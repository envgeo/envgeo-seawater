"""Depth profile observation grouping / 深度プロファイルの観測単位の検証。"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAGE = Path(__file__).resolve().parents[1] / "pages" / "37_Depth_Profile.py"
spec = importlib.util.spec_from_file_location("depth_profile_grouping", PAGE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_distinct_observations_and_incomplete_identifiers():
    """Different days/cruises do not connect; incomplete metadata become points.

    異なる日・航海を分け、識別情報が不足する行は点として表示する。
    """
    frame = pd.DataFrame({
        "Latitude_degN": [35.] * 8, "Longitude_degE": [135.] * 8,
        "Year": [2020] * 8, "Month": [5] * 8,
        "Day": [1, 1, 2, 2, 1, 1, None, None],
        "Cruise": ["A", "A", "A", "A", "B", "B", "", ""],
        "reference": ["Source"] * 8,
        "Depth_m": [0, 100, 0, 100, 0, 100, 0, 100],
        "d18O": [-.9, -.8, -.6, -.5, .1, .2, .3, .4],
    })
    classified = module.classify_profile_rows(frame)
    assert classified["_profile_group"].notna().sum() == 6
    assert classified["_profile_group"].iloc[0] == classified["_profile_group"].iloc[1]
    assert len(set(classified["_profile_group"].iloc[[0, 2, 4]])) == 3
    fig, ax = plt.subplots()
    missing, ambiguous, assumed = module.draw_profile_groups(ax, frame, "d18O", color="blue", linewidth=1,
                                                   linestyle="-", alpha=1, label="test")
    assert (missing, ambiguous, assumed) == (2, 0, 6)
    lines = [line for line in ax.lines if line.get_linestyle() != "None"]
    points = [line for line in ax.lines if line.get_linestyle() == "None"]
    assert len(lines) == 1 and len(points) == 1
    assert np.isnan(lines[0].get_xdata()).sum() == 3
    assert set(points[0].get_xdata()) == {0.3, 0.4}
    plt.close(fig)


def test_profile_id_and_dates_prevent_cross_observation_connections():
    """Use explicit IDs and distinguish known days / 観測IDと日付で区切る。"""
    frame = pd.DataFrame({
        "Profile_ID": ["P1", "P1", "P2", "P2", "P1", "P1"],
        "Cruise": ["A"] * 6, "Date": ["2020-05-01"] * 4 + ["2020-05-02"] * 2,
        "Depth_m": [0, 100] * 3, "d18O": [0, 1, 2, 3, 4, 5],
    })
    result = module.classify_profile_rows(frame)
    assert result["_profile_group"].notna().all()
    assert len(set(result["_profile_group"])) == 3
    assert set(result["_profile_method"]) == {"profile ID"}


def test_repeated_depths_without_profile_id_are_not_connected():
    """Repeated depths are ambiguous / 水深重複がある場合は接続しない。"""
    frame = pd.DataFrame({
        "Latitude_degN": [35.] * 4, "Longitude_degE": [135.] * 4,
        "Year": [2020] * 4, "Month": [5] * 4, "Day": [1] * 4,
        "Cruise": ["A"] * 4, "Depth_m": [0, 100, 0, 100],
        "d18O": [0., 1., 2., 3.],
    })
    result = module.classify_profile_rows(frame)
    assert result["_profile_group"].isna().all()
    assert set(result["_profile_method"]) == {"ambiguous repeated depths"}


def test_nasa_inference_preserves_source_runs_and_repeated_depths():
    """Filtering cannot join separated runs; repeated depths remain connected.

    絞り込みで離れた元行を結合せず、水深重複も接続する。
    """
    source = module.envgeo_utils.OVERLAP_SOURCE_COLUMN
    row = module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({
        source: ['NASA GISS global'] * 8,
        row: list(range(8)),
        'reference': ['A', 'A', 'B', 'A', 'A', 'C', 'C', 'C'],
        'Latitude_degN': [35.] * 8, 'Longitude_degE': [135.] * 8,
        'Year': [2020] * 8, 'Month': [5] * 8,
        'Depth_m': [0, 100, 0, 0, 100, 0, 100, 0],
        'd18O': list(range(8)),
    })
    lookup = module.build_inferred_profile_lookup(frame)
    assert lookup[("NASA GISS global", 0)][0] == lookup[("NASA GISS global", 1)][0]
    assert lookup[("NASA GISS global", 0)][0] != lookup[("NASA GISS global", 3)][0]
    assert lookup[("NASA GISS global", 5)][0] == lookup[("NASA GISS global", 6)][0] == lookup[("NASA GISS global", 7)][0]
    subset = frame.iloc[[0, 1, 3, 4, 5, 6]]
    result = module.classify_profile_rows(subset, lookup, {"NASA GISS global"})
    assert result['_profile_group'].notna().sum() == 6
    assert module.profile_visibility(subset, 'd18O', False, inferred_lookup=lookup, inferred_sources={"NASA GISS global"}).tolist() == [True, True, True, True, True, True]
    assert not module.profile_visibility(subset, 'd18O', False, inferred_lookup=lookup, inferred_sources=set()).any()
    assert module.profile_visibility(subset, 'd18O', True, inferred_lookup=lookup, inferred_sources=set()).all()
    fig, ax = plt.subplots()
    module.draw_profile_groups(ax, frame.iloc[5:8], 'd18O', color='blue', linewidth=1,
                               linestyle='-', alpha=1, label='NASA', inferred_lookup=lookup, inferred_sources={"NASA GISS global"})
    assert list(ax.lines[0].get_ydata()[:3]) == [0, 0, 100]
    assert list(ax.lines[0].get_xdata()[:3]) == [5, 7, 6]
    plt.close(fig)


def test_coral_inference_does_not_merge_sources_and_overrides_ambiguous_fallback():
    """Coral and NASA runs stay separate and Coral can be switched off.

    CoralとNASAの元行を分け、Coralの推定を切り替える。
    """
    source = module.envgeo_utils.OVERLAP_SOURCE_COLUMN
    row = module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ["NASA GISS global"] * 2 + ["CoralHydro2k global"] * 3,
        row: [0, 1, 0, 1, 2], "reference": ["A"] * 5,
        "Latitude_degN": [35.] * 5, "Longitude_degE": [135.] * 5,
        "Year": [2020] * 5, "Month": [5] * 5, "Day": [1] * 5,
        "Cruise": ["A"] * 5, "Depth_m": [0, 100, 0, 100, 0], "d18O": [0., 1., 2., 3., 4.]})
    lookup = module.build_inferred_profile_lookup(frame)
    coral = frame.iloc[2:]
    on = module.classify_profile_rows(coral, lookup, {"CoralHydro2k global"})
    off = module.classify_profile_rows(coral, lookup, set())
    assert on["_profile_group"].nunique() == 1 and on["_profile_group"].notna().all()
    assert off["_profile_group"].isna().all()
    assert lookup[("NASA GISS global", 0)][0] != lookup[("CoralHydro2k global", 0)][0]
    assert module.profile_visibility(coral, "d18O", False, inferred_lookup=lookup, inferred_sources={"CoralHydro2k global"}).all()
    assert not module.profile_visibility(coral, "d18O", False, inferred_lookup=lookup, inferred_sources=set()).any()


def test_inferred_grouping_preserves_boundaries_before_filtering():
    """Keep original boundaries even when the separating row is filtered out.

    旧版の隣接判定を使い、別データセットやアップロードをまたいで結ばない。
    """
    source = module.envgeo_utils.OVERLAP_SOURCE_COLUMN
    row = module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['CoralHydro2k global'] * 3 + ['NASA GISS global'] * 2 + ['Uploaded data'],
        row: [0, 1, 2, 0, 1, 0], 'reference': ['A', 'B', 'A', 'A', 'A', 'A'],
        'Latitude_degN': [35.] * 6, 'Longitude_degE': [135.] * 6,
        'Year': [2020] * 6, 'Month': [None] * 6,
        'Depth_m': [0., 50., 100., 0., 100., 0.], 'd18O': [0., np.nan, 1., 2., 3., 4.]})
    lookup = module.build_inferred_profile_lookup(frame, 'd18O')
    assert lookup[('CoralHydro2k global', 0)][0] != lookup[('CoralHydro2k global', 2)][0]
    assert lookup[('NASA GISS global', 0)][0] != lookup[('CoralHydro2k global', 0)][0]
    assert ('Uploaded data', 0) not in lookup
    result = module.profile_visibility(frame, 'd18O', False, inferred_lookup=lookup,
                                       inferred_sources={'CoralHydro2k global', 'NASA GISS global'})
    assert result.tolist() == [False, False, False, True, True, False]


def test_bundled_boundaries_include_date_and_cast_before_filtering():
    """Known dates and cast IDs split runs; missing values never join dates.

    日付とキャストIDの変化で区切り、欠損行を介して異なる日を結ばない。
    """
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['Around Japan'] * 6, row: range(6), 'reference': ['A'] * 6,
        'Latitude_degN': [35.] * 6, 'Longitude_degE': [135.] * 6,
        'Year': [2020] * 6, 'Month': [5] * 6, 'Day': [1, 1, None, 2, 2, 2],
        'Cast_ID': ['A', 'A', 'A', 'A', 'B', 'B'],
        'Depth_m': [100., 0., 50., 0., 100., 0.], 'd18O': [1., 0., np.nan, 2., 3., 4.]})
    lookup = module.build_inferred_profile_lookup(frame)
    groups = [lookup[('Around Japan', i)][0] for i in range(6)]
    assert groups[0] == groups[1] and groups[4] == groups[5]
    assert len({groups[0], groups[2], groups[3], groups[4]}) == 4
    assert module.profile_visibility(frame, 'd18O', False, inferred_lookup=lookup,
        inferred_sources={'Around Japan'}).tolist() == [True, True, False, False, True, True]


def test_missing_coordinates_do_not_form_an_inferred_site():
    """Missing coordinates do not establish a site / 座標欠損を同一地点とみなさない。"""
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['Around Japan'] * 2, row: [0, 1],
        'Latitude_degN': [np.nan, np.nan], 'Longitude_degE': [135., 135.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Depth_m': [0., 100.], 'd18O': [0., 1.]})
    lookup = module.build_inferred_profile_lookup(frame)
    assert lookup[('Around Japan', 0)][0] is None
    assert lookup[('Around Japan', 1)][0] is None


def test_distance_limit_uses_first_point_and_handles_dateline():
    """Distance changes groups without allowing chaining / 基準点距離で連鎖を防ぐ。"""
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['Around Japan'] * 3, row: [0, 1, 2],
        'Latitude_degN': [0.] * 3, 'Longitude_degE': [179.999, -179.998, -179.995],
        'Year': [2020] * 3, 'Month': [5] * 3, 'Day': [1] * 3})
    a = module.build_inferred_profile_lookup(frame, distance_m=100)
    b = module.build_inferred_profile_lookup(frame, distance_m=500)
    assert a[('Around Japan', 0)][0] != a[('Around Japan', 1)][0]
    assert b[('Around Japan', 0)][0] == b[('Around Japan', 1)][0]
    assert b[('Around Japan', 0)][0] != b[('Around Japan', 2)][0]


def test_upload_groups_preserve_original_boundaries_after_filtering():
    """A removed separator never joins uploads / 間の行を除いても別観測を結ばない。"""
    frame = pd.DataFrame({'Cruise': ['A'] * 5, 'Station': ['S', 'S', 'T', 'S', 'S'],
        'Date': ['2020-05-01'] * 5, 'Month': [5] * 5,
        'Latitude_degN': [35.] * 5, 'Longitude_degE': [135.] * 5,
        'Depth_m': [0., 10., 0., 20., 30.], 'd18O': [0., 1., 2., 3., 4.]})
    assigned = module.assign_uploaded_profile_groups(frame)
    filtered = assigned.iloc[[0, 1, 3, 4]]
    grouped = module.classify_profile_rows(filtered)
    assert grouped['_profile_group'].iloc[0] == grouped['_profile_group'].iloc[1]
    assert grouped['_profile_group'].iloc[2] == grouped['_profile_group'].iloc[3]
    assert grouped['_profile_group'].iloc[0] != grouped['_profile_group'].iloc[2]
    assert module.profile_visibility(filtered, 'd18O', False).all()


def test_horizontal_continuous_data_never_connect():
    """Continuous surface observations are points / 連続表層観測は線で結ばない。"""
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['CoralHydro2k global'] * 2, row: [1, 2],
        'reference': [module.HORIZONTAL_REFERENCE] * 2, 'Latitude_degN': [-18.] * 2,
        'Longitude_degE': [146., 146.001], 'Year': [2012] * 2, 'Month': [2] * 2,
        'Depth_m': [1.9, 1.9], 'd18O': [0., 1.]})
    lookup = module.build_inferred_profile_lookup(frame, distance_m=1000)
    for sources in ({'CoralHydro2k global'}, set()):
        assert not module.profile_visibility(frame, 'd18O', False, inferred_lookup=lookup, inferred_sources=sources).any()
        assert module.profile_visibility(frame, 'd18O', True, inferred_lookup=lookup, inferred_sources=sources).all()


def test_same_depth_only_is_unconnected_across_plot_and_map():
    """Same-depth observations are points / 同じ水深だけの場合は単独点。"""
    frame = pd.DataFrame({'Profile_ID': ['A', 'A'], 'Month': [5, 5],
        'Depth_m': [1.9, 1.9], 'd18O': [0., 1.], 'Latitude_degN': [35., 35.],
        'Longitude_degE': [135., 135.]})
    frame = module.assign_uploaded_profile_groups(frame)
    assert not module.profile_visibility(frame, 'd18O', False).any()
    assert module.profile_visibility(frame, 'd18O', True).all()
    points, stats = module.profile_map_points(frame, 'd18O', False)
    assert points.empty and stats['profiles'] == 0
    points, stats = module.profile_map_points(frame, 'd18O', True)
    assert len(points) == 2 and stats['points'] == 2


def test_separate_time_field_warns_without_splitting():
    """Time differences are reported without assuming separate casts.

    時刻差は表示するが、別キャストと決めて分割しない。
    """
    frame = pd.DataFrame({'Profile_ID': ['A', 'A'], 'Date': ['2020-05-01'] * 2,
        'Time': ['10:00:00', '12:00:00'], 'Month': [5, 5],
        'Depth_m': [0., 100.], 'd18O': [0., 1.]})
    frame = module.assign_uploaded_profile_groups(frame)
    assert module.count_profile_time_spans(frame, 'd18O') == 1
    assert module.profile_visibility(frame, 'd18O', False).all()


def test_exported_groups_match_draw_states_and_preserve_user_columns():
    """Export real groups and states, without overwriting upload columns.

    描画と一致するグループを出力し、同名の利用者列を上書きしない。
    """
    frame = pd.DataFrame({'Cruise': ['A'] * 3, 'Station': ['S', 'S', 'T'],
        'Date': ['2020-05-01'] * 3, 'Month': [5] * 3,
        'Latitude_degN': [35.] * 3, 'Longitude_degE': [135., 135.002, 135.],
        'Depth_m': [0., 100., 30.], 'd18O': [0., 1., 2.],
        'EnvGeo profile group ID': ['original'] * 3})
    prepared = module.assign_uploaded_profile_groups(frame, 500)
    out, names = module.profile_export_rows(prepared, 'd18O', True)
    ids = out[names['EnvGeo profile group ID']].tolist()
    assert ids[0] == ids[1] and ids[1] != ids[2]
    assert out['EnvGeo profile group ID'].tolist() == ['original'] * 3
    assert out[names['EnvGeo profile display state']].tolist() == ['profile line', 'profile line', 'unconnected point']
    assert out[names['EnvGeo source row (0-based)']].tolist() == [0, 1, 2]


def test_reference_export_uses_original_source_and_groups():
    """Bundled rows expose their pre-filter source and group IDs.

    同梱データの元出典・元行・フィルター前のグループを出力する。
    """
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    original = pd.DataFrame({source: ['Around Japan'] * 3, row: [3, 4, 5],
        'reference': ['A'] * 3, 'Latitude_degN': [35.] * 3, 'Longitude_degE': [135.] * 3,
        'Year': [2020] * 3, 'Month': [5] * 3, 'Day': [1] * 3,
        'Depth_m': [0., 50., 100.], 'd18O': [0., 1., 2.]})
    lookup = module.build_inferred_profile_lookup(original)
    filtered = original.iloc[[0, 2]]
    out, names = module.profile_export_rows(filtered, 'd18O', False, True, lookup, {'Around Japan'})
    assert out[names['EnvGeo source']].tolist() == ['Around Japan', 'Around Japan']
    assert out[names['EnvGeo source row (0-based)']].tolist() == [3, 5]
    assert out[names['EnvGeo profile group ID']].nunique() == 1
    assert out[names['EnvGeo profile grouping method']].tolist() == ['source inferred'] * 2
    assert out[names['EnvGeo profile display state']].tolist() == ['profile line'] * 2


def test_around_japan_inference_keeps_sources_and_uploads_separate():
    """Missing days can be inferred within Around Japan, never across sources.

    日が欠けたAround Japanは推定し、出典やアップロードをまたがない。
    """
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    frame = pd.DataFrame({source: ['Around Japan', 'Around Japan', 'NASA GISS global', 'NASA GISS global', 'Uploaded data', 'Uploaded data'],
                          row: [0, 1, 0, 1, 0, 1], 'reference': ['A'] * 6,
                          'Latitude_degN': [35.] * 6, 'Longitude_degE': [135.] * 6,
                          'Year': [2020] * 6, 'Month': [5] * 6, 'Day': [None] * 6,
                          'Cruise': ['A'] * 6, 'Depth_m': [0., 100.] * 3,
                          'd18O': [0., 1., 2., 3., 4., 5.]})
    lookup = module.build_inferred_profile_lookup(frame, 'd18O')
    assert lookup[('Around Japan', 0)][0] == lookup[('Around Japan', 1)][0]
    assert lookup[('Around Japan', 0)][0] != lookup[('NASA GISS global', 0)][0]
    assert ('Uploaded data', 0) not in lookup
    visible = module.profile_visibility(frame, 'd18O', False, inferred_lookup=lookup,
                                        inferred_sources={'Around Japan', 'NASA GISS global'})
    assert visible.tolist() == [True, True, True, True, False, False]
    assert not module.profile_visibility(frame.iloc[:2], 'd18O', False, inferred_lookup=lookup,
                                          inferred_sources=set()).any()


def test_infinite_reference_values_match_drawing_counts_and_csv(monkeypatch):
    """Exclude non-finite reference points consistently / 同梱の非有限値を一貫して除外する。"""
    from contextlib import nullcontext
    from io import BytesIO
    import envgeo_utils as u
    frame = pd.DataFrame({
        'Profile_ID': ['P'] * 6, 'Cruise': ['A'] * 6, 'Year': [2020] * 6,
        'Month': [5] * 6, 'Day': [1] * 6, 'd18O': [0., np.inf, -np.inf, .5, .7, 1.],
        'Depth_m': [0., 10., 20., np.inf, -np.inf, 100.],
    })
    fig, ax = plt.subplots()
    module.draw_profile_groups(ax, frame, 'd18O', color='blue', linewidth=1,
                               linestyle='-', alpha=1, label='reference', show_unconnected=False)
    line = ax.lines[0]
    assert list(line.get_xdata()[:2]) == [0., 1.]
    assert list(line.get_ydata()[:2]) == [0., 100.]
    assert not np.isinf(line.get_xdata()).any() and not np.isinf(line.get_ydata()).any()
    visible = module.profile_visibility(frame, 'd18O', False)
    assert visible.tolist() == [True, False, False, False, False, True]
    output = []
    monkeypatch.setattr(u.st, 'expander', lambda *a, **k: nullcontext())
    monkeypatch.setattr(u.st, 'caption', lambda *a, **k: None)
    monkeypatch.setattr(u.st, 'dataframe', lambda *a, **k: None)
    monkeypatch.setattr(u.st, 'download_button', lambda label, data, **kwargs: output.append(data))
    def condition(rows):
        invalid = ~(np.isfinite(rows['d18O']) & np.isfinite(rows['Depth_m']))
        return module.profile_visibility(rows, 'd18O', False) | invalid
    u.display_separate_filtered_tables(frame, pd.DataFrame(), ['d18O', 'Depth_m'], 'depth_profile',
                                        reference_condition=condition, require_finite=True)
    exported = pd.read_csv(BytesIO(output[0]))
    assert exported['Plotted'].tolist() == visible.tolist()
    assert 'invalid d18O' in exported.loc[1, 'Plot exclusion reason']
    assert 'invalid Depth_m' in exported.loc[3, 'Plot exclusion reason']
    plt.close(fig)
    fig, ax = plt.subplots()
    module.draw_profile_groups(ax, frame.iloc[1:5], 'd18O', color='blue', linewidth=1,
                               linestyle='-', alpha=1, label='reference', show_unconnected=True)
    assert not ax.lines
    plt.close(fig)


def test_profile_color_mean_handles_missing_and_dateline():
    """Use finite values and circular longitude means / 欠損除外と経度の円平均を確認。"""
    frame = pd.DataFrame({'Longitude_degE': [179., -179., np.nan], 'Salinity': [30., np.nan, 34.]})
    assert abs(abs(module.profile_mean(frame, 'Longitude_degE')) - 180.) < 1e-8
    assert module.profile_mean(frame, 'Salinity') == 32.
    assert np.isnan(module.profile_mean(frame, 'missing'))
    assert np.isnan(module.profile_mean(pd.DataFrame({'Longitude_degE': [0., 180.]}), 'Longitude_degE'))


def test_profile_mean_color_draws_lines_and_missing_color():
    """Each line uses one group mean; missing values use fallback color.

    線全体に平均の色を使い、欠損時は固定色にする。
    """
    frame = pd.DataFrame({'Profile_ID': ['A', 'A', 'B', 'B'], 'Year': [2020] * 4,
        'Month': [5] * 4, 'Day': [1] * 4, 'Cruise': ['C'] * 4,
        'Depth_m': [0., 100., 0., 100.], 'd18O': [0., 1., 2., 3.],
        'Salinity': [30., 34., np.nan, np.nan]})
    fig, ax = plt.subplots()
    seen = []
    def mapper(value):
        seen.append(value)
        return 'blue' if np.isfinite(value) else 'gray'
    module.draw_profile_groups(ax, frame, 'd18O', color='red', linewidth=1,
        linestyle='-', alpha=1, label='test', show_line_markers=True,
        color_mapper=mapper, color_column='Salinity')
    assert seen[0] == 32. and np.isnan(seen[1])
    assert len(ax.collections[0].get_segments()) == 2
    assert len(ax.collections[1].get_offsets()) == 4
    assert module.profile_visibility(frame, 'd18O', False).all()
    plt.close(fig)


def test_profile_color_category_requires_single_value():
    """Ambiguous categories are not silently assigned to a profile.

    複数の分類値を持つプロファイルの色を勝手に決めない。
    """
    assert module.profile_color_value(pd.DataFrame({'Cruise': ['A', 'A', None]}), 'Cruise', True) == 'A'
    assert module.profile_color_value(pd.DataFrame({'Cruise': ['A', 'B']}), 'Cruise', True) is None
    assert module.profile_color_value(pd.DataFrame({'Cruise': [None, None]}), 'Cruise', True) is None


def test_profile_map_shallowest_and_coordinate_fallback():
    """Choose one mappable sample per line, plus enabled singletons.

    線ごとの最浅有効座標と表示中の単独点を選択する。
    """
    frame = pd.DataFrame({
        'Profile_ID': ['A','A','B','B','C','C','D',None],
        'Station': ['S1','S1','S2','S2','S3','S3','S4',None],
        'Cruise': ['X']*7+[None], 'Year':[2020]*8, 'Month':[5]*8, 'Day':[1]*8,
        'Depth_m':[0.,100.,20.,50.,0.,50.,7.,8.], 'd18O':[0.,.1,.2,.3,.4,.5,.6,.7],
        'Latitude_degN':[None,35.,36.,36.,None,None,37.,38.],
        'Longitude_degE':[None,135.,136.,136.,None,None,137.,138.],
    })
    points, stats = module.profile_map_points(frame, 'd18O', False)
    assert points['Profile_ID'].tolist() == ['A', 'B']
    assert points['Depth_m'].tolist() == [100., 20.]
    assert stats == {'profiles': 3, 'points': 0, 'missing_coordinates': 1, 'fallback': 1}
    points, stats = module.profile_map_points(frame, 'd18O', True)
    assert len(points) == 4 and set(points['Depth_m']) == {100.,20.,7.,8.}
    assert stats == {'profiles': 3, 'points': 2, 'missing_coordinates': 1, 'fallback': 1}


def test_shared_sampling_map_view_world_and_empty():
    """Use a broad view for worldwide locations and a safe empty fallback.

    全球地点は広い範囲で表示し、地点がない場合は既定値に戻す。
    """
    coords = pd.DataFrame({'Longitude_degE': [-170., -90., 0., 90., 170.],
                           'Latitude_degN': [-60., 0., 60., 10., -10.]})
    lat, lon, zoom = module.envgeo_utils.sampling_map_view(coords)
    assert -90 <= lat <= 90 and -180 <= lon <= 180 and 1 <= zoom <= 2
    assert module.envgeo_utils.sampling_map_view(pd.DataFrame({
        'Longitude_degE': [], 'Latitude_degN': []})) == (36., 138., 4.)


def test_saved_groups_restore_with_separate_export_ids_and_original_source():
    source, row = module.envgeo_utils.OVERLAP_SOURCE_COLUMN, module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    original = pd.DataFrame({source: ['NASA GISS global'] * 2, row: [10, 11],
        'Latitude_degN': [35., 35.], 'Longitude_degE': [135., 135.],
        'Year': [2020, 2020], 'Month': [5, 5],
        'Depth_m': [0., 100.], 'd18O': [-.3, -.1]})
    lookup = module.build_inferred_profile_lookup(original)
    first, _ = module.profile_export_rows(original, 'd18O', False, True, lookup, {'NASA GISS global'})
    second, _ = module.profile_export_rows(original, 'd18O', False, True, lookup, {'NASA GISS global'})
    assert first['EnvGeo profile export ID'].iloc[0] != second['EnvGeo profile export ID'].iloc[0]
    uploaded = pd.concat([first, second], ignore_index=True).drop(columns=[source, row])
    without = module.classify_profile_rows(module.assign_uploaded_profile_groups(uploaded))
    assert without['_profile_group'].isna().all()
    restored = module.assign_uploaded_profile_groups(uploaded, restore_saved=True)
    classified = module.classify_profile_rows(restored)
    groups = classified['_profile_group'].tolist()
    assert groups[0] == groups[1] and groups[2] == groups[3] and groups[0] != groups[2]
    assert restored['EnvGeo source'].tolist() == ['NASA GISS global'] * 4
    assert restored['d18O'].tolist() == [-.3, -.1, -.3, -.1]
    out, names = module.profile_export_rows(restored, 'd18O', False)
    assert out[names['EnvGeo profile display state']].tolist() == ['profile line'] * 4


def test_legacy_saved_group_can_be_restored_explicitly():
    frame = pd.DataFrame({'EnvGeo source': ['Around Japan'] * 2,
                          'EnvGeo profile group ID': ['legacy-group'] * 2,
                          'Month': [5, 5], 'Depth_m': [0., 100.], 'd18O': [0., 1.]})
    restored = module.assign_uploaded_profile_groups(frame, restore_saved=True)
    assert module.classify_profile_rows(restored)['_profile_group'].nunique() == 1


def test_csv_roundtrips_keep_columns_values_provenance_and_grouping():
    import io
    source = module.envgeo_utils.OVERLAP_SOURCE_COLUMN
    row = module.envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    original = pd.DataFrame({source: ['NASA GISS global'] * 2, row: [10, 11],
        'Latitude_degN': [35., 35.], 'Longitude_degE': [135., 135.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Depth_m': [0., 100.],
        'd18O': [-.3, -.1], 'EnvGeo profile group ID': ['user A', 'user B'],
        'EnvGeo profile metadata schema': ['user schema A', 'user schema B'],
        'user note': ['alpha', 'beta']})
    lookup = module.build_inferred_profile_lookup(original)
    exported, names = module.profile_export_rows(original, 'd18O', False, True, lookup, {'NASA GISS global'})
    exported = exported.drop(columns=[source, row])
    initial_columns = list(exported.columns)
    for _ in range(3):
        loaded = pd.read_csv(io.StringIO(exported.to_csv(index=False)))
        loaded = module.envgeo_utils.prepare_uploaded_data(loaded)
        assigned = module.assign_uploaded_profile_groups(loaded, restore_saved=True)
        classified = module.classify_profile_rows(assigned)
        assert classified['_profile_group'].iloc[0] == classified['_profile_group'].iloc[1]
        exported, names = module.profile_export_rows(assigned, 'd18O', False)
        # Normal preparation may add columns once; future exports must not add metadata columns.
        exported = exported.drop(columns=[c for c in (source, row, module.UPLOAD_GROUP_COLUMN,
            module.UPLOAD_METHOD_COLUMN, module.UPLOAD_ROW_COLUMN) if c in exported])
        if _ == 0:
            stable_columns = list(exported.columns)
        else:
            assert list(exported.columns) == stable_columns
        assert set(initial_columns).issubset(exported.columns)
        assert exported['EnvGeo profile group ID'].tolist() == ['user A', 'user B']
        assert exported['EnvGeo profile metadata schema'].tolist() == ['user schema A', 'user schema B']
        assert exported['user note'].tolist() == ['alpha', 'beta']
        assert exported[names['EnvGeo source']].tolist() == ['NASA GISS global'] * 2
        assert exported[names['EnvGeo source row (0-based)']].tolist() == [10, 11]
        assert exported[names['EnvGeo profile display state']].tolist() == ['profile line'] * 2
        assert exported['Depth_m'].tolist() == [0., 100.]
        assert exported['d18O'].tolist() == [-.3, -.1]


def test_unrecognized_schema_never_overwrites_user_columns():
    frame = pd.DataFrame({'EnvGeo profile metadata schema': ['not envgeo'] * 2,
                          'EnvGeo source': ['user source'] * 2,
                          'Depth_m': [0., 100.], 'd18O': [-.3, -.1]})
    out, names = module.profile_export_rows(frame, 'd18O', False)
    assert out['EnvGeo source'].tolist() == ['user source'] * 2
    assert out['EnvGeo profile metadata schema'].tolist() == ['not envgeo'] * 2
    assert names['EnvGeo source'] != 'EnvGeo source'
