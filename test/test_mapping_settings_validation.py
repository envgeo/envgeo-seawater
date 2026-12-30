"""Validate Mapping settings without applying them.

Mappingの設定を適用せずに検証する。
"""

import copy
import json

import pandas as pd
import pytest

import envgeo_mapping_settings as mapping
import envgeo_user_data
import envgeo_utils


@pytest.fixture
def snapshot():
    """A representative bundled-data configuration / 同梱データの設定例。"""
    return {
        'format': mapping.FORMAT, 'version': 1, 'source': envgeo_utils.data_source_ENVGEO,
        'fingerprint': 'a' * 64, 'upload': None, 'app_version': '1.3.6.dev0',
        'code_sha256': {'32_Isotope_Hydrographic_Mapping.py': 'b' * 64},
        'settings_prepared_at_utc': '2026-12-17T10:00:00Z',
        'filters': {'selected_dataset': ['EnvGeo Dataset'], 'selected_references': [],
            'selected_cruise': [], 'selected_months': [1, 6, 12], 'year_range': [2015, 2021],
            'longitude_range': [120, 150], 'latitude_range': [20, 45],
            'depth_range': [0, 1000], 'salinity_range': [20, 36],
            'd18o_range': [-5, 2], 'temperature_range': [0, 30]},
        'display': {'map_type': 'Scatter Map', 'map_center': 'Pacific (180°)',
            'mapped_parameter': 'd18O', 'region_preset': 'Dataset default',
            'longitude_range': [120, 145], 'latitude_range': [20, 45],
            'colormap': 'Jet', 'reverse_colormap': False, 'color_range': [-2, 1],
            'show_upload_missing': True, 'show_title': True,
            'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0], 'colorbar_font_size': 12,
            'colorbar_thickness': 4, 'colorbar_length': 50, 'show_legend': False,
            'legend_position': 'Upper right', 'longitude_tick_spacing': 0.0,
            'latitude_tick_spacing': 0.0, 'tick_font_size': 15,
            'map_style': envgeo_utils.MAP_MODE_OPTIONS[0]},
    }


@pytest.fixture
def uploaded():
    """Synthetic upload settings / 架空アップロードの設定。"""
    return {'fingerprint': 'c' * 64,
        'mapping': {'Longitude_degE': 'lon', 'Latitude_degN': 'lat'}, 'color_source': 'tracer',
        'marker': {'match_reference': False, 'color_mode': 'Use current colorbar when possible',
            'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
            'size': 140, 'outline_width': 1.2, 'opacity': 0.95, 'outline_color': '#111111'}}


@pytest.mark.parametrize('map_type', ['Scatter Map', 'Contour Map'])
def test_valid_bundled_and_uploaded_settings(snapshot, uploaded, map_type):
    """Both map types and JSON round trips validate without mutation.

    両地図形式とJSON往復を、設定の変更なしに検証する。
    """
    snapshot['display']['map_type'] = map_type
    before = copy.deepcopy(snapshot)
    assert mapping.validate(snapshot) == before
    assert snapshot == before
    assert mapping.validate(json.loads(json.dumps(snapshot))) == before
    snapshot['upload'] = uploaded
    assert mapping.validate(snapshot) == snapshot
    if map_type == 'Scatter Map':
        snapshot['display']['mapped_parameter'] = 'Uploaded: tracer'
        assert mapping.validate(snapshot) == snapshot


@pytest.mark.parametrize('field', ['format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'])
def test_required_fields_are_not_optional(snapshot, field):
    """Reject missing top-level fields / 必須項目の不足を拒否する。"""
    del snapshot[field]
    with pytest.raises(ValueError):
        mapping.validate(snapshot)


def test_separate_upload_ranges_are_optional_and_validate_bounds(snapshot, uploaded):
    snapshot["upload"] = uploaded
    assert "upload_spatial_ranges" not in mapping.validate(snapshot)["filters"]
    ranges = {"longitude_range": [-70, 140], "latitude_range": [20, 65], "depth_range": [0, 30]}
    snapshot["filters"]["upload_spatial_ranges"] = ranges
    assert mapping.validate(snapshot)["filters"]["upload_spatial_ranges"] == ranges
    for key, bad in (("longitude_range", [-181, 140]), ("latitude_range", [65, 20]),
                     ("depth_range", [0, float("inf")])):
        invalid = copy.deepcopy(snapshot)
        invalid["filters"]["upload_spatial_ranges"][key] = bad
        with pytest.raises(ValueError, match="uploaded"):
            mapping.validate(invalid)


def test_separate_upload_ranges_override_shared_spatial_limits_only():
    frame = pd.DataFrame({
        "Longitude_degE": [135., 295., 295., 135., None],
        "Latitude_degN": [35., 40., 65., 35., None],
        "Depth_m": [5., 30., 5., 40., None],
    })
    filters = {
        "area_filter_preset": "Japan and surrounding area",
        "apply_upload_geography": True,
        "longitude_range": [120, 145], "latitude_range": [20, 45], "depth_range": [0, 10],
        "upload_spatial_ranges": {
            "longitude_range": [-70, 140], "latitude_range": [20, 50], "depth_range": [0, 30],
        },
    }
    assert envgeo_utils.upload_spatial_filter_reasons(frame, filters).tolist() == [
        "", "", "Outside uploaded latitude range", "Outside uploaded depth range", "",
    ]


@pytest.mark.parametrize('group,key,value', [
    ('root', 'version', True), ('root', 'version', 2), ('root', 'fingerprint', 'xyz'),
    ('root', 'source', []), ('root', 'unknown', 1), ('root', 'code_sha256', {'page': 'z' * 64}),
    ('filters', 'selected_months', [13]), ('filters', 'depth_range', [10, 0]),
    ('filters', 'year_range', [float('nan'), 1]), ('filters', 'extra', True),
    ('filters', 'depth_range', [0, 10 ** 1000]),
    ('filters', 'missing_value_policy', 'unknown'),
    ('filters', 'missing_value_fields', ['Temperature_degC', 'Temperature_degC']),
    ('filters', 'missing_value_fields', ['Salinity']),
    ('display', 'map_type', 'Other'), ('display', 'map_center', []),
    ('display', 'longitude_range', [-180, 180]), ('display', 'latitude_range', [20, 20]),
    ('display', 'color_range', [0, float('inf')]), ('display', 'reverse_colormap', 1),
    ('display', 'colormap', 'not-a-colormap'), ('display', 'longitude_tick_spacing', 0.01),
    ('display', 'colorbar_length', 101), ('display', 'extra', 1), ('display', 'exclude_nasa_x', 'false'),
    ('display', 'exclude_environmental_notes', 'false'), ('display', 'exclude_land_crossings', 0),
    ('display', 'show_contour_upload_markers', 'false'),
    ('display', 'show_contour_reference_markers', 'false'),
    ('display', 'contour_color_bands', 300), ('display', 'contour_color_bands', 50.0),
    ('display', 'contour_color_bands', '100'),
    ('root', 'uploaded_filename', '/private/observations.csv'),
    ('root', 'uploaded_filename', 12),
])
def test_invalid_values_are_rejected(snapshot, group, key, value):
    """Reject invalid types, ranges, choices and unknown fields.

    型・範囲・選択肢の不正と未知の項目を拒否する。
    """
    target = snapshot if group == 'root' else snapshot[group]
    target[key] = value
    before = copy.deepcopy(snapshot)
    with pytest.raises(ValueError):
        mapping.validate(snapshot)
    assert snapshot.keys() == before.keys()


def test_missing_nested_fields_and_invalid_upload(snapshot, uploaded):
    """Reject incomplete settings and incompatible upload-only contour colors.

    項目不足と独自列のコンター指定を拒否する。
    """
    for group, field in [('filters', 'depth_range'), ('display', 'map_style')]:
        candidate = copy.deepcopy(snapshot)
        del candidate[group][field]
        with pytest.raises(ValueError):
            mapping.validate(candidate)
    snapshot['upload'] = uploaded
    snapshot['display'].update(map_type='Contour Map', mapped_parameter='Uploaded: tracer')
    with pytest.raises(ValueError, match='uploaded map parameter'):
        mapping.validate(snapshot)
    snapshot['display'].update(map_type='Scatter Map', mapped_parameter='d18O')
    uploaded['mapping']['Latitude_degN'] = 'lon'
    with pytest.raises(ValueError, match='column assignments'):
        mapping.validate(snapshot)


def test_unassigned_coordinates_and_optional_metadata(snapshot, uploaded):
    """Accept an unassigned coordinate and absent version metadata.

    座標の未割当と任意の版情報の欠落を受け付ける。
    """
    uploaded['mapping']['Latitude_degN'] = envgeo_user_data.COLUMN_NOT_ASSIGNED
    snapshot['upload'] = uploaded
    for key in ('app_version', 'code_sha256', 'settings_prepared_at_utc'):
        del snapshot[key]
    assert mapping.validate(snapshot) == snapshot


@pytest.fixture
def matching_data(snapshot, uploaded):
    """Matching synthetic tables and fingerprints / 照合値が一致する架空データ。"""
    bundled = pd.DataFrame({'Dataset': ['EnvGeo Dataset', 'EnvGeo Dataset'],
                            'Longitude_degE': [130., 131.], 'd18O': [-1., 0.]})
    user = pd.DataFrame({'lon': [130., 131.], 'lat': [30., 31.], 'tracer': [1., 2.]})
    snapshot['fingerprint'] = mapping.fingerprint(bundled)
    uploaded['fingerprint'] = mapping.fingerprint(user)
    snapshot['upload'] = uploaded
    return bundled, user


def test_matching_data_do_not_modify_input(snapshot, matching_data):
    """Match both inputs without altering tables or settings.

    両データを照合し、表と設定を変更しない。
    """
    bundled, user = matching_data
    old_bundled, old_user, old_settings = bundled.copy(deep=True), user.copy(deep=True), copy.deepcopy(snapshot)
    assert mapping.check_inputs(snapshot, bundled, user) is None
    pd.testing.assert_frame_equal(bundled, old_bundled)
    pd.testing.assert_frame_equal(user, old_user)
    assert snapshot == old_settings
    snapshot['upload'] = None
    assert 'Clear shared uploaded data' in mapping.check_inputs(snapshot, bundled, user)
    assert mapping.check_inputs(snapshot, bundled, None) is None


@pytest.mark.parametrize('change,expected', [
    ('missing_upload', 'Load the original uploaded data'),
    ('missing_mapping', 'lon'), ('missing_color', 'tracer'),
    ('nonnumeric_color', 'no numeric values'), ('changed_value', 'Uploaded data differ'),
    ('row_order', 'Uploaded data differ'), ('column_order', 'Uploaded data differ'),
    ('missing_bundled', 'bundled data are unavailable'), ('missing_dataset_column', 'Dataset column'),
    ('changed_bundled', 'bundled data differ'), ('missing_dataset', 'Saved datasets are unavailable'),
])
def test_mismatched_inputs_are_explained(snapshot, matching_data, change, expected):
    """Explain data mismatches without applying any settings.

    不一致を案内し、設定を適用しない。
    """
    bundled, user = matching_data
    if change == 'missing_upload': user = None
    elif change == 'missing_mapping': user = user.drop(columns=['lon'])
    elif change == 'missing_color': user = user.drop(columns=['tracer'])
    elif change == 'nonnumeric_color': user['tracer'] = ['x', 'y']
    elif change == 'changed_value': user.loc[0, 'lat'] = 40
    elif change == 'row_order': user = user.iloc[::-1]
    elif change == 'column_order': user = user[['lat', 'lon', 'tracer']]
    elif change == 'missing_bundled': bundled = None
    elif change == 'missing_dataset_column': bundled = bundled.drop(columns=['Dataset'])
    elif change == 'changed_bundled': bundled.loc[0, 'd18O'] = 2
    elif change == 'missing_dataset': snapshot['filters']['selected_dataset'] = ['Not present']
    before = copy.deepcopy(snapshot)
    reason = mapping.check_inputs(snapshot, bundled, user)
    assert expected in reason
    assert 'Settings were not applied' in reason
    assert snapshot == before


def test_filtered_map_parameters_are_checked_separately(snapshot, matching_data):
    """Check selectable columns while allowing zero filtered rows.

    絞り込み結果が0行でも、選択可能な列を確認する。
    """
    bundled, _ = matching_data
    assert mapping.check_selected_columns(snapshot, bundled.iloc[:0]) is None
    snapshot['display'].update(mapped_parameter='Salinity', color_range=[30, 35])
    assert 'Salinity' in mapping.check_selected_columns(snapshot, bundled)
    assert 'No mappable' in mapping.check_selected_columns(snapshot, bundled.drop(columns=['d18O']))
    snapshot['display']['mapped_parameter'] = 'Uploaded: tracer'
    assert 'Uploaded: tracer' in mapping.check_selected_columns(snapshot, bundled)
    combined = bundled.assign(__mapping_upload_color=[1., 2.])
    assert mapping.check_selected_columns(snapshot, combined) is None


@pytest.mark.parametrize('with_upload', [False, True])
def test_preview_matches_mapping_sidebar(snapshot, uploaded, monkeypatch, with_upload):
    """Compare preview to actual Mapping sidebar rows and column mappings.

    試算とMappingの共通サイドバーによる絞り込み・列対応を比較する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = b'east,north,source_depth,Salinity,d18O,tracer,Year,Month\n130,30,10,32,-1,2,2020,6\n131,31,300,33,0,4,2020,6\n'
    captured = {}
    original_upload = st.file_uploader
    original_columns = envgeo_user_data.render_column_controls
    original_sidebar = envgeo_utils.sidebar_filter_and_display

    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(data)
        return original_upload(label, *args, **kwargs)

    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy(deep=True)
        return original_columns(frame, *args, **kwargs)

    def sidebar(*args, **kwargs):
        result = original_sidebar(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Longitude column').set_value('east')
        next(w for w in app.selectbox if w.label == 'Latitude column').set_value('north')
        next(w for w in app.selectbox if w.label == 'Depth (Depth_m)').set_value('source_depth')
        next(w for w in app.selectbox if w.label == 'Uploaded column for color mapping').set_value('tracer')
        app.run(timeout=120)
        assert not app.exception

    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = mapping.fingerprint(bundled)
    raw = captured.get('raw') if with_upload else None
    if with_upload:
        uploaded['fingerprint'] = mapping.fingerprint(raw)
        uploaded['mapping'] = {'Longitude_degE': 'east', 'Latitude_degN': 'north', 'Depth_m': 'source_depth'}
        snapshot['upload'] = uploaded

    def compare():
        filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('isotope_mapping')])
        snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
        reason, reference, user = mapping.preview_saved_filter_rows(snapshot, bundled, raw)
        assert reason is None, reason
        actual_reference, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)

    compare()
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value('East China Sea')
    next(w for w in app.radio if w.label == 'Bundled-data overlap display').set_value(envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE)
    if with_upload:
        next(w for w in app.checkbox if w.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    compare()


@pytest.mark.parametrize(
    ('source', 'datasets', 'reference', 'depth_range', 'count'),
    [
        (envgeo_utils.data_source_AROUND_JAPAN, ['Around Japan'], 'Wakita et al. (2023)', (0, 10), 254),
        (envgeo_utils.data_source_AROUND_JAPAN, ['Around Japan'], 'Wakita et al. (2023)', (0, 50), 873),
        (
            envgeo_utils.data_source_GLOBAL,
            ['Around Japan', 'Global (CISE-LOCEAN V6)'],
            'CISE-LOCEAN V6',
            (0, 10),
            8847,
        ),
    ],
)
def test_mapping_keeps_valid_references_and_depth_when_submitting_filters(
    source, datasets, reference, depth_range, count
):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run()
    next(widget for widget in app.radio if widget.label.startswith('Data source')).set_value(source)
    app.run()
    next(widget for widget in app.multiselect if widget.label == 'Choose datasets').set_value(datasets)
    next(widget for widget in app.multiselect if widget.label == 'Reference').set_value(
        [reference, 'Kodama et al. (2024)']
    )
    next(widget for widget in app.slider if widget.label == 'Water Depth (m)').set_value(depth_range)
    next(widget for widget in app.button if widget.label == 'Apply settings').click()
    app.run()

    assert not app.exception
    assert next(widget for widget in app.multiselect if widget.label == 'Reference').value == [reference]
    assert next(widget for widget in app.slider if widget.label == 'Water Depth (m)').value == depth_range
    assert any(f'{count} data found' in item.value for item in app.markdown)


def test_wakita_json_restore_can_widen_and_undo_filters(monkeypatch):
    import io
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import envgeo_settings_compat

    transfer = {}
    original_uploader = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == 'Saved mapping settings':
            return io.BytesIO(transfer['restore']) if 'restore' in transfer else None
        return original_uploader(label, *args, **kwargs)

    def export(label, prepare, *, key):
        transfer['export'], _ = prepare()

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download_on_demand', export)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run()

    def control(kind, label):
        return next(widget for widget in getattr(app, kind) if widget.label == label)

    def apply():
        control('button', 'Apply settings').click()
        app.run()
        assert not app.exception

    control('radio', 'Data source (see Home > About):').set_value(envgeo_utils.data_source_AROUND_JAPAN)
    app.run()
    control('multiselect', 'Choose datasets').set_value(['Around Japan'])
    control('multiselect', 'Reference').set_value(['Wakita et al. (2023)'])
    control('slider', 'Water Depth (m)').set_value((0, 50))
    apply()
    snapshot = json.loads(transfer['export'])
    assert snapshot['filters']['depth_range'] == [0, 50]
    assert 'follow_data_filters' not in snapshot['filters']
    transfer['restore'] = json.dumps(snapshot).encode()
    app.run()
    assert any('Settings were applied once' in item.value for item in app.success)
    assert any('873 data found' in item.value for item in app.markdown)
    control('multiselect', 'Reference').set_value(['Wakita et al. (2023)', 'Horikawa et al (2023)'])
    apply()
    assert any('873 data found' in item.value for item in app.markdown)
    assert any('exclude all 83 observations' in item.value for item in app.warning)
    before = json.loads(transfer['export'])
    widening = control('multiselect', 'Filters to widen')
    assert widening.value == []
    assert set(widening.options) == {
        'Cruise / Area / Transect', 'Longitude', 'Latitude', 'Salinity', 'δ¹⁸O', 'Water temperature'
    }
    fields = ('selected_cruise', 'longitude_range', 'latitude_range',
              'salinity_range', 'd18o_range', 'temperature_range')
    widening.set_value(list(fields))
    app.run()
    control('button', 'Widen selected filters (+83 observations)').click()
    app.run()
    assert not app.exception
    assert any('956 data found' in item.value for item in app.markdown)
    widened = json.loads(transfer['export'])
    assert {key for key, value in widened['filters'].items() if value != before['filters'][key]} == set(fields)
    assert widened['filters']['depth_range'] == [0, 50]
    reason, rows, _ = mapping.preview_saved_filter_rows(
        widened, envgeo_utils.load_isotope_data(envgeo_utils.data_source_AROUND_JAPAN), None
    )
    assert reason is None
    assert rows['reference'].value_counts().to_dict() == {
        'Wakita et al. (2023)': 873, 'Horikawa et al (2023)': 83
    }
    control('button', 'Undo widening').click()
    app.run()
    assert not app.exception
    assert any('873 data found' in item.value for item in app.markdown)
    assert json.loads(transfer['export'])['filters'] == before['filters']


@pytest.mark.parametrize('with_upload', [False, True])
def test_page_prepares_mapping_settings(monkeypatch, direct_settings_download_for_existing_tests, with_upload):
    """Save current Mapping controls with bundled or synthetic uploaded data.

    同梱データと架空アップロードの現在のMapping設定を保存する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = r'C:\private\航海.csv'

    data = b'east,north,Depth,Salinity,d18O,tracer,Year,Month\n130,30,10,32,-1,2,2020,6\n131,31,300,33,0,4,2020,6\n'
    captured = {}
    old_upload, old_download = st.file_uploader, st.download_button
    old_columns = envgeo_user_data.render_column_controls

    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(data)
        return old_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download mapping settings (JSON)':
            captured['json'] = bytes(data)
            captured['filename'] = kwargs.get('file_name', args[0] if args else '')
        if label == 'Download settings (TXT)':
            captured['text'] = bytes(data)
            captured['text_filename'] = kwargs['file_name']
            assert kwargs['mime'] == 'text/plain'
        return old_download(label, data, *args, **kwargs)

    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy(deep=True)
        return old_columns(frame, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Longitude column').set_value('east')
        next(w for w in app.selectbox if w.label == 'Latitude column').set_value('north')
        next(w for w in app.selectbox if w.label == 'Uploaded column for color mapping').set_value('tracer')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(160)
    next(w for w in app.radio if w.label == 'Map type').set_value('Contour Map')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(True)
    app.run(timeout=120)
    assert not app.exception
    assert 'json' in captured, [w.value for w in app.warning]
    panel = next(panel for panel in app.expander if panel.label == 'Current settings (text)')
    assert not panel.proto.expanded
    assert panel.get('code')[0].value.encode('utf-8') == captured['text'] == captured['json']
    assert Path(captured['text_filename']).stem == Path(captured['filename']).stem
    assert Path(captured['text_filename']).suffix == '.txt'
    saved = json.loads(captured['json'])
    assert mapping.validate(saved) == saved
    assert saved['display']['map_type'] == 'Contour Map'
    assert saved['display']['reverse_colormap'] is True
    assert saved['filters']['selected_dataset']
    assert saved['fingerprint'] == mapping.fingerprint(envgeo_utils.load_isotope_data(saved['source']))
    assert saved['app_version'] == envgeo_utils.APP_VERSION and saved['code_sha256'] == mapping.code_fingerprints()
    assert captured['filename'].startswith('mapping_settings_') and captured['filename'].endswith('Z.json')
    assert (saved['upload'] is not None) == with_upload
    assert saved.get('uploaded_filename') == ('航海.csv' if with_upload else None)
    if with_upload:
        assert saved['upload']['fingerprint'] == mapping.fingerprint(captured['raw'])
        assert saved['upload']['mapping'] == {'Longitude_degE': 'east', 'Latitude_degN': 'north'}
        assert saved['upload']['color_source'] == 'tracer'
        assert saved['upload']['marker']['size'] == 160
        next(w for w in app.radio if w.label == 'Map type').set_value('Scatter Map')
        app.run(timeout=120)
        next(w for w in app.selectbox if w.label == 'Mapped parameter').set_value('Uploaded: tracer')
        app.run(timeout=120)
        assert not app.exception
        assert json.loads(captured['json'])['display']['mapped_parameter'] == 'Uploaded: tracer'


@pytest.mark.parametrize('with_upload', [False, True])
def test_mapping_restore_and_mismatch_are_atomic(monkeypatch, direct_settings_download_for_existing_tests, with_upload):
    """Restore saved data and reject a mismatched JSON without partial application.

    保存時のデータで復元し、不一致JSONを途中適用せずに拒否する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = b'east,north,Depth,Salinity,d18O,tracer,Year,Month\n130,30,10,32,-1,2,2020,6\n131,31,300,33,0,4,2020,6\n'
    selected, captured = {'json': None, 'upload_on': True}, {}
    old_upload, old_download = st.file_uploader, st.download_button

    def uploader(label, *args, **kwargs):
        if with_upload and selected['upload_on'] and label == 'Upload user data':
            return Upload(content)
        if label == 'Saved mapping settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return old_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download mapping settings (JSON)':
            captured['json'] = bytes(data)
        return old_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    depth = next(w for w in app.slider if w.label == 'Water Depth (m)')
    low, high = depth.value
    depth.set_value((low, min(high, low + 300)))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Longitude column').set_value('east')
        next(w for w in app.selectbox if w.label == 'Latitude column').set_value('north')
        next(w for w in app.selectbox if w.label == 'Uploaded column for color mapping').set_value('tracer')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(160)
    next(w for w in app.radio if w.label == 'Map type').set_value('Contour Map')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(True)
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.number_input if w.label == 'Color minimum').set_value(-2.0)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(2.0)
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['display']['map_type'] == 'Contour Map' and saved['display']['color_range'] == [-2.0, 2.0]
    saved_json = captured['json']
    depth = next(w for w in app.slider if w.label == 'Water Depth (m)')
    depth.set_value((low, min(high, low + 100)))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.radio if w.label == 'Map type').set_value('Scatter Map')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(False)
    if with_upload:
        next(w for w in app.number_input if w.label == 'Marker size').set_value(80)
    app.run(timeout=120)
    assert not app.exception
    selected['json'] = saved_json
    app.run(timeout=120)
    assert not app.exception, app.exception
    assert next(w.value for w in app.radio if w.label == 'Map type') == 'Contour Map'
    assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap') is True
    assert next(w.value for w in app.number_input if w.label == 'Color minimum') == -2.0
    assert next(w.value for w in app.number_input if w.label == 'Color maximum') == 2.0
    assert list(next(w.value for w in app.slider if w.label == 'Water Depth (m)')) == saved['filters']['depth_range']
    if with_upload:
        assert next(w.value for w in app.selectbox if w.label == 'Longitude column') == 'east'
        assert next(w.value for w in app.number_input if w.label == 'Marker size') == 160
    assert any('Settings were applied once' in item.value for item in app.success)
    if with_upload:
        # Clearing the upload explains which settings may change; reselection restores them.
        # アップロード解除時の案内とJSON再選択による復元を確認する。
        selected['upload_on'] = False
        next(w for w in app.button if w.label == 'Clear shared uploaded data').click()
        app.run(timeout=120)
        assert any('remove and select this JSON again' in item.value for item in app.warning)
        assert any('upload-dependent map settings and column assignments may have changed' in item.value for item in app.info)
        selected['upload_on'] = True
        app.run(timeout=120)
        assert any('select it again' in item.value for item in app.info)
        selected['json'] = None
        app.run(timeout=120)
        selected['json'] = saved_json
        app.run(timeout=120)
        assert any('Settings were applied once' in item.value for item in app.success)
        assert next(w.value for w in app.selectbox if w.label == 'Longitude column') == 'east'
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(False)
    app.run(timeout=120)
    bad = copy.deepcopy(saved)
    bad['fingerprint'] = '0' * 64
    bad['display']['reverse_colormap'] = True
    selected['json'] = json.dumps(bad).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('bundled data differ' in item.value for item in app.warning)
    assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap') is False
    assert any('Previous filters and map settings remain' in item.value for item in app.info)
    if with_upload:
        bad = copy.deepcopy(saved)
        bad['upload']['fingerprint'] = '0' * 64
        selected['json'] = json.dumps(bad).encode()
        app.run(timeout=120)
        assert not app.exception
        assert any('Uploaded data differ' in item.value for item in app.warning)
        assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap') is False
    else:
        # Switching sources clears restored filters and leaves one reselection instruction.
        # データソース切り替え時の解除と再選択案内を確認する。
        selected['json'] = None
        app.run(timeout=120)
        selected['json'] = saved_json
        app.run(timeout=120)
        source = next(w for w in app.radio if w.label.startswith('Data source'))
        original = source.value
        source.set_value(next(option for option in source.options if option != original))
        app.run(timeout=120)
        assert any('data source changed' in item.value for item in app.info)
        assert sum('select it again' in item.value for item in app.info) == 1
        next(w for w in app.radio if w.label.startswith('Data source')).set_value(original)
        app.run(timeout=120)
        selected['json'] = None
        app.run(timeout=120)
        selected['json'] = saved_json
        app.run(timeout=120)
        assert any('Settings were applied once' in item.value for item in app.success)


@pytest.mark.parametrize('source,preset', [
    ('global', 'Bering Sea'),
    ('envgeo', 'East China Sea'),
])
def test_restored_filter_preset_preserves_map_outputs(monkeypatch, source, preset):
    """Match data, title and location-map view across settings restoration.

    復元前後で抽出データ、図のタイトル、地点地図の表示を比較する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    selected, captured = {'json': None}, {}
    old_upload, old_pyplot, old_plotly = st.file_uploader, st.pyplot, st.plotly_chart
    old_sidebar = envgeo_utils.sidebar_filter_and_display

    def uploader(label, *args, **kwargs):
        if label == 'Saved mapping settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return old_upload(label, *args, **kwargs)
    def download(label, prepare, *, key):
        data, _ = prepare()
        captured['json'] = bytes(data)
        st.button('Export current settings as JSON', key=f'{key}_prepare')
    def sidebar(*args, **kwargs):
        result = old_sidebar(*args, **kwargs)
        captured['rows'] = result[0].copy(deep=True)
        return result
    def pyplot(fig=None, *args, **kwargs):
        if fig is not None and fig.axes:
            captured['title'] = fig.axes[0].get_title()
        return old_pyplot(fig, *args, **kwargs)
    def plotly(fig, *args, **kwargs):
        if str(kwargs.get('key', '')).startswith('parameter_map_'):
            box = fig.layout.mapbox
            captured['map'] = (box.center.lat, box.center.lon, box.zoom, box.uirevision)
        return old_plotly(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'pyplot', pyplot)
    monkeypatch.setattr(st, 'plotly_chart', plotly)
    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download_on_demand', download)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=180)
    app.session_state["mapping_sampling_location_panel"] = True
    app.run(timeout=180)
    if source == 'global':
        next(w for w in app.radio if w.label == 'Data source (see Home > About):').set_value(envgeo_utils.data_source_GLOBAL)
        app.run(timeout=180)
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value(preset)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=180)
    assert not app.exception
    saved_json = captured['json']
    before_rows, before_title, before_map = captured['rows'].copy(deep=True), captured['title'], captured['map']
    assert json.loads(saved_json)['filters']['area_filter_preset'] == preset
    assert preset in before_map[3]
    if preset == 'Bering Sea':
        assert 'Lon:160°E–162°W' in before_title
    selected['json'] = saved_json
    app.run(timeout=180)
    assert not app.exception
    pd.testing.assert_frame_equal(captured['rows'].reset_index(drop=True), before_rows.reset_index(drop=True), check_dtype=False)
    assert captured['title'] == before_title
    assert captured['map'] == before_map
    assert json.loads(captured['json'])['display'] == json.loads(saved_json)['display']
    # A later user change should still update the map preset.
    # 復元後に利用者が地域を変えた場合も地図の設定が連動する。
    next_preset = 'North Pacific' if source == 'global' else 'Sea of Japan'
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value(next_preset)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=180)
    assert not app.exception
    assert next_preset in captured['map'][3]
    assert json.loads(captured['json'])['display']['region_preset'] == next_preset


def test_mapping_all_display_and_upload_fields_roundtrip(monkeypatch, direct_settings_download_for_existing_tests):
    """Round-trip representative non-default map and upload controls.

    地図とアップロードの代表的な初期値以外の設定を往復する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = (b'east,north,Depth,Salinity,d18O,tracer,Year,Month,Temperature_degC\n'
               b'130,30,10,32,-1,2,2020,6,22\n131,31,300,33,0,4,2020,6,\n')
    selected, captured = {'json': None, 'filename': 'synthetic.csv'}, {}
    original_uploader, original_download = st.file_uploader, st.download_button

    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            file = Upload(content)
            file.name = selected['filename']
            return file
        if label == 'Saved mapping settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original_uploader(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download mapping settings (JSON)':
            captured['json'] = bytes(data)
        if label == 'Download missing-value decisions (CSV)':
            captured['decisions'] = pd.read_csv(io.BytesIO(data()))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    page = Path(__file__).resolve().parents[1] / 'pages/32_Isotope_Hydrographic_Mapping.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    missing_panel = next(panel for panel in app.expander if panel.label == 'Missing-value handling')
    assert not missing_panel.proto.expanded
    assert missing_panel.radio[0].value == envgeo_utils.MISSING_FILTER_INCLUDE
    for label, value in [('Longitude column', 'east'), ('Latitude column', 'north'),
                         ('Uploaded column for color mapping', 'tracer')]:
        next(w for w in app.selectbox if w.label == label).set_value(value)
    next(w for w in app.radio if w.label == 'Map type').set_value('Contour Map')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(True)
    next(w for w in app.checkbox if w.label == 'Show data source legend').set_value(True)
    next(w for w in app.checkbox if w.label == 'Show figure title').set_value(False)
    next(w for w in app.radio if w.label == '**Map center**').set_value('Pacific (180°)')
    next(w for w in app.radio if w.label == 'Map style').set_value('Coastline (offline)')
    next(w for w in app.radio if w.label == 'Unknown filter values').set_value(envgeo_utils.MISSING_FILTER_REQUIRE)
    next(w for w in app.multiselect if w.label == 'Fields for the missing-value policy').set_value(['Temperature_degC'])
    app.run(timeout=120)
    assert not app.exception
    app.checkbox(key="mapping_exclude_nasa_x").set_value(False)
    app.checkbox(key="mapping_exclude_environmental_notes").set_value(True)
    assert app.checkbox(key="mapping_exclude_land_crossings").value
    app.checkbox(key="mapping_exclude_land_crossings").set_value(False)
    # Keep the deeper row in the missing-temperature check. / 深い試料も水温欠測の判定に含める。
    next(w for w in app.sidebar.slider if w.label == 'Water Depth (m)').set_value((0, 300))
    next(w for w in app.selectbox if w.label == 'Colormap').set_value('Viridis')
    next(w for w in app.slider if w.label == 'Map Longitude').set_value((125, 150))
    next(w for w in app.slider if w.label == 'Map Latitude').set_value((25, 40))
    for label, value in [('Color minimum', -2.0), ('Color maximum', 2.0),
                         ('Colorbar font size', 16), ('Colorbar thickness', 7),
                         ('Colorbar length', 75), ('Map tick font size', 19),
                         ('Longitude grid spacing (°)', 10.0), ('Latitude grid spacing (°)', 5.0),
                         ('Marker size', 160), ('Outline width', 2.0)]:
        next(w for w in app.number_input if w.label == label).set_value(value)
    next(w for w in app.selectbox if w.label == 'Legend position').set_value('Lower left')
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['display']['colorbar_length'] == 75
    assert saved['display']['legend_position'] == 'Lower left'
    assert saved['display']['exclude_nasa_x'] is False
    assert saved['display']['exclude_environmental_notes'] is True
    assert saved['display']['exclude_land_crossings'] is False
    assert any("Land-crossing exclusion is off." in item.value for item in app.warning)
    assert saved['upload']['marker']['size'] == 160
    assert saved['uploaded_filename'] == 'synthetic.csv'
    assert saved['filters']['missing_value_policy'] == envgeo_utils.MISSING_FILTER_REQUIRE
    assert saved['filters']['missing_value_fields'] == ['Temperature_degC']
    upload_decisions = captured['decisions'].loc[lambda df: df['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL)]
    assert upload_decisions['Accepted by data filters'].tolist() == [True, False]
    assert upload_decisions['Filter decision reason'].tolist() == [
        'Matches filter conditions', 'Excluded: unknown Temperature_degC',
    ]
    saved_bytes = captured['json']
    next(w for w in app.radio if w.label == 'Map type').set_value('Scatter Map')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(False)
    app.checkbox(key="mapping_exclude_nasa_x").set_value(True)
    app.checkbox(key="mapping_exclude_environmental_notes").set_value(False)
    app.checkbox(key="mapping_exclude_land_crossings").set_value(True)
    next(w for w in app.radio if w.label == 'Unknown filter values').set_value(envgeo_utils.MISSING_FILTER_INCLUDE)
    next(w for w in app.number_input if w.label == 'Marker size').set_value(80)
    app.run(timeout=120)
    selected['filename'] = 'same-data-renamed.csv'
    selected['json'] = saved_bytes
    app.run(timeout=120)
    assert not app.exception
    restored = json.loads(captured['json'])
    assert restored['display'] == saved['display']
    assert restored['filters'] == saved['filters']
    assert restored['upload'] == saved['upload']
    assert restored['uploaded_filename'] == 'same-data-renamed.csv'
    assert not app.checkbox(key="mapping_exclude_land_crossings").value
    assert any("Land-crossing exclusion is off." in item.value for item in app.warning)
    assert not any("predates the NASA GISS (X) exclusion setting" in item.value for item in app.info)

    # Legacy snapshots use the default. / 旧設定では既定値を使う。
    del saved['uploaded_filename']
    del saved['display']['exclude_nasa_x']
    del saved['display']['exclude_environmental_notes']
    del saved['display']['exclude_land_crossings']
    del saved['filters']['missing_value_policy']
    del saved['filters']['missing_value_fields']
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=120)
    assert not app.exception
    assert app.checkbox(key="mapping_exclude_nasa_x").value
    assert json.loads(captured['json'])['display']['exclude_nasa_x'] is True
    assert not app.checkbox(key="mapping_exclude_environmental_notes").value
    assert json.loads(captured['json'])['display']['exclude_environmental_notes'] is False
    assert app.checkbox(key="mapping_exclude_land_crossings").value
    assert json.loads(captured['json'])['display']['exclude_land_crossings'] is True
    assert any("predates the land-crossing exclusion setting" in item.value for item in app.info)
    assert not any("Land-crossing exclusion is off." in item.value for item in app.warning)
    assert any("The default (On) was applied for contour interpolation." in item.value for item in app.info)
    assert json.loads(captured['json'])['filters']['missing_value_policy'] == envgeo_utils.MISSING_FILTER_INCLUDE
    assert any("Older settings use the default" in item.value for item in app.caption)
