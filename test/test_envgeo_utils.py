#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for the shared :mod:`envgeo_utils` module.

This module protects shared behaviour used across public pages: data loading,
quality flags, geographical presets, uploaded-data preparation, coastlines,
and export helpers. It does not replace page-level scientific validation.
このモジュールは、公開ページに共通するデータ読込、品質フラグ、地理プリセット、
アップロードデータ前処理、海岸線、書出し補助の挙動を保護する。ページごとの科学的検証を
置き換えるものではない。
"""

import io
import warnings

import pandas as pd
import pytest
import plotly.graph_objects as go
from pandas.api.types import is_numeric_dtype

import envgeo_utils


def test_map_colorbar_style_applies_to_shared_and_upload_scales():
    fig = go.Figure(go.Scattermapbox(lat=[35], lon=[135],
        marker=dict(color=[1], showscale=True, colorbar=dict(title='Upload'))))
    fig.update_layout(coloraxis=dict(colorbar=dict(title='Reference')))
    envgeo_utils.standardize_map_colorbars(fig)
    for bar in (fig.layout.coloraxis.colorbar, fig.data[0].marker.colorbar):
        assert bar.bgcolor == 'rgba(255,255,255,0.75)'
        assert bar.x == 0.98 and bar.xanchor == 'right'
        assert bar.title.text in ('Upload', 'Reference')


def test_sampling_map_view_includes_region_and_remote_location():
    coords = pd.DataFrame({'Longitude_degE': [-65.0], 'Latitude_degN': [40.0]})
    lat, lon, zoom = envgeo_utils.sampling_map_view(coords, 'Bering Sea')
    # The smallest containing arc runs east from 160 E through 198 E to 295 E.
    assert lon == pytest.approx(-132.5)
    assert 40 < lat < 66
    assert 1 <= zoom <= 15


def test_sampling_map_view_preserves_wide_region_and_manual_behavior():
    coords = pd.DataFrame({'Longitude_degE': [135.0], 'Latitude_degN': [35.0]})
    _, lon, _ = envgeo_utils.sampling_map_view(coords, 'Indo-Pacific')
    assert lon == pytest.approx(155.0)
    assert envgeo_utils.sampling_map_view(coords, envgeo_utils.AREA_FILTER_MANUAL) == envgeo_utils.sampling_map_view(coords)
    assert envgeo_utils.sampling_map_view(coords, 'Global')[1] == pytest.approx(0.0)


REQUIRED_COLUMNS = {
    "Dataset",
    "Latitude_degN",
    "Longitude_degE",
    "Depth_m",
    "Salinity",
    "d18O",
}


# Verifies that app version metadata is kept in one reusable place.
# アプリのバージョン情報が、使い回せる共通定数として管理されていることを確認する。
def test_app_version_metadata_is_available():
    assert envgeo_utils.APP_VERSION == "1.3.7.dev0"
    assert envgeo_utils.APP_VERSION_DATE == "2026-12-28"
    assert envgeo_utils.APP_VERSION in envgeo_utils.APP_VERSION_LABEL
    assert envgeo_utils.APP_VERSION_LABEL == envgeo_utils.APP_VERSION
    assert envgeo_utils.version == envgeo_utils.APP_VERSION


def test_page_heading_keeps_title_and_renders_smaller_version(monkeypatch):
    calls = []
    monkeypatch.setattr(envgeo_utils.st, "markdown", lambda body, **kwargs: calls.append((body, kwargs)))
    envgeo_utils.page_heading("Data overlap check", "1.3.6.dev0")
    assert calls[0][0].startswith("## Data overlap check ")
    assert 'font-size:0.55em' in calls[0][0]
    assert "(1.3.6.dev0)" in calls[0][0]


def test_year_range_reports_unknown_only_when_years_are_unavailable(monkeypatch):
    monkeypatch.setattr(envgeo_utils.st, "session_state", {"_envgeo_year_filter_unavailable": True})
    assert envgeo_utils.format_year_filter_range(0, 0) == "Unknown"
    monkeypatch.setattr(envgeo_utils.st, "session_state", {"_envgeo_year_filter_unavailable": False})
    assert envgeo_utils.format_year_filter_range(2015, 2021) == "2015-2021"


def test_apply_standard_map_layout_keeps_map_and_legend_inside_full_figure():
    fig = envgeo_utils.apply_standard_map_layout(go.Figure(), height=480)

    assert tuple(fig.layout.mapbox.domain.x) == (0.0, 1.0)
    assert tuple(fig.layout.mapbox.domain.y) == (0.0, 1.0)
    assert fig.layout.height == 480
    assert fig.layout.margin.autoexpand is False
    assert fig.layout.legend.x == 0.01
    assert fig.layout.legend.y == 0.01
    assert fig.layout.legend.bgcolor == "rgba(255,255,255,0.85)"


# Verifies that quality rules document both machine-readable ranges and Japanese explanations.
# 品質チェック基準に、機械的に使える範囲と日本語説明の両方が含まれていることを確認する。
def test_quality_value_rules_are_documented():
    rules = envgeo_utils.QUALITY_VALUE_RULES

    assert rules["Depth_m"]["valid_range"] == (0, None)
    assert rules["Temperature_degC"]["valid_range"] == (-5, 45)
    assert rules["Salinity"]["valid_range"] == (0, 50)

    for rule in rules.values():
        assert rule["flag"]
        assert rule["description_ja"]


# Verifies compact UI text for quality-flag criteria.
# 品質フラグ基準をページ下部などに短く表示できることを確認する。
def test_quality_flag_criteria_text_mentions_core_rules():
    text = envgeo_utils.quality_flag_criteria_text()

    assert "Quality flags" in text
    assert "Depth_m" in text
    assert "Temperature_degC" in text
    assert "Salinity" in text
    assert "NaN" in text


# Verifies that figure download filenames are built safely in one shared function.
# 図の保存ファイル名が、共通関数で安全に整形されることを確認する。
def test_build_figure_filename_removes_unsafe_characters():
    filename = envgeo_utils.build_figure_filename(
        "Fig_T-S_SW",
        'Lon:120-140, Lat:30-40, Name:"test/data"',
    )

    assert filename.endswith(".png")
    for unsafe_character in [":", ",", " ", '"', "/"]:
        assert unsafe_character not in filename
    assert filename.startswith("Fig_T-S_SW_")


# Verifies fallback names for empty titles.
# 空のタイトルでも保存可能なファイル名が作られることを確認する。
def test_build_figure_filename_uses_fallback_for_empty_text():
    import re
    assert re.fullmatch(r"figure_\d{8}_\d{6}\.png", envgeo_utils.build_figure_filename("", "", "png"))


def test_html_filename_includes_local_timestamp(monkeypatch):
    from datetime import datetime

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 11, 20, 30, 45)

    monkeypatch.setattr(envgeo_utils, "datetime", FixedDatetime)
    assert envgeo_utils.build_figure_filename("p04_3d4d", extension="html") == "p04_3d4d_20261211_203045.html"
    assert envgeo_utils.build_figure_filename("plot", "selected", "HTML") == "plot_selected_20261211_203045.html"
    assert envgeo_utils.build_figure_filename("plot", extension="PNG") == "plot_20261211_203045.png"
    assert envgeo_utils.build_figure_filename("plot", extension="csv") == "plot.csv"


# Verifies reusable map-region presets for integrated and future pages.
# 統合ページや将来の共通地図設定で使う海域プリセットが利用できることを確認する。
def test_map_region_presets_include_expected_ocean_regions():
    presets = envgeo_utils.MAP_REGION_PRESETS

    for region in [
        "Japan and surrounding area",
        "East China Sea",
        "Kuroshio region",
        "North Pacific",
        "Tropical Pacific",
        "Indian Ocean",
        "North Atlantic",
        "Mediterranean Sea",
        "Arctic Ocean",
        "Southern Ocean",
        "Southern Ocean - Pacific sector",
        "Antarctic margin",
        "Global",
    ]:
        assert region in presets
        center_lat, center_lon, zoom = envgeo_utils.map_region_view(region)
        assert -90 <= center_lat <= 90
        assert -180 <= center_lon <= 180
        assert 1 <= zoom <= 15


# Verifies that area presets can initialize Data filtering lon/lat sliders.
# Data filtering のエリアプリセットが、緯度経度スライダーの初期範囲として使えることを確認する。
def test_area_filter_bounds_uses_region_presets_within_data_extent():
    lon_min, lon_max, lat_min, lat_max = envgeo_utils.area_filter_bounds(
        "Japan and surrounding area",
        100,
        180,
        0,
        70,
    )

    assert (lon_min, lon_max, lat_min, lat_max) == (120.0, 155.0, 20.0, 50.0)


# Verifies that Manual keeps the full current data extent.
# Manual 選択時は、現在のデータ範囲全体を保つことを確認する。
def test_area_filter_bounds_manual_keeps_full_data_extent():
    assert envgeo_utils.area_filter_bounds(
        envgeo_utils.AREA_FILTER_MANUAL,
        110,
        150,
        10,
        60,
    ) == (110.0, 150.0, 10.0, 60.0)


# Verifies the shared longitude-normalization helper, regardless of
# whether the input already uses -180..180 or 0..360.
# -180..180 と 0..360 のどちらの表記でも、共通ヘルパーが同じ正準値に
# 正規化することを確認する。
def test_normalize_longitude_deg_handles_both_conventions():
    assert envgeo_utils.normalize_longitude_deg(-162.0) == pytest.approx(-162.0)
    assert envgeo_utils.normalize_longitude_deg(198.0) == pytest.approx(-162.0)
    assert envgeo_utils.normalize_longitude_deg(179.0) == pytest.approx(179.0)
    assert envgeo_utils.normalize_longitude_deg(-179.0) == pytest.approx(-179.0)
    assert envgeo_utils.normalize_longitude_deg(181.0) == pytest.approx(-179.0)

    series_360 = pd.Series([160.0, 200.0, 330.0])
    normalized = envgeo_utils.normalize_longitude_deg(series_360)
    assert list(normalized.round(1)) == [160.0, -160.0, -30.0]


def test_normalize_longitude_preserves_exact_in_range_values_and_boundaries():
    import numpy as np
    values = pd.Series([135.4, 135.6, -180.0, 179.999999, 180.0, 181.0, 220.1, np.nan],
                       index=list("abcdefgh"))
    result = envgeo_utils.normalize_longitude_deg(values)
    assert result.index.equals(values.index)
    assert result.loc["a"] == values.loc["a"]
    assert result.loc["b"] == values.loc["b"]
    assert result.loc["c"] == -180.0
    assert result.loc["d"] == values.loc["d"]
    assert result.loc["e"] == -180.0
    assert result.loc["f"] == -179.0
    assert result.loc["g"] == pytest.approx(-139.9)
    assert pd.isna(result.loc["h"])
    assert envgeo_utils.normalize_longitude_deg(135.4) == 135.4
    assert envgeo_utils.normalize_longitude_deg(180.0) == -180.0
    assert envgeo_utils.normalize_longitude_deg(np.array([135.4, 180.0])).tolist() == [135.4, -180.0]
    assert pd.Series([envgeo_utils.normalize_longitude_deg(135.4)]).between(135.4, 135.6).iloc[0]
    mask = envgeo_utils.region_preset_longitude_mask(pd.Series([179.0, 180.0, -179.0, 140.0]), "Bering Sea")
    assert mask.tolist() == [True, True, True, False]


def test_uploaded_longitude_conventions_preserve_source():
    """Normalize equivalent locations and preserve source / 経度の元値を保持する。"""
    source = pd.DataFrame({"Longitude_degE": [190.0, -170.0, 180.0, -181.0, 500.0]})
    result = envgeo_utils.prepare_uploaded_data(source)
    assert result["Longitude_degE"].tolist() == pytest.approx([-170, -170, -180, 179, 500])
    assert result["Longitude_original_degE"].tolist() == pytest.approx([190, -170, 180, -181, 500])
    assert source["Longitude_degE"].tolist() == [190, -170, 180, -181, 500]
    repeated = envgeo_utils.prepare_uploaded_data(result)
    assert repeated["Longitude_original_degE"].tolist() == pytest.approx([190, -170, 180, -181, 500])


# Verifies which area-filter presets are flagged as antimeridian-crossing.
# どのエリアプリセットが日付変更線をまたぐと判定されるかを確認する。
def test_region_preset_crosses_dateline_flags_only_wrap_around_presets():
    assert envgeo_utils.region_preset_crosses_dateline("Bering Sea") is True
    assert envgeo_utils.region_preset_crosses_dateline("North Pacific") is True
    assert envgeo_utils.region_preset_crosses_dateline("Mediterranean Sea") is False
    assert envgeo_utils.region_preset_crosses_dateline("Sea of Japan") is False
    assert envgeo_utils.region_preset_crosses_dateline(envgeo_utils.AREA_FILTER_MANUAL) is False


# Regression test for the Bering Sea Data-filtering bug: a single
# Longitude range slider cannot express a range crossing the antimeridian,
# so the old area_filter_bounds()-based slider silently fell back to the
# full data longitude range and let unrelated basins (e.g. the North
# Atlantic) through on latitude alone. The OR-based mask must keep points
# on either arm of the Bering Sea and reject points east of it (mainland
# North America) or on the wrong ocean (North Atlantic) at the same
# latitude — and must do so identically whether longitude is expressed as
# -180..180 or 0..360.
# Bering Sea の Data filtering 不具合の回帰テスト: 単一の Longitude range
# スライダーでは日付変更線をまたぐ範囲を表現できず、従来の
# area_filter_bounds() ベースのスライダーはデータの全経度範囲へ静かに
# フォールバックし、緯度だけで北大西洋のような無関係な海域まで通してし
# まっていた。OR条件のマスクは、ベーリング海の両端（東経160度以東・
# 西経162度以西）の点を残し、その東側（北米大陸）や別の海域（北大西洋）
# の同緯度の点を除外しなければならず、経度が -180..180 と 0..360 の
# どちらの表記でも同じ結果になる必要がある。
@pytest.mark.parametrize(
    ("lon_included", "lon_excluded"),
    [
        # -180..180 convention.
        ((160.0, 179.0, -179.0, -162.0), (-150.0, -30.0)),
        # 0..360 convention for the same real-world points.
        ((160.0, 179.0, 181.0, 198.0), (210.0, 330.0)),
    ],
)
def test_bering_sea_longitude_mask_uses_or_condition_across_conventions(
    lon_included, lon_excluded
):
    lon_values = pd.Series(list(lon_included) + list(lon_excluded))
    mask = envgeo_utils.region_preset_longitude_mask(lon_values, "Bering Sea")

    assert mask.iloc[: len(lon_included)].all(), (
        "Points on either arm of the Bering Sea (160E.. / ..162W) must be kept."
    )
    assert not mask.iloc[len(lon_included):].any(), (
        "Points east of the Bering Sea (mainland North America) or in an "
        "unrelated basin (North Atlantic) at the same latitude must be excluded."
    )


@pytest.mark.parametrize(('region', 'expected'), [
    ('Western North Pacific', [False, True, True, True, False]),
    ('Global', [True, True, True, True, True]),
    ('Indo-Pacific', [False, True, True, True, True]),
])
def test_region_preset_longitude_mask_boundaries(region, expected):
    """Handle ±180 and global extents / 180度の端点と全球範囲を扱う。"""
    values = pd.Series([0.0, 120.0, 179.0, 180.0, -100.0])
    assert envgeo_utils.region_preset_longitude_mask(values, region).tolist() == expected


# Verifies that the EnvGeo core dataset can be loaded successfully and is not empty.
# 日本海データセットが正常に読み込まれ、空でないことを確認する。
def test_load_isotope_data_envgeo_not_empty():
    df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_ENVGEO)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_bundled_dataset_labels_preserve_source_and_counts():
    """The core and regional sources stay separately selectable and exportable."""
    core = envgeo_utils.load_isotope_data(envgeo_utils.data_source_ENVGEO)
    combined = envgeo_utils.load_isotope_data(envgeo_utils.data_source_AROUND_JAPAN)
    source = envgeo_utils.OVERLAP_SOURCE_COLUMN
    core_label = "EnvGeo Dataset"
    assert set(core["Dataset"]) == {core_label}
    assert set(combined["Dataset"]) >= {core_label, "Around Japan"}
    for label in (core_label, "Around Japan"):
        rows = combined.loc[combined["Dataset"].eq(label)]
        assert not rows.empty
        expected_sources = (
            {"EnvGeo Dataset [ECS–Japan Sea]"} if label == core_label
            else {"Around Japan", "Wakita (Tsugaru Strait)"}
        )
        assert set(rows[source]) == expected_sources
    assert len(combined.loc[combined["Dataset"].eq(core_label)]) == len(core)
    exported = pd.read_csv(io.StringIO(combined[["Dataset"]].to_csv(index=False)))
    assert exported["Dataset"].value_counts().to_dict() == combined["Dataset"].value_counts().to_dict()


def test_overlap_and_normal_loading_share_regional_source_ids(monkeypatch):
    """Keep cited source IDs in both entry points / 通常読込と重複チェックで原典IDを共有する。"""
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, "1")
    source = envgeo_utils.OVERLAP_SOURCE_COLUMN
    source_id = envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    label = "Around Japan"
    audit = envgeo_utils.read_bundled_overlap_source(label)
    assert audit.index.tolist() == list(range(419))
    assert audit[source].eq(label).all()
    for scope in (envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
        combined = envgeo_utils.load_isotope_data(scope)
        loaded = combined.loc[combined[source].eq(label)].set_index(source_id)
        assert loaded.index.tolist() == audit.index.tolist()
        assert not combined["reference"].eq("Kubota et al. (2022)").any()


def test_wakita_scope_and_field_holds(monkeypatch):
    """Keep Wakita source IDs and field-specific holds / Wakitaの原典行と項目別保留を確認する。"""
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, "1")
    label = "Wakita (Tsugaru Strait)"
    row_id = "Wakita_Original_Excel_Row"
    envgeo = envgeo_utils.load_isotope_data(envgeo_utils.data_source_ENVGEO)
    assert not envgeo[envgeo_utils.OVERLAP_SOURCE_COLUMN].eq(label).any()
    audit = envgeo_utils.read_bundled_overlap_source(label)

    for scope in (envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
        combined = envgeo_utils.load_isotope_data(scope)
        wakita = combined.loc[combined[envgeo_utils.OVERLAP_SOURCE_COLUMN].eq(label)].set_index(row_id)
        assert len(wakita) == 1604
        assert wakita["Dataset"].eq("Around Japan").all()
        assert wakita["reference"].eq("Wakita et al. (2023)").all()
        assert not combined["Dataset"].eq(label).any()
        assert wakita.index.is_unique and wakita.index.tolist() == audit.index.tolist()
        assert not wakita.index.isin(range(4433, 4440)).any()
        assert wakita["d18O"].notna().all()
        for field, held_rows, original in (
            ("Salinity", {1459, 5868}, "Wakita Source Salinity"),
            ("Depth_m", {3075, 3076, 4432}, "Wakita Source Depth_m"),
        ):
            assert set(wakita.index[wakita[field].isna()]) == held_rows
            assert set(wakita.index[wakita[original].notna()]) == held_rows


def test_mapping_depth_limit_is_reachable_in_ten_meter_steps():
    depths = pd.Series([0.0, 5501.9091])
    default, minimum, maximum = envgeo_utils.water_depth_slider_limits(depths, (0, 10))

    assert default == (0, 10)
    assert (minimum, maximum) == (0, 5510)
    assert (maximum - minimum) % envgeo_utils.WATER_DEPTH_SLIDER_STEP_M == 0
    assert envgeo_utils.water_depth_slider_limits(depths)[2] == 5502


def test_cise_v6_global_scope_field_hold_and_reviewed_pairs(monkeypatch):
    """Check Global integration and preserve audit inputs / Globalの統合と照合用原観測を確認する。"""
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, "1")
    source_column = envgeo_utils.OVERLAP_SOURCE_COLUMN
    source = "CISE-LOCEAN V6 global"
    coral_source = "CoralHydro2k global"
    for scope, size in (
        (envgeo_utils.data_source_ENVGEO, 2222),
        (envgeo_utils.data_source_AROUND_JAPAN, 4245),
    ):
        data = envgeo_utils.load_isotope_data(scope)
        assert len(data) == size and not data[source_column].eq(source).any()

    data = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)
    assert len(data) == 63_931
    assert data[source_column].eq("Wakita (Tsugaru Strait)").sum() == 1_604
    v6 = data.loc[data[source_column].eq(source)].set_index("Source_row")
    assert len(v6) == 15_566 and v6.index.is_unique
    assert not v6.index.isin([15138, 15217, 15218, 15358]).any()
    ovide = v6.loc[1928]
    assert ovide["Cruise"] == "Ovide2016" and ovide["d18O_flag"] == 2
    assert ovide[["d18O", "d-excess", "CISE_d_excess"]].isna().all()
    assert ovide[["CISE Source d18O", "CISE Source d-excess", "dD"]].tolist() == [-9.911, 77.95, -1.34]
    assert ovide[["Salinity", "Depth_m"]].notna().all()

    original = envgeo_utils.read_bundled_overlap_source(coral_source)["CoralHydro2k ID"]
    integrated = data.loc[data[source_column].eq(coral_source), "CoralHydro2k ID"]
    pairs = pd.read_csv(envgeo_utils.envgeo_assets.asset_path(envgeo_utils._CISE_V6_PRIORITY_PAIRS))
    assert len(original) == 18_598 and len(original) - len(integrated) == 27
    assert set(original) - set(integrated) == set(pairs["CoralHydro2k ID"])
    assert set(pairs["V6 Source_row"]) <= set(v6.index)


def test_load_isotope_data_global_not_empty():
    df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


# Verifies that the loaded dataframe contains the core columns required by the application.
# 読み込まれたデータフレームに、アプリの主要処理に必要な基本列が含まれていることを確認する。
def test_load_isotope_data_has_required_columns():
    df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_AROUND_JAPAN)
    assert REQUIRED_COLUMNS.issubset(df.columns)


# Verifies that the main analytical columns are converted to numeric types during data loading.
# 主要な解析用列がデータ読み込み時に数値型へ正しく変換されていることを確認する。
def test_load_isotope_data_numeric_columns_are_numeric():
    df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)

    numeric_cols = [
        "d18O",
        "dD",
        "Longitude_degE",
        "Latitude_degN",
        "Depth_m",
        "Temperature_degC",
        "Salinity",
    ]

    for col in numeric_cols:
        assert col in df.columns
        assert is_numeric_dtype(df[col]), f"{col} is not numeric"


# Verifies that a blank separator row is inserted when observation groups change.
# 観測グループが切り替わる位置で、区切り用の空白行が挿入されることを確認する。
def test_insert_gap_rows_inserts_blank_row_between_groups():
    df = pd.DataFrame(
        {
            "Latitude_degN": [35.0, 35.0, 36.0],
            "Longitude_degE": [135.0, 135.0, 136.0],
            "Year": [2020, 2020, 2020],
            "Month": [1, 1, 2],
            "reference": ["A", "A", "B"],
            "d18O": [0.1, 0.2, 0.3],
        }
    )

    out = envgeo_utils.insert_gap_rows(df)

    assert len(out) == len(df) + 1
    gap_rows = out[out.isna().all(axis=1)]
    assert len(gap_rows) == 1


# Verifies that inserting gap rows does not disturb the original order of non-empty observations.
# 空白行を挿入しても、元の観測データの順序が維持されていることを確認する。
def test_insert_gap_rows_preserves_non_gap_row_order():
    df = pd.DataFrame(
        {
            "Latitude_degN": [35.0, 35.0, 36.0],
            "Longitude_degE": [135.0, 135.0, 136.0],
            "Year": [2020, 2020, 2020],
            "Month": [1, 1, 2],
            "reference": ["A", "A", "B"],
            "d18O": [0.1, 0.2, 0.3],
        }
    )

    out = envgeo_utils.insert_gap_rows(df)
    non_gap = out[out["d18O"].notna()].reset_index(drop=True)

    pd.testing.assert_series_equal(non_gap["d18O"], df["d18O"], check_names=False)
    pd.testing.assert_series_equal(non_gap["reference"], df["reference"], check_names=False)


# Verifies that no blank row is inserted when all observations belong to the same group.
# すべて同じ観測グループの場合、余計な空白行が入らないことを確認する。
def test_insert_gap_rows_does_not_insert_gap_within_same_group():
    df = pd.DataFrame(
        {
            "Latitude_degN": [35.0, 35.0],
            "Longitude_degE": [135.0, 135.0],
            "Year": [2020, 2020],
            "Month": [1, 1],
            "reference": ["A", "A"],
            "d18O": [0.1, 0.2],
        }
    )

    out = envgeo_utils.insert_gap_rows(df)

    assert len(out) == len(df)
    assert out.isna().all(axis=1).sum() == 0


# Verifies that missing metadata can be handled consistently during group checks.
# メタデータに欠損があっても、グループ判定が安定して動くことを確認する。
def test_insert_gap_rows_handles_missing_group_metadata():
    df = pd.DataFrame(
        {
            "Latitude_degN": [35.0, 35.0, 36.0],
            "Longitude_degE": [135.0, 135.0, 136.0],
            "Year": [2020, 2020, 2020],
            "Month": [1, 1, 1],
            "reference": [None, None, None],
            "d18O": [0.1, 0.2, 0.3],
        }
    )

    out = envgeo_utils.insert_gap_rows(df)

    assert len(out) == len(df) + 1
    assert out.isna().all(axis=1).sum() == 1


# Verifies that depth-related variables use the dedicated depth colorscale.
# 深度に関する変数に対して、専用の深度カラースケールが返されることを確認する。
def test_get_custom_colorscale_returns_depth_scale_for_depth():
    scale = envgeo_utils.get_custom_colorscale("Depth_m")
    assert isinstance(scale, list)
    assert scale[0][1] == "red"
    assert scale[-1][1] == "darkblue"


# Verifies that non-depth variables use the standard colorscale.
# 深度以外の変数に対して、標準カラースケールが返されることを確認する。
def test_get_custom_colorscale_returns_standard_scale_for_non_depth():
    scale = envgeo_utils.get_custom_colorscale("d18O")
    assert isinstance(scale, list)
    assert "darkblue" in scale
    assert "red" in scale


# Verifies shared Plotly colormap options, including cmocean choices for oceanographic data.
# 海洋データ向けのcmocean候補を含む、共通Plotlyカラーマップ選択肢を確認する。
def test_plotly_colormap_options_include_cmocean_choices():
    options = envgeo_utils.get_plotly_colormap_options("Salinity")

    assert options["cmocean thermal"] == "thermal"
    assert options["cmocean haline"] == "haline"
    assert options["cmocean deep"] == "deep"
    assert options["cmocean balance"] == "balance"
    assert options["cmocean delta"] == "delta"
    assert options["Jet"] == "jet"


# Verifies that EnvGeo remains the default while cmocean stays available as a suggestion.
# 初期値はEnvGeo標準のままにし、cmoceanは候補として利用できることを確認する。
def test_colormap_default_is_envgeo_with_cmocean_suggestions():
    assert envgeo_utils.recommended_plotly_colormap_label("Temperature_degC") == "EnvGeo variable default"
    assert envgeo_utils.recommended_plotly_colormap_label("Salinity") == "EnvGeo variable default"
    assert envgeo_utils.recommended_plotly_colormap_label("Depth_m") == "EnvGeo variable default"
    assert envgeo_utils.recommended_plotly_colormap_label("d18O") == "EnvGeo variable default"
    assert envgeo_utils.recommended_plotly_colormap_label("d-excess") == "EnvGeo variable default"

    assert envgeo_utils.suggested_cmocean_colormap_label("Temperature_degC") == "cmocean thermal"
    assert envgeo_utils.suggested_cmocean_colormap_label("Salinity") == "cmocean haline"
    assert envgeo_utils.suggested_cmocean_colormap_label("Depth_m") == "cmocean deep"
    assert envgeo_utils.suggested_cmocean_colormap_label("d18O") == "cmocean balance"
    assert envgeo_utils.suggested_cmocean_colormap_label("d-excess") == "cmocean delta"


# Verifies that Matplotlib figures can use the shared EnvGeo/cmocean colormap selector.
# Matplotlib図でも共通カラーマップ選択を使えることを確認する。
def test_get_matplotlib_colormap_returns_colormap_object():
    colormap = envgeo_utils.get_matplotlib_colormap("d18O", "EnvGeo variable default")

    assert hasattr(colormap, "__call__")
    assert hasattr(colormap, "name")


# Verifies that the legacy Jet palette remains available for pages that used it originally.
# 以前からJetを使っていたページ向けに、Jetカラーマップが引き続き使えることを確認する。
def test_get_matplotlib_colormap_supports_jet():
    colormap = envgeo_utils.get_matplotlib_colormap("d18O", "Jet")

    assert colormap.name == "jet"


def test_japanese_font_fallback_renders_without_changing_english_text():
    """Render Japanese labels / 日本語を描画し英語のフォント設定を維持する。"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.set_xlabel("d18O 確定")
    ax.set_ylabel("Salinity")
    before = ax.yaxis.label.get_fontfamily()
    if not envgeo_utils.apply_japanese_font_fallback(fig):
        plt.close(fig)
        pytest.skip("No Japanese font available")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(io.BytesIO(), format="png")
    plt.close(fig)
    assert not any("Glyph" in str(item.message) and "missing from font" in str(item.message) for item in caught)
    assert ax.yaxis.label.get_fontfamily() == before


def test_japanese_and_mathtext_render_in_canvas_and_saved_png(caplog):
    """Render mixed Japanese and math without missing glyphs / 日本語と下付き数式を両方描く。"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    title = fig.suptitle(r'd18O 確定 x δD$_{\mathrm{VSMOW}}$ (‰)')
    ax.set_xlabel('d18O 確定')
    if not envgeo_utils.apply_japanese_font_fallback(fig):
        plt.close(fig)
        pytest.skip('No Japanese font available')
    with caplog.at_level('WARNING', logger='matplotlib'):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fig.canvas.draw()
            output = io.BytesIO()
            fig.savefig(output, format='png')
    assert output.getvalue().startswith(b'\x89PNG')
    assert r'$_{\mathrm{VSMOW}}$' in title.get_text()
    assert not any('glyph' in record.message.lower() and ('missing' in record.message.lower() or 'does not have' in record.message.lower()) for record in caplog.records)
    assert not any('glyph' in str(item.message).lower() and 'missing' in str(item.message).lower() for item in caught)
    plt.close(fig)


def test_shallow_depth_palette_is_shared_for_non_depth_variables():
    """Use the depth palette on any variable / 任意の項目で浅層用配色を使う。"""
    import numpy as np
    expected = envgeo_utils.get_custom_colorscale("Depth_m")
    for variable in ("Salinity", "d18O", "Depth_m"):
        assert envgeo_utils.get_plotly_colormap(variable, "EnvGeo shallow depth") == expected
        actual = envgeo_utils.get_matplotlib_colormap(variable, "EnvGeo shallow depth")
        depth = envgeo_utils.get_matplotlib_colormap("Depth_m", "EnvGeo variable default")
        assert np.allclose(actual(np.linspace(0, 1, 21)), depth(np.linspace(0, 1, 21)))


def test_isotope_figure_label_formats_reference_for_both_backends():
    """Use subscript notation without inventing a reference / 既知の基準だけを右下に示す。"""
    assert envgeo_utils.isotope_figure_label('d18O', '/ ‰', reference='VSMOW') == r'δ¹⁸O$_{\mathrm{VSMOW}}$ / ‰'
    assert envgeo_utils.isotope_figure_label('dD', '×1000', reference='VSMOW', plotly=True) == '10³ × δD<sub>VSMOW</sub>'
    assert envgeo_utils.isotope_figure_label('d-excess', '(‰)') == 'd-excess (‰)'
    assert envgeo_utils.isotope_figure_label('温度', '×1000') == '温度'


def test_plotly_isotope_labels_preserve_data_and_custom_columns():
    """Change only known figure labels / 既知の図ラベルだけを変える。"""
    fig = go.Figure(go.Scatter3d(x=[1], y=[2], z=[3], marker={"color": [4], "colorbar": {"title": "d-excess"}}))
    fig.update_layout(scene={"xaxis_title": "d18O", "yaxis_title": "d18O 確定", "zaxis_title": "Depth_m"})
    envgeo_utils.apply_plotly_isotope_labels(fig, '/ ‰')
    assert fig.layout.scene.xaxis.title.text == 'δ¹⁸O / ‰'
    assert fig.layout.scene.yaxis.title.text == 'd18O 確定'
    assert fig.data[0].marker.colorbar.title.text == 'd-excess / ‰'
    assert list(fig.data[0].x) == [1]


# Verifies that common uploaded-data labels can be mapped to standard EnvGeo columns.
# アップロードデータでよくある列名の別名を、標準列名へ自動変換できることを確認する。
def test_standardize_uploaded_column_names_maps_common_aliases():
    df = pd.DataFrame(
        {
            "lon": [135.0],
            "lat": [35.0],
            "sampling_month": [4],
            "Depth": [10.0],
            "Temp": [20.0],
            "S": [34.5],
            "δ18O": [0.1],
            "delta_D": [1.2],
        }
    )

    out = envgeo_utils.standardize_uploaded_column_names(df)

    for column in [
        "Longitude_degE",
        "Latitude_degN",
        "Month",
        "Depth_m",
        "Temperature_degC",
        "Salinity",
        "d18O",
        "dD",
    ]:
        assert column in out.columns
    assert out.attrs["standardized_column_renames"]["lon"] == "Longitude_degE"
    assert out.attrs["standardized_column_renames"]["δ18O"] == "d18O"


# Verifies that existing standard columns are not overwritten by alias columns.
# 既に標準列がある場合は、別名列より標準列を優先することを確認する。
def test_standardize_uploaded_column_names_preserves_existing_standard_columns():
    df = pd.DataFrame(
        {
            "Longitude_degE": [135.0],
            "lon": [140.0],
            "Latitude_degN": [35.0],
        }
    )

    out = envgeo_utils.standardize_uploaded_column_names(df)

    assert out["Longitude_degE"].tolist() == [135.0]
    assert "lon" in out.columns
    assert "lon" not in out.attrs["standardized_column_renames"]


# Verifies that unambiguous Japanese labels are recognized without guessing unknown labels.
# 明確な日本語列名のみを標準列名へ変換できることを確認する。
def test_standardize_uploaded_column_names_maps_japanese_aliases():
    df = pd.DataFrame(
        {"経度": [135.0], "緯度": [35.0], "月": [4], "水深": [10], "水温": [20], "塩分": [34.5]}
    )

    out = envgeo_utils.standardize_uploaded_column_names(df)

    assert {
        "Longitude_degE",
        "Latitude_degN",
        "Month",
        "Depth_m",
        "Temperature_degC",
        "Salinity",
    }.issubset(out.columns)


class NamedBytesIO(io.BytesIO):
    """In-memory upload stand-in with a Streamlit-style filename.

    Streamlit形式のファイル名を持つ、メモリ内アップロードの代替オブジェクト。
    """

    def __init__(self, content, name):
        super().__init__(content)
        self.name = name


# Verifies that CSV uploads are read directly from memory.
# CSVアップロードをファイル保存なしで読み込めることを確認する。
def test_read_uploaded_table_reads_csv_from_memory():
    uploaded_file = NamedBytesIO(b"Salinity,Temperature_degC\n34.5,20.0\n", "sample.csv")

    out = envgeo_utils.read_uploaded_table(uploaded_file)

    assert out.to_dict("records") == [{"Salinity": 34.5, "Temperature_degC": 20.0}]


# Verifies the complete upload preparation contract used by app pages.
# 数値化、品質判定、d-excess計算の一連の前処理を確認する。
def test_prepare_uploaded_data_applies_numeric_quality_and_d_excess():
    df = pd.DataFrame(
        {
            "Depth": ["10", "-1"],
            "Temp": ["20", "46"],
            "S": ["34.5", "55"],
            "delta18o": ["0.5", "1.0"],
            "d2h": ["4", "10"],
        }
    )

    out = envgeo_utils.prepare_uploaded_data(df)

    assert out["Dataset"].tolist() == ["Uploaded data", "Uploaded data"]
    assert out.loc[0, "d-excess"] == 0.0
    assert pd.isna(out.loc[1, "Depth_m"])
    assert pd.isna(out.loc[1, "Temperature_degC"])
    assert pd.isna(out.loc[1, "Salinity"])
    assert "Depth_m outside valid range" in out.loc[1, envgeo_utils.QUALITY_FLAG_COLUMN]
    assert "Temperature_degC outside valid range" in out.loc[1, envgeo_utils.QUALITY_FLAG_COLUMN]
    assert "Salinity outside valid range" in out.loc[1, envgeo_utils.QUALITY_FLAG_COLUMN]


def test_prepare_uploaded_data_preserves_source_dataset_but_uses_upload_category():
    """Browser uploads must remain selectable even when their file has Dataset.

    元表のDataset値を残しつつ、画面上ではUploaded dataとして一貫して選択できることを確認する。
    """
    out = envgeo_utils.prepare_uploaded_data(
        pd.DataFrame(
            {
                "Dataset": ["Around Japan", "Field campaign B"],
                "d18O": [0.1, 0.2],
            }
        )
    )

    assert out["Dataset"].tolist() == ["Uploaded data", "Uploaded data"]
    assert out[envgeo_utils.UPLOADED_SOURCE_DATASET_COLUMN].tolist() == [
        "Around Japan",
        "Field campaign B",
    ]


def test_spreadsheet_numeric_values_accept_invisible_unicode_spaces():
    values = pd.Series(["34.620\u00a0", " 141.103 ", "\u22120.30", None])

    converted = envgeo_utils.coerce_numeric_values(values)

    assert converted.iloc[:3].tolist() == [34.62, 141.103, -0.3]
    assert pd.isna(converted.iloc[3])


def test_spreadsheet_numeric_values_accept_pyarrow_strings():
    pytest.importorskip("pyarrow")
    values = pd.Series(
        ["34.620\u00a0", "\u3000141.103", "\u22120.30"],
        dtype="string[pyarrow]",
    )

    converted = envgeo_utils.coerce_numeric_values(values)

    assert converted.tolist() == [34.62, 141.103, -0.3]


# Verifies that d-excess remains unknown when dD is not supplied.
# dDが無い場合にd-excessを推測せずNaNとすることを確認する。
def test_prepare_uploaded_data_keeps_d_excess_nan_without_dd():
    out = envgeo_utils.prepare_uploaded_data(
        pd.DataFrame({"Salinity": [34.5], "Temperature_degC": [20], "d18O": [0.5]})
    )

    assert out["d-excess"].isna().all()


def test_arrow_display_dataframe_coerces_mixed_identifier_columns_to_strings():
    """Mixed spreadsheet identifiers must not trigger Streamlit Arrow errors.

    表計算ソフト由来の型が混在する識別子で、Streamlit Arrowエラーを起こさない。
    """
    source = pd.DataFrame({"Station": [14, "14_5", None], "Salinity": [34.1, 34.2, 34.3]})

    displayed = envgeo_utils.arrow_display_dataframe(source)

    assert str(displayed["Station"].dtype) == "string"
    assert displayed["Station"].tolist() == ["14", "14_5", pd.NA]
    assert source["Station"].tolist() == [14, "14_5", None]


def test_filter_uploaded_data_for_sidebar_keeps_overlay_separate_and_filterable():
    uploaded = pd.DataFrame(
        {
            "Year": [2020, 2021, 2021],
            "Month": [1, 2, 3],
            "Longitude_degE": [135.0, 140.0, 145.0],
            "Latitude_degN": [35.0, 36.0, 37.0],
            "Depth_m": [10.0, 20.0, 30.0],
            "Salinity": [34.0, 35.0, 36.0],
        }
    )
    state = {
        envgeo_utils._uploaded_filter_state_key("test"): {
            "show": True,
            "apply_reference_filters": True,
            "selected_dataset": [],
            "selected_cruise": [],
            "selected_months": [2, 3],
            "year_range": (2021, 2021),
            "longitude_range": (139, 146),
            "latitude_range": (0, 90),
            "depth_range": (0, 100),
            "salinity_range": (0, 100),
            "d18o_range": (-10, 10),
            "temperature_range": (0, 40),
        }
    }

    filtered = envgeo_utils.filter_uploaded_data_for_sidebar(
        uploaded, "test", state=state
    )

    assert filtered.index.tolist() == [1, 2]
    state[envgeo_utils._uploaded_filter_state_key("test")]["show"] = False
    assert envgeo_utils.filter_uploaded_data_for_sidebar(
        uploaded, "test", state=state
    ).empty


def test_combine_reference_and_uploaded_skips_all_na_columns_without_future_warning():
    """An all-NA column does not affect rows or emit a Pandas warning.

    全NAの列を安全に扱い、結合結果やPandasの将来仕様警告に影響しないことを確認する。
    """
    reference = pd.DataFrame({"Dataset": ["Reference data"], "d18O": [None]})
    uploaded = pd.DataFrame({"Dataset": ["Uploaded data"], "d18O": [0.1]})

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        combined = envgeo_utils.combine_reference_and_uploaded_for_filtering(
            reference, uploaded
        )

    assert combined["Dataset"].tolist() == ["Reference data", "Uploaded data"]
    assert pd.isna(combined.loc[0, "d18O"])
    assert combined.loc[1, "d18O"] == 0.1
    assert not any(issubclass(item.category, FutureWarning) for item in captured)


# Verifies that unknown labels can be assigned manually without losing source columns.
# 未知の列名を手動対応させても、元の列を残したまま品質判定できることを確認する。
def test_apply_uploaded_column_mapping_copies_and_validates_selected_columns():
    source = pd.DataFrame(
        {
            "Water property A": [20.0, 50.0],
            "Water property B": [34.5, 60.0],
            "New element": [1.2, 1.5],
        }
    )

    out = envgeo_utils.apply_uploaded_column_mapping(
        source,
        {
            "Temperature_degC": "Water property A",
            "Salinity": "Water property B",
        },
    )

    assert out.loc[0, "Temperature_degC"] == 20.0
    assert out.loc[0, "Salinity"] == 34.5
    assert pd.isna(out.loc[1, "Temperature_degC"])
    assert pd.isna(out.loc[1, "Salinity"])
    assert out["New element"].tolist() == [1.2, 1.5]
    assert out.attrs["manual_column_mapping"] == {
        "Temperature_degC": "Water property A",
        "Salinity": "Water property B",
    }


# Verifies that a stale manual mapping cannot silently select a missing column.
# 古い手動対応で存在しない列を黙って採用しないことを確認する。
def test_apply_uploaded_column_mapping_rejects_missing_source_column():
    source = pd.DataFrame({"Unknown temperature": [20.0]})

    try:
        envgeo_utils.apply_uploaded_column_mapping(
            source,
            {"Temperature_degC": "Missing column"},
        )
    except KeyError as exc:
        assert "Missing column" in str(exc)
    else:
        raise AssertionError("Missing source column should raise KeyError")


# Verifies that automatic column confirmation does not erase existing quality flags.
# 自動認識済み列の確認で、既存の品質フラグが消えないことを確認する。
def test_apply_uploaded_column_mapping_preserves_existing_quality_flags():
    prepared = envgeo_utils.prepare_uploaded_data(
        pd.DataFrame({"Temperature_degC": [50.0], "Salinity": [34.5]})
    )

    mapped = envgeo_utils.apply_uploaded_column_mapping(
        prepared,
        {
            "Temperature_degC": "Temperature_degC",
            "Salinity": "Salinity",
        },
    )

    quality_rows = envgeo_utils.get_quality_rows(mapped)
    assert len(quality_rows) == 1
    assert "Temperature_degC outside valid range" in quality_rows.iloc[0][
        envgeo_utils.QUALITY_FLAG_COLUMN
    ]
    assert "original=50.0" in quality_rows.iloc[0][
        envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN
    ]


# Verifies that manual assignments add new flags without removing earlier ones.
# 手動列対応で新しい品質フラグを追加しても、以前のフラグを保持することを確認する。
def test_apply_uploaded_column_mapping_merges_existing_and_new_quality_flags():
    prepared = envgeo_utils.prepare_uploaded_data(
        pd.DataFrame({"Depth_m": [-1.0], "Unknown temperature": [50.0], "S": [34.5]})
    )

    mapped = envgeo_utils.apply_uploaded_column_mapping(
        prepared,
        {
            "Temperature_degC": "Unknown temperature",
            "Salinity": "Salinity",
        },
    )

    flag = mapped.loc[0, envgeo_utils.QUALITY_FLAG_COLUMN]
    assert "Depth_m outside valid range" in flag
    assert "Temperature_degC outside valid range" in flag


# Verifies that shared page state is memory-only and can be cleared explicitly.
# ページ間で共有するメモリ上のデータを保持・取得・消去できることを確認する。
def test_uploaded_data_session_helpers_round_trip_and_clear():
    state = {}
    source = pd.DataFrame({"Salinity": [34.5]})

    envgeo_utils.store_uploaded_data(source, "sample.csv", state=state)
    loaded = envgeo_utils.get_uploaded_data(state=state)

    assert loaded.equals(source)
    assert envgeo_utils.get_uploaded_filename(state=state) == "sample.csv"
    loaded.loc[0, "Salinity"] = 0
    assert envgeo_utils.get_uploaded_data(state=state).loc[0, "Salinity"] == 34.5

    envgeo_utils.clear_uploaded_data(state=state)
    assert envgeo_utils.get_uploaded_data(state=state).empty
    assert envgeo_utils.get_uploaded_filename(state=state) is None


def test_local_user_data_is_labeled_as_user_excel_data(tmp_path):
    local_file = tmp_path / "researcher_data.csv"
    local_file.write_text(
        "Longitude,Latitude,Depth,delta18o\n135.0,35.0,10,0.5\n",
        encoding="utf-8",
    )
    loaded = envgeo_utils.load_local_user_data(local_file)

    assert loaded["Dataset"].tolist() == ["User Excel data"]
    assert loaded["Longitude_degE"].tolist() == [135.0]


def test_missing_local_user_data_file_reports_clear_error(tmp_path):
    missing_file = tmp_path / "missing.xlsx"

    with pytest.raises(FileNotFoundError, match="not found"):
        envgeo_utils.load_local_user_data(missing_file)


def test_reference_loader_merges_configured_user_excel_data(tmp_path, monkeypatch):
    local_file = tmp_path / "user_data.xlsx"
    pd.DataFrame(
        {
            "Longitude_degE": [135.0],
            "Latitude_degN": [35.0],
            "Depth_m": [10.0],
            "d18O": [0.5],
        }
    ).to_excel(local_file, index=False)
    monkeypatch.delenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, raising=False)
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_PATH_ENV, str(local_file))
    envgeo_utils.load_isotope_data.clear()

    try:
        loaded = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)
        user_rows = loaded.loc[loaded["Dataset"] == envgeo_utils.USER_EXCEL_DATA_LABEL]
        assert len(user_rows) == 1
        assert user_rows.iloc[0]["d18O"] == 0.5
    finally:
        envgeo_utils.load_isotope_data.clear()


def test_reference_loader_skips_empty_user_excel_without_future_warning(tmp_path, monkeypatch):
    """The empty public template does not affect loading or pandas dtypes.

    空の公開テンプレートがデータ読込やpandasのdtypeに影響しない。
    """
    local_file = tmp_path / "user_data.xlsx"
    pd.DataFrame(columns=["Longitude_degE", "Latitude_degN", "d18O"]).to_excel(
        local_file, index=False
    )
    monkeypatch.delenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, raising=False)
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_PATH_ENV, str(local_file))
    envgeo_utils.load_isotope_data.clear()

    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            loaded = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)

        assert envgeo_utils.USER_EXCEL_DATA_LABEL not in loaded["Dataset"].tolist()
        assert not any(issubclass(item.category, FutureWarning) for item in captured)
    finally:
        envgeo_utils.load_isotope_data.clear()


def test_local_user_data_cache_token_changes_when_same_file_is_updated(
    tmp_path, monkeypatch
):
    local_file = tmp_path / "user_data.csv"
    local_file.write_text("d18O\n0.1\n", encoding="utf-8")
    monkeypatch.delenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, raising=False)
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_PATH_ENV, str(local_file))

    first_token = envgeo_utils._local_user_data_cache_token()
    local_file.write_text("d18O\n0.2\n0.3\n", encoding="utf-8")
    second_token = envgeo_utils._local_user_data_cache_token()

    assert first_token != second_token


# Verifies that coastline loading returns valid longitude and latitude lists of equal length.
# 海岸線データ読み込み結果として、有効な経度・緯度リストが同じ長さで返ることを確認する。
def test_load_coastline_data_returns_same_length_coordinate_lists():
    lon, lat = envgeo_utils.load_coastline_data(envgeo_utils.data_source_GLOBAL)
    assert isinstance(lon, list)
    assert isinstance(lat, list)
    assert len(lon) > 0
    assert len(lon) == len(lat)


# Verifies that the smaller Natural Earth CSV can be selected explicitly.
# 軽量なNatural Earth 110m版をCSVから明示的に読み込めることを確認する。
def test_load_coastline_data_supports_110m_csv():
    lon_50m, lat_50m = envgeo_utils.load_coastline_data(
        envgeo_utils.data_source_GLOBAL,
        resolution="50m",
    )
    lon_110m, lat_110m = envgeo_utils.load_coastline_data(
        envgeo_utils.data_source_GLOBAL,
        resolution="110m",
    )

    assert len(lon_110m) == len(lat_110m)
    assert 0 < len(lon_110m) < len(lon_50m)


def test_plot_bundled_coastline_uses_csv_without_cartopy_downloader(monkeypatch):
    """The Matplotlib helper plots bundled coordinates without Cartopy I/O.

    Matplotlib補助関数がCartopyのI/Oなしで同梱座標を描画する。
    """
    calls = []

    class DummyAxes:
        def plot(self, lon, lat, **kwargs):
            calls.append((lon, lat, kwargs))

    marker_transform = object()
    monkeypatch.setattr(
        envgeo_utils,
        "load_coastline_data",
        lambda ref_data, resolution="50m": ([130.0, 131.0, None], [35.0, 36.0, None]),
    )

    assert envgeo_utils.plot_bundled_coastline(
        DummyAxes(), transform=marker_transform, zorder=7
    )
    assert len(calls) == 1
    lon, lat, kwargs = calls[0]
    assert lon == [130.0, 131.0, None]
    assert lat == [35.0, 36.0, None]
    assert kwargs["transform"] is marker_transform
    assert kwargs["zorder"] == 7


# Verifies that the public dataset choices remain available for app pages.
# アプリページで使う公開データセット選択肢が維持されていることを確認する。
def test_data_sources_include_expected_public_choices():
    assert envgeo_utils.data_source_ENVGEO in envgeo_utils.DATA_SOURCES
    assert envgeo_utils.data_source_AROUND_JAPAN in envgeo_utils.DATA_SOURCES
    assert envgeo_utils.data_source_GLOBAL in envgeo_utils.DATA_SOURCES


# Verifies the standard d-excess calculation: d-excess = dD - 8 * d18O.
# 標準的な d-excess 計算式 dD - 8 * d18O が正しく適用されることを確認する。
def test_add_d_excess_calculates_expected_values():
    df = pd.DataFrame({"d18O": [0.5, -1.0], "dD": [4.0, -5.0]})

    out = envgeo_utils.add_d_excess(df)

    assert out["d-excess"].tolist() == [0.0, 3.0]


# Verifies compact statistics used by the shared sidebar summary.
# 共通サイドバー統計表示で使う概要統計が正しく計算されることを確認する。
def test_summarize_filtered_data_includes_core_statistics_and_quality_count():
    df = pd.DataFrame(
        {
            "d18O": [0.0, 1.0, None],
            "dD": [0.0, 10.0, None],
            "d-excess": [0.0, 2.0, None],
            "Salinity": [34.0, 35.0, None],
            "Temperature_degC": [10.0, 12.0, None],
            "Depth_m": [0.0, 100.0, None],
            envgeo_utils.QUALITY_FLAG_COLUMN: ["", "Depth_m outside valid range", ""],
        }
    )

    summary = envgeo_utils.summarize_filtered_data(df)

    assert summary["row_count"] == 3
    assert summary["quality_flag_count"] == 1
    assert summary["statistics"]["d18O"]["count"] == 2
    assert summary["statistics"]["d18O"]["mean"] == 0.5
    assert summary["statistics"]["d18O"]["min"] == 0.0
    assert summary["statistics"]["d18O"]["max"] == 1.0
    assert summary["statistics"]["d-excess"]["mean"] == 1.0


# Verifies CSV export data for sidebar-filtered reports.
# サイドバー抽出データの概要レポートをCSVとして書き出せることを確認する。
def test_filtered_statistics_exclude_nonfinite_without_changing_rows():
    import numpy as np

    frame = pd.DataFrame({'d18O': [-0.2, -0.4, np.inf, -np.inf],
                          'dD': [np.inf, -np.inf, None, None]})
    before = frame.copy(deep=True)
    summary = envgeo_utils.summarize_filtered_data(frame)
    assert summary['row_count'] == 4
    assert summary['statistics']['d18O']['count'] == 2
    assert summary['statistics']['d18O']['mean'] == pytest.approx(-0.3)
    assert summary['statistics']['dD']['count'] == 0
    assert np.isnan(summary['statistics']['dD']['mean'])
    pd.testing.assert_frame_equal(frame, before)


def test_build_filtered_report_csv_includes_filters_and_statistics():
    df = pd.DataFrame(
        {
            "d18O": [0.0, 1.0, None],
            "Salinity": [34.0, 35.0, None],
            envgeo_utils.QUALITY_FLAG_COLUMN: ["", "Salinity outside valid range", ""],
        }
    )

    csv_text = envgeo_utils.build_filtered_report_csv(
        df,
        {"Year": "2020-2026", "Month": "[1, 2]"},
        {"ECS2021": 10},
    ).decode("utf-8-sig")
    header = csv_text.splitlines()[0]

    assert "Overview" in csv_text
    assert "Filter Conditions" in csv_text
    assert "Filtered Data Counts" in csv_text
    assert "Statistics" in csv_text
    assert header == "Section,Item,Value,Count,Mean,Stdev,Min,Max"
    assert "Quality flags" in csv_text
    assert "2020-2026" in csv_text
    assert "ECS2021" in csv_text
    assert "d18O" in csv_text
    assert "Salinity" in csv_text


# Verifies that missing isotope values produce NaN instead of an incorrect number.
# 同位体値が欠損している場合、誤った数値ではなくNaNになることを確認する。
def test_add_d_excess_handles_missing_values():
    df = pd.DataFrame({"d18O": [0.5, None], "dD": [None, -5.0]})

    out = envgeo_utils.add_d_excess(df)

    assert out["d-excess"].isna().all()


# Verifies that loaded app data already include d-excess for reuse by pages.
# 読み込み済みデータに d-excess が含まれ、各ページで使い回せることを確認する。
def test_load_isotope_data_includes_d_excess_column():
    df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)

    assert "d-excess" in df.columns


def test_overlap_provenance_requires_evidence_and_preserves_ambiguous_records():
    base = {
        "Latitude_degN": 35.0, "Longitude_degE": 140.0, "Year": 2000,
        "Month": 4, "Day": 12, "Depth_m": 0.0, "Salinity": None,
        "d18O": -2.0, "reference": "Example (2000)",
    }
    giss = pd.DataFrame([
        base,
        {**base, "Latitude_degN": 36.0, "Month": None},
        {**base, "Latitude_degN": 37.0},
        {**base, "Latitude_degN": 38.0},
        {**base, "Latitude_degN": 39.0},
        {**base, "Latitude_degN": 40.0},
        {**base, "Latitude_degN": 41.0},
    ])
    coral = giss.copy()
    coral["reference"] = "Example. (2000)"
    coral["Data provenance notes"] = "Data retrieved from GISS Database."
    coral.loc[1, "Month"] = 5
    coral.loc[2, "Month"] = 5
    coral.loc[3, "Day"] = 13
    coral.loc[4, "Data provenance notes"] = "From original publication. Also available in GISS Database."
    coral.loc[6, "Month"] = 0
    coral = pd.concat([coral, coral.loc[[5]]], ignore_index=True)
    original_giss, original_coral = giss.copy(), coral.copy()

    review = envgeo_utils.screen_giss_coral_provenance(giss, coral)

    assert list(zip(review["GISS row"], review["Coral row"])) == [(0, 0), (1, 1)]
    assert review["Missing_GISS"].tolist() == ["Salinity", "Month, Salinity"]
    assert review["Missing_Coral"].tolist() == ["Salinity", "Salinity"]
    assert review["Month evidence"].tolist() == ["Recorded months agree", "Month unknown on one side"]
    assert envgeo_utils.screen_dataset_pair_for_overlaps(giss, coral, "GISS", "Coral").empty
    pd.testing.assert_frame_equal(giss, original_giss)
    pd.testing.assert_frame_equal(coral, original_coral)


def test_overlap_screening_flags_strong_and_review_candidates_without_mutating_sources():
    """Same Year--Month candidates are flagged, never removed or rewritten."""
    japan = pd.DataFrame(
        {
            "Latitude_degN": [35.0, 35.0, 36.0],
            "Longitude_degE": [140.0, 140.0, 141.0],
            "Year": [1996, 1996, 1996],
            "Month": [9, 9, 9],
            "Depth_m": [20.1, 120.0, 10.0],
            "Salinity": [34.1, 34.5, 33.0],
            "d18O": [0.2, 0.3, -0.1],
            "reference": ["Japan reference", "Japan reference", "Japan reference"],
        },
        index=["japan-a", "japan-b", "japan-c"],
    )
    nasa = pd.DataFrame(
        {
            "Latitude_degN": [35.02, 35.0, 36.0],
            "Longitude_degE": [140.02, 140.0, 141.0],
            "Year": [1996, 1996, 1996],
            "Month": [9, 9, 10],
            "Depth_m": [20.0, 127.0, 10.0],
            "Salinity": [34.0, 34.5, 33.0],
            "d18O": [0.25, 0.3, -0.1],
            "reference": ["NASA reference", "NASA reference", "NASA reference"],
        },
        index=["nasa-a", "nasa-review", "nasa-wrong-month"],
    )
    japan_before = japan.copy(deep=True)
    nasa_before = nasa.copy(deep=True)

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(japan, nasa, "Japan", "NASA")
    annotated = envgeo_utils.annotate_overlap_candidates(japan, audit, "Japan")

    pd.testing.assert_frame_equal(japan, japan_before)
    pd.testing.assert_frame_equal(nasa, nasa_before)
    assert len(audit) == 2
    assert set(audit["Candidate_Class"]) == {"Strong candidate", "Review candidate"}
    assert annotated.loc["japan-a", envgeo_utils.OVERLAP_FLAG_COLUMN] == "Strong candidate"
    assert annotated.loc["japan-b", envgeo_utils.OVERLAP_FLAG_COLUMN] == "Review candidate"
    assert annotated.loc["japan-c", envgeo_utils.OVERLAP_FLAG_COLUMN] == ""
    assert annotated.loc["japan-a", envgeo_utils.OVERLAP_CANDIDATE_COUNT_COLUMN] == 1
    assert audit.loc[audit["Candidate_ID"] == "Japan:1--NASA:1", "Review_Difference_Category"].item() == "Coordinate/depth difference only"
    assert set(audit["Left_Reference"]) == {"Japan reference"}
    assert set(audit["Right_Reference"]) == {"NASA reference"}
    assert set(audit["Left_Citation"]) == {"Japan reference"}
    assert set(audit["Right_Citation_Field"]) == {"reference"}


def test_overlap_screening_uses_dataset_citation_when_reference_is_blank():
    left = pd.DataFrame({
        "Latitude_degN": [35.0], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0], "reference": ["Japan reference"],
    })
    right = pd.DataFrame({
        "Latitude_degN": [35.0], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0], "reference": [None],
        "Dataset citation": ["Coral dataset citation"],
    })

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(left, right, "Japan", "Coral")

    assert audit.loc[0, "Right_Reference"] == ""
    assert audit.loc[0, "Right_Citation"] == "Coral dataset citation"
    assert audit.loc[0, "Right_Citation_Field"] == "Dataset citation"


def test_overlap_screening_marks_only_rounding_compatible_one_to_one_strong_matches():
    """Near candidates are not silently treated as duplicate links."""
    base = {
        "Latitude_degN": [35.0, 35.0], "Longitude_degE": [140.0, 140.0],
        "Year": [2020, 2020], "Month": [1, 1], "Depth_m": [10.0, 10.0],
        "Salinity": [34.3, 34.3], "d18O": [0.18, 0.18],
    }
    left = pd.DataFrame(base)
    right = pd.DataFrame({
        **base,
        "Salinity": [34.4, 34.3],
        "d18O": [0.18, 0.27],
    })

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(left, right, "A", "B")

    # 34.3 and 34.4 can differ by the combined ±0.05 rounding allowance,
    # but 0.18 and 0.27 cannot be explained by hundredth-place rounding.
    # Both left records can reach the same rounded right record, but the
    # one-to-one selector retains only one deterministic link.
    assert audit["Rounding_Compatible"].sum() == 2
    assert audit["One_to_One_Rounding_Match"].sum() == 1
    selected = audit.loc[audit["One_to_One_Rounding_Match"]].iloc[0]
    assert selected["Salinity_Rounding_Allowance"] == pytest.approx(0.1)
    assert selected["d18O_Rounding_Allowance"] == pytest.approx(0.01)


def test_overlap_display_filter_is_reversible_and_leaves_untracked_rows_visible(monkeypatch):
    source_column = envgeo_utils.OVERLAP_SOURCE_COLUMN
    row_column = envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    source = pd.DataFrame(
        {
            source_column: ["NASA GISS global", "CoralHydro2k global", "Uploaded data"],
            row_column: [4, 9, 0],
            "d18O": [0.1, 0.2, 0.3],
        }
    )
    candidates = pd.DataFrame(
        {
            source_column: ["NASA GISS global", "CoralHydro2k global"],
            row_column: [4, 9],
            "Display_Mode": [
                envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE,
                envgeo_utils.OVERLAP_DISPLAY_STRONG,
            ],
        }
    )
    monkeypatch.setattr(envgeo_utils, "bundled_overlap_display_candidates", lambda: candidates)

    all_rows, all_hidden = envgeo_utils.filter_bundled_overlap_display_rows(
        source, envgeo_utils.OVERLAP_DISPLAY_ALL
    )
    one_to_one, one_to_one_hidden = envgeo_utils.filter_bundled_overlap_display_rows(
        source, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE
    )
    strong, strong_hidden = envgeo_utils.filter_bundled_overlap_display_rows(
        source, envgeo_utils.OVERLAP_DISPLAY_STRONG
    )

    assert all_rows.equals(source)
    assert all_hidden == 0
    assert one_to_one_hidden == 1
    assert one_to_one[source_column].tolist() == ["CoralHydro2k global", "Uploaded data"]
    assert strong_hidden == 1
    assert strong[source_column].tolist() == ["NASA GISS global", "Uploaded data"]


@pytest.mark.parametrize("mode", [envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG])
def test_reuploaded_bundled_provenance_is_not_hidden(monkeypatch, mode):
    import io
    source_col = envgeo_utils.OVERLAP_SOURCE_COLUMN
    row_col = envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    csv = pd.DataFrame({source_col: ["NASA GISS global"], row_col: [4],
                        "Salinity": [34.0], "Note": ["original"]}).to_csv(index=False)
    upload = envgeo_utils.prepare_uploaded_data(pd.read_csv(io.StringIO(csv)))
    reference = pd.DataFrame({source_col: ["NASA GISS global"], row_col: [4],
                              "Dataset": ["EnvGeo Dataset"], "Salinity": [34.0]})
    combined = envgeo_utils.combine_reference_and_uploaded_for_filtering(reference, upload)
    candidates = pd.DataFrame({source_col: ["NASA GISS global"], row_col: [4],
                               "Display_Mode": [mode]})
    monkeypatch.setattr(envgeo_utils, "bundled_overlap_display_candidates", lambda: candidates)
    result, hidden = envgeo_utils.filter_bundled_overlap_display_rows(combined, mode)
    assert hidden == 1
    assert result["Dataset"].tolist() == [envgeo_utils.UPLOADED_DATA_LABEL]
    assert result["Note"].tolist() == ["original"]
    assert result[source_col].tolist() == ["NASA GISS global"]
    assert result[row_col].tolist() == [4]
    restored, hidden = envgeo_utils.filter_bundled_overlap_display_rows(combined, envgeo_utils.OVERLAP_DISPLAY_ALL)
    assert hidden == 0 and len(restored) == 2


def test_overlap_screening_requires_valid_matching_year_and_month():
    row = {
        "Latitude_degN": [35.0], "Longitude_degE": [140.0],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0],
    }
    left = pd.DataFrame({**row, "Year": [2020], "Month": [9]})
    missing_month = pd.DataFrame({**row, "Year": [2020], "Month": [None]})
    different_month = pd.DataFrame({**row, "Year": [2020], "Month": [10]})

    assert envgeo_utils.screen_dataset_pair_for_overlaps(left, missing_month, "A", "B").empty
    assert envgeo_utils.screen_dataset_pair_for_overlaps(left, different_month, "A", "B").empty


def test_overlap_input_summary_matches_required_field_screening():
    frame = pd.DataFrame({"Latitude_degN": [30, 31, 32, 33], "Longitude_degE": [130, 131, 132, 133],
                          "Year": [2020, 2020, None, 2020], "Month": [1, 13, None, 2],
                          "Depth_m": [10, 20, 30, 40], "Salinity": [34, 34, None, 34], "d18O": [0, 0, 0, 0]})
    summary = envgeo_utils.overlap_input_summary(frame)
    assert (summary["total"], summary["eligible"], summary["excluded"]) == (4, 2, 2)
    assert summary["missing_by_field"]["Month"] == 2
    assert summary["missing_by_field"]["Year"] == 1
    assert summary["missing_by_field"]["Salinity"] == 1
    assert summary["periods"] == {(2020, 1), (2020, 2)}
    assert envgeo_utils.overlap_input_summary(frame.iloc[:0])["eligible"] == 0


def test_overlap_screening_uses_separate_coordinate_differences_and_wraps_dateline():
    left = pd.DataFrame({
        "Latitude_degN": [10.0], "Longitude_degE": [179.95], "Year": [2020], "Month": [1],
        "Depth_m": [5.0], "Salinity": [34.0], "d18O": [0.0],
    })
    right = pd.DataFrame({
        "Latitude_degN": [10.05], "Longitude_degE": [-179.95], "Year": [2020], "Month": [1],
        "Depth_m": [5.0], "Salinity": [34.0], "d18O": [0.0],
    })

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(left, right, "A", "B")

    assert len(audit) == 1
    assert audit.loc[0, "Candidate_Class"] == "Strong candidate"
    assert audit.loc[0, "Latitude_Difference_deg"] == pytest.approx(0.05)
    assert audit.loc[0, "Longitude_Difference_deg"] == pytest.approx(0.1)


def test_overlap_screening_classifies_review_value_disagreements():
    base = {
        "Latitude_degN": [35.0], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0],
    }
    left = pd.DataFrame(base)
    salinity_only = pd.DataFrame({**base, "Salinity": [34.15]})
    isotope_only = pd.DataFrame({**base, "d18O": [0.15]})
    multiple = pd.DataFrame({**base, "Salinity": [34.15], "d18O": [0.15]})

    assert envgeo_utils.screen_dataset_pair_for_overlaps(left, salinity_only, "A", "B").loc[0, "Review_Difference_Category"] == "Salinity difference"
    assert envgeo_utils.screen_dataset_pair_for_overlaps(left, isotope_only, "A", "B").loc[0, "Review_Difference_Category"] == "δ18O difference"
    assert envgeo_utils.screen_dataset_pair_for_overlaps(left, multiple, "A", "B").loc[0, "Review_Difference_Category"] == "Multiple differences"


def test_overlap_review_category_keeps_coordinate_depth_exceedance_separate_from_value_category():
    left = pd.DataFrame({
        "Latitude_degN": [35.0], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0],
    })
    right = pd.DataFrame({
        "Latitude_degN": [35.15], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.15], "d18O": [-0.15],
    })

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(left, right, "A", "B")

    assert audit.loc[0, "Review_Difference_Category"] == "Multiple differences"
    assert audit.loc[0, "Coordinate_Depth_Strong_Exceeded"]
    assert audit.loc[0, "Salinity_Strong_Exceeded"]
    assert audit.loc[0, "d18O_Strong_Exceeded"]
    assert audit.loc[0, "Salinity_d18O_Change_Direction"] == "Opposite signed changes"


def test_overlap_review_category_is_salinity_when_coordinate_and_salinity_exceed():
    left = pd.DataFrame({
        "Latitude_degN": [35.0], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.0], "d18O": [0.0],
    })
    right = pd.DataFrame({
        "Latitude_degN": [35.15], "Longitude_degE": [140.0], "Year": [2020], "Month": [1],
        "Depth_m": [10.0], "Salinity": [34.15], "d18O": [0.0],
    })

    audit = envgeo_utils.screen_dataset_pair_for_overlaps(left, right, "A", "B")

    assert audit.loc[0, "Review_Difference_Category"] == "Salinity difference"
    assert audit.loc[0, "Coordinate_Depth_Strong_Exceeded"]
    assert audit.loc[0, "Salinity_Strong_Exceeded"]
    assert not audit.loc[0, "d18O_Strong_Exceeded"]


def test_overlap_criteria_text_describes_review_not_automatic_deletion():
    text = envgeo_utils.overlap_criteria_text()

    assert "Year and Month" in text
    assert "latitude" in text
    assert "longitude" in text
    assert "not automatically removed" in text
    assert "5 m depth" in text


@pytest.mark.parametrize('label', ['EnvGeo variable default', 'Viridis', 'RdYlBu'])
def test_reverse_plotly_colormap_preserves_endpoints_and_default(label):
    from plotly.colors import get_colorscale
    original = envgeo_utils.get_plotly_colormap('Depth_m', label)
    normal = get_colorscale(original) if isinstance(original, str) else original
    reversed_scale = envgeo_utils.get_plotly_colormap('Depth_m', label, reverse=True)
    if isinstance(normal[0], str):
        assert reversed_scale == list(reversed(normal))
    else:
        assert [entry[1] for entry in reversed_scale] == [entry[1] for entry in reversed(normal)]
        assert [entry[0] for entry in reversed_scale] == pytest.approx([1-float(entry[0]) for entry in reversed(normal)])
    assert envgeo_utils.get_plotly_colormap('Depth_m', label) == original


def test_uploaded_lowercase_year_and_day_are_standardized_without_overwriting():
    frame = pd.DataFrame({'year': [2020, 2020], 'month': [5, 5], 'day': [1, 1]})
    prepared = envgeo_utils.prepare_uploaded_data(frame)
    assert prepared['Year'].tolist() == [2020, 2020]
    assert prepared['Month'].tolist() == [5, 5]
    assert prepared['Day'].tolist() == [1, 1]
    both = envgeo_utils.prepare_uploaded_data(pd.DataFrame({'Year': [2021], 'year': [2020], 'Day': [2], 'day': [1]}))
    assert both['Year'].tolist() == [2021] and both['year'].tolist() == [2020]
    assert both['Day'].tolist() == [2] and both['day'].tolist() == [1]


@pytest.mark.parametrize('column', ['Year', 'Month', 'Day', 'Longitude_degE', 'Latitude_degN',
    'Depth_m', 'Temperature_degC', 'Salinity', 'd18O', 'dD', 'd-excess'])
@pytest.mark.parametrize('bad', ['abc', 'n.d.'])
def test_unreadable_numeric_input_reports_original_and_survives_reupload(column, bad):
    import io
    source = pd.DataFrame({column: [bad], 'user_note': ['keep']})
    prepared = envgeo_utils.prepare_uploaded_data(source)
    flag = prepared.loc[0, envgeo_utils.QUALITY_FLAG_COLUMN]
    detail = prepared.loc[0, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN]
    assert f'{column} could not be read as a number' in flag
    assert f'original={bad}' in detail
    assert len(envgeo_utils.get_quality_rows(prepared)) == 1
    serialized = pd.read_csv(io.StringIO(prepared.to_csv(index=False)))
    repeated = envgeo_utils.prepare_uploaded_data(serialized)
    assert repeated.loc[0, envgeo_utils.QUALITY_FLAG_COLUMN] == flag
    assert repeated.loc[0, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN] == detail
    assert repeated.loc[0, 'user_note'] == 'keep'
    if column == 'd-excess':
        assert repeated.loc[0, 'd-excess (uploaded)'] == bad


def test_missing_codes_and_blank_are_not_reported_as_unreadable():
    import io
    f = NamedBytesIO(b'Year,Month,Day,Depth_m,Latitude_degN\nNA,**, ,NA,**\n', 'test.csv')
    result = envgeo_utils.prepare_uploaded_data(envgeo_utils.read_uploaded_table(f))
    assert envgeo_utils.get_quality_rows(result).empty
    assert pd.isna(result.loc[0, 'Year']) and pd.isna(result.loc[0, 'Depth_m'])
    assert pd.isna(result.loc[0, 'Month']) and pd.isna(result.loc[0, 'Latitude_degN'])
    assert result.loc[0, 'Day'] == ' '


def test_unreadable_numeric_values_from_excel_are_flagged():
    import io
    file = io.BytesIO()
    pd.DataFrame({'Depth_m': ['n.d.'], 'd18O': ['abc']}).to_excel(file, index=False)
    f = NamedBytesIO(file.getvalue(), 'test.xlsx')
    result = envgeo_utils.prepare_uploaded_data(envgeo_utils.read_uploaded_table(f))
    details = result.loc[0, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN]
    assert 'Depth_m could not be read as a number (original=n.d.)' in details
    assert 'd18O could not be read as a number (original=abc)' in details
