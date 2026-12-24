"""Tests for Page 05, User Data Check & Quick Visualizer.

Verifies the internal ``_EnvGeoDataOrigin`` column and hover-header behaviour
without a real network, data file, or Streamlit server.
内部の``_EnvGeoDataOrigin``列とhover見出しの挙動を、実ネットワーク、実データファイル、
Streamlit serverなしで確認する。

Test isolation: stubs inserted into sys.modules are fully removed after
this module's tests finish, so subsequent test files (e.g. test_offline_map.py)
run against the real modules.
テストで注入したstubは終了後にすべて取り除き、後続テストが実際のmoduleを読むようにする。
"""
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Stub factories / stub生成
# ---------------------------------------------------------------------------

def _make_streamlit_stub():
    st = types.ModuleType("streamlit")
    for attr in (
        "set_page_config", "title", "caption", "subheader", "write", "info",
        "warning", "error", "radio", "selectbox", "number_input", "checkbox",
        "sidebar", "tabs", "expander", "plotly_chart", "download_button",
        "dataframe", "segmented_control", "container",
    ):
        setattr(st, attr, MagicMock(return_value=None))
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=cm)
    cm.__exit__ = MagicMock(return_value=False)
    st.sidebar = MagicMock()
    st.sidebar.container = MagicMock(return_value=cm)
    st.tabs = MagicMock(return_value=[cm] * 6)
    st.expander = MagicMock(return_value=cm)
    st.session_state = {}
    return st


def _make_envgeo_utils_stub():
    eu = types.ModuleType("envgeo_utils")
    eu.QUALITY_FLAG_COLUMN = "_QualityFlag"
    eu.QUALITY_ORIGINAL_VALUE_COLUMN = "_QualityOriginalValue"
    eu.LIGHT_FIGURE_INK = "#262730"
    # Keep this stub aligned with the shared internal metadata used by page 05.
    # Page 05で参照する共通の内部メタデータ定数をスタブにも用意する。
    eu.OVERLAP_SOURCE_COLUMN = "_EnvGeo_Overlap_Source"
    eu.OVERLAP_SOURCE_ROW_COLUMN = "_EnvGeo_Overlap_Source_Row"
    eu.USER_EXCEL_DATA_LABEL = "User Excel data"
    eu.UPLOADED_DATA_LABEL = "Uploaded"
    eu.data_source_ENVGEO = "EnvGeo [ECS–Japan Sea]"
    eu.data_source_AROUND_JAPAN = "Around Japan"
    eu.data_source_GLOBAL = "Global"
    eu.MAP_MODE_OPTIONS = ["Standard"]
    eu.MAP_MODE_DEFAULT_INDEX = 0
    eu.MAP_REGION_PRESETS = {}
    eu.AUTO_APPLY_NOTE = ""
    eu.OFFLINE_FALLBACK_WARNING = "fallback"
    eu.load_isotope_data = MagicMock(return_value=pd.DataFrame())
    eu.combine_reference_and_uploaded_for_filtering = MagicMock(
        side_effect=lambda ref, upl: pd.concat(
            [df for df in [ref, upl] if not df.empty], ignore_index=True
        ) if not (ref.empty and upl.empty) else pd.DataFrame()
    )
    eu.split_uploaded_rows = MagicMock(return_value=(pd.DataFrame(), pd.DataFrame()))
    eu.sidebar_filter_and_display = MagicMock(side_effect=lambda df, *a, **kw: (df,))
    eu.get_quality_rows = MagicMock(return_value=pd.DataFrame())
    eu.render_quality_flag_criteria_note = MagicMock()
    eu.arrow_display_dataframe = MagicMock(side_effect=lambda df: df)
    eu.stretch_width_kwargs = MagicMock(return_value={})
    eu.get_plotly_colormap_options = MagicMock(return_value={"Viridis": "viridis"})
    eu.recommended_plotly_colormap_label = MagicMock(return_value="Viridis")
    eu.build_upload_template_csv = MagicMock(return_value=b"")
    eu.build_figure_filename = MagicMock(return_value="fig.html")
    eu.render_card_tab_style = MagicMock()
    eu.resolve_map_mode = MagicMock(return_value=("Standard", False))
    eu.add_coastline_overlay = MagicMock()
    eu.add_graticule_overlay = MagicMock()
    return eu


# Names of every stub module we will inject / 注入するstub module名
_STUB_NAMES = [
    "streamlit",
    "envgeo_utils",
    "envgeo_user_data",
    "envgeo_map_data",
    "plotly",
    "plotly.express",
    "plotly.graph_objects",
    "scipy",
    "scipy.stats",
    "PIL",
    "PIL.Image",
]


@pytest.fixture(scope="module")
def p05():
    """Load p05 with stubs; restore sys.modules fully after all tests in this module."""
    # Save the state of sys.modules for every stub name *before* installing stubs
    saved = {name: sys.modules.get(name, None) for name in _STUB_NAMES}
    # Settings modules imported here can retain the stub Streamlit instance.
    for name in ("envgeo_ts_settings", "envgeo_quick_visualizer_settings", "envgeo_settings_compat"):
        saved[name] = sys.modules.get(name)
    # Also save the p05 module name itself in case it was already imported
    saved["p05_quick_viz"] = sys.modules.get("p05_quick_viz", None)

    # Install named stubs
    sys.modules["streamlit"] = _make_streamlit_stub()
    sys.modules["envgeo_utils"] = _make_envgeo_utils_stub()
    for name in _STUB_NAMES:
        if name not in ("streamlit", "envgeo_utils"):
            sys.modules[name] = MagicMock()

    # Locate and load the actual page file
    page_path = (
        Path(__file__).parent.parent / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    )
    if not page_path.exists():
        # Restore before skipping so other tests aren't affected
        _restore(saved)
        pytest.skip(f"Page file not found: {page_path}")

    spec = importlib.util.spec_from_file_location("p05_quick_viz", page_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p05_quick_viz"] = mod
    spec.loader.exec_module(mod)

    yield mod  # tests run here

    # ---- Teardown: restore sys.modules to pre-stub state ----
    _restore(saved)


def _restore(saved: dict):
    """Remove or restore sys.modules entries to their pre-stub state."""
    for name, original in saved.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


# ---------------------------------------------------------------------------
# Fixtures / fixture
# ---------------------------------------------------------------------------

@pytest.fixture()
def ref_df():
    return pd.DataFrame({
        "Salinity": [34.0, 34.5],
        "d18O": [-0.5, -0.3],
        "Temperature_degC": [5.0, 6.0],
    })


@pytest.fixture()
def excel_ref_df():
    return pd.DataFrame({
        "Salinity": [33.0],
        "Dataset": ["User Excel data"],
    })


@pytest.fixture()
def uploaded_df():
    return pd.DataFrame({
        "Salinity": [30.0],
        "d18O": [0.1],
        "Dataset": ["MyCustomDataset"],
    })


def test_plot_caption_counts_missing_color_and_invalid_latitude(p05):
    frame = pd.DataFrame({"Longitude_degE": [130, 131, 132, 133],
                          "Latitude_degN": [30, 31, 91, 33],
                          "value": [1, None, 3, 4]})
    columns = p05.plot_columns(["Longitude_degE", "Latitude_degN"], "value")
    valid = p05.plot_rows(frame, columns)
    count = int(valid["Latitude_degN"].between(-90, 90).sum())
    caption = p05.plot_count_caption(frame, count, columns, geographic=True)
    assert "Plotted: 2 / 4" in caption
    assert "1 missing or nonnumeric values (value)" in caption
    assert "1 invalid latitude" in caption


def test_2d_excludes_missing_color_before_regression(p05, monkeypatch):
    frame = pd.DataFrame({"x": [1., 2., 3.], "y": [2., 4., 6.], "color": [1., None, 3.]})
    style = {"size": 64, "marker": "o", "alpha": 0.6, "outline_color": "#111111", "outline_width": 0.1, "color": "#000000"}
    captured = []
    monkeypatch.setattr(p05.envgeo_utils, "get_plotly_colormap", lambda *_: "Viridis", raising=False)
    monkeypatch.setattr(p05, "add_regression", lambda fig, data, x, y: captured.append(data.index.tolist()))
    _, count = p05.create_2d(frame, "x", "y", "color", style, True)
    assert count == 2
    assert captured == [[0, 2]]


def test_missing_color_visibility_and_fixed_uploaded_color(p05):
    frame = pd.DataFrame({"x": [1., 2., 3., None], "y": [1., 2., 3., 4.],
                          "color": [None, None, 3., None],
                          p05._ORIGIN_COL: ["Reference data", "User-uploaded data", "Reference data", "User-uploaded data"]})
    style = {"show_reference_missing_color": True, "show_uploaded_missing_color": False}
    groups, keep, *_ = p05.classify_plot_rows(frame, ["x", "y"], "color", style)
    assert keep.tolist() == [True, False, True, False]
    assert groups["Reference (no color value)"].tolist() == [True, False, False, False]
    style["color_mode"] = "Fixed marker color"
    groups, keep, *_ = p05.classify_plot_rows(frame, ["x", "y"], "color", style)
    assert keep.tolist() == [True, True, True, False]
    assert groups["Uploaded data (fixed color)"].tolist() == [False, True, False, False]
    assert "1 missing or invalid required axis/coordinate values" in p05.quick_caption(frame, ["x", "y"], "color", style)


def test_quick_caption_distinguishes_invalid_axes_from_hidden_missing_color(p05):
    frame = pd.DataFrame({"x": [None, 1., 2.], "y": [1., 2., 3.], "color": [None, None, 4.]})
    caption = p05.quick_caption(frame, ["x", "y"], "color", {})
    assert "Plotted: 1 / 3" in caption
    assert "1 missing or invalid required axis/coordinate values" in caption
    assert "1 hidden by missing-color display settings (color)" in caption


def test_geographic_view_handles_no_plottable_rows(p05):
    frame = pd.DataFrame({"Longitude_degE": [None, 130.], "Latitude_degN": [30., 31.],
                          "Depth_m": [10., 20.], "color": [1., None]})
    figure, count = p05.create_geographic(frame, "color", {}, False)
    assert figure is None
    assert count == 0


@pytest.mark.parametrize("kind", ["2d", "3d", "map"])
def test_reverse_colormap_applies_to_all_colored_traces(p05, monkeypatch, kind):
    monkeypatch.setattr(p05.envgeo_utils, "get_plotly_colormap", lambda *_: "Viridis", raising=False)
    for constructor in ("Scatter", "Scatter3d", "Scattermapbox"):
        monkeypatch.setattr(p05.go, constructor, lambda **kwargs: kwargs, raising=False)
    frame = pd.DataFrame({"x": [130., 131.], "y": [30., 31.], "z": [10., 20.], "color": [1., 2.],
                          p05._ORIGIN_COL: ["Reference data", "User-uploaded data"]})
    style = {"size": 64, "marker": "o", "alpha": 0.6, "outline_color": "#111111", "outline_width": 0.1,
             "color": "#000000", "reverse_colormap": True}
    fig = MagicMock()
    axes = ["x", "y", "z"] if kind == "3d" else ["x", "y"]
    p05.add_quick_traces(fig, frame, axes, "color", style, None, kind)
    assert fig.add_trace.call_count == 2
    assert all(call.args[0]["marker"]["reversescale"] is True for call in fig.add_trace.call_args_list)
    style["reverse_colormap"] = False
    fig = MagicMock()
    p05.add_quick_traces(fig, frame, axes, "color", style, None, kind)
    assert all(call.args[0]["marker"]["reversescale"] is False for call in fig.add_trace.call_args_list)
    style["color_range"] = [-3.0, 8.0]
    fig = MagicMock()
    p05.add_quick_traces(fig, frame, axes, "color", style, None, kind)
    assert all((call.args[0]["marker"]["cmin"], call.args[0]["marker"]["cmax"]) == (-3.0, 8.0)
               for call in fig.add_trace.call_args_list)



# ---------------------------------------------------------------------------
# Test 1: reference rows → hover header "Reference data"
# ---------------------------------------------------------------------------

def test_reference_row_hover_header(p05, ref_df):
    df = ref_df.copy()
    df[p05._ORIGIN_COL] = "Reference data"
    texts = p05.rich_hover_text(df)
    assert texts[0].startswith("<b>Reference data</b>"), texts[0]


# ---------------------------------------------------------------------------
# Test 2: uploaded rows → hover header "User-uploaded data"
# ---------------------------------------------------------------------------

def test_uploaded_row_hover_header(p05, uploaded_df):
    df = uploaded_df.copy()
    df[p05._ORIGIN_COL] = "User-uploaded data"
    texts = p05.rich_hover_text(df)
    assert texts[0].startswith("<b>User-uploaded data</b>"), texts[0]


# ---------------------------------------------------------------------------
# Test 3: custom Dataset value does NOT change origin label
# ---------------------------------------------------------------------------

def test_custom_dataset_stays_uploaded(p05):
    df = pd.DataFrame({
        "Salinity": [28.0],
        "Dataset": ["ArbitraryName"],
        p05._ORIGIN_COL: ["User-uploaded data"],
    })
    texts = p05.rich_hover_text(df)
    assert texts[0].startswith("<b>User-uploaded data</b>"), texts[0]


# ---------------------------------------------------------------------------
# Test 4: USER_EXCEL_DATA_LABEL rows → hover header "User Excel data"
# ---------------------------------------------------------------------------

def test_user_excel_row_hover_header(p05, excel_ref_df):
    _USER_EXCEL_LABEL = "User Excel data"
    df = excel_ref_df.copy()
    df[p05._ORIGIN_COL] = df["Dataset"].apply(
        lambda d: "User Excel data" if d == _USER_EXCEL_LABEL else "Reference data"
    )
    texts = p05.rich_hover_text(df)
    assert texts[0].startswith("<b>User Excel data</b>"), texts[0]


# ---------------------------------------------------------------------------
# Test 5: _ORIGIN_COL absent from _user_facing_df() output
# ---------------------------------------------------------------------------

def test_origin_col_absent_from_user_facing_df(p05):
    df = pd.DataFrame({
        "Salinity": [34.0, 33.0],
        p05._ORIGIN_COL: ["Reference data", "User-uploaded data"],
        "d18O": [-0.5, 0.1],
    })
    out = p05._user_facing_df(df)
    assert p05._ORIGIN_COL not in out.columns, (
        f"_ORIGIN_COL leaked into user-facing df: {list(out.columns)}"
    )
    assert "Salinity" in out.columns
    assert "d18O" in out.columns


# ---------------------------------------------------------------------------
# Test 6: _ORIGIN_COL absent from numeric_columns() output
# ---------------------------------------------------------------------------

def test_origin_col_absent_from_numeric_columns(p05):
    df = pd.DataFrame({
        "Salinity": [34.0],
        "d18O": [-0.5],
        p05._ORIGIN_COL: ["Reference data"],
    })
    cols = p05.numeric_columns(df)
    assert p05._ORIGIN_COL not in cols, (
        f"_ORIGIN_COL appeared in numeric_columns: {cols}"
    )
    assert "Salinity" in cols


# ---------------------------------------------------------------------------
# Test 7: _ORIGIN_COL not printed in hover body (no double-display)
# ---------------------------------------------------------------------------

def test_origin_col_not_in_hover_body(p05):
    df = pd.DataFrame({
        "Salinity": [34.0],
        p05._ORIGIN_COL: ["Reference data"],
    })
    texts = p05.rich_hover_text(df)
    assert p05._ORIGIN_COL not in texts[0], (
        f"_ORIGIN_COL column name visible in hover text: {texts[0]}"
    )


def test_sample_rows_keeps_csv_source_unchanged(p05):
    origin = p05._ORIGIN_COL
    frame = pd.DataFrame({origin: ["Reference data"] * 100 + ["User-uploaded data"] * 3,
                          "value": range(103)})
    selected, sampled = p05.sample_rows(frame, 10)
    assert sampled and len(selected) == 10
    assert len(frame) == 103
    assert selected.equals(p05.sample_rows(frame, 10)[0])


def test_sample_rows_caps_uploads_when_they_exceed_limit(p05):
    origin = p05._ORIGIN_COL
    frame = pd.DataFrame({origin: ["User-uploaded data"] * 15, "value": range(15)})
    selected, sampled = p05.sample_rows(frame, 10)
    assert sampled and len(selected) == 10
    assert selected[origin].eq("User-uploaded data").all()
    assert selected.equals(p05.sample_rows(frame, 10)[0])


def test_sample_rows_without_origin_and_below_limit(p05):
    frame = pd.DataFrame({"value": range(12)})
    assert p05.sample_rows(frame, 20)[0].equals(frame)
    selected, sampled = p05.sample_rows(frame, 10)
    assert sampled and len(selected) == 10
