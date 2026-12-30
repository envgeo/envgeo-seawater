"""Mapping display, contour and CSV checks for the public development version."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import envgeo_utils
import envgeo_user_data

@pytest.fixture(autouse=True)

def _force_online_map_mode(monkeypatch):
    """Keep generic overlay tests independent of the host network state.

    The dedicated vertical-section tests cover offline fallback separately.
    汎用overlayテストは実行ホストのネットワーク状態に依存させない。
    オフライン縮退はVertical Section専用テストで別途確認する。
    """
    monkeypatch.setattr(
        envgeo_utils,
        "check_online_connectivity",
        lambda mode="Standard": True,
    )


def _app_test():
    return pytest.importorskip("streamlit.testing.v1").AppTest


def _run_page(page_name, data, *, open_sampling_map=False):
    app = _app_test().from_file(str(ROOT / "pages" / page_name))
    if open_sampling_map and page_name.startswith("32_"):
        app.session_state["mapping_sampling_location_panel"] = True
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = (
        envgeo_utils.prepare_uploaded_data(pd.DataFrame(data))
    )
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = "apptest.csv"
    app.run(timeout=45)
    return app


def _visible_text(app):
    values = []
    for element_type in (
        "markdown",
        "text",
        "caption",
        "success",
        "warning",
        "info",
        "error",
    ):
        values.extend(str(item.value) for item in getattr(app, element_type))
    return values


def test_mapping_legend_handles_matching_reference_style(monkeypatch):
    """Matching reference markers must draw and export with a visible legend."""
    import streamlit as st
    pytest.importorskip('cartopy')
    figures = []
    original = st.pyplot

    def capture(fig, *args, **kwargs):
        fig.canvas.draw()
        legend = fig.axes[0].get_legend()
        figures.append([] if legend is None else [item.get_text() for item in legend.get_texts()])
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(st, 'pyplot', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Year': [2020, 2020], 'Month': [6, 6], 'Depth_m': [10., 20.],
        'Salinity': [33., 34.], 'd18O': [-1.5, -1.2],
    })
    assert not next(x for x in app.checkbox if x.label == 'Show data source legend').value
    assert figures[-1] == []
    next(x for x in app.checkbox if x.label == 'Show data source legend').check()
    next(x for x in app.checkbox if x.label == 'Match reference data appearance').check()
    app.run(timeout=120)
    assert not app.exception
    assert figures[-1] == ['Reference data', 'Uploaded data']
    next(x for x in app.checkbox if x.label == 'Show data source legend').uncheck()
    app.run(timeout=120)
    assert not app.exception
    assert figures[-1] == []


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_fit_region_and_uploaded_locations_csv(monkeypatch):
    import io
    import streamlit as st

    pytest.importorskip('cartopy')
    exports = {}
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get('file_name') == 'isotope_hydrographic_map_uploaded.csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., -65., 179., -179., 500., None],
        'Latitude_degN': [35., 40., 35., 35., 95., 35.],
        'Year': [2020] * 6, 'Month': [6] * 6, 'Depth_m': [10.] * 6,
        'Salinity': [34.] * 6, 'Temperature_degC': [10.] * 6,
        'd18O': [-.3] * 6, 'dD': [-2.] * 6,
    })
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value('Japan and surrounding area')
    next(x for x in app.checkbox if x.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(x for x in app.button if x.label == 'Apply settings').click()
    app.run(timeout=120)
    assert not app.exception
    assert exports['uploaded']['Plotted'].sum() == 1
    next(x for x in app.button if x.label == 'Fit region and uploaded locations').click()
    app.run(timeout=120)
    assert not app.exception
    assert next(x for x in app.radio if x.label == '**Map center**').value == 'Pacific (180°)'
    out = exports['uploaded']
    assert out['Plotted'].tolist() == [True, True, True, True, False, False]
    assert any('Uploaded overlay: 4 / 6 plotted' in text for text in _visible_text(app))


def test_mapping_static_title_toggle_scatter_and_contour(monkeypatch):
    """Switch headings for both map types / 散布図・コンター図のタイトル切替を確認。"""
    import streamlit as st
    titles = []
    original = st.pyplot

    def capture(fig, *args, **kwargs):
        titles.append(fig.axes[0].get_title())
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(st, 'pyplot', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.], 'd18O': [-0.3, -0.2],
    })
    assert not app.exception and '\nFilter: Lon:' in titles[-1]
    assert next(item.value for item in app.sidebar.slider if item.label == 'Water Depth (m)') == (0, 10)
    toggle = next(item for item in app.checkbox if item.label == 'Show figure title')
    assert toggle.value is True
    toggle.set_value(False)
    app.run(timeout=60)
    assert not app.exception and titles[-1] == ''
    next(item for item in app.sidebar.slider if item.label == 'Water Depth (m)').set_value((10, 20))
    next(item for item in app.button if item.label == 'Apply settings!').click()
    app.run(timeout=90)
    next(item for item in app.radio if item.label == 'Map type').set_value('Contour Map')
    app.run(timeout=90)
    assert not app.exception and titles[-1] == ''
    assert next(item.value for item in app.sidebar.slider if item.label == 'Water Depth (m)') == (10, 20)
    next(item for item in app.checkbox if item.label == 'Show figure title').set_value(True)
    app.run(timeout=90)
    assert not app.exception and '\nFilter: Lon:' in titles[-1]


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_overlay_explains_excluded_coordinates_and_values(monkeypatch):
    """Match counts and CSV reasons / 表示件数とCSVの除外理由を照合する。"""
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_download)
    pytest.importorskip("cartopy")
    app = _run_page("32_Isotope_Hydrographic_Mapping.py", {
        "Longitude_degE": [135.0, 136.0, None],
        "Latitude_degN": [35.0, 36.0, None],
        "d18O": [0.1, None, None],
    })
    checkbox = next(item for item in app.checkbox if item.label.startswith("Show uploaded points without"))
    checkbox.set_value(False)
    app.run(timeout=60)
    assert not app.exception
    messages = [value for value in _visible_text(app) if "Uploaded overlay:" in value]
    assert any("1 / 3 plotted" in value for value in messages)
    assert int(exports['uploaded']['Plotted'].sum()) == 1
    reasons = exports['uploaded']['Plot exclusion reason'].fillna('')
    assert reasons.str.contains('d18O', regex=False).any()
    assert reasons.str.contains('Latitude_degN', regex=False).any()
    next(item for item in app.checkbox if item.label.startswith("Show uploaded points without")).set_value(True)
    app.run(timeout=60)
    messages = [value for value in _visible_text(app) if "Uploaded overlay:" in value]
    assert any("2 / 3 plotted" in value for value in messages)
    assert int(exports['uploaded']['Plotted'].sum()) == 2


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_all_missing_values_keeps_location_map_and_csv(monkeypatch):
    import io
    import streamlit as st
    pytest.importorskip('cartopy')
    exports = {}
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., None, 999.], 'Latitude_degN': [35., 36., 37.],
        'd18O': [-0.3, -0.2, -0.1], 'dD': [None, None, None],
    }, open_sampling_map=True)
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=90)
    next(item for item in app.selectbox if item.label == 'Mapped parameter').set_value('dD')
    app.run(timeout=90)
    assert not app.exception
    assert any('static map cannot be drawn' in text.lower() for text in _visible_text(app))
    assert any('Filtered plot: 0 / 3' in text for text in _visible_text(app))
    assert int(exports['uploaded']['Plotted'].sum()) == 0
    assert len(app.get('plotly_chart')) == 1
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = [trace for trace in fig['data'] if trace.get('name', '').startswith('Uploaded data')]
    assert sum(len(trace.get('lat', [])) for trace in traces if trace.get('showlegend')) == 1
    assert fig['layout']['coloraxis']['showscale'] is False
    assert exports['uploaded']['Plot exclusion reason'].fillna('').str.contains('dD').all()
    next(item for item in app.checkbox if item.label.startswith('Show uploaded points without')).set_value(False)
    app.run(timeout=90)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert any(trace.get('name') == 'Uploaded data (no color value)' for trace in fig['data'])
    next(item for item in app.selectbox if item.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=90)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert any(trace.get('name') == 'Uploaded data' for trace in fig['data'])
    assert int(exports['uploaded']['Plotted'].sum()) == 0
    next(item for item in app.radio if item.label == 'Map type').set_value('Contour Map')
    app.run(timeout=90)
    assert not app.exception
    assert any('static map cannot be drawn' in text.lower() for text in _visible_text(app))
    assert app.get('plotly_chart')


def test_mapping_all_invalid_coordinates_keeps_csv_and_explains_map():
    pytest.importorskip('cartopy')
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [None, 999.], 'Latitude_degN': [35., 36.],
        'd18O': [-0.3, -0.2],
    }, open_sampling_map=True)
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=90)
    assert not app.exception
    assert any('static map cannot be drawn' in text.lower() for text in _visible_text(app))
    assert any('No locations can be shown' in text for text in _visible_text(app))
    assert any('Filtered plot: 0 / 2' in text for text in _visible_text(app))
    assert any(item.label == 'Filtered uploaded dataset (CSV)' for item in app.expander)


def test_mapping_contour_uses_uploaded_only_selected_data_without_error():
    pytest.importorskip("cartopy")
    app = _run_page(
        "32_Isotope_Hydrographic_Mapping.py",
        {
            # Two points give a marker-only map. / 2地点では観測点だけを描く。
            "Longitude_degE": [135.0, 136.0],
            "Latitude_degN": [35.0, 36.0],
            "Depth_m": [0, 10],
            "d18O": [0.1, 0.2],
        },
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    next(item for item in app.radio if item.label == "Map type").set_value(
        "Contour Map"
    )
    app.run(timeout=60)

    assert not app.exception
    assert any("Only observation points are shown" in item.value for item in app.warning)
    assert any("Filtered plot: 2 / 2 plotted" in text for text in _visible_text(app))


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_without_upload_counts_only_reference_rows(monkeypatch):
    import io
    import streamlit as st

    pytest.importorskip("cartopy")
    monkeypatch.setattr(envgeo_utils, "check_online_connectivity", lambda mode="Standard": False)
    exports = {}
    original_download = st.download_button

    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key in (
            "isotope_hydrographic_map_filtered_reference_csv",
            "isotope_hydrographic_map_filtered_uploaded_csv",
        ):
            exports[key] = pd.read_csv(io.BytesIO(data() if callable(data) else data), low_memory=False)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)
    app = _app_test().from_file(str(ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"))
    app.session_state["mapping_data_source"] = envgeo_utils.data_source_ENVGEO
    app.session_state["mapping_map_type"] = "Contour Map"
    app.session_state["mapping_mapped_parameter"] = "d18O"
    app.run(timeout=120)

    assert not app.exception
    visible_text = _visible_text(app)
    assert next(slider.value for slider in app.sidebar.slider if slider.label == "Water Depth (m)") == (0, 10)
    assert any("Filtered plot: 1,435 / 1,435 plotted (0 excluded" in text for text in visible_text)
    assert not any("Uploaded overlay:" in text for text in visible_text)
    assert not any(item.label == "Filtered uploaded dataset (CSV)" for item in app.expander)
    assert set(exports) == {"isotope_hydrographic_map_filtered_reference_csv"}
    reference = exports["isotope_hydrographic_map_filtered_reference_csv"]
    assert len(reference) == 1_435
    assert reference["Depth_m"].between(0, 10).all()
    assert reference["Plotted"].all()
    assert reference["Used in interpolation"].all()


@pytest.fixture(scope="module")
def mapping_surface_reference():
    reference = envgeo_utils.load_isotope_data(envgeo_utils.data_source_ENVGEO)
    return reference.loc[reference["Depth_m"].between(0, 5)].reset_index(drop=True)


@pytest.fixture
def mapping_contour_grids(monkeypatch):
    geoaxes = pytest.importorskip("cartopy.mpl.geoaxes")

    grids = []
    original_contourf = geoaxes.GeoAxes.contourf

    def capture_contourf(axes, longitude, latitude, values, *args, **kwargs):
        grids.append((longitude.copy(), latitude.copy(), values.copy()))
        return original_contourf(axes, longitude, latitude, values, *args, **kwargs)

    monkeypatch.setattr(geoaxes.GeoAxes, "contourf", capture_contourf)
    monkeypatch.setattr(envgeo_utils, "check_online_connectivity", lambda mode="Standard": False)
    return grids


@pytest.fixture
def run_mapping_contour(monkeypatch, mapping_contour_grids):
    def run(reference, *, show_reference_points=True):
        # Supply the audited data to the loader. / 監査用の試料を読み込み関数へ渡す。
        monkeypatch.setattr(envgeo_utils, "load_isotope_data", lambda source: reference.copy())
        mapping_contour_grids.clear()
        app = _app_test().from_file(str(ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"))
        app.session_state["mapping_map_type"] = "Contour Map"
        app.session_state["mapping_map_center"] = "Atlantic (0°)"
        app.session_state["mapping_mapped_parameter"] = "d18O"
        if not show_reference_points:
            app.session_state["mapping_show_contour_reference_markers"] = False
        app.run(timeout=60)
        assert not app.exception
        assert len(mapping_contour_grids) <= 1
        return app, mapping_contour_grids[0] if mapping_contour_grids else None

    return run


@pytest.mark.parametrize("lon_center", [0, 180], ids=["atlantic", "pacific"])
def test_mapping_contour_masks_only_paths_that_cross_land(lon_center):
    import runpy
    from shapely.geometry import box

    namespace = runpy.run_path(str(ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"))
    interpolate = namespace["interpolate_contour_grid"]
    offset = 179 if lon_center == 180 else 0
    points = np.array([[offset, 0.], [offset + 4., 0.], [offset, 4.]])
    if lon_center == 180:
        land = [box(179.9, 0.4, 180., 0.6), box(-180., 0.4, -179.9, 0.6)]
    else:
        land = [box(0.9, 0.4, 1.1, 0.6)]
    # A zero-weight vertex lies beyond a barrier from the third point.
    # 3点目から重みがゼロの頂点への経路には陸がある。
    island_longitude = -179.5 if lon_center == 180 else 1.5
    land.append(box(island_longitude - 0.01, 1.99, island_longitude + 0.01, 2.01))
    # A shore touch on that edge is permitted. / 同じ辺が海岸線に触れるだけなら残す。
    shore_longitude = -178. if lon_center == 180 else 3.
    land.append(box(shore_longitude - 0.25, -0.1, shore_longitude + 0.25, 0.))
    longitude = np.array([[offset + 2., offset + 0.25, offset + 3., offset + 1.]])
    latitude = np.array([[1., 2.75, 0., 0.5]])

    actual = interpolate(points, np.array([0., 4., 4.]), longitude, latitude, land, lon_center)

    # The second point shares the first point's triangle. / 2点目は1点目と同じ三角形にある。
    np.testing.assert_allclose(actual, [[np.nan, 3., 3., np.nan]])

    unmasked = interpolate(
        points, np.array([0., 4., 4.]), longitude, latitude, land, lon_center,
        exclude_land_crossings=False,
    )
    np.testing.assert_allclose(unmasked, [[3., 3., 3., 1.5]])


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_upload_markers_do_not_change_interpolation(
    monkeypatch, mapping_surface_reference, mapping_contour_grids
):
    """Toggle and restore marker visibility / 観測点の表示切替と設定の復元を確認する。"""
    from io import BytesIO
    from cartopy.mpl.geoaxes import GeoAxes
    import envgeo_settings_compat
    import streamlit as st

    reference = mapping_surface_reference.iloc[:3].assign(
        Longitude_degE=[140., 141., 140.], Latitude_degN=[30., 30., 31.],
        Depth_m=5., d18O=-0.5,
    )
    monkeypatch.setattr(envgeo_utils, "load_isotope_data", lambda source: reference.copy())

    class Upload(BytesIO):
        name = "contour.csv"

    upload = (
        b"Longitude_degE,Latitude_degN,Depth_m,Year,Month,Salinity,d18O\n"
        b"141,31,5,2020,6,34,6\n142,31,5,2020,6,34,6\n142,32,5,2020,6,34,6\n"
        b"143,31,,2020,6,34,6\n"
    )
    controls = {"restore": None}
    exports = {}
    markers = []
    draw_markers = GeoAxes.scatter
    download = st.download_button
    real_uploader = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == "Upload user data":
            return Upload(upload)
        if label == "Saved mapping settings" and controls["restore"] is not None:
            return BytesIO(controls["restore"])
        return real_uploader(label, *args, **kwargs)

    def capture_download(label, data, *args, **kwargs):
        if label == "Download filtered uploaded data (CSV)":
            exports["table"] = pd.read_csv(BytesIO(data() if callable(data) else data), low_memory=False)
        return download(label, data, *args, **kwargs)

    def capture_markers(axes, x, y, *args, **kwargs):
        if kwargs.get("zorder") == 10:
            markers.extend(zip(x, y))
        return draw_markers(axes, x, y, *args, **kwargs)

    def capture_settings(label, prepare, *, key):
        exports["settings"], _ = prepare()

    monkeypatch.setattr(st, "file_uploader", uploader)
    monkeypatch.setattr(st, "download_button", capture_download)
    monkeypatch.setattr(GeoAxes, "scatter", capture_markers)
    monkeypatch.setattr(envgeo_settings_compat, "render_settings_download_on_demand", capture_settings)

    app = _app_test().from_file(str(ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"))
    app.session_state["mapping_map_type"] = "Contour Map"
    app.session_state["mapping_mapped_parameter"] = "d18O"
    key = "mapping_show_contour_upload_markers"

    def run(expected_visible):
        markers.clear()
        mapping_contour_grids.clear()
        app.run(timeout=120)
        assert not app.exception and not app.error
        assert app.checkbox(key=key).value is expected_visible
        assert json.loads(exports["settings"])["display"]["show_contour_upload_markers"] is expected_visible
        assert len(markers) == (4 if expected_visible else 0)
        return mapping_contour_grids[0], exports["table"]

    (lon, lat, grid), visible = run(True)
    assert grid.max() > 5
    assert visible["Plotted"].all()
    assert visible["Used in interpolation"].tolist() == [True, True, True, False]
    assert visible["Interpolation exclusion reason"].iloc[-1] == "Missing or invalid water depth"

    def check_hidden_result(result):
        (hidden_lon, hidden_lat, hidden_grid), hidden = result
        np.testing.assert_array_equal(hidden_lon, lon)
        np.testing.assert_array_equal(hidden_lat, lat)
        np.testing.assert_array_equal(hidden_grid.mask, grid.mask)
        np.testing.assert_array_equal(hidden_grid.compressed(), grid.compressed())
        assert not hidden["Plotted"].any()
        assert hidden["Plot exclusion reason"].eq("Uploaded points are hidden on the contour map").all()
        display_columns = ["Plotted", "Plot exclusion reason"]
        pd.testing.assert_frame_equal(visible.drop(columns=display_columns), hidden.drop(columns=display_columns))

    app.checkbox(key=key).set_value(False)
    check_hidden_result(run(False))
    hidden_settings = exports["settings"]
    app.checkbox(key=key).set_value(True)
    run(True)
    controls["restore"] = hidden_settings
    check_hidden_result(run(False))

    legacy = json.loads(hidden_settings)
    del legacy["display"]["show_contour_upload_markers"]
    controls["restore"] = json.dumps(legacy).encode()
    _, restored_visible = run(True)
    pd.testing.assert_frame_equal(visible, restored_visible)


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_toyama_coordinate_mean_is_independent_of_row_order(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    import io
    import streamlit as st
    from cartopy.mpl.geoaxes import GeoAxes

    exports, marker_positions = [], []
    original_download, original_scatter = st.download_button, GeoAxes.scatter

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get("key") == "isotope_hydrographic_map_filtered_reference_csv":
            exports.append(pd.read_csv(io.BytesIO(data() if callable(data) else data), low_memory=False))
        return original_download(label, data, *args, **kwargs)

    def capture_scatter(axes, x, y, *args, **kwargs):
        marker_positions.append(np.column_stack([x, y]))
        return original_scatter(axes, x, y, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)
    monkeypatch.setattr(GeoAxes, "scatter", capture_scatter)
    surface = mapping_surface_reference
    assert len(surface) == 1_143
    station = surface["Longitude_degE"].eq(137.330) & surface["Latitude_degN"].eq(36.837)
    first, second = surface.index[station]
    assert sorted(surface.loc[station, "d18O"]) == [-3.48, -1.41]
    order = np.arange(len(surface))
    order[[first, second]] = [second, first]

    app, (lon, lat, original) = run_mapping_contour(surface)
    _, (swapped_lon, swapped_lat, swapped) = run_mapping_contour(surface.iloc[order])
    np.testing.assert_array_equal(lon, swapped_lon)
    np.testing.assert_array_equal(lat, swapped_lat)
    np.testing.assert_array_equal(original.mask, swapped.mask)
    np.testing.assert_array_equal(original.compressed(), swapped.compressed())
    assert original.count() == 9_927

    column = np.abs(lon - 137.200933).argmin()
    row = np.abs(lat - 36.767410).argmin()
    assert (lon[column], lat[row]) == pytest.approx((137.200933, 36.767410), abs=1e-6)
    # The land screen masks the previous coastal probe.
    # 以前の沿岸の照合格子は陸域判定で空白になる。
    assert original.mask[row, column]
    assert any("1,143 observations at 1,111 unique locations" in item.value for item in app.caption)
    assert len(exports) == len(marker_positions) == 2
    for export, positions in zip(exports, marker_positions):
        assert len(export) == len(positions) == 1_143
        station_rows = export.loc[export["Longitude_degE"].eq(137.330) & export["Latitude_degN"].eq(36.837)]
        assert sorted(station_rows["d18O"]) == [-3.48, -1.41]
        assert station_rows["Used in interpolation"].all()
        assert station_rows["Plotted"].all()
        at_station = np.isclose(positions, [137.330, 36.837], rtol=0, atol=1e-9).all(axis=1)
        assert np.count_nonzero(at_station) == 2


def test_mapping_contour_color_bands_round_trip(
    monkeypatch, mapping_surface_reference, mapping_contour_grids, run_mapping_contour
):
    """Check display-only bands and their saved default. / 色の段階数と設定の復元を確認する。"""
    from io import BytesIO

    import streamlit as st
    import envgeo_settings_compat

    output = {}
    restore = None
    download, uploader, pyplot = st.download_button, st.file_uploader, st.pyplot

    def capture_download(label, data, *args, **kwargs):
        if label == "Download Contour Map":
            output["png"] = data.getvalue()
        return download(label, data, *args, **kwargs)

    def capture_preview(fig, *args, **kwargs):
        contours = [item for item in fig.axes[0].collections if hasattr(item, "levels")]
        [contour] = contours
        output["levels"] = contour.levels.copy()
        return pyplot(fig, *args, **kwargs)

    def restore_file(label, *args, **kwargs):
        if label == "Saved mapping settings" and restore is not None:
            return BytesIO(restore)
        return uploader(label, *args, **kwargs)

    def capture_settings(label, prepare, *, key):
        output["settings"], _ = prepare()

    monkeypatch.setattr(st, "download_button", capture_download)
    monkeypatch.setattr(st, "pyplot", capture_preview)
    monkeypatch.setattr(st, "file_uploader", restore_file)
    monkeypatch.setattr(envgeo_settings_compat, "render_settings_download_on_demand", capture_settings)
    app, (lon, lat, grid) = run_mapping_contour(mapping_surface_reference, show_reference_points=False)
    key = "mapping_contour_color_bands"
    assert app.selectbox(key=key).value == 50
    assert len(output["levels"]) == 51
    levels_50 = output["levels"]
    png_50 = output["png"]
    assert png_50.startswith(b"\x89PNG")

    def check_draw(count):
        mapping_contour_grids.clear()
        app.run(timeout=90)
        assert not app.exception and not app.error
        assert app.selectbox(key=key).value == count
        assert json.loads(output["settings"])["display"]["contour_color_bands"] == count
        assert len(output["levels"]) == count + 1
        np.testing.assert_array_equal(output["levels"][[0, -1]], levels_50[[0, -1]])
        actual_lon, actual_lat, actual_grid = mapping_contour_grids[0]
        np.testing.assert_array_equal(actual_lon, lon)
        np.testing.assert_array_equal(actual_lat, lat)
        np.testing.assert_array_equal(actual_grid.mask, grid.mask)
        np.testing.assert_array_equal(actual_grid.compressed(), grid.compressed())

    app.selectbox(key=key).set_value(100)
    check_draw(100)
    png_100 = output["png"]
    assert png_100.startswith(b"\x89PNG")
    assert png_100 != png_50
    saved = output["settings"]

    app.selectbox(key=key).set_value(50)
    check_draw(50)
    restore = saved
    check_draw(100)
    assert output["png"] == png_100
    legacy = json.loads(saved)
    del legacy["display"]["contour_color_bands"]
    restore = json.dumps(legacy).encode()
    check_draw(50)
    assert output["png"] == png_50


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_reference_points_can_be_hidden_and_restored(
    monkeypatch, mapping_surface_reference, mapping_contour_grids, run_mapping_contour
):
    """Verify reference markers, PNG, grid and JSON. / 同梱観測点・PNG・格子・JSONを確認する。"""
    from io import BytesIO

    from matplotlib.collections import PathCollection
    from PIL import Image
    import streamlit as st
    import envgeo_settings_compat

    output = {}
    restore = None
    download = st.download_button
    uploader = st.file_uploader
    pyplot = st.pyplot

    def capture_download(label, data, *args, **kwargs):
        if label == "Download Contour Map":
            output["png"] = data.getvalue()
        if kwargs.get("key") == "isotope_hydrographic_map_filtered_reference_csv":
            output["csv"] = pd.read_csv(BytesIO(data() if callable(data) else data), low_memory=False)
        return download(label, data, *args, **kwargs)

    def capture_preview(fig, *args, **kwargs):
        output["markers"] = sum(
            len(collection.get_offsets()) for collection in fig.axes[0].collections
            if isinstance(collection, PathCollection) and collection.get_zorder() == 5
        )
        return pyplot(fig, *args, **kwargs)

    def restore_file(label, *args, **kwargs):
        if label == "Saved mapping settings" and restore is not None:
            return BytesIO(restore)
        return uploader(label, *args, **kwargs)

    def capture_settings(label, prepare, *, key):
        output["settings"], _ = prepare()

    monkeypatch.setattr(st, "download_button", capture_download)
    monkeypatch.setattr(st, "pyplot", capture_preview)
    monkeypatch.setattr(st, "file_uploader", restore_file)
    monkeypatch.setattr(envgeo_settings_compat, "render_settings_download_on_demand", capture_settings)
    app, (lon, lat, grid) = run_mapping_contour(mapping_surface_reference)
    checkbox_key = "mapping_show_contour_reference_markers"
    settings_key = "show_contour_reference_markers"
    assert app.checkbox(key=checkbox_key).value is True
    assert output["markers"] == len(mapping_surface_reference)
    visible = output["csv"]
    assert visible["Used in interpolation"].all()
    assert visible["Plotted"].all()
    visible_png = output["png"]

    def check_draw(show):
        mapping_contour_grids.clear()
        app.run(timeout=90)
        assert not app.exception and not app.error
        assert app.checkbox(key=checkbox_key).value is show
        assert json.loads(output["settings"])["display"][settings_key] is show
        assert output["markers"] == (len(visible) if show else 0)
        actual_lon, actual_lat, actual_grid = mapping_contour_grids[0]
        np.testing.assert_array_equal(actual_lon, lon)
        np.testing.assert_array_equal(actual_lat, lat)
        np.testing.assert_array_equal(actual_grid.mask, grid.mask)
        np.testing.assert_array_equal(actual_grid.compressed(), grid.compressed())
        reported = output["csv"]
        assert reported["Plotted"].eq(show).all()
        if not show:
            assert reported["Plot exclusion reason"].eq("Reference points are hidden on the contour map").all()
        display_columns = ["Plotted", "Plot exclusion reason"]
        pd.testing.assert_frame_equal(reported.drop(columns=display_columns), visible.drop(columns=display_columns))

    app.checkbox(key=checkbox_key).set_value(False)
    check_draw(False)
    with Image.open(BytesIO(visible_png)) as before, Image.open(BytesIO(output["png"])) as after:
        assert before.size == after.size
        assert not np.array_equal(np.asarray(before), np.asarray(after))
    hidden_settings = output["settings"]

    app.checkbox(key=checkbox_key).set_value(True)
    check_draw(True)
    restore = hidden_settings
    check_draw(False)
    legacy = json.loads(hidden_settings)
    del legacy["display"][settings_key]
    restore = json.dumps(legacy).encode()
    check_draw(True)


@pytest.mark.parametrize(
    "locations",
    [
        pytest.param([(135, 35)], id="one-point"),
        pytest.param([(135, 35), (136, 36)], id="two-points"),
        pytest.param([(135, 35), (136, 36), (137, 37)], id="collinear"),
        pytest.param([(135, 35)] * 3, id="coincident"),
    ],
)
@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_draws_only_points_without_linear_coverage(
    monkeypatch, mapping_surface_reference, run_mapping_contour, locations
):
    """Check the marker-only map. / 観測点だけの地図を確認する。"""
    import io
    import scipy.interpolate
    import streamlit as st

    figures, attempts, exports = [], [], {}
    original_pyplot = st.pyplot
    original_interpolator = scipy.interpolate.LinearNDInterpolator
    original_download = st.download_button

    def capture_pyplot(figure, *args, **kwargs):
        figures.append(figure)
        return original_pyplot(figure, *args, **kwargs)

    def capture_interpolator(points, values):
        attempts.append(len(points))
        return original_interpolator(points, values)

    def capture_download(label, data, *args, **kwargs):
        if label in ("Download Observation Map", "Download Contour Map"):
            exports[label] = data.getvalue()
        if kwargs.get("key") == "isotope_hydrographic_map_filtered_reference_csv":
            exports["reference"] = pd.read_csv(io.BytesIO(data() if callable(data) else data), low_memory=False)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "pyplot", capture_pyplot)
    monkeypatch.setattr(scipy.interpolate, "LinearNDInterpolator", capture_interpolator)
    monkeypatch.setattr(st, "download_button", capture_download)
    longitude, latitude = zip(*locations)
    observations = [-0.14, 0.20, 0.35][: len(locations)]
    reference = mapping_surface_reference.iloc[: len(locations)].assign(
        Longitude_degE=longitude, Latitude_degN=latitude, d18O=observations
    )

    app, grid = run_mapping_contour(reference, show_reference_points=False)
    assert app.checkbox(key="mapping_show_contour_reference_markers").value is False
    assert grid is None
    assert attempts == ([3] if len(set(locations)) >= 3 else [])
    assert any("Only observation points are shown" in item.value for item in app.warning)
    assert not any("Contour colors are interpolated" in item.value for item in app.info)
    [figure] = figures
    [axes] = figure.axes
    np.testing.assert_allclose(axes.collections[-1].get_offsets(), locations, atol=1e-9, rtol=0)
    assert "Download Contour Map" not in exports
    assert exports["Download Observation Map"].startswith(b"\x89PNG")
    csv = exports["reference"]
    assert csv["d18O"].tolist() == observations
    assert csv["Plotted"].all()
    assert not csv["Used in interpolation"].any()
    assert csv["Interpolation exclusion reason"].eq("No contour area for linear interpolation").all()


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_north_pacific_retains_values_and_marks_color_overflow(
    monkeypatch, mapping_contour_grids, request
):
    """Check the filter toggle and color limits. / 除外設定と色範囲外の表示を確認する。"""
    import io
    import cartopy.crs as ccrs
    import streamlit as st
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    # Preserve the Wakita-era acceptance inputs / Wakita追加時点の受入試験入力を再現する。
    monkeypatch.delitem(envgeo_utils._BUNDLED_FILES, "CISE-LOCEAN V6 global")
    envgeo_utils.load_isotope_data.clear()
    request.addfinalizer(envgeo_utils.load_isotope_data.clear)

    # Sample the gap away from markers. / 観測点を避けて白抜け跡の色を調べる。
    probe_lon, probe_lat = 147.408928, 16.967394
    rendered_pixels = []
    colorbars = []
    exports = {}
    original_pyplot = st.pyplot
    original_download = st.download_button

    def capture_pyplot(figure, *args, **kwargs):
        axes = figure.axes[0]
        colorbar = getattr(figure.axes[-1], "_colorbar", None)
        colorbars.append(colorbar)
        x, y = axes.projection.transform_point(probe_lon, probe_lat, ccrs.PlateCarree())
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        column, row = np.rint(axes.transData.transform((x, y))).astype(int)
        pixel = np.asarray(canvas.buffer_rgba())[-1 - row, column]
        rendered_pixels.append(tuple(pixel[:3]))
        return original_pyplot(figure, *args, **kwargs)

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get("key") == "isotope_hydrographic_map_filtered_reference_csv":
            exports["reference"] = data() if callable(data) else data
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "pyplot", capture_pyplot)
    monkeypatch.setattr(st, "download_button", capture_download)
    app = _app_test().from_file(str(ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"))
    app.session_state["mapping_data_source"] = envgeo_utils.data_source_GLOBAL
    app.session_state["mapping_map_type"] = "Contour Map"
    app.session_state["mapping_map_center"] = "Pacific (180°)"
    app.session_state["mapping_region_preset"] = "North Pacific"
    app.session_state["mapping_mapped_parameter"] = "d18O"
    app.run(timeout=120)
    assert not app.exception
    next(slider for slider in app.sidebar.slider if slider.label == "Water Depth (m)").set_value((0, 90))
    app.run(timeout=120)
    assert not app.exception
    assert len(mapping_contour_grids) == len(rendered_pixels) == 2
    flag_control = "mapping_exclude_nasa_x"
    assert app.checkbox(key=flag_control).value
    lon, lat, excluded = mapping_contour_grids[-1]
    region = (lat[:, None] >= 10) & (lat[:, None] <= 25) & (lon >= 140) & (lon <= 155)
    assert excluded.max() == pytest.approx(1.594252, abs=1e-6)
    assert excluded[region].max() == pytest.approx(0.462678, abs=1e-6)
    assert np.count_nonzero(excluded[region] > 2) == 0
    assert rendered_pixels[-1] != (255, 255, 255)
    # Include the Wakita observations in the Global totals / Globalの件数にWakita観測を含める。
    assert any(
        "29,538 observations at 11,715 unique locations" in item.value
        and "Excluded by NASA GISS (X) source note: 35 (filter on)." in item.value
        and "Excluded for unknown water depth: 8." in item.value
        for item in app.caption
    )
    csv = pd.read_csv(io.BytesIO(exports["reference"]), low_memory=False)
    flagged = csv["Interpolation exclusion reason"].eq("NASA GISS source note (X)")
    assert flagged.sum() == 35
    assert not csv.loc[flagged, "Used in interpolation"].any()
    assert csv["Used in interpolation"].sum() == 29_538
    wakita = csv["reference"].eq("Wakita et al. (2023)")
    assert csv.loc[wakita, "Dataset"].eq("Around Japan").all()
    assert csv.loc[wakita, "Used in interpolation"].sum() == 1_074
    assert not csv["reference"].eq("Kubota et al. (2022)").any()
    unknown_depth = csv["Depth_m"].isna()
    assert unknown_depth.sum() == 8
    assert (wakita & unknown_depth).sum() == 3
    assert csv.loc[unknown_depth, "Interpolation exclusion reason"].eq("Missing or invalid water depth").all()
    culprit = csv["Longitude_degE"].eq(146) & csv["Latitude_degN"].eq(15) & csv["d18O"].eq(2.8)
    assert csv.loc[culprit, "Notes"].tolist() == ["(A)(X)(D)"]
    assert csv.loc[culprit, "Plotted"].tolist() == [True]
    assert csv.loc[culprit, "Interpolation exclusion reason"].tolist() == ["NASA GISS source note (X)"]

    app.checkbox(key=flag_control).set_value(False)
    app.run(timeout=120)
    assert not app.exception
    assert len(mapping_contour_grids) == len(rendered_pixels) == 3
    original_lon, original_lat, original = mapping_contour_grids[-1]
    np.testing.assert_array_equal(original_lon, lon)
    np.testing.assert_array_equal(original_lat, lat)
    # Compare the surviving water grid after land screening. / 陸横断の除外後に残る水域格子を確認する。
    assert original[region].max() == pytest.approx(2.716180, abs=1e-6)
    assert np.count_nonzero(original[region] > 2) == 188
    assert any("29,573 observations at 11,723 unique locations" in item.value
               and "Excluded by NASA GISS (X) source note: 0 (filter off)." in item.value
               for item in app.caption)
    probe_row = np.abs(lat - probe_lat).argmin()
    probe_column = np.abs(lon - probe_lon).argmin()
    assert original[probe_row, probe_column] > 2
    assert rendered_pixels[-1] != (255, 255, 255)
    assert colorbars[-1].extend == colorbars[-1].mappable.extend == "both"
    assert colorbars[-1].get_ticks()[[0, -1]].tolist() == [-5.0, 2.0]
    assert "Triangles show values outside the color range" in colorbars[-1].ax.get_xlabel()

    color_maximum = next(number for number in app.number_input if number.label == "Color maximum")
    assert color_maximum.value == 2.0
    color_maximum.set_value(3.0)
    app.run(timeout=120)
    assert not app.exception
    assert len(mapping_contour_grids) == len(rendered_pixels) == 4
    np.testing.assert_array_equal(mapping_contour_grids[-1][2], original)
    assert rendered_pixels[-1] != (255, 255, 255)

    app.checkbox(key=flag_control).set_value(True)
    next(number for number in app.number_input if number.label == "Color maximum").set_value(2.0)
    app.run(timeout=120)
    assert not app.exception
    np.testing.assert_array_equal(mapping_contour_grids[-1][2], excluded)

    app.radio(key="mapping_map_type").set_value("Scatter Map")
    app.run(timeout=120)
    assert not app.exception
    assert len(mapping_contour_grids) == 5
    scatter_csv = pd.read_csv(io.BytesIO(exports["reference"]), low_memory=False)
    assert len(scatter_csv) == len(csv)
    assert scatter_csv.loc[culprit, "Notes"].tolist() == ["(A)(X)(D)"]
    assert scatter_csv.loc[culprit, "Plotted"].tolist() == [True]
    assert "Used in interpolation" not in scatter_csv


def test_mapping_contour_colors_finite_extremes_and_keeps_gaps_and_land_blank(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    import cartopy.crs as ccrs
    import streamlit as st
    from cartopy.mpl.geoaxes import GeoAxes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap

    original_contourf = GeoAxes.contourf

    def contour_with_extremes(axes, longitude, latitude, values, *args, **kwargs):
        lon, lat = np.meshgrid(longitude, latitude)
        grid = np.full(lon.shape, np.nan)
        grid[(lon > 123) & (lon < 126) & (lat > 27) & (lat < 30)] = -9
        grid[(lon > 142) & (lon < 144) & (lat > 31) & (lat < 33)] = 9
        grid[(lon > 138) & (lon < 139) & (lat > 35.5) & (lat < 36.5)] = 9
        return original_contourf(axes, longitude, latitude, np.ma.masked_invalid(grid), *args, **kwargs)

    pixels = {}
    original_pyplot = st.pyplot

    def capture_pyplot(figure, *args, **kwargs):
        axes = figure.axes[0]
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        raster = np.asarray(canvas.buffer_rgba())
        for label, (lon, lat) in {
            "below": (124.5, 28),
            "above": (143, 32),
            "missing": (141, 28),
            "land": (138.5, 36.1),
        }.items():
            xy = axes.projection.transform_point(lon, lat, ccrs.PlateCarree())
            column, row = np.rint(axes.transData.transform(xy)).astype(int)
            pixels[label] = tuple(raster[-1 - row, column, :3])
        return original_pyplot(figure, *args, **kwargs)

    pale = LinearSegmentedColormap.from_list("pale", ["white", "#478877", "#fffced"])
    monkeypatch.setattr(envgeo_utils, "get_matplotlib_colormap", lambda *args, **kwargs: pale)
    monkeypatch.setattr(GeoAxes, "contourf", contour_with_extremes)
    monkeypatch.setattr(st, "pyplot", capture_pyplot)
    run_mapping_contour(mapping_surface_reference.iloc[:4])

    assert max(pixels["below"]) < 220
    assert max(pixels["above"]) < 220
    assert pixels["missing"] == pixels["land"] == (255, 255, 255)


def test_mapping_contour_excludes_only_the_nasa_giss_x_token(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    notes = ["(X)", "(A)(X)(D)", "(Dx)", "(D)(Dx)", "(Ox)", "(LX)", "(D?)", "(O?)", None, "text X", "(X)"]
    records = mapping_surface_reference.iloc[:len(notes)].assign(Notes=notes)
    records[envgeo_utils.OVERLAP_SOURCE_COLUMN] = ["NASA GISS global"] * (len(notes) - 1) + ["Around Japan"]
    app, _ = run_mapping_contour(records)
    assert any("9 observations at" in item.value
               and "Excluded by NASA GISS (X) source note: 2 (filter on)." in item.value
               for item in app.caption)
    monkeypatch.setattr(envgeo_utils, "load_isotope_data", lambda source: records.iloc[:2].copy())
    app.run(timeout=60)
    assert not app.exception
    assert any("No observations remain for contour interpolation" in item.value for item in app.info)
    assert any(item.label == "Filtered reference dataset (CSV)" for item in app.expander)
    assert not any("Interpolation exclusion reason" in item.value for item in app.dataframe)
    app.session_state["isotope_hydrographic_map_filtered_reference_panel"] = True
    app.run(timeout=60)
    assert not app.exception
    table = next(item.value for item in app.dataframe if "Interpolation exclusion reason" in item.value)
    assert table["Notes"].tolist() == ["(X)", "(A)(X)(D)"]
    assert table["Used in interpolation"].eq("False").all()
    assert table["Plotted"].eq("False").all()


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_environmental_notes_preserve_observations(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    import io
    import streamlit as st

    exports = {}
    original_download = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get("key") == "isotope_hydrographic_map_filtered_reference_csv":
            exports["reference"] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    records = mapping_surface_reference.iloc[:8].assign(
        # Use offshore locations to isolate the source-note filters. / 環境注記の検証には沖合の座標を使う。
        Longitude_degE=[140, 141, 142, 143, 144, 143, 142, 144],
        Latitude_degN=[30, 30, 30, 31, 31, 33, 32, 32],
        Notes=["(L)(A)", None, None, None, "(LX)", "(L)", "(L)(X)", None],
        Vertical=["Coastal shallow water", None, None, "coastal", None, " Coastal Shallow Water ", None, None],
        **{
            "Location type": [None, " River or Estuary ", "coastal", "coastal, possibly estuarine", None, None, None, None],
            "Location description": [None, None, "Likely to be estaurine or river data", None, None, None, None, None],
            envgeo_utils.OVERLAP_SOURCE_COLUMN: ["NASA GISS global"] + ["CoralHydro2k global"] * 3
            + ["NASA GISS global", "Another regional source", "NASA GISS global", "Around Japan"],
        },
    )
    app, _ = run_mapping_contour(records)
    control = app.checkbox(key="mapping_exclude_environmental_notes")
    assert not control.value
    original = exports["reference"]
    assert original["Used in interpolation"].sum() == 7

    control.set_value(True).run(timeout=60)
    assert not app.exception
    contour = exports["reference"]
    assert contour["Used in interpolation"].tolist() == [False, False, False, True, True, False, False, True]
    assert contour["Interpolation exclusion reason"].fillna("").tolist() == [
        "NASA GISS environmental note (L)", "CoralHydro2k environmental metadata",
        "CoralHydro2k environmental metadata", "", "", "Coastal shallow-water sampling (environmental note)",
        "NASA GISS source note (X)", "",
    ]
    assert any(
        "Excluded from interpolation: 1 NASA GISS (L), 2 CoralHydro2k, 1 coastal shallow-water sampling." in item.value
        for item in app.caption
    )
    assert contour["Plotted"].all()

    app.radio(key="mapping_map_type").set_value("Scatter Map").run(timeout=60)
    assert not app.exception
    scatter = exports["reference"]
    assert "Used in interpolation" not in scatter.columns
    fields = ["Longitude_degE", "Latitude_degN", "d18O", "Notes", "Vertical", "Location type", "Location description"]
    for frame in (contour, scatter):
        pd.testing.assert_frame_equal(frame[fields], original[fields])
    assert scatter["Plotted"].all()

    monkeypatch.setattr(
        envgeo_utils, "load_isotope_data", lambda source: records.assign(Vertical="Coastal shallow water"),
    )
    app.radio(key="mapping_map_type").set_value("Contour Map").run(timeout=60)
    assert not app.exception
    assert not exports["reference"]["Used in interpolation"].any()
    assert exports["reference"]["Plotted"].all()
    assert any(button.label == "Download Observation Map" for button in app.get("download_button"))


def test_mapping_sampling_location_map_is_deferred(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    """Opening the panel generates the map on demand. / 開いたときだけ採水地点地図を作る。"""
    import streamlit as st

    calls = []
    original_chart = st.plotly_chart

    def capture_chart(fig, *args, **kwargs):
        if str(kwargs.get("key", "")).startswith("parameter_map_"):
            calls.append(fig)
        return original_chart(fig, *args, **kwargs)

    monkeypatch.setattr(st, "plotly_chart", capture_chart)
    app, grid = run_mapping_contour(mapping_surface_reference)
    assert grid is not None
    assert any(panel.label == "Show sampling locations" for panel in app.expander)
    assert not calls
    assert not app.get("plotly_chart")

    app.session_state["mapping_sampling_location_panel"] = True
    app.run(timeout=60)
    assert not app.exception
    assert len(calls) == len(app.get("plotly_chart")) == 1

    app.session_state["mapping_sampling_location_panel"] = False
    app.run(timeout=60)
    assert not app.exception
    assert len(calls) == 1
    assert not app.get("plotly_chart")


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_observation_table_and_csv_are_deferred(
    monkeypatch, mapping_surface_reference, run_mapping_contour
):
    import io
    import streamlit as st

    key = "isotope_hydrographic_map_filtered_reference"
    csv_requests, serialized = {}, []
    download, to_csv = st.download_button, pd.DataFrame.to_csv

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get("key") == f"{key}_csv":
            csv_requests["reference"] = data
        return download(label, data, *args, **kwargs)

    def capture_csv(frame, *args, **kwargs):
        if "Interpolation exclusion reason" in frame:
            serialized.append(len(frame))
        return to_csv(frame, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)
    monkeypatch.setattr(pd.DataFrame, "to_csv", capture_csv)
    app, _ = run_mapping_contour(mapping_surface_reference.iloc[:6])
    assert callable(csv_requests["reference"])
    assert not any("Interpolation exclusion reason" in item.value for item in app.dataframe)
    assert not serialized

    app.session_state[f"{key}_panel"] = True
    app.run(timeout=60)
    assert not app.exception
    table = next(item.value for item in app.dataframe if "Interpolation exclusion reason" in item.value)
    assert len(table) == 6
    assert not serialized

    exported = pd.read_csv(io.BytesIO(csv_requests["reference"]()))
    assert serialized == [6]
    assert exported["Used in interpolation"].astype(str).tolist() == table["Used in interpolation"].tolist()
    assert exported["Interpolation exclusion reason"].fillna("").tolist() == table["Interpolation exclusion reason"].tolist()


def test_mapping_observation_csv_rejects_a_previous_table_button(monkeypatch):
    """Exercise the real preparation gate / 実際のCSV準備ボタンで前回の操作を検証する。"""
    from io import BytesIO

    import streamlit as st

    downloads = []
    download = st.download_button

    def capture(label, data, *args, **kwargs):
        downloads.append(data)
        return download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app = _app_test().from_string("""
import pandas as pd
import streamlit as st
import envgeo_utils

source = st.session_state.source
rows = pd.DataFrame({"Dataset": [source]})
envgeo_utils.display_separate_filtered_tables(
    rows, pd.DataFrame(), [], "isotope_hydrographic_map",
    on_demand=True, revision_key="revision",
)
""")
    prefix = "isotope_hydrographic_map_filtered_reference"
    app.session_state["source"] = "Around Japan"
    app.session_state["revision"] = 1
    app.run()
    assert app.button(key=f"{prefix}_prepare_1").proto.disabled
    assert not app.dataframe and not downloads

    app.session_state[f"{prefix}_panel"] = True
    app.run()
    assert app.dataframe[0].value["Dataset"].tolist() == ["Around Japan"]
    stale_button = app.button(key=f"{prefix}_prepare_1")
    assert not stale_button.proto.disabled
    stale_button.click()
    app.session_state[f"{prefix}_panel"] = False
    app.run()
    assert not app.exception and not downloads

    app.session_state[f"{prefix}_panel"] = True
    app.run()
    app.button(key=f"{prefix}_prepare_1").click()
    app.session_state["source"] = "Global"
    app.session_state["revision"] = 2
    app.session_state[f"{prefix}_panel"] = True
    app.run()
    assert not app.exception
    assert not downloads
    assert app.dataframe[0].value["Dataset"].tolist() == ["Global"]

    app.session_state[f"{prefix}_panel"] = True
    app.button(key=f"{prefix}_prepare_2").click().run()
    assert not app.exception
    [csv_data] = downloads
    assert pd.read_csv(BytesIO(csv_data()))["Dataset"].tolist() == ["Global"]


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_contour_excludes_nonfinite_inputs_and_matches_csv(monkeypatch):
    import io
    import scipy.interpolate
    import streamlit as st

    pytest.importorskip("cartopy")
    exports, inputs = {}, []
    original_download, original_interpolator = st.download_button, scipy.interpolate.LinearNDInterpolator

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        if kwargs.get('key') == 'sidebar_filtered_data_download_filtered_summary_csv':
            exports['summary'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original_download(label, data, *args, **kwargs)

    def capture_interpolator(points, values):
        inputs.append((points.copy(), values.copy()))
        return original_interpolator(points, values)

    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(scipy.interpolate, 'LinearNDInterpolator', capture_interpolator)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [142., 143., 142., 143., 142.5, 142.5],
        'Latitude_degN': [31., 31., 32., 32., 31.5, 31.5],
        'Year': [2020] * 6, 'Month': [6] * 6, 'Depth_m': [10.] * 5 + [None],
        'Salinity': [34.] * 6, 'Temperature_degC': [10.] * 6,
        'd18O': [-0.2, -0.3, -0.4, float('inf'), float('-inf'), -0.3],
        'dD': [-2.] * 6,
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.radio if x.label == 'Map type').set_value('Contour Map')
    next(x for x in app.checkbox if x.label.startswith('Show uploaded points without')).set_value(False)
    app.run(timeout=120)
    assert not app.exception
    assert inputs and all(np.isfinite(points).all() and np.isfinite(values).all() for points, values in inputs)
    out = exports['uploaded']
    assert out['Plotted'].tolist() == [True, True, True, False, False, True]
    assert out['Used in interpolation'].tolist() == [True, True, True, False, False, False]
    assert out.loc[5, 'Interpolation exclusion reason'] == 'Missing or invalid water depth'
    assert out.loc[~out['Plotted'], 'Plot exclusion reason'].str.contains('d18O', regex=False).all()
    assert any('Uploaded overlay: 4 / 6 plotted' in text for text in _visible_text(app))
    assert out.loc[[3, 4], 'd18O'].isna().all()
    original_values = out.loc[[3, 4], envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN]
    assert original_values.str.extract(r'\(original=(-?inf)\)')[0].tolist() == ['inf', '-inf']
    app.session_state['mapping_filter_summary_panel'] = True
    app.run(timeout=120)
    assert not app.exception
    stats = exports['summary']
    row = stats.loc[(stats['Section'] == 'Statistics') & (stats['Item'] == 'd18O')].iloc[0]
    assert row['Count'] == 4 and row['Mean'] == pytest.approx(-0.3)
    assert row['Min'] == pytest.approx(-0.4) and row['Max'] == pytest.approx(-0.2)
    visible_stats = [element.value for element in app.dataframe
                     if isinstance(element.value, pd.DataFrame) and 'Parameter' in element.value.columns]
    assert any(((frame['Parameter'] == 'd18O') & (frame['Count'] == 4)
                & np.isclose(frame['Mean'], -0.3)).any() for frame in visible_stats)


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_invalid_coordinates_excluded_from_plots_retained_in_csv(monkeypatch):
    import io
    import scipy.interpolate
    import streamlit as st
    pytest.importorskip('cartopy')
    outputs, grids = {}, []
    download, interpolate = st.download_button, scipy.interpolate.LinearNDInterpolator
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            outputs['csv'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return download(label, data, *args, **kwargs)
    def capture_grid(points, values):
        grids.append((points.copy(), values.copy()))
        return interpolate(points, values)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(scipy.interpolate, 'LinearNDInterpolator', capture_grid)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [142., 143., 142., 143., 999., 142., float('inf')],
        'Latitude_degN': [31., 31., 32., 32., 31., 999., 31.],
        'Year': [2020]*7, 'Month': [6]*7, 'Depth_m': [10.]*7,
        'Salinity': [34.]*7, 'd18O': [-.1, -.2, -.3, -.4, -.5, -.6, -.7],
    }, open_sampling_map=True)
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=120)
    assert not app.exception
    def check():
        frame = outputs['csv']
        assert len(frame) == 7
        assert frame['Plotted'].tolist() == [True]*4 + [False]*3
        assert frame.loc[4:, 'Plot exclusion reason'].fillna('').str.contains('coordinate|Longitude', case=False).all()
        assert frame.loc[4:, 'Quality_Flags'].fillna('').str.contains('range or non-finite').all()
        figure = json.loads(app.get('plotly_chart')[-1].proto.spec)
        points = [t for t in figure['data'] if t.get('name') == 'Uploaded data']
        assert sum(len(t.get('lat', [])) for t in points) == 4
    check()
    next(x for x in app.radio if x.label == 'Map type').set_value('Contour Map')
    app.run(timeout=120)
    assert not app.exception
    check()
    assert grids and all(np.isfinite(p).all() and np.isfinite(v).all() for p, v in grids)
