"""Mapping display, contour and CSV checks for the public development version."""
from pathlib import Path
import sys
import json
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


def _run_page(page_name, data):
    app = _app_test().from_file(str(ROOT / "pages" / page_name))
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


def test_mapping_fit_region_and_uploaded_locations_csv(monkeypatch):
    import io
    import streamlit as st

    pytest.importorskip('cartopy')
    exports = {}
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get('file_name') == 'isotope_hydrographic_map_uploaded.csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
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
    toggle = next(item for item in app.checkbox if item.label == 'Show figure title')
    assert toggle.value is True
    toggle.set_value(False)
    app.run(timeout=60)
    assert not app.exception and titles[-1] == ''
    next(item for item in app.radio if item.label == 'Map type').set_value('Contour Map')
    app.run(timeout=90)
    assert not app.exception and titles[-1] == ''
    next(item for item in app.checkbox if item.label == 'Show figure title').set_value(True)
    app.run(timeout=90)
    assert not app.exception and '\nFilter: Lon:' in titles[-1]


def test_mapping_overlay_explains_excluded_coordinates_and_values(monkeypatch):
    """Match counts and CSV reasons / 表示件数とCSVの除外理由を照合する。"""
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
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


def test_mapping_all_missing_values_keeps_location_map_and_csv(monkeypatch):
    import io
    import streamlit as st
    pytest.importorskip('cartopy')
    exports = {}
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., None, 999.], 'Latitude_degN': [35., 36., 37.],
        'd18O': [-0.3, -0.2, -0.1], 'dD': [None, None, None],
    })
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
    })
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
            # Two locations intentionally exercise the nearest-neighbour
            # fallback: linear interpolation requires three non-collinear rows.
            "Longitude_degE": [135.0, 136.0],
            "Latitude_degN": [35.0, 36.0],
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
    assert any("Contour colors are interpolated" in str(item.value) for item in app.info)
    assert any("Nearest-neighbor interpolation is used" in str(item.value) for item in app.warning)
    assert not any(
        "could not be interpolated" in str(item.value).lower()
        for item in app.warning
    )


def test_mapping_contour_excludes_nonfinite_inputs_and_matches_csv(monkeypatch):
    import io
    import numpy as np
    import scipy.interpolate
    import streamlit as st

    pytest.importorskip("cartopy")
    exports, inputs = {}, []
    original_download, original_griddata = st.download_button, scipy.interpolate.griddata

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        if kwargs.get('key') == 'sidebar_filtered_data_download_filtered_summary_csv':
            exports['summary'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)

    def capture_griddata(points, values, *args, **kwargs):
        inputs.append((np.asarray(points, dtype=float), np.asarray(values, dtype=float)))
        return original_griddata(points, values, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(scipy.interpolate, 'griddata', capture_griddata)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136., 135., 136., 135.5],
        'Latitude_degN': [35., 35., 36., 36., 35.5],
        'Year': [2020] * 5, 'Month': [6] * 5, 'Depth_m': [10.] * 5,
        'Salinity': [34.] * 5, 'Temperature_degC': [10.] * 5,
        'd18O': [-0.2, -0.3, -0.4, float('inf'), float('-inf')],
        'dD': [-2.] * 5,
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.radio if x.label == 'Map type').set_value('Contour Map')
    next(x for x in app.checkbox if x.label.startswith('Show uploaded points without')).set_value(False)
    app.run(timeout=120)
    assert not app.exception
    assert inputs and all(np.isfinite(points).all() and np.isfinite(values).all() for points, values in inputs)
    out = exports['uploaded']
    assert out['Plotted'].tolist() == [True, True, True, False, False]
    assert out.loc[~out['Plotted'], 'Plot exclusion reason'].str.contains('d18O', regex=False).all()
    assert any('Uploaded overlay: 3 / 5 plotted' in text for text in _visible_text(app))
    assert np.isposinf(out.loc[3, 'd18O']) and np.isneginf(out.loc[4, 'd18O'])
    stats = exports['summary']
    row = stats.loc[(stats['Section'] == 'Statistics') & (stats['Item'] == 'd18O')].iloc[0]
    assert row['Count'] == 3 and row['Mean'] == pytest.approx(-0.3)
    assert row['Min'] == pytest.approx(-0.4) and row['Max'] == pytest.approx(-0.2)
    visible_stats = [element.value for element in app.dataframe
                     if isinstance(element.value, pd.DataFrame) and 'Parameter' in element.value.columns]
    assert any(((frame['Parameter'] == 'd18O') & (frame['Count'] == 3)
                & np.isclose(frame['Mean'], -0.3)).any() for frame in visible_stats)


def test_mapping_invalid_coordinates_excluded_from_plots_retained_in_csv(monkeypatch):
    import io
    import numpy as np
    import scipy.interpolate
    import streamlit as st
    pytest.importorskip('cartopy')
    outputs, grids = {}, []
    download, griddata = st.download_button, scipy.interpolate.griddata
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'isotope_hydrographic_map_filtered_uploaded_csv':
            outputs['csv'] = pd.read_csv(io.BytesIO(data))
        return download(label, data, *args, **kwargs)
    def capture_grid(points, values, *args, **kwargs):
        grids.append((np.asarray(points), np.asarray(values)))
        return griddata(points, values, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(scipy.interpolate, 'griddata', capture_grid)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136., 135., 136., 999., 135., float('inf')],
        'Latitude_degN': [35., 35., 36., 36., 35., 999., 35.],
        'Year': [2020]*7, 'Month': [6]*7, 'Depth_m': [10.]*7,
        'Salinity': [34.]*7, 'd18O': [-.1, -.2, -.3, -.4, -.5, -.6, -.7],
    })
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
