#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AppTests for shared uploaded-data filtering and foreground overlays.

Maintainer: Toyoho Ishimura, Kyoto University
Last updated: 2026-09-22
"""

from pathlib import Path
import sys
import importlib.util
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


def _vertical_section_module():
    page_path = ROOT / "pages" / "53_Vertical_Section_Visualizer.py"
    spec = importlib.util.spec_from_file_location(
        "test_vertical_section_visualizer",
        page_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize('page_name', [
    '31_Salinity-d18O_Relationship.py', '32_Isotope_Hydrographic_Mapping.py',
    '34_T-S_diagram.py', '35_Custom_Parameter_Plot.py', '37_Depth_Profile.py',
    '03_[Interactive]_2Dplus_Visualizer.py', '04_[Interactive]_3D_4D_Visualizer.py',
])
def test_uploaded_geographic_filter_switch_preserves_map(page_name):
    if page_name.startswith('32_'):
        pytest.importorskip('cartopy')
    data = {
        'Profile_ID':['A','A','B','B'], 'Station':['S1','S1','S2','S2'],
        'Longitude_degE':[135.,135.,-65.,-65.], 'Latitude_degN':[35.,35.,40.,40.],
        'Year':[2020]*4, 'Month':[6]*4, 'Day':[1]*4, 'Cruise':['TEST']*4,
        'Depth_m':[0.,100.,0.,100.], 'Salinity':[34.,34.2,34.4,34.6],
        'Temperature_degC':[10.,11.,12.,13.], 'd18O':[-.3,-.2,-.4,-.1],
        'dD':[-2.,-1.,-3.,0.],
    }
    app = _run_page(page_name, data, open_sampling_map=True)
    if page_name.startswith('31_'):
        assert any(item.label.startswith('Area map: EnvGeo Dataset') for item in app.sidebar.expander)
    select = next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset')
    select.set_value('Japan and surrounding area')
    next(x for x in app.button if x.label == 'Apply settings').click()
    app.run(timeout=120)
    toggle = next(x for x in app.checkbox if x.label == 'Apply geographic filters to uploaded data')
    assert toggle.value is True
    assert not app.exception
    def upload_lons():
        fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
        return [float(lon) for t in fig['data'] if t.get('name') == 'Uploaded data'
                for lon in t.get('lon', []) if lon is not None]
    assert upload_lons() and all(x == 135 for x in upload_lons())
    toggle.set_value(False)
    next(x for x in app.button if x.label == 'Apply settings').click()
    app.run(timeout=120)
    assert not app.exception
    assert set(upload_lons()) == {135., -65.}
    key = next(k for k in ('sal_d18o','isotope_mapping','ts_diagram','custom_plot','depth_profile','interactive_2d','interactive_3d')
               if app.session_state.filtered_state.get(f'uploaded_data_filter::{k}') is not None)
    assert app.session_state[f'uploaded_data_filter::{key}']['apply_upload_geography'] is False


def test_upload_geographic_switch_updates_custom_csv_and_regression(monkeypatch):
    import io
    import streamlit as st

    figures, exports = [], {}
    original_plot, original_download = st.pyplot, st.download_button

    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return original_plot(fig, *args, **kwargs)

    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key == 'custom_parameter_plot_filtered_uploaded_csv':
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 135., -65., -65.],
        'Latitude_degN': [35., 35., 40., 40.],
        'Year': [2020] * 4, 'Month': [6] * 4,
        'Depth_m': [0., 100., 0., 100.], 'Salinity': [34., 34.2, 34.4, 34.6],
        'd18O': [-.3, -.2, -.4, -.1], 'dD': [-2., -1., -3., 0.],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value('Japan and surrounding area')
    next(x for x in app.button if x.label == 'Apply settings').click()
    next(x for x in app.checkbox if x.label == 'Show regression equation and statistics').set_value(True)
    app.run(timeout=120)
    assert not app.exception
    assert exports['custom_parameter_plot_filtered_uploaded_csv']['Plotted'].sum() == 2
    assert any('N = 2' in text.get_text() for text in figures[-1].texts)

    next(x for x in app.checkbox if x.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(x for x in app.button if x.label == 'Apply settings').click()
    app.run(timeout=120)
    assert not app.exception
    assert exports['custom_parameter_plot_filtered_uploaded_csv']['Plotted'].sum() == 4
    assert any('N = 4' in text.get_text() for text in figures[-1].texts)




def _assert_reference_missing_legend(app):
    """Check each page actually uses the common missing-value legend rules."""
    figure = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = {trace.get('name'): trace for trace in figure['data']}
    normal = traces['Reference data']
    missing = traces['Reference data (no color value)']
    assert len(normal['lat']) > 0 and len(missing['lat']) > 0
    assert normal['showlegend'] and missing['showlegend']
    assert normal['legendgroup'] != missing['legendgroup']
    assert missing['marker']['color'] == '#888888'
    assert missing['marker']['opacity'] == 0.85


@pytest.mark.parametrize('page_name', [
    '34_T-S_diagram.py', '35_Custom_Parameter_Plot.py',
])
def test_bundled_nullable_color_missing_locations_have_separate_legend(page_name):
    """Nullable reference values must remain visible as missing-color locations."""
    app = _app_test().from_file(str(ROOT / 'pages' / page_name))
    app.run(timeout=120)
    next(item for item in app.radio if item.label.startswith('Data source')).set_value('EnvGeo + Global')
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('dD')
    app.run(timeout=120)
    assert not app.exception
    assert next(item for item in app.radio if item.label.startswith('Data source')).value == 'EnvGeo + Global'
    assert next(item for item in app.selectbox if item.label == 'Color parameter').value == 'dD'
    _assert_reference_missing_legend(app)


@pytest.mark.parametrize(('page_name', 'selector'), [
    ('31_Salinity-d18O_Relationship.py', 'Color parameter'),
    ('32_Isotope_Hydrographic_Mapping.py', 'Mapped parameter'),
])
def test_bundled_missing_color_locations_remain_on_map(page_name, selector):
    if page_name.startswith('32_'):
        pytest.importorskip('cartopy')
    app = _app_test().from_file(str(ROOT / 'pages' / page_name))
    if page_name.startswith("32_"):
        app.session_state["mapping_sampling_location_panel"] = True
    app.run(timeout=120)
    next(item for item in app.radio if item.label.startswith('Data source')).set_value('EnvGeo + Global')
    next(item for item in app.selectbox if item.label == selector).set_value('dD')
    app.run(timeout=120)
    assert not app.exception
    assert next(item for item in app.radio if item.label.startswith('Data source')).value == 'EnvGeo + Global'
    assert next(item for item in app.selectbox if item.label == selector).value == 'dD'
    _assert_reference_missing_legend(app)


@pytest.mark.parametrize('page_name', ['34_T-S_diagram.py', '35_Custom_Parameter_Plot.py'])
@pytest.mark.parametrize('longitudes', [[170., -170.], [135., -65.]])
def test_individual_map_fits_distant_uploaded_locations(page_name, longitudes):
    app = _run_page(page_name, {
        'Longitude_degE': longitudes, 'Latitude_degN': [35., 40.],
        'Salinity': [34., 34.5], 'Temperature_degC': [10., 12.],
        'd18O': [-0.3, -0.2], 'dD': [-2., -1.],
    })
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=90)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    coordinates = pd.DataFrame({'Longitude_degE': longitudes, 'Latitude_degN': [35., 40.]})
    lat, lon, zoom = envgeo_utils.sampling_map_view(coordinates)
    assert fig['layout']['mapbox']['center']['lon'] == pytest.approx(lon)
    assert fig['layout']['mapbox']['center']['lat'] == pytest.approx(lat)
    assert fig['layout']['mapbox']['zoom'] == pytest.approx(max(0., zoom - 1.))


@pytest.mark.parametrize('page_name', ['34_T-S_diagram.py', '35_Custom_Parameter_Plot.py'])
def test_individual_map_respects_dateline_region_preset(page_name):
    app = _run_page(page_name, {
        'Longitude_degE': [170., -170.], 'Latitude_degN': [55., 55.],
        'Salinity': [34., 34.5], 'Temperature_degC': [10., 12.],
        'd18O': [-0.3, -0.2], 'dD': [-2., -1.],
    })
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    next(item for item in app.sidebar.selectbox if item.label == 'Area filter preset').set_value('Bering Sea')
    app.run(timeout=90)
    assert not app.exception
    assert next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').value == ['Uploaded data']
    assert next(item for item in app.sidebar.selectbox if item.label == 'Area filter preset').value == 'Bering Sea'
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    center = fig['layout']['mapbox']['center']
    # The map fits the whole preset and plotted points in Mercator coordinates,
    # not the arithmetic latitude midpoint used by the older preset helper.
    import math
    mercator = lambda lat: math.degrees(math.asinh(math.tan(math.radians(lat))))
    expected_y = (mercator(51.) + mercator(66.)) / 2
    assert center['lon'] == pytest.approx(179.)
    assert mercator(center['lat']) == pytest.approx(expected_y)
    # At the configured 500 px fitting size, both the 38° longitude span and
    # the projected latitude span must fit; the page adds another zoom margin.
    zoom = fig['layout']['mapbox']['zoom']
    view_span = 500. * 360. / (256. * 2 ** zoom)
    assert view_span >= 38.
    assert view_span >= mercator(66.) - mercator(51.)
    upload = next(trace for trace in fig['data'] if trace.get('name') == 'Uploaded data')
    assert set(upload['lon']) == {170., -170.}
    assert list(upload['lat']) == [55., 55.]


@pytest.mark.parametrize(('page_name', 'selector', 'parameter'), [
    ('31_Salinity-d18O_Relationship.py', 'Color parameter', 'Depth_m'),
    ('32_Isotope_Hydrographic_Mapping.py', 'Mapped parameter', 'Temperature_degC'),
])
@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_location_map_upload_missing_independent_of_figure(page_name, selector, parameter, monkeypatch):
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') in ('sal_d18o_download_uploaded', 'isotope_hydrographic_map_filtered_uploaded_csv'):
            exports['uploaded'] = pd.read_csv(io.BytesIO(data() if callable(data) else data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    if page_name.startswith('32_'):
        pytest.importorskip('cartopy')
    app = _run_page(page_name, {
        'Longitude_degE': [135., 136., None], 'Latitude_degN': [35., 36., 37.],
        'Salinity': [34., 34.2, 34.4], 'd18O': [-0.3, -0.2, -0.1],
        'Depth_m': [10., None, 20.], 'Temperature_degC': [10., None, 12.],
    }, open_sampling_map=True)
    next(item for item in app.selectbox if item.label == selector).set_value(parameter)
    app.run(timeout=90)
    plotted_when_shown = int(exports['uploaded']['Plotted'].sum())
    toggle = next(item for item in app.checkbox if item.label.startswith('Show uploaded points without'))
    toggle.set_value(False)
    app.run(timeout=90)
    assert not app.exception
    assert int(exports['uploaded']['Plotted'].sum()) == plotted_when_shown - 1
    assert parameter in str(exports['uploaded'].loc[1, 'Plot exclusion reason'])
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = {t.get('name'): t for t in fig['data'] if t.get('showlegend')}
    assert len(traces['Uploaded data']['lat']) == 1
    assert len(traces['Uploaded data (no color value)']['lat']) == 1
    assert traces['Uploaded data']['legendgroup'] != traces['Uploaded data (no color value)']['legendgroup']
    outlines = [t for t in fig['data'] if t.get('name') == 'Uploaded data outline']
    assert {t['legendgroup'] for t in outlines} == {traces['Uploaded data']['legendgroup'], traces['Uploaded data (no color value)']['legendgroup']}
    next(item for item in app.checkbox if item.label == 'Match reference data appearance').set_value(True)
    app.run(timeout=90)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = {t.get('name'): t for t in fig['data'] if t.get('showlegend')}
    assert len(traces['Uploaded data']['lat']) == 1
    assert len(traces['Uploaded data (no color value)']['lat']) == 1
    next(item for item in app.checkbox if item.label == 'Match reference data appearance').set_value(False)
    app.run(timeout=90)
    next(item for item in app.selectbox if item.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=90)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = {t.get('name'): t for t in fig['data'] if t.get('showlegend')}
    assert len(traces['Uploaded data']['lat']) == 2
    assert 'Uploaded data (no color value)' not in traces
    assert int(exports['uploaded']['Plotted'].sum()) == plotted_when_shown


def test_interactive_3d_map_upload_color_and_legend():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    def map_figure():
        assert not app.exception
        return json.loads(app.get('plotly_chart')[-1].proto.spec)
    def upload_trace(fig):
        return next(t for t in fig['data'] if t.get('name') == 'Uploaded data')

    next(x for x in app.selectbox if x.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=60)
    mixed = map_figure()
    assert any(t.get('name') == 'Reference data' and t.get('showlegend') for t in mixed['data'])
    assert upload_trace(mixed)['marker']['color'] == '#D4D4D4'
    assert upload_trace(mixed)['showlegend'] is True
    assert mixed['layout']['showlegend'] is True
    assert mixed['layout']['legend']['x'] == 0.01
    assert mixed['layout']['legend']['y'] == 0.01
    assert mixed['layout']['legend']['groupclick'] == 'togglegroup'
    assert next(t for t in mixed['data'] if t.get('name') == 'Uploaded data outline')['legendgroup'] == upload_trace(mixed)['legendgroup']
    assert mixed['layout']['margin']['autoexpand'] is False
    assert mixed['layout']['mapbox']['domain']['x'] == [0.0, 1.0]
    assert mixed['layout']['coloraxis']['colorbar']['y'] == 0.5
    assert mixed['layout']['coloraxis']['colorbar']['x'] == 0.98
    assert mixed['layout']['coloraxis']['colorbar']['bgcolor'] == 'rgba(255,255,255,0.75)'
    assert mixed['layout']['margin']['b'] == 0
    assert mixed['layout']['coloraxis']['showscale'] is True

    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=60)
    fixed_only = map_figure()
    assert not any(t.get('name') == 'Reference data' for t in fixed_only['data'])
    assert upload_trace(fixed_only)['marker']['color'] == '#D4D4D4'
    assert fixed_only['layout']['showlegend'] is True
    assert fixed_only['layout']['coloraxis']['showscale'] is False
    assert any('Uploaded locations: 2 / 2' in t for t in _visible_text(app))

    next(x for x in app.selectbox if x.label == 'Marker color mode').set_value('Use current colorbar when possible')
    app.run(timeout=60)
    scaled_only = map_figure()
    assert upload_trace(scaled_only)['marker']['coloraxis'] == 'coloraxis'
    assert scaled_only['layout']['coloraxis']['showscale'] is True
    next(x for x in app.checkbox if x.label == 'Match reference data appearance').set_value(True)
    app.run(timeout=60)
    matched_only = map_figure()
    assert upload_trace(matched_only)['marker']['coloraxis'] == 'coloraxis'
    assert matched_only['layout']['coloraxis']['showscale'] is True




def test_interactive_3d_reverse_colormap_on_plot_and_map():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    reverse = next(item for item in app.checkbox if item.label == 'Reverse colormap')
    assert reverse.value is False
    next(item for item in app.selectbox if item.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=60)
    before = [json.loads(c.proto.spec) for c in app.get('plotly_chart')[:2]]
    next(item for item in app.checkbox if item.label == 'Reverse colormap').set_value(True)
    app.run(timeout=60)
    assert not app.exception
    after = [json.loads(c.proto.spec) for c in app.get('plotly_chart')[:2]]
    for original, changed in zip(before, after):
        old_scale = original['layout']['coloraxis']['colorscale']
        new_scale = changed['layout']['coloraxis']['colorscale']
        assert [item[1] for item in new_scale] == [item[1] for item in reversed(old_scale)]
        assert [item[0] for item in new_scale] == pytest.approx([1 - item[0] for item in reversed(old_scale)])
    fixed_before = [t['marker']['color'] for t in before[0]['data'] if t.get('name') == 'Uploaded data']
    fixed_after = [t['marker']['color'] for t in after[0]['data'] if t.get('name') == 'Uploaded data']
    assert fixed_before and fixed_before == fixed_after
    next(item for item in app.selectbox if item.label == 'Colormap').set_value('Viridis')
    app.run(timeout=60)
    assert not app.exception
    named = [json.loads(c.proto.spec)['layout']['coloraxis']['colorscale'] for c in app.get('plotly_chart')[:2]]
    assert named[0][0][1] == named[1][0][1]
    assert named[0][0][1] != named[0][-1][1]


def test_interactive_3d_figure_controls_follow_view_and_preserve_ranges():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    assert not app.exception
    assert any('Counts include points outside the 3D view' in t for t in _visible_text(app))
    assert any('Plotted can include points outside the 3D view' in t for t in _visible_text(app))
    assert {'Prepare 3D figure HTML', 'Prepare location map HTML'} <= {x.label for x in app.button}
    view = next(item for item in app.radio if item.label == 'Plot type')
    assert next(item.value for item in app.number_input if item.label == 'Marker size') == 3
    assert not any(item.label == 'Longitude minimum' for item in app.number_input)
    view.set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    assert not app.exception
    next(item for item in app.number_input if item.label == 'Longitude minimum').set_value(125)
    next(item for item in app.number_input if item.label == 'Longitude maximum').set_value(140)
    app.run(timeout=60)
    view = next(item for item in app.radio if item.label == 'Plot type')
    view.set_value('Salinity-δ18O-depth-temperature (Fig.1)')
    app.run(timeout=60)
    assert not any(item.label == 'Longitude minimum' for item in app.number_input)
    next(item for item in app.radio if item.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    assert not app.exception
    assert [next(item.value for item in app.number_input if item.label == label) for label in ('Longitude minimum', 'Longitude maximum')] == [125, 140]
    next(item for item in app.radio if item.label == 'Plot type').set_value('Custom 4D view beta')
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.radio if item.label == 'Custom view type') == 'Full custom X-Y-Z-color'
    assert {item.label: item.value for item in app.selectbox if item.label in ('X axis', 'Y axis', 'Z axis', 'Color parameter')} == {
        'X axis': 'd18O', 'Y axis': 'dD', 'Z axis': 'Depth_m', 'Color parameter': 'Temperature_degC',
    }
    assert any(item.label == 'Z axis' for item in app.selectbox)
    next(item for item in app.selectbox if item.label == 'Z axis').set_value('Salinity')
    app.run(timeout=60)
    assert not app.exception
    assert not any(item.label == 'Depth minimum (m)' for item in app.number_input)


def test_interactive_3d_map_settings_survive_custom_view_switches():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    def radio(label):
        return next(x for x in app.radio if x.label == label)
    def field(label):
        return next(x for x in app.number_input if x.label == label)
    def check_map_settings():
        assert next(x.value for x in app.selectbox if x.label == 'Map-depth region preset') == 'Bering Sea'
        assert radio('Map center for map-depth views').value == 'Pacific (180°)'
        assert [field(x).value for x in ('Longitude minimum', 'Longitude maximum', 'Latitude minimum', 'Latitude maximum', 'Depth maximum (m)')] == [165, 195, 51, 66, 500]
        assert next(x.value for x in app.checkbox if x.label == 'Reverse colormap') is True
    radio('Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    next(x for x in app.selectbox if x.label == 'Map-depth region preset').set_value('Bering Sea')
    app.run(timeout=60)
    field('Longitude minimum').set_value(165)
    field('Longitude maximum').set_value(195)
    field('Depth maximum (m)').set_value(500)
    next(x for x in app.checkbox if x.label == 'Reverse colormap').set_value(True)
    app.run(timeout=60)
    check_map_settings()
    radio('Plot type').set_value('Custom 4D view beta')
    app.run(timeout=60)
    radio('Custom view type').set_value('Map-depth with custom color')
    app.run(timeout=60)
    assert not app.exception
    check_map_settings()
    radio('Plot type').set_value('Salinity-δ18O-depth-temperature (Fig.1)')
    app.run(timeout=60)
    radio('Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    assert not app.exception
    check_map_settings()


def test_interactive_3d_fit_region_uploads_across_dateline():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 179., -179., None],
        'Latitude_degN': [35., 35., 36., 35.],
        'Year': [2020] * 4, 'Month': [6] * 4, 'Depth_m': [10.] * 4,
        'Salinity': [34.] * 4, 'Temperature_degC': [10.] * 4,
        'd18O': [-.3] * 4, 'dD': [-2.] * 4,
    })
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value('Japan and surrounding area')
    next(x for x in app.checkbox if x.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(x for x in app.button if x.label == 'Apply settings').click()
    next(x for x in app.radio if x.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.button if x.label == 'Fit region and uploaded locations').click()
    app.run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.radio if x.label == 'Map center for map-depth views') == 'Pacific (180°)'
    def value(label):
        return next(x.value for x in app.number_input if x.label == label)
    assert value('Longitude minimum') <= 120 and value('Longitude maximum') >= 181
    assert value('Latitude minimum') <= 20 and value('Latitude maximum') >= 45
    next(x for x in app.number_input if x.label == 'Longitude maximum').set_value(200)
    app.run(timeout=120)
    assert value('Longitude maximum') == 200
    next(x for x in app.radio if x.label == 'Plot type').set_value('Custom 4D view beta')
    app.run(timeout=120)
    next(x for x in app.radio if x.label == 'Custom view type').set_value('Map-depth with custom color')
    app.run(timeout=120)
    assert not app.exception
    assert value('Longitude maximum') == 200
    assert any(x.label == 'Fit region and uploaded locations' for x in app.button)


def test_interactive_3d_region_center_and_full_preset_bounds():
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    next(x for x in app.radio if x.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)

    def choose_region(region):
        next(x for x in app.selectbox if x.label == 'Map-depth region preset').set_value(region)
        app.run(timeout=60)
        assert not app.exception

    def bounds():
        return tuple(next(x.value for x in app.number_input if x.label == label) for label in
                     ('Longitude minimum', 'Longitude maximum', 'Latitude minimum', 'Latitude maximum'))

    def center():
        return next(x.value for x in app.radio if x.label == 'Map center for map-depth views')

    choose_region('Bering Sea')
    assert center() == 'Pacific (180°)'
    assert bounds() == (160, 198, 51, 66)
    next(x for x in app.radio if x.label == 'Map center for map-depth views').set_value('Atlantic (0°)')
    app.run(timeout=60)
    assert center() == 'Atlantic (0°)'
    assert any('crosses the edge' in t for t in _visible_text(app))
    choose_region('South Pacific')
    assert center() == 'Pacific (180°)'
    assert bounds() == (140, 290, -60, 0)
    choose_region('North Atlantic')
    assert center() == 'Atlantic (0°)'
    assert bounds() == (-85, 20, 0, 70)
    choose_region('Global')
    assert center() == 'Atlantic (0°)'
    assert bounds() == (-180, 180, -90, 90)


def test_interactive_3d_map_depth_counts_match_csv_and_map(monkeypatch):
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button

    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key == 'interactive_3d_filtered_uploaded_csv_prepared':
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Station': ['valid-a', 'missing-lon', 'missing-depth', 'valid-b'],
        'Longitude_degE': [134., None, 136., 137.],
        'Latitude_degN': [35., 36., 37., 38.],
        'Depth_m': [20., 30., None, 70.], 'Salinity': [33., 34., 35., 34.],
        'Temperature_degC': [10., 12., 14., 20.],
        'd18O': [-0.8, -0.6, -0.4, -0.2], 'dD': [-6., -5., -4., -3.],
        'Year': [2020] * 4, 'Month': [6] * 4,
    })
    assert not app.exception
    assert any('Uploaded data: 3 / 4 plotted in the 3D figure.' in t for t in _visible_text(app))
    assert any('Uploaded locations: 2 / 3' in t for t in _visible_text(app))
    next(x for x in app.radio if x.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    assert not app.exception
    exports.clear()
    app.button(key='interactive_3d_filtered_uploaded_csv').click().run(timeout=60)
    assert not app.exception
    table = exports['interactive_3d_filtered_uploaded_csv_prepared'].set_index('Station')
    assert table['Plotted'].to_dict() == {
        'valid-a': True, 'missing-lon': False, 'missing-depth': False, 'valid-b': True,
    }
    assert 'Longitude_degE' in table.loc['missing-lon', 'Plot exclusion reason']
    assert any('Uploaded data: 2 / 4 plotted in the 3D figure.' in t for t in _visible_text(app))
    assert any('Uploaded locations: 2 / 2' in t for t in _visible_text(app))
    next(x for x in app.radio if x.label == 'Plot type').set_value('Custom 4D view beta')
    app.run(timeout=60)
    next(x for x in app.radio if x.label == 'Custom view type').set_value('Map-depth with custom color')
    app.run(timeout=60)
    assert not app.exception
    exports.clear()
    app.button(key='interactive_3d_filtered_uploaded_csv').click().run(timeout=60)
    assert not app.exception
    table = exports['interactive_3d_filtered_uploaded_csv_prepared'].set_index('Station')
    assert table['Plotted'].to_dict() == {
        'valid-a': True, 'missing-lon': False, 'missing-depth': False, 'valid-b': True,
    }


def test_interactive_3d_no_valid_map_coordinates_keeps_csv_available():
    app = _run_page_uploaded_only('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [None, None], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [33., 34.],
        'Temperature_degC': [10., 15.], 'd18O': [-0.5, -0.3],
        'dD': [-4., -2.], 'Year': [2020, 2020], 'Month': [6, 6],
    })
    assert not app.exception
    assert any('Map locations: 0 / 2' in t for t in _visible_text(app))
    assert any('No 3D-plot rows have valid coordinates' in t for t in _visible_text(app))
    next(x for x in app.radio if x.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    app.run(timeout=60)
    assert not app.exception
    assert any('Filtered plot: 0 / 2' in t for t in _visible_text(app))
    app.button(key='interactive_3d_filtered_uploaded_csv').click().run(timeout=60)
    assert not app.exception
    assert any(x.label == 'Download filtered uploaded data (CSV)' for x in app.get('download_button'))




@pytest.mark.parametrize('temperatures, expected', [
    ([15.001, 15.003, None, float('inf')], (15.001, 15.003)),
    ([15., 15., None, float('inf')], (14.85, 15.15)),
])
def test_interactive_3d_standard_color_ranges_with_sparse_values(temperatures, expected, monkeypatch):
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button
    def capture_csv(label, data, *args, **kwargs):
        if kwargs.get('key') == 'interactive_3d_filtered_uploaded_csv_prepared':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_csv)
    app = _run_page_uploaded_only('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [134., 135., 136., 137.], 'Latitude_degN': [35., 36., 37., 38.],
        'Depth_m': [10., 20., 30., 40.], 'Salinity': [33., 34., 34., 35.],
        'Temperature_degC': temperatures, 'd18O': [-.8, -.6, -.4, -.2],
        'dD': [-6., -5., -4., -3.], 'Year': [2020]*4, 'Month': [6]*4,
    })
    assert not app.exception
    assert any('Filtered plot: 4 / 4' in t for t in _visible_text(app))
    assert any('Map locations: 4 / 4' in t for t in _visible_text(app))
    assert not any('colorbar range' in x.label.lower() for x in app.slider)
    inputs = [(x.label, x.value) for x in app.number_input if x.label in ('Minimum', 'Maximum')]
    assert [value for _, value in inputs] == pytest.approx([*expected, *expected])
    for chart in app.get('plotly_chart'):
        coloraxis = json.loads(chart.proto.spec)['layout']['coloraxis']
        assert (coloraxis['cmin'], coloraxis['cmax']) == pytest.approx(expected)
    table = next(d.value for d in app.dataframe if 'Plotted' in d.value and len(d.value) == 4)
    assert table['Plotted'].astype(str).tolist() == ['True', 'True', 'True', 'True']
    app.button(key='interactive_3d_filtered_uploaded_csv').click().run(timeout=60)
    assert not app.exception
    assert exports['uploaded']['Plotted'].tolist() == [True, True, True, True]
    assert exports['uploaded']['Plot exclusion reason'].isna().all()


@pytest.fixture(
    params=[
        ("03_[Interactive]_2Dplus_Visualizer.py", "interactive_2d_ts_filtered_reference_csv", True),
        ("34_T-S_diagram.py", "ts_diagram_filtered_reference_csv", False),
    ],
    ids=["interactive-2d", "static-ts"],
)
def ts_page(request):
    page_name, export_key, interactive = request.param
    app = _app_test().from_file(str(ROOT / "pages" / page_name))
    if interactive:
        app.session_state["interactive_2d_plot_type_selection"] = "Temperature–Salinity (T–S) diagram"
    return app, export_key, interactive


@pytest.fixture
def ts_plot_coordinates(monkeypatch):
    import streamlit as st
    from matplotlib.collections import PathCollection

    plotted = []
    original_plotly = st.plotly_chart
    original_pyplot = st.pyplot

    def capture_plotly(figure, *args, **kwargs):
        if kwargs.get("key") == "ts_native_selection":
            plotted[:] = [
                (float(x), float(y))
                for trace in figure.data
                if trace.type in ("scatter", "scattergl") and "markers" in (trace.mode or "")
                for x, y in zip(trace.x, trace.y, strict=True)
            ]
        return original_plotly(figure, *args, **kwargs)

    def capture_pyplot(figure, *args, **kwargs):
        plotted[:] = [
            (float(x), float(y))
            for collection in figure.axes[0].collections
            if isinstance(collection, PathCollection) and collection.get_label() == "filtered data"
            for x, y in collection.get_offsets()
        ]
        return original_pyplot(figure, *args, **kwargs)

    monkeypatch.setattr(st, "plotly_chart", capture_plotly)
    monkeypatch.setattr(st, "pyplot", capture_pyplot)
    return plotted


def test_ts_missing_temperature_matches_plot_and_reference_exports(
    monkeypatch, ts_page, ts_plot_coordinates,
):
    import io
    import streamlit as st

    app, export_key, interactive = ts_page

    reference = pd.DataFrame({
        "Dataset": ["EnvGeo Dataset"] * 4,
        "reference": ["Synthetic reference"] * 4,
        "Cruise": ["TEST"] * 4,
        "Station": ["sample-a", "missing-temperature", "sample-b", "sample-c"],
        "Transect": ["TEST"] * 4,
        "Year": [2020] * 4,
        "Month": [6] * 4,
        "Day": [1, 2, 3, 4],
        "Longitude_degE": [135.0, 136.0, 137.0, 138.0],
        "Latitude_degN": [35.0, 36.0, 37.0, 38.0],
        "Depth_m": [10.0, 20.0, 30.0, 40.0],
        "Salinity": [34.1, 34.2, 34.1, 34.8],
        "Temperature_degC": [12.5, None, 12.5, 8.0],
        "d18O": [-0.3, -0.4, -0.5, -0.6],
        "dD": [-2.0, -3.0, -4.0, -5.0],
        "d-excess": [0.4, 0.2, 0.0, -0.2],
    })
    monkeypatch.setattr(envgeo_utils, "load_isotope_data", lambda *args, **kwargs: reference.copy())

    exports = {}
    original_download = st.download_button
    download_key = f"{export_key}_prepared" if interactive else export_key

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get("key") == download_key:
            exports["reference"] = pd.read_csv(io.BytesIO(data), keep_default_na=False)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)

    app.run(timeout=60)
    assert not app.exception
    if interactive:
        app.button(key=export_key).click().run(timeout=60)
        assert not app.exception

    assert any("Filtered plot: 3 / 4 plotted (1 excluded" in text for text in _visible_text(app))
    # Count overlapping samples separately. / 座標が重なる試料も別々に数える。
    assert sorted(ts_plot_coordinates) == [(34.1, 12.5), (34.1, 12.5), (34.8, 8.0)]

    reference_expander = next(expander for expander in app.expander
                              if expander.label == "Filtered reference dataset (CSV)")
    display = reference_expander.dataframe[0].value
    expected = {
        "sample-a": ("True", ""),
        "missing-temperature": ("False", "Missing or invalid Temperature_degC"),
        "sample-b": ("True", ""),
        "sample-c": ("True", ""),
    }
    for table in (display, exports["reference"]):
        assert len(table) == len(expected)
        flags_and_reasons = table.set_index("Station")[["Plotted", "Plot exclusion reason"]]
        assert {station: (str(plotted_flag), reason)
                for station, plotted_flag, reason in flags_and_reasons.itertuples()} == expected


@pytest.fixture(scope="module")
def bundled_ts_coordinates():
    from openpyxl import load_workbook

    # Read the workbook directly. / アプリの読み込み処理を介さず原表を読む。
    path = ROOT / "dataset" / "01_ECS_JAPAN_SEA_Kodam_et_al_2024.xlsx"
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].values
        headers = next(rows)
        salinity_column = headers.index("Salinity")
        temperature_column = headers.index("Temperature_degC")
        samples = [(row[salinity_column], row[temperature_column]) for row in rows]
    finally:
        workbook.close()

    assert len(samples) == 2222
    assert sum(temperature in (None, "NA") for _, temperature in samples) == 1
    coordinates = [(float(salinity), float(temperature)) for salinity, temperature in samples
                   if temperature not in (None, "NA")]
    assert len(coordinates) == 2221
    return sorted(coordinates)


def test_bundled_ts_coordinates_match_workbook(monkeypatch, ts_page, ts_plot_coordinates,
                                               bundled_ts_coordinates):
    monkeypatch.setenv(envgeo_utils.LOCAL_USER_DATA_DISABLE_ENV, "1")
    app, _, _ = ts_page
    app.run(timeout=90)
    assert not app.exception
    assert any("Filtered plot: 2,221 / 2,222 plotted (1 excluded" in text
               for text in _visible_text(app))
    assert len(ts_plot_coordinates) == 2221
    assert sorted(ts_plot_coordinates) == bundled_ts_coordinates


def test_ts_figure_controls_keep_visibility_defaults_and_toggle(monkeypatch):
    """Keep figure options functional after moving them / 設定移動後の初期値と切替を確認。"""
    app = _run_page("34_T-S_diagram.py", {
        "Longitude_degE": [135.0, 136.0], "Latitude_degN": [35.0, 36.0],
        "Salinity": [34.0, 34.5], "Temperature_degC": [10.0, 12.0],
    })
    assert not app.exception
    background = next(item for item in app.checkbox if item.label == "Show background data")
    legend = next(item for item in app.checkbox if item.label == "Show legend")
    title = next(item for item in app.checkbox if item.label == "Show figure title")
    assert background.value is False
    assert legend.value is True
    assert title.value is True
    axis_inputs = {item.label: item.value for item in app.number_input}
    assert [axis_inputs[name] for name in ("Salinity minimum", "Salinity maximum", "Temperature minimum", "Temperature maximum")] == [20.0, 36.0, -1.0, 30.0]
    next(item for item in app.number_input if item.label == "Salinity minimum").set_value(25.5)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == "Salinity minimum") == 25.5
    assert not any("Background plot:" in text for text in _visible_text(app))
    next(item for item in app.checkbox if item.label == "Show background data").set_value(True)
    next(item for item in app.checkbox if item.label == "Show legend").set_value(False)
    next(item for item in app.checkbox if item.label == "Show figure title").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.checkbox if item.label == "Show background data") is True
    assert next(item.value for item in app.checkbox if item.label == "Show legend") is False
    assert next(item.value for item in app.checkbox if item.label == "Show figure title") is False
    assert any("Background plot:" in text for text in _visible_text(app))
    interval = next(item for item in app.selectbox if item.label == "Density contour interval (approx. σ0)")
    assert interval.value == 1.0
    interval.set_value(2.0)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.selectbox if item.label == "Density contour interval (approx. σ0)") == 2.0
    # No density calculation should be needed when disabled.
    # 非表示では密度計算も実行しないことを確認する。
    import gsw
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Density calculation ran while contours were disabled")
    monkeypatch.setattr(gsw, "sigma0", fail_if_called)
    next(item for item in app.selectbox if item.label == "Density contour interval (approx. σ0)").set_value(0.0)
    app.run(timeout=60)
    assert not app.exception
    assert not any("Density contours: approximate" in text for text in _visible_text(app))


def test_ts_upload_only_color_counts_missing_values(monkeypatch):
    """An original numeric upload column colors uploads only / 独自列と欠損点を確認。"""
    import streamlit as st
    import io
    import re
    captured = {}
    original_plotly = st.plotly_chart
    original_download = st.download_button
    def capture_map(fig, *args, **kwargs):
        if kwargs.get('key') == 'TS_plot':
            captured['map'] = fig
        return original_plotly(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture_map)
    def capture_csv(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key in ('ts_diagram_filtered_reference_csv', 'ts_diagram_filtered_uploaded_csv'):
            captured[key] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_csv)
    def check_counts(app):
        captions = [x.value for x in app.markdown]
        counts = [x for x in captions if 'Filtered plot:' in str(x) or 'Uploaded overlay:' in str(x)]
        assert 'Filtered plot:' in counts[0] and 'Uploaded overlay:' in counts[1]
        reference = captured['ts_diagram_filtered_reference_csv']
        upload = captured['ts_diagram_filtered_uploaded_csv']
        match = re.search(r'Filtered plot: ([\d,]+) / ([\d,]+)', counts[0])
        assert int(match[1].replace(',', '')) == int(reference['Plotted'].sum() + upload['Plotted'].sum())
        assert int(match[2].replace(',', '')) == len(reference) + len(upload)
        assert f"Uploaded overlay: {int(upload['Plotted'].sum()):,} / {len(upload):,}" in counts[1]
    app = _app_test().from_file(str(ROOT / "pages" / "34_T-S_diagram.py"))
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(
        pd.DataFrame({
            "Longitude_degE": [135.0, 136.0, 137.0],
            "Latitude_degN": [35.0, 36.0, 37.0],
            "Salinity": [34.0, 34.2, 34.4],
            "Temperature_degC": [10.0, 11.0, 12.0],
            "d18O": [0.1, None, 0.3],
            "独自測定": [0.0012, None, 0.0047],
        })
    )
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = "synthetic.csv"
    app.session_state["ts_upload_color_source"] = "独自測定"
    app.run(timeout=60)
    assert not app.exception
    select = next(item for item in app.selectbox if item.label == "Color parameter")
    select.set_value("Uploaded: 独自測定")
    app.run(timeout=60)
    assert not app.exception
    check_counts(app)
    assert any("Only uploaded data are color-coded" in text for text in _visible_text(app))
    assert any("Uploaded overlay: 3 / 3 plotted" in text for text in _visible_text(app))
    assert any("Uploaded locations: 3 / 3" in text for text in _visible_text(app))
    assert any("Map locations use valid coordinates" in text for text in _visible_text(app))
    upload_traces = [trace for trace in captured['map'].data if trace.name == 'Uploaded data']
    assert any(trace.marker.cmin == 0.0012 and trace.marker.cmax == 0.0047 for trace in upload_traces)
    assert captured['map'].layout.showlegend is True
    assert any(trace.marker.showscale and trace.marker.colorbar.x == 0.98 for trace in upload_traces)
    assert any(trace.name == 'Reference data' for trace in captured['map'].data)
    assert next(item.value for item in app.number_input if item.label == "Color minimum") == 0.0012
    assert next(item.value for item in app.number_input if item.label == "Color maximum") == 0.0047
    assert envgeo_utils.upload_color_input_format((0.0012, 0.0047)) == (0.0001, "%.4f")
    palette = next(item for item in app.selectbox if item.label == "Colormap")
    assert palette.value == "EnvGeo variable default"
    palette.set_value("EnvGeo shallow depth")
    next(item for item in app.checkbox if item.label == "Show uploaded points without 独自測定 values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    check_counts(app)
    assert any("Uploaded overlay: 2 / 3 plotted" in text for text in _visible_text(app))
    assert any("Uploaded locations: 3 / 3" in text for text in _visible_text(app))
    assert sum(len(trace.lon) for trace in captured['map'].data if trace.name in ('Uploaded data', 'Uploaded data (no color value)')) == 3
    assert next(item.value for item in app.selectbox if item.label == "Colormap") == "EnvGeo shallow depth"
    next(item for item in app.number_input if item.label == "Color minimum").set_value(0.002)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == "Color minimum") == 0.002


def test_ts_scatter_marker_controls_apply_to_reference_and_matched_upload(monkeypatch):
    """Check defaults and matched markers / 初期値と同梱点への一致表示を確認。"""
    from matplotlib.axes import Axes
    calls = []
    original = Axes.scatter
    def capture(self, *args, **kwargs):
        calls.append(kwargs.copy())
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Axes, 'scatter', capture)
    app = _run_page('34_T-S_diagram.py', {
        'Longitude_degE': [135.], 'Latitude_degN': [35.], 'Salinity': [34.],
        'Temperature_degC': [12.], 'd18O': [-0.3],
    })
    assert not app.exception
    assert next(x.value for x in app.number_input if x.label == 'Scatter marker size') == 100
    assert next(x.value for x in app.number_input if x.label == 'Scatter outline width') == 0.5
    next(x for x in app.number_input if x.label == 'Scatter marker size').set_value(150)
    next(x for x in app.number_input if x.label == 'Scatter outline width').set_value(1.2)
    next(x for x in app.checkbox if x.label == 'Match reference data appearance').set_value(True)
    calls.clear()
    app.run(timeout=60)
    assert not app.exception
    reference = next(k for k in calls if k.get('label') == 'filtered data')
    uploaded = next(k for k in calls if k.get('label') == 'Uploaded data')
    assert reference['s'] == 150 and reference['lw'] == 1.2
    assert uploaded['s'] == 150 and uploaded['linewidths'] == 1.2


@pytest.mark.parametrize('is_3d', [False, True])
@pytest.mark.parametrize('fixed_color', [False, True])
def test_interactive_uploaded_overlay_preserves_row_positions_and_style(is_3d, fixed_color):
    import plotly.express as px
    frame = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 3, 4], 'z': [4, 5, 6],
                          'Dataset': ['reference', envgeo_utils.UPLOADED_DATA_LABEL, 'reference']})
    fig = (px.scatter_3d(frame, x='x', y='y', z='z', color='z') if is_3d
           else px.scatter(frame, x='x', y='y', color='z'))
    style = {'color_mode': 'Fixed marker color' if fixed_color else 'Use current colorbar when possible',
             'color': '#ff0000', 'marker': 'D', 'size': 100, 'alpha': .7,
             'outline_width': 2, 'outline_color': '#111111'}
    curve, positions = envgeo_user_data.add_interactive_uploaded_overlay(fig, frame, style)
    assert curve == 1 and positions == [1]
    assert fig.data[0].marker.size is None
    assert list(fig.data[0].x) == [1, 3]
    assert list(fig.data[1].x) == [2]
    assert fig.data[1].marker.symbol == 'diamond'
    assert fig.data[1].marker.line.width == 2
    assert fig.data[1].marker.color == '#ff0000' if fixed_color else fig.data[1].marker.coloraxis == 'coloraxis'


@pytest.mark.parametrize('is_3d', [False, True])
def test_interactive_uploaded_overlay_with_missing_customdata(is_3d):
    """Preserve row mapping with missing hover data / 欠損値を含む行の対応を保つ。"""
    import plotly.graph_objects as go
    frame = pd.DataFrame({'Dataset': ['reference', envgeo_utils.UPLOADED_DATA_LABEL, 'reference']})
    trace_type = go.Scatter3d if is_3d else go.Scattergl
    kwargs = {'x': [1, 2, 3], 'y': [2, 3, 4],
              'customdata': [[pd.NA, 'a'], [2, pd.NA], [3, 'c']]}
    if is_3d:
        kwargs['z'] = [4, 5, 6]
    fig = go.Figure(trace_type(**kwargs))
    style = {'color_mode': 'Fixed marker color', 'color': '#ff0000', 'marker': 'D',
             'size': 100, 'alpha': .7, 'outline_width': 2, 'outline_color': '#111111'}
    curve, positions = envgeo_user_data.add_interactive_uploaded_overlay(fig, frame, style)
    assert (curve, positions) == (1, [1])
    assert list(fig.data[0].x) == [1, 3]
    assert list(fig.data[1].x) == [2]
    assert list(fig.data[0].customdata[0]) == [None, 'a']
    assert list(fig.data[1].customdata[0]) == [2, None]


@pytest.mark.parametrize('is_3d', [False, True])
def test_uploaded_overlay_preserves_reference_marker(is_3d):
    """Keep reference marker style / 同梱点のサイズと枠線を維持する。"""
    import plotly.express as px
    frame = pd.DataFrame({'x': [1, 2, 3], 'y': [2, 3, 4], 'z': [4, 5, 6],
                          'Dataset': ['reference', envgeo_utils.UPLOADED_DATA_LABEL, 'reference']})
    fig = (px.scatter_3d(frame, x='x', y='y', z='z', color='z') if is_3d
           else px.scatter(frame, x='x', y='y', color='z'))
    fig.data[0].marker.update(size=3, opacity=0.8, line={'width': 0})
    before = fig.data[0].marker.to_plotly_json()
    style = {'color_mode': 'Use current colorbar when possible', 'color': '#dddddd',
             'marker': 'D', 'size': 10, 'alpha': 0.95, 'outline_width': 0.01,
             'outline_color': '#111111'}
    envgeo_user_data.add_interactive_uploaded_overlay(fig, frame, style)
    after = fig.data[0].marker.to_plotly_json()
    for key in ('size', 'opacity', 'line'):
        assert after[key] == before[key]
    assert list(fig.data[0].x) == [1, 3]


def test_2d_upload_overlay_selection_maps_back_to_original_rows():
    path = ROOT / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('interactive_2d_selection_test', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    points = [{'curveNumber': 1, 'pointIndex': 4}, {'curveNumber': 3, 'pointIndex': 1},
              {'curveNumber': 0, 'pointIndex': 0}]
    assert page.selected_point_indices(points, 10, scatter_curve_number=1,
                                       uploaded_curve_number=3, uploaded_positions=[4, 7]) == [5, 7]


@pytest.mark.parametrize('is_3d', [False, True])
def test_matching_reference_style_keeps_original_scatter(is_3d):
    """Reference mode keeps all rows in the original trace / 同梱点と同じ描画を維持。"""
    import plotly.express as px
    frame = pd.DataFrame({'x': [1, 2], 'y': [2, 3], 'z': [4, 5],
                          'Dataset': ['reference', envgeo_utils.UPLOADED_DATA_LABEL]})
    fig = (px.scatter_3d(frame, x='x', y='y', z='z', color='z') if is_3d
           else px.scatter(frame, x='x', y='y', color='z'))
    before = fig.to_json()
    assert envgeo_user_data.add_interactive_uploaded_overlay(
        fig, frame, {'match_reference': True}) == (None, [])
    assert fig.to_json() == before


@pytest.mark.parametrize('page_name', [
    '31_Salinity-d18O_Relationship.py', '32_Isotope_Hydrographic_Mapping.py',
    '34_T-S_diagram.py', '35_Custom_Parameter_Plot.py',
    '37_Depth_Profile.py', '53_Vertical_Section_Visualizer.py',
])
def test_reference_marker_switch_runs_with_uploaded_data(page_name):
    """Switch with uploaded rows / アップロード行を含め一致表示を検証する。"""
    app = _run_page(page_name, {
        'Longitude_degE': [135.0, 136.0], 'Latitude_degN': [35.0, 36.0],
        'Depth_m': [10.0, 20.0], 'Salinity': [34.0, 33.0],
        'Temperature_degC': [15.0, 12.0], 'd18O': [-0.3, -0.4],
        'Year': [2020, 2020], 'Month': [6, 6],
    })
    assert not app.exception
    switch = next(item for item in app.checkbox if item.label == 'Match reference data appearance')
    switch.check().run(timeout=60)
    assert not app.exception


def test_reference_marker_switch_copies_map_appearance():
    """Map points match their reference trace / 地図上でも同梱地点と同じ表示にする。"""
    import plotly.graph_objects as go
    fig = go.Figure(go.Scattermapbox(lon=[130], lat=[35], mode='markers',
                                    marker={'size': 9, 'color': 'blue', 'opacity': 0.8}))
    frame = pd.DataFrame({'Longitude_degE': [135], 'Latitude_degN': [36]})
    result, count = envgeo_user_data.add_uploaded_map_overlay(
        fig, frame, {'match_reference': True})
    assert count == 1
    assert result.data[-1].marker.size == 9
    assert result.data[-1].marker.color == 'blue'
    assert result.data[-1].marker.opacity == 0.8


def test_map_reference_match_can_show_missing_values_in_fixed_color():
    """Keep missing-value locations visible / 欠損地点を固定色で残す。"""
    import plotly.graph_objects as go
    fig = go.Figure(go.Scattermapbox(lon=[130, 131], lat=[35, 36], mode='markers',
                                    marker={'size': 9, 'color': [0.1, 0.2], 'coloraxis': 'coloraxis'}))
    fig.add_trace(go.Scattermapbox(lon=[132], lat=[34], mode='markers',
                                  name='Reference data (no color value)',
                                  marker={'color': 'lightgray'}))
    frame = pd.DataFrame({'Longitude_degE': [135, 136], 'Latitude_degN': [36, 37], 'd18O': [0.3, None]})
    result, count = envgeo_user_data.add_uploaded_map_overlay(
        fig, frame, {'match_reference': True, 'color': '#dddddd'},
        color_column='d18O', match_missing_fixed=True)
    assert count == 2
    assert list(result.data[-2].lon) == [135]
    assert list(result.data[-1].lon) == [136]
    assert result.data[-1].marker.color == '#dddddd'










def test_isotope_axis_dense_ticks_have_distinct_signed_labels(monkeypatch):
    """Dense isotope ticks stay distinct / 同位体軸の密な目盛りを区別する。"""
    import io
    from matplotlib.figure import Figure

    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0], 'Latitude_degN': [35.0], 'Depth_m': [10.0],
        'Salinity': [34.5], 'Temperature_degC': [15.0], 'd18O': [0.3],
        'Year': [2020], 'Month': [6],
    })
    next(item for item in app.number_input if item.label == 'δ¹⁸O minimum (‰)').set_value(0.0)
    next(item for item in app.number_input if item.label == 'δ¹⁸O maximum (‰)').set_value(1.0)
    next(item for item in app.number_input if item.label == 'Y tick count').set_value(16)
    captured = []
    original_savefig = Figure.savefig

    def capture_labels(fig, destination, *args, **kwargs):
        result = original_savefig(fig, destination, *args, **kwargs)
        if isinstance(destination, io.BytesIO) and fig.axes and fig.axes[0].get_xlabel() == 'Salinity':
            captured.append([label.get_text() for label in fig.axes[0].get_yticklabels()])
        return result

    monkeypatch.setattr(Figure, 'savefig', capture_labels)
    app.run(timeout=60)
    assert not app.exception
    assert captured
    labels = captured[0]
    assert len(labels) == 16 and len(set(labels)) == 16
    assert all(label.startswith('+') for label in labels)
    assert float(labels[0]) == pytest.approx(0.0)
    assert float(labels[-1]) == pytest.approx(1.0)




















def test_2d_upload_column_mapping_preserves_original_values():
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135.0, 136.0], 'Latitude_degN': [35.0, 36.0],
        'custom_depth': [10.0, 20.0], 'custom_salt': [34.0, 33.0],
        'custom_temp': [15.0, 12.0], 'custom_o': [-0.3, -0.5],
        'custom_h': [-2.0, -4.0],
    })
    for label, source in {
        'Depth column (optional)': 'custom_depth',
        'Salinity column (optional)': 'custom_salt',
        'Temperature column (optional)': 'custom_temp',
        'δ¹⁸O column (optional)': 'custom_o',
        'δD column (optional)': 'custom_h',
    }.items():
        next(item for item in app.selectbox if item.label == label).set_value(source)
    app.run(timeout=60)
    assert not app.exception
    table = next(item.value for item in app.dataframe
                 if 'Plotted' in item.value.columns and 'custom_depth' in item.value.columns
                 and len(item.value) == 2)
    for target, source in [('Depth_m', 'custom_depth'), ('Salinity', 'custom_salt'),
                           ('Temperature_degC', 'custom_temp'), ('d18O', 'custom_o'),
                           ('dD', 'custom_h')]:
        assert pd.to_numeric(table[target]).tolist() == pd.to_numeric(table[source]).tolist()
    assert table['Plotted'].astype(str).tolist() == ['True', 'True']


@pytest.mark.parametrize('plot_type', [
    'd18O-Salinity relationship', 'dD-δ18O relationship',
    'Temperature–Salinity (T–S) diagram', 'Custom 2D/2.5D plot',
])
def test_2d_linked_map_matches_uploaded_fixed_color(plot_type):
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value(plot_type)
    next(item for item in app.selectbox if item.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=60)
    assert not app.exception
    plot, location_map = [json.loads(item.proto.spec) for item in app.get('plotly_chart')[:2]]
    point = next(trace for trace in plot['data'] if trace.get('name') == 'Uploaded data')
    marker = next(trace for trace in location_map['data'] if trace.get('name') == 'Uploaded data')
    outline = next(trace for trace in location_map['data'] if trace.get('name') == 'Uploaded data outline')
    assert point['marker']['color'] == marker['marker']['color'] == '#D4D4D4'
    assert marker['legendgroup'] == outline['legendgroup']
    assert location_map['layout']['legend']['groupclick'] == 'togglegroup'
    next(item for item in app.selectbox if item.label == 'Marker color mode').set_value('Use current colorbar when possible')
    app.run(timeout=60)
    assert not app.exception
    plot, location_map = [json.loads(item.proto.spec) for item in app.get('plotly_chart')[:2]]
    point = next(trace for trace in plot['data'] if trace.get('name') == 'Uploaded data')
    assert point['marker']['coloraxis'] == 'coloraxis'
    assert len(location_map['data'][0]['marker']['color']) > 2


def test_2d_custom_selection_csv_retains_uploaded_columns(monkeypatch):
    import io
    import streamlit as st
    from types import SimpleNamespace

    exports = {}
    original_download = st.download_button
    original_plot = st.plotly_chart

    def select_uploaded_point(fig, **kwargs):
        result = original_plot(fig, **kwargs)
        if kwargs.get('key', '').startswith('fig_custom_xy_') and kwargs.get('on_select') == 'rerun':
            return SimpleNamespace(selection=SimpleNamespace(points=[
                {'curve_number': 1, 'point_index': 1},
            ]))
        return result

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key', '').endswith('_selected_csv_prepared'):
            exports['selected'] = pd.read_csv(io.BytesIO(data))
            exports['filename'] = args[0]
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(st, 'plotly_chart', select_uploaded_point)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135.0, 136.0], 'Latitude_degN': [35.0, 36.0],
        'Depth_m': [10.0, 20.0], 'Salinity': [34.0, 33.0],
        'Temperature_degC': [15.0, 12.0], 'd18O': [-0.3, -0.5],
        'dD': [-2.0, -4.0], 'original_note': ['first', 'second'],
        '_original_value': [42, 99],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value('Custom 2D/2.5D plot')
    app.run(timeout=60)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'X axis').set_value('Salinity')
    app.run(timeout=60)
    assert not app.exception
    assert not exports
    next(b for b in app.button if (b.key or '').endswith('_selected_csv')).click().run(timeout=60)
    assert not app.exception
    assert exports['filename'] == 'p03_fig_custom_xy_Salinity_dD_selected.csv'
    selected = exports['selected']
    assert len(selected) == 1
    assert selected['original_note'].tolist() == ['second']
    assert selected['_original_value'].tolist() == [99]
    assert selected['Longitude_degE'].tolist() == [136.0]








@pytest.mark.parametrize('page_name', [
    '03_[Interactive]_2Dplus_Visualizer.py', '04_[Interactive]_3D_4D_Visualizer.py',
    '32_Isotope_Hydrographic_Mapping.py', '34_T-S_diagram.py',
    '35_Custom_Parameter_Plot.py', '37_Depth_Profile.py',
])
def test_isotope_style_can_be_changed_on_other_pages(page_name):
    """Switch notation on each page / 各ページで表記を切り替える。"""
    app = _run_page(page_name, {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.2],
        'dD': [-2.0, -1.0],
    })
    assert not app.exception
    selectors = app.selectbox
    selector = next(item for item in selectors if item.label == 'Isotope label style')
    assert selector.value == '(‰)'
    selector.set_value('×1000')
    app.run(timeout=60)
    assert not app.exception
    selectors = app.selectbox
    assert next(item for item in selectors if item.label == 'Isotope label style').value == '×1000'


@pytest.mark.parametrize(
    "page_name",
    [
        "31_Salinity-d18O_Relationship.py",
        "32_Isotope_Hydrographic_Mapping.py",
        "34_T-S_diagram.py",
        "35_Custom_Parameter_Plot.py",
        "37_Depth_Profile.py",
        "53_Vertical_Section_Visualizer.py",
    ],
)
def test_uploaded_dataset_option_is_visible_in_common_filter(page_name):
    if page_name == "32_Isotope_Hydrographic_Mapping.py":
        pytest.importorskip("cartopy")
    app = _app_test().from_file(str(ROOT / "pages" / page_name))
    app.run(timeout=60)

    assert not app.exception
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.options


@pytest.mark.parametrize(
    ("page_name", "data"),
    [
        (
            "31_Salinity-d18O_Relationship.py",
            {"Salinity": [34.5, 35.0], "d18O": [0.1, 0.2]},
        ),
        (
            "34_T-S_diagram.py",
            {"Salinity": [34.5, 35.0], "Temperature_degC": [20.0, 22.0]},
        ),
        (
            "37_Depth_Profile.py",
            {"d18O": [0.1, 0.2], "Depth_m": [10.0, 20.0], "Month": [1, 2]},
        ),
        (
            "35_Custom_Parameter_Plot.py",
            {"d18O": [0.1, 0.2], "dD": [1.0, 2.0], "NovelElement": [3.0, 4.0]},
        ),
    ],
)
def test_uploaded_overlay_pages_render_shared_controls_and_points(page_name, data):
    app = _run_page(page_name, data)

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data columns" in expander_labels
    assert "Uploaded marker style" in expander_labels
    assert "Uploaded data quality check" in expander_labels
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.value
    assert any("(Uploaded data: 2)" in value for value in _visible_text(app))
    assert any("Uploaded overlay:" in value for value in _visible_text(app))


@pytest.mark.parametrize('page_name', [
    '32_Isotope_Hydrographic_Mapping.py', '34_T-S_diagram.py', '37_Depth_Profile.py',
])
def test_uploaded_only_map_has_no_duplicate_reference_points(page_name, monkeypatch):
    """Draw upload points once / アップロード地点を重複描画しない。"""
    import streamlit as st
    figures = []
    original = st.plotly_chart
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture)
    app = _run_page(page_name, {
        'Longitude_degE': [134.123456, 135.234567], 'Latitude_degN': [34.123456, 35.234567],
        # Both points pass the default Mapping depth filter. / 両地点をMappingの既定水深範囲に収める。
        'Depth_m': [5., 10.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.2],
    }, open_sampling_map=True)
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    if page_name == '37_Depth_Profile.py':
        next(item for item in app.checkbox if item.label == 'Show points without connecting lines').set_value(True)
    app.run(timeout=60)
    assert not app.exception
    map_fig = figures[-1]
    uploads = [t for t in map_fig.data if t.type == 'scattermapbox' and t.name in ('Uploaded data', 'Uploaded data (no color value)')]
    assert sum(len(t.lat) for t in uploads) == 2
    reference = [t for t in map_fig.data if t.type == 'scattermapbox' and t.name in ('', 'Reference data')]
    assert sum(len(t.lat) for t in reference) == 0
    assert map_fig.layout.showlegend is True




def test_mapping_colorbar_numeric_defaults_by_data_source():
    """Japan-region length defaults to 50 / 日本周辺ではカラーバー長さを50にする。"""
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.], 'd18O': [-0.3, -0.2],
    })
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Colorbar thickness') == 4
    assert next(item.value for item in app.number_input if item.label == 'Colorbar length') == 50
    next(item for item in app.radio if item.label.startswith('Data source')).set_value('EnvGeo + Around Japan')
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Colorbar length') == 50
    next(item for item in app.number_input if item.label == 'Colorbar length').set_value(55)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Colorbar length') == 55
    next(item for item in app.radio if item.label.startswith('Data source')).set_value(envgeo_utils.data_source_GLOBAL)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Colorbar length') == 90


def test_mapping_color_range_numeric_inputs():
    """Color bounds allow exact entry and reject reversed limits / 色範囲の数値入力と逆転を検証。"""
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.], 'd18O': [-0.3, -0.2],
    })
    assert not app.exception
    minimum = next(item for item in app.number_input if item.label == 'Color minimum')
    maximum = next(item for item in app.number_input if item.label == 'Color maximum')
    assert minimum.value == pytest.approx(-1.5)
    assert maximum.value == pytest.approx(1.0)
    minimum.set_value(-0.47)
    maximum.set_value(0.83)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Color minimum') == pytest.approx(-0.47)
    next(item for item in app.number_input if item.label == 'Color minimum').set_value(0.9)
    app.run(timeout=60)
    assert any('Color minimum must be less' in item.value for item in app.warning)


def test_mapping_page_uploaded_overlay_with_cartopy():
    pytest.importorskip("cartopy")
    app = _run_page(
        "32_Isotope_Hydrographic_Mapping.py",
        {
            "Longitude_degE": [135.0, 136.0],
            "Latitude_degN": [35.0, 36.0],
            "d18O": [0.1, 0.2],
        },
    )

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data columns" in expander_labels
    assert "Uploaded marker style" in expander_labels
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.value
    assert any("Uploaded overlay:" in value for value in _visible_text(app))












def test_mapping_warns_when_linear_contour_has_no_drawable_cells():
    pytest.importorskip("cartopy")
    app = _run_page(
        "32_Isotope_Hydrographic_Mapping.py",
        {
            # A narrow, non-collinear triangle falls between grid points.
            # 非常に細い三角形で、描画可能な格子セルがない場合を確認する。
            "Longitude_degE": [130.0, 140.0, 130.000001],
            "Latitude_degN": [30.0, 35.0, 30.000001],
            "Depth_m": [5.0, 5.0, 5.0],
            "d18O": [0.1, 0.2, 0.3],
        },
    )
    next(item for item in app.sidebar.multiselect if item.label == "Choose datasets").set_value(["Uploaded data"])
    next(item for item in app.radio if item.label == "Map type").set_value("Contour Map")
    app.run(timeout=60)
    assert not app.exception
    assert any("3 observations at 3 unique locations" in item.value
               and "Excluded for unknown water depth: 0." in item.value
               for item in app.caption)
    assert any("Only observation points are shown" in item.value
               and "a drawable area" in item.value for item in app.warning)
    assert any(item.label == "Download Observation Map" for item in app.get("download_button"))
    assert not any("Nearest-neighbor interpolation is used" in str(item.value) for item in app.warning)


def test_mapping_warns_for_narrow_linear_contour():
    pytest.importorskip("cartopy")
    app = _run_page(
        "32_Isotope_Hydrographic_Mapping.py",
        {
            # Narrow triangle offshore / 陸をまたがない沖合の細い三角形。
            "Longitude_degE": [130.0, 130.0, 140.0],
            "Latitude_degN": [23.5, 23.9, 23.5],
            "Depth_m": [5.0, 5.0, 5.0],
            "d18O": [0.1, 0.2, 0.3],
        },
    )
    next(item for item in app.sidebar.multiselect if item.label == "Choose datasets").set_value(["Uploaded data"])
    next(item for item in app.radio if item.label == "Map type").set_value("Contour Map")
    app.run(timeout=60)
    assert not app.exception
    assert any("3 observations at 3 unique locations" in item.value
               and "Excluded for unknown water depth: 0." in item.value
               for item in app.caption)
    assert any("interpolated area is a narrow band" in str(item.value) for item in app.warning)
    assert any(item.label == "Download Contour Map" for item in app.get("download_button"))
    assert not any("Nearest-neighbor interpolation is used" in str(item.value) for item in app.warning)


def test_quick_visualizer_supports_shared_uploaded_4d_data(monkeypatch):
    import io
    import streamlit as st

    def unexpected_reference_load(*args, **kwargs):
        raise AssertionError("Quick Visualizer must not load bundled comparison data")
    monkeypatch.setattr(envgeo_utils, "load_isotope_data", unexpected_reference_load)
    downloads = []
    original_download = st.download_button
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get("key") == "quick_visualizer_download_filtered_prepared":
            downloads.append(data)
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture_download)
    app = _run_page(
        "05_[Utils]_User_Data_Check_Quick_Visualizer.py",
        {
            "Longitude_degE": [135.0, 136.0, "139°46′01″"],
            "Latitude_degN": [35.0, 36.0, 37.0],
            "Depth_m": [10.0, 20.0, 30.0],
            "Salinity": [34.5, 34.7, 34.9],
            "d18O": [0.1, 0.2, 0.3],
            "dD": [1.0, 2.0, 3.0],
            "Temperature_degC": [18.0, 17.0, 16.0],
            "Custom note": ["alpha", "beta", "gamma"],
        },
    )

    assert not app.exception
    assert {"✅ Overview & Quality", "📈 2D Explore", "🧊 3D / 4D", "🗺️ 2D Map", "🌍 3D Map", "🗂️ Data & Export"}.issubset(
        {item.label for item in app.tabs}
    )
    assert len(app.get("popover")) > 0
    assert not any(item.label.startswith("Comparison data source") for item in app.radio)
    assert not any(item.label.startswith("Reference context") for item in app.selectbox)
    assert not any(item.label.startswith("Area map: EnvGeo Dataset") for item in app.sidebar.expander)
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.options
    assert next(item for item in app.selectbox if item.label == "X axis").value == "Salinity"
    assert next(item for item in app.selectbox if item.label == "Y axis").value == "d18O"
    assert next(item for item in app.selectbox if item.label == "Z axis").value == "Depth_m"
    assert next(
        item for item in app.selectbox
        if item.label == "Color / fourth dimension (optional)"
    ).value == "Temperature_degC"
    assert len(app.get("plotly_chart")) == 4
    assert not downloads
    app.button(key="quick_visualizer_download_filtered").click().run(timeout=60)
    assert not app.exception
    assert downloads and all(data.startswith(b"\xef\xbb\xbf") for data in downloads)
    saved = pd.read_csv(io.BytesIO(downloads[-1]))
    assert saved["Custom note"].tolist() == ["alpha", "beta", "gamma"]
    assert "139°46′01″" in saved.to_string()
    assert "could not be read as a number" in saved.to_string()


def test_quick_visualizer_2d_map_enables_mouse_wheel_zoom():
    page_text = (
        ROOT / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    ).read_text(encoding="utf-8")

    assert '"scrollZoom": True, "displayModeBar": True, "modeBarButtonsToRemove": ["toImage"]' in page_text


def test_quick_visualizer_hides_internal_overlap_provenance_columns():
    """Quick Visualizer must not expose overlap identifiers as numeric axes.

    Quick Visualizerの数値軸候補に、内部の重複監査来歴列を出さない。
    """
    page_text = (
        ROOT / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    ).read_text(encoding="utf-8")

    # Do not import this page here: test_quick_visualizer deliberately stubs
    # SciPy and Streamlit during its isolated module tests.  A source-level
    # assertion keeps the regression check independent of that test state.
    # ここでページをimportしない。test_quick_visualizerは分離試験中にSciPyと
    # Streamlitをstub化するため、ソース検査で回帰要件を安全に確認する。
    assert "envgeo_utils.OVERLAP_SOURCE_COLUMN" in page_text
    assert "envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN" in page_text


def test_integrated_beta_map_enables_mouse_wheel_zoom():
    """Shared-filter beta map should retain Plotly navigation controls.

    共通フィルターbetaの地図でも、ホイールズームとツールバー操作を有効にする。
    """
    integrated_page = ROOT / "pages" / "90_Integrated_Visualizer_beta.py"
    if not integrated_page.is_file():
        pytest.skip("Integrated Visualizer beta is not included in this repository.")
    page_text = integrated_page.read_text(encoding="utf-8")
    if "INTEGRATED_BETA_MAP_CONTROLS_ENABLED = True" not in page_text:
        pytest.skip("Integrated beta map controls are not enabled in this repository.")

    map_block = page_text.split("def render_map", 1)[1].split(
        "def render_ts_diagram", 1
    )[0]
    assert 'plotly_image_config("p90_map", fig, {"scrollZoom": True, "displayModeBar": True})' in map_block


def test_integrated_beta_map_uses_explicit_uploaded_colorscale():
    """Keep valid uploaded values from falling back to black on the beta map.

    共通フィルターbeta地図で、有効なアップロード値がMapbox色軸継承によって
    黒くフォールバックしないよう、共通rendererで明示的に色尺度を適用する。
    """
    integrated_page = ROOT / "pages" / "90_Integrated_Visualizer_beta.py"
    if not integrated_page.is_file():
        pytest.skip("Integrated Visualizer beta is not included in this repository.")
    page_text = integrated_page.read_text(encoding="utf-8")
    map_block = page_text.split("def render_map", 1)[1].split(
        "def render_ts_diagram", 1
    )[0]

    assert "envgeo_user_data.add_uploaded_map_overlay(" in map_block
    assert 'coloraxis="coloraxis"' not in map_block


def test_quick_visualizer_marker_style_precedes_data_filtering():
    page_text = (
        ROOT / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    ).read_text(encoding="utf-8")

    assert page_text.index("style = envgeo_user_data.render_marker_style_controls") < page_text.index(
        "filter_result = envgeo_utils.sidebar_filter_and_display"
    )


def test_quick_visualizer_geographic_scene_has_page04_style_projection(monkeypatch):
    page_path = ROOT / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    spec = importlib.util.spec_from_file_location("quick_visualizer", page_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module.envgeo_utils,
        "load_coastline_data",
        lambda *_args, **_kwargs: ([135.0, 136.0], [35.0, 36.0]),
    )
    data = pd.DataFrame({
        "Longitude_degE": [135.0, 136.0, 137.0],
        "Latitude_degN": [35.0, 36.0, 37.0],
        "Depth_m": [10.0, 50.0, 100.0],
        "Temperature_degC": [18.0, 17.0, 16.0],
    })

    figure, count = module.create_geographic(
        data,
        "Temperature_degC",
        {"color": "#cccccc", "size": 16, "marker": "D", "alpha": 0.9, "outline_width": 1, "outline_color": "#111111"},
        True,
    )

    assert count == 3
    assert figure.layout.scene.aspectmode == "manual"
    assert figure.layout.scene.zaxis.autorange is False
    assert figure.layout.scene.aspectratio.z == 0.58
    coastline_traces = {trace.name: trace for trace in figure.data if str(trace.name).startswith("Coastline")}
    assert set(coastline_traces) == {"Coastline (surface)", "Coastline projection"}
    assert coastline_traces["Coastline projection"].line.color == "#8c959b"


def test_quick_visualizer_hover_includes_station_and_oceanographic_fields():
    page_path = ROOT / "pages" / "05_[Utils]_User_Data_Check_Quick_Visualizer.py"
    spec = importlib.util.spec_from_file_location("quick_visualizer_hover", page_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hover = module.rich_hover_text(pd.DataFrame({
        "Station": ["14_5"], "Cruise": ["KT-01"], "Salinity": [34.56],
        "Temperature_degC": [15.2], "d18O": [0.24], "Custom element": ["present"],
    }))

    assert "Station: 14_5" in hover[0]
    assert "Salinity: 34.56" in hover[0]
    assert "Custom element: present" in hover[0]


@pytest.mark.parametrize(
    ("page_name", "data"),
    [
        (
            "31_Salinity-d18O_Relationship.py",
            {"Salinity": [34.5, 35.0], "d18O": [0.1, 0.2]},
        ),
        (
            "32_Isotope_Hydrographic_Mapping.py",
            {
                "Longitude_degE": [135.0, 136.0],
                "Latitude_degN": [35.0, 36.0],
                "d18O": [0.1, 0.2],
            },
        ),
        (
            "34_T-S_diagram.py",
            {"Salinity": [34.5, 35.0], "Temperature_degC": [20.0, 22.0]},
        ),
        (
            "35_Custom_Parameter_Plot.py",
            {"d18O": [0.1, 0.2], "dD": [1.0, 2.0]},
        ),
    ],
)
def test_uploaded_only_subdataset_does_not_raise(page_name, data):
    if page_name == "32_Isotope_Hydrographic_Mapping.py":
        pytest.importorskip("cartopy")
    app = _run_page(page_name, data)
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    app.run(timeout=60)

    assert not app.exception


def test_integrated_views_skip_upload_overlays_when_required_columns_are_absent():
    """Arbitrary uploaded columns must not stop the Map, T-S, or Salinity-d18O tabs.

    任意項目のみのアップロードでも、90ページの各既存データ図がKeyErrorで停止しない。
    """
    integrated_page = ROOT / "pages" / "90_Integrated_Visualizer_beta.py"
    if not integrated_page.is_file():
        pytest.skip("Integrated Visualizer beta is not included in this repository.")
    app = _run_page(
        "90_Integrated_Visualizer_beta.py",
        {"NovelParameter": [1.0, 2.0], "SampleID": ["A", "B"]},
    )
    # The compatibility toggle follows the embedded page controls.
    # 互換設定は埋め込みページの設定より後に置く。
    assert app.sidebar.expander[-1].label == "Legacy shared-filter workflow"
    legacy_toggle = next(
        item
        for item in app.sidebar.checkbox
        if item.label == "Enable legacy Shared-filter beta"
    )
    legacy_toggle.set_value(True)
    app.run(timeout=60)

    assert not app.exception
    assert any(item.label == "Uploaded rows" and item.value == "2"
               for item in app.metric)
    assert any("data available" in value and "+ 2 uploaded, not filtered" in value
               for value in _visible_text(app))
    reference_count = int(next(item.value for item in app.metric
                               if item.label == "Reference rows").replace(",", ""))
    assert any(f"{reference_count + 2:,} data available" in value
               for value in _visible_text(app))
    assert any(
        "Uploaded data are not overlaid in T-S Diagram" in value
        for value in _visible_text(app)
    )


def test_depth_profile_upload_observation_boundaries_and_points(monkeypatch):
    """Render separate casts and unexplained rows / 観測分離と点表示を検証する。"""
    import numpy as np
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("37_Depth_Profile.py", {
        "Longitude_degE": [135.] * 6, "Latitude_degN": [35.] * 6,
        "Year": [2020] * 6, "Month": [5] * 6, "Day": [1, 1, 2, 2, None, None],
        "Cruise": ["A", "A", "B", "B", None, None],
        "Depth_m": [0., 100., 0., 100., 0., 100.],
        "d18O": [-0.9, -0.8, 0.1, 0.2, 0.3, 0.4],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.checkbox if x.label == "Show points without connecting lines").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    assert any("2 uploaded" in x and "without connecting lines" in x for x in _visible_text(app))
    lines = [line for line in figures[-1].axes[0].lines if line.get_label().startswith("Uploaded")]
    assert len(lines) == 1
    assert np.isnan(lines[0].get_xdata()).sum() == 2
    point_lines = [line for line in figures[-1].axes[0].lines if line.get_linestyle() == "None"]
    assert any(set(np.round(line.get_xdata(), 3)) == {0.3, 0.4} for line in point_lines)


def test_depth_profile_unconnected_toggle_matches_csv(monkeypatch):
    """Match plot and CSV when single points are hidden or shown.

    単独点の表示切替とCSVの描画状態を照合する。
    """
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("depth_profile_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("37_Depth_Profile.py", {
        "Longitude_degE": [135.] * 5, "Latitude_degN": [35.] * 5,
        "Year": [2020] * 5, "Month": [5] * 5, "Day": [1, 1, 2, None, None],
        "Cruise": ["A", "A", "B", None, None], "Depth_m": [0., 100., 20., 0., 100.],
        "d18O": [-0.9, -0.8, 0.1, 0.2, 0.3],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    app.run(timeout=60)
    assert not app.exception
    toggle = next(x for x in app.checkbox if x.label == "Show points without connecting lines")
    assert toggle.value is False
    csv = exports["depth_profile_filtered_uploaded_csv"]
    assert csv["Plotted"].tolist() == [True, True, False, False, False]
    assert all("unconnected" in str(x).lower() for x in csv.loc[~csv["Plotted"], "Plot exclusion reason"])
    assert any("Uploaded overlay: 2 / 5 plotted" in x for x in _visible_text(app))
    toggle.set_value(True)
    app.run(timeout=60)
    assert not app.exception
    csv = exports["depth_profile_filtered_uploaded_csv"]
    assert csv["Plotted"].tolist() == [True] * 5
    assert any("Uploaded overlay: 5 / 5 plotted" in x for x in _visible_text(app))


def test_depth_profile_distance_rebuilds_upload_plot_map_and_csv(monkeypatch):
    """Changing distance updates upload groups, map and CSV together.

    距離の変更をアップロードの図・地図・CSVに反映する。
    """
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('37_Depth_Profile.py', {
        'Longitude_degE': [135., 135.002], 'Latitude_degN': [35., 35.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
        'Cruise': ['A', 'A'], 'Station': ['S', 'S'],
        'Depth_m': [0., 100.], 'd18O': [-.5, -.2],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=90)
    assert not app.exception
    distance = next(x for x in app.number_input if x.label == 'Profile distance limit (m)')
    assert distance.value == 100.0
    assert exports['uploaded']['Plotted'].tolist() == [False, False]
    distance.set_value(500.0)
    app.run(timeout=90)
    assert not app.exception
    assert exports['uploaded']['Plotted'].tolist() == [True, True]
    assert not any(name.startswith('_envgeo_depth_profile_') for name in exports['uploaded'].columns)
    assert any('Uploaded overlay: 2 / 2 plotted' in text for text in _visible_text(app))
    assert any('1 reference; 1 uploaded' in text or '(0 reference; 1 uploaded)' in text for text in _visible_text(app))


def test_depth_profile_defaults_and_edits_survive_unrelated_reruns():
    data = {'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
            'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
            'Depth_m': [0., 100.], 'd18O': [-.5, -.2]}
    app = _run_page('37_Depth_Profile.py', data)
    def value(label):
        return next(x for x in app.number_input if x.label == label).value
    assert value('Marker size') == 10
    assert value('Outline width') == pytest.approx(1.2)
    assert value('Profile distance limit (m)') == 100
    background = next(x for x in app.checkbox if x.label == 'Show background data')
    background.set_value(not background.value).run(timeout=90)
    assert value('Marker size') == 10
    assert value('Outline width') == pytest.approx(1.2)
    assert value('Profile distance limit (m)') == 100
    next(x for x in app.number_input if x.label == 'Profile distance limit (m)').set_value(500).run(timeout=90)
    background = next(x for x in app.checkbox if x.label == 'Show background data')
    background.set_value(not background.value).run(timeout=90)
    assert value('Profile distance limit (m)') == 500


def test_depth_profile_saved_settings_reproduce_uploaded_groups(monkeypatch, direct_settings_download_for_existing_tests):
    """Reapply saved settings to original input and compare the exported rows.

    保存設定を元入力に再適用し、グループ・描画状態・元行を照合する。
    """
    import io
    import streamlit as st
    captured = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get('key')
        if key == 'depth_profile_filtered_uploaded_csv':
            captured['csv'] = pd.read_csv(io.BytesIO(data))
        elif key == 'depth_profile_settings_json':
            captured['json'] = json.loads(data.decode('utf-8'))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    data = {'Longitude_degE': [135., 135.002, 135.003, 135.],
        'Latitude_degN': [35.] * 4, 'Year': [2020] * 4, 'Month': [5] * 4,
        'Day': [1, 1, 1, 2], 'Cruise': ['A'] * 4, 'Station': ['S', 'S', 'S', 'T'],
        'Depth_m': [0., 100., 200., 0.], 'd18O': [-.5, -.2, -.1, .1]}
    first = _run_page('37_Depth_Profile.py', data)
    next(x for x in first.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in first.number_input if x.label == 'Profile distance limit (m)').set_value(500.)
    next(x for x in first.checkbox if x.label == 'Show points without connecting lines').set_value(True)
    first.run(timeout=90)
    assert not first.exception
    manifest, exported = captured['json'], captured['csv'].copy()
    assert manifest['grouping']['distance_m'] == 500.
    assert manifest['filters']['selected_dataset'] == ['Uploaded data']
    assert manifest['inputs']['upload_prepared_sha256_csv_utf8']
    assert manifest['code_sha256']['37_Depth_Profile.py']
    names = manifest['csv_columns']['uploaded']
    columns = [names['EnvGeo source row (0-based)'], names['EnvGeo profile group ID'],
               names['EnvGeo profile grouping method'], names['EnvGeo profile display state'], 'Plotted']
    assert exported[columns[0]].tolist() == [0, 1, 2, 3]
    assert exported[columns[1]].iloc[0] == exported[columns[1]].iloc[1]
    assert exported[columns[3]].tolist() == ['profile line', 'profile line', 'profile line', 'unconnected point']
    second = _run_page('37_Depth_Profile.py', data)
    next(x for x in second.sidebar.multiselect if x.label == 'Choose datasets').set_value(manifest['filters']['selected_dataset'])
    next(x for x in second.number_input if x.label == 'Profile distance limit (m)').set_value(manifest['grouping']['distance_m'])
    next(x for x in second.checkbox if x.label == 'Show points without connecting lines').set_value(manifest['display']['show_unconnected'])
    second.run(timeout=90)
    assert not second.exception
    assert captured['json']['inputs']['upload_prepared_sha256_csv_utf8'] == manifest['inputs']['upload_prepared_sha256_csv_utf8']
    pd.testing.assert_frame_equal(exported[columns], captured['csv'][columns])


def test_depth_profile_month_and_unconnected_toggles_csv(monkeypatch):
    """Validate both switches and CSV / 月欠損と単独点の切替を照合する。"""
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("depth_profile_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("37_Depth_Profile.py", {
        "Longitude_degE": [135.] * 6, "Latitude_degN": [35.] * 6,
        "Profile_ID": ["P1", "P1", "P2", "P2", "P3", None],
        "Year": [2020] * 6, "Month": [5, 5, None, None, 5, None],
        "Depth_m": [0., 100., 0., 100., 20., 30.],
        "d18O": [-.9, -.8, -.6, -.5, .1, .2],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    app.run(timeout=60)
    assert not app.exception
    def check(count, flags):
        csv = exports["depth_profile_filtered_uploaded_csv"]
        assert csv["Plotted"].tolist() == flags
        assert any(f"Uploaded overlay: {count} / 6 plotted" in text for text in _visible_text(app))
    check(4, [True, True, True, True, False, False])
    next(x for x in app.checkbox if x.label == "Show uploaded data without Month information").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    check(2, [True, True, False, False, False, False])
    csv = exports["depth_profile_filtered_uploaded_csv"]
    assert "Month unavailable" in csv.loc[2, "Plot exclusion reason"]
    assert "Unconnected point" in csv.loc[4, "Plot exclusion reason"]
    next(x for x in app.checkbox if x.label == "Show points without connecting lines").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    check(3, [True, True, False, False, True, False])
    next(x for x in app.checkbox if x.label == "Show uploaded data without Month information").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    check(6, [True] * 6)


def test_depth_profile_embedded_mode_uses_integrated_upload_owner():
    app = _app_test().from_file(str(ROOT / "pages" / "37_Depth_Profile.py"))
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = (
        envgeo_utils.prepare_uploaded_data(
            pd.DataFrame({"d18O": [0.1], "Depth_m": [10.0]})
        )
    )
    app.session_state[envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY] = (
        "37_Depth_Profile.py"
    )
    app.run(timeout=45)

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data overlay" not in expander_labels
    assert "Uploaded data columns" in expander_labels
    assert any(item.label == "Month (optional)" for item in app.selectbox)
    marker_size = next(
        item for item in app.number_input if item.label == "Marker size"
    )
    assert marker_size.value == 10
    assert any(item.label == "Line width" for item in app.number_input)
    assert any(item.label == "Line style" for item in app.selectbox)


def test_depth_profile_draws_when_only_uploaded_subdataset_is_selected():
    app = _run_page(
        "37_Depth_Profile.py",
        {
            "d18O": [0.1, 0.2],
            "Depth_m": [10.0, 20.0],
            "Month": [1, 2],
        },
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    next(x for x in app.checkbox if x.label == "Show points without connecting lines").set_value(True)
    app.run(timeout=60)

    assert not app.exception
    assert not any(
        "No valid d18O(VSMOW) depth-profile data" in str(item.value)
        for item in app.warning
    )
    assert any("Uploaded overlay: 2 / 2 plotted" in value for value in _visible_text(app))


def test_custom_plot_isotope_labels_show_vsmow(monkeypatch):
    """Keep VSMOW subscript in the plot / 図の同位体軸にVSMOWを下付き表示。"""
    import streamlit as st
    labels = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        labels.append((fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel(), fig._suptitle.get_text()))
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture)
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Salinity': [34., 33.], 'd18O': [-0.3, -0.2], 'dD': [-2., -1.],
    })
    for style, suffix in [('(‰)', ' (‰)'), ('/ ‰', ' / ‰'), ('×1000', '')]:
        next(item for item in app.selectbox if item.label == 'Isotope label style').set_value(style)
        app.run(timeout=60)
        assert not app.exception
        assert r'$_{\mathrm{VSMOW}}$' in labels[-1][0]
        assert labels[-1][0].endswith(suffix)
        assert r'$_{\mathrm{VSMOW}}$' in labels[-1][2]


def test_custom_plot_supports_uploaded_only_numeric_axes():
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {
            "Experimental_X": [1.0, 2.0, "bad"],
            "Experimental_Y": [10.0, 20.0, 30.0],
        },
    )

    next(item for item in app.selectbox if item.label == "X axis").set_value(
        "Experimental_X"
    )
    next(item for item in app.selectbox if item.label == "Y axis").set_value(
        "Experimental_Y"
    )
    app.run(timeout=45)

    assert not app.exception
    assert any(
        "Uploaded overlay: 2 / 3 plotted" in value for value in _visible_text(app)
    )


def test_custom_plot_colors_by_uploaded_only_column():
    """Use an uploaded-only color column / アップロード独自列で色分けする。"""
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'd18O': [-0.3, -0.2], 'dD': [-2., -1.], '独自測定': [0.1, 0.2],
    })
    assert any('Uploaded numeric columns can be selected directly' in x.value for x in app.caption)
    for label in ('X axis', 'Y axis', 'Color parameter', 'Size by'):
        assert '独自測定' in next(item.options for item in app.selectbox if item.label == label)
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('独自測定')
    app.run(timeout=60)
    assert not app.exception


def test_custom_plot_color_range_uses_observed_uploaded_values():
    """Color limits use measured values / 色範囲は実測の最小・最大を使う。"""
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136.], "Latitude_degN": [35., 36.],
        "d18O": [-0.3, -0.2], "dD": [-2., -1.],
        "Small_measurement": [0.0012, 0.0047],
    })
    next(item for item in app.selectbox if item.label == "Color parameter").set_value("Small_measurement")
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == "Color range min") == 0.0012
    assert next(item.value for item in app.number_input if item.label == "Color range max") == 0.0047


def test_custom_plot_axis_limits_exclude_rows_missing_other_axis():
    """Axis limits follow drawable pairs / 描画できる軸の組で範囲を決める。"""
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Experimental_X": [1.0, 2.0, None],
        "Experimental_Y": [0.1, 0.2, -1000.0],
    })
    next(item for item in app.selectbox if item.label == "X axis").set_value("Experimental_X")
    next(item for item in app.selectbox if item.label == "Y axis").set_value("Experimental_Y")
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == "Y axis range min") > 0
    assert next(item.value for item in app.number_input if item.label == "Y axis range max") > 0.2


def test_custom_plot_keeps_compatible_axis_after_dataset_selection():
    """Custom Plot should retain an axis that remains available after filtering.

    Custom Parameter Plotは、Dataset選択後も利用可能な軸を保持する。
    """
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {
            "d18O": [0.1, 0.2],
            "dD": [1.0, 2.0],
            "Salinity": [34.5, 35.0],
        },
    )
    next(item for item in app.selectbox if item.label == "X axis").set_value(
        "Salinity"
    )
    app.run(timeout=60)
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    app.run(timeout=60)

    assert not app.exception
    assert next(
        item for item in app.selectbox if item.label == "X axis"
    ).value == "Salinity"


def test_custom_plot_figure_controls_keep_size_by_defaults():
    """Preserve variable marker size / マーカーサイズの設定を維持する。"""
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'd18O': [-0.3, -0.2], 'dD': [-2., -1.],
    })
    assert not app.exception
    assert app.get('popover')
    assert any(item.value == 'Figure for Publications and Presentations' for item in app.subheader)
    assert not any(item.label == 'X axis' for item in app.sidebar.selectbox)
    assert next(item.value for item in app.selectbox if item.label == 'Size by') == 'Fixed size'
    assert next(item.value for item in app.number_input if item.label == 'Base marker size') == 80
    assert next(item.value for item in app.number_input if item.label == 'Scatter outline width') == 0.5
    assert next(item.value for item in app.checkbox if item.label == 'Show figure title') is True
    assert next(item.value for item in app.checkbox if item.label == 'Regression line') is False
    assert any('Filtered plot:' in str(item.value) for item in app.markdown)
    next(item for item in app.selectbox if item.label == 'Size by').set_value('Depth_m')
    next(item for item in app.checkbox if item.label == 'Show figure title').set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Size contrast') == 4.0
    # A larger multiplier can be entered / より大きな増幅率を入力できる。
    next(item for item in app.number_input if item.label == 'Size contrast').set_value(20.0)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Size contrast') == 20.0


def test_custom_plot_size_by_shares_scale_with_uploads(monkeypatch):
    """Equal values produce equal marker areas / 同値のマーカー面積を揃える。"""
    import numpy as np
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136.], "Latitude_degN": [35., 36.],
        "d18O": [-0.3, -0.2], "dD": [-2., -1.], "Depth_m": [0., 1000.],
    })
    next(x for x in app.selectbox if x.label == "Size by").set_value("Depth_m")
    app.run(timeout=60)
    assert not app.exception
    ax = figures[-1].axes[0]
    reference = next(c for c in ax.collections if c.get_label() == "Filtered data")
    upload = next(c for c in ax.collections if c.get_label() == "Uploaded data")
    reference_values = np.asarray(reference.get_array())
    upload_values = np.asarray(upload.get_array())
    for value in (0., 1000.):
        ref_sizes = reference.get_sizes()[reference_values == value]
        up_sizes = upload.get_sizes()[upload_values == value]
        assert len(ref_sizes) and len(up_sizes)
        assert np.allclose(ref_sizes, up_sizes[0])
    # Minimum remains the base marker area rather than shrinking nearly to zero.
    # 最小値も基準面積を保ち、極端に小さくならない。
    assert np.isclose(upload.get_sizes()[upload_values == 0.][0], 80.)
    assert np.isclose(upload.get_sizes()[upload_values == 1000.][0], 80. * 4.)
    assert any("Size by uses a shared scale" in str(x.value) for x in app.caption)


def test_custom_plot_count_matches_separate_csv(monkeypatch):
    """Combined counts match CSV flags / 合算件数とCSV描画フラグを照合。"""
    import io
    import re
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key.startswith('custom_parameter_plot_filtered_'):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'd18O': [-0.3, -0.2, None], 'dD': [-2., None, -1.],
    })
    assert not app.exception
    ref = exports['custom_parameter_plot_filtered_reference_csv']
    up = exports['custom_parameter_plot_filtered_uploaded_csv']
    caption = next(item.value for item in app.markdown if 'Filtered plot:' in item.value)
    match = re.search(r'Filtered plot: ([\d,]+) / ([\d,]+)', caption)
    assert int(match[1].replace(',', '')) == int(ref['Plotted'].sum() + up['Plotted'].sum())
    assert int(match[2].replace(',', '')) == len(ref) + len(up)
    assert any(f"Uploaded overlay: {int(up['Plotted'].sum())} / {len(up)}" in str(item.value) for item in app.markdown)


def test_custom_plot_toggle_uploaded_missing_color_matches_csv(monkeypatch):
    """Switch missing-color uploads and preserve CSV rows / 欠損点切替とCSVを照合。"""
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("custom_parameter_plot_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136.], "Latitude_degN": [35., 36.],
        "d18O": [-0.3, -0.2], "dD": [-2., -1.], "ColorTest": [1., None],
    })
    next(item for item in app.selectbox if item.label == "Color parameter").set_value("ColorTest")
    app.run(timeout=60)
    option = next(item for item in app.checkbox if item.label == "Show uploaded points without ColorTest values")
    assert option.value is True
    assert exports["custom_parameter_plot_filtered_uploaded_csv"]["Plotted"].sum() == 2
    option.set_value(False)
    app.run(timeout=60)
    assert not app.exception
    up = exports["custom_parameter_plot_filtered_uploaded_csv"]
    assert len(up) == 2 and up["Plotted"].sum() == 1
    assert "hidden by plot settings" in up.loc[~up["Plotted"], "Plot exclusion reason"].iloc[0]
    assert any("Uploaded overlay: 1 / 2 plotted" in str(x.value) for x in app.markdown)


def test_custom_plot_missing_color_toggle_regression_and_counts(monkeypatch):
    """Regression and counts follow the color toggle / 欠損点切替でNと件数を確認。"""
    import streamlit as st
    import re
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136., 137.], "Latitude_degN": [35., 36., 37.],
        "d18O": [-0.3, -0.2, -0.1], "dD": [-3., -1., 2.],
        "ColorTest": [1., None, 3.],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.selectbox if x.label == "Color parameter").set_value("ColorTest")
    next(x for x in app.checkbox if x.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    def result():
        note = " ".join(t.get_text() for t in figures[-1].texts)
        count = next(x.value for x in app.markdown if "Filtered plot:" in x.value)
        return int(re.search(r"N = (\d+)", note).group(1)), count
    before_n, before_count = result()
    assert before_n == 3 and "Filtered plot: 3 / 3 plotted" in before_count
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    after_n, after_count = result()
    assert after_n == 2 and "Filtered plot: 2 / 3 plotted" in after_count
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    restored_n, restored_count = result()
    assert restored_n == 3 and "Filtered plot: 3 / 3 plotted" in restored_count


def test_custom_plot_missing_color_toggle_with_reference_data(monkeypatch):
    """Changing the upload toggle preserves reference counts / 同梱点を保持して件数を確認。"""
    import re
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "d18O": [-0.3, -0.2, -0.1], "dD": [-3., -1., 2.],
        "ColorTest": [1., None, 3.],
    })
    next(x for x in app.selectbox if x.label == "Color parameter").set_value("ColorTest")
    next(x for x in app.checkbox if x.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    def result():
        note = " ".join(t.get_text() for t in figures[-1].texts)
        caption = next(x.value for x in app.markdown if "Filtered plot:" in x.value)
        return int(re.search(r"N = (\d+)", note).group(1)), int(re.search(r"Filtered plot: ([\d,]+)", caption).group(1).replace(",", ""))
    before_n, before_plot = result()
    assert before_plot > 3
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    after_n, after_plot = result()
    assert before_n - after_n == 1
    assert before_plot - after_plot == 1


def test_custom_plot_combined_size_and_color_missing_counts_match_regression(monkeypatch):
    """Check combined display settings / サイズと色の欠損を組み合わせて照合。"""
    import re
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136., 137., 138.],
        "Latitude_degN": [35., 36., 37., 38.],
        "d18O": [-0.3, -0.2, -0.1, 0.1], "dD": [-3., -1., 2., 3.],
        "Depth_m": [0., 10., None, 20.], "ColorTest": [1., None, 5., 3.],
    })
    next(x for x in app.selectbox if x.label == "Color parameter").set_value("ColorTest")
    next(x for x in app.selectbox if x.label == "Size by").set_value("Depth_m")
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    def result():
        note = " ".join(t.get_text() for t in figures[-1].texts)
        caption = next(x.value for x in app.markdown if "Filtered plot:" in x.value)
        uploaded = next(x.value for x in app.markdown if "Uploaded overlay:" in x.value)
        n = int(re.search(r"N = (\d+)", note).group(1))
        plotted = int(re.search(r"Filtered plot: ([\d,]+)", caption).group(1).replace(",", ""))
        count = int(re.search(r"Uploaded overlay: ([\d,]+)", uploaded).group(1).replace(",", ""))
        return n, plotted, count
    shown = result()
    assert shown[0] == shown[1] and shown[2] == 3 and shown[1] > 3
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    hidden = result()
    assert hidden[0] == hidden[1] and hidden[2] == 2
    assert shown[0] - hidden[0] == 1
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    app.run(timeout=60)
    assert not app.exception
    uploaded_only = result()
    assert uploaded_only == (2, 2, 2)


def test_custom_plot_background_toggle_draws_unfiltered_reference(monkeypatch):
    """Background toggle adds reference points / 背景切替で同梱点の描画を確認。"""
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {"d18O": [-0.3], "dD": [-2.]})
    assert not app.exception
    def labels():
        return [collection.get_label() for collection in figures[-1].axes[0].collections]
    assert "Reference data (unfiltered)" not in labels()
    next(x for x in app.checkbox if x.label == "Show unfiltered reference data").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    assert "Reference data (unfiltered)" in labels()
    assert any("unfiltered reference points" in str(x.value) for x in app.caption)
    next(x for x in app.checkbox if x.label == "Show unfiltered reference data").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert "Reference data (unfiltered)" not in labels()


def test_custom_plot_background_regression_is_separate(monkeypatch):
    """Background fit uses its own points / 背景の近似式は背景点で計算する。"""
    import re
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {"d18O": [-0.3, -0.2], "dD": [-2., -1.]})
    next(x for x in app.checkbox if x.label == "Show unfiltered reference data").set_value(True)
    next(x for x in app.checkbox if x.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    fig = figures[-1]
    note = " ".join(t.get_text() for t in fig.texts)
    background = next(c for c in fig.axes[0].collections if c.get_label() == "Reference data (unfiltered)")
    assert int(re.search(r"Reference \(unfiltered\):.*?N = (\d+)", note).group(1)) == len(background.get_offsets())
    assert "Fit (plotted points):" in note
    # Independently verify statistics from the background scatter positions.
    # 背景散布点から統計量を別途計算して照合する。
    import numpy as np
    points = background.get_offsets()
    predicted = np.polyval(np.polyfit(points[:, 0], points[:, 1], 1), points[:, 0])
    rmse = np.sqrt(np.mean((points[:, 1] - predicted) ** 2))
    r2 = 1 - np.sum((points[:, 1] - predicted) ** 2) / np.sum((points[:, 1] - np.mean(points[:, 1])) ** 2)
    assert f"RMSE = {rmse:.3f}" in note and f"R² = {r2:.2f}" in note
    ref_line = next(line for line in fig.axes[0].lines if line.get_label() == "Reference regression (unfiltered)")
    filtered_line = next(line for line in fig.axes[0].lines if line.get_label() == "Regression line")
    assert ref_line.get_zorder() > filtered_line.get_zorder()
    assert ref_line.get_linestyle() == '--' and filtered_line.get_linestyle() == '-'
    next(x for x in app.color_picker if x.label == 'Regression color').set_value('#228844')
    next(x for x in app.color_picker if x.label == 'Unfiltered reference regression color').set_value('#7755aa')
    next(x for x in app.selectbox if x.label == 'Regression line style').set_value('Dotted')
    next(x for x in app.selectbox if x.label == 'Unfiltered reference regression line style').set_value('Dash-dot')
    app.run(timeout=60)
    assert not app.exception
    styled = figures[-1]
    lines = {line.get_label(): line for line in styled.axes[0].lines}
    assert lines['Regression line'].get_color() == '#228844' and lines['Regression line'].get_linestyle() == ':'
    assert lines['Reference regression (unfiltered)'].get_color() == '#7755aa' and lines['Reference regression (unfiltered)'].get_linestyle() == '-.'
    assert any('Fit (plotted points):' in t.get_text() and t.get_color() == '#228844' for t in styled.texts)
    assert any('Reference (unfiltered):' in t.get_text() and t.get_color() == '#7755aa' for t in styled.texts)
    assert ' '.join(t.get_text() for t in styled.texts) == note
    assert all(t.get_fontsize() == 12 for t in fig.axes[0].get_legend().get_texts())
    next(x for x in app.number_input if x.label == "Legend font size").set_value(9)
    app.run(timeout=60)
    assert not app.exception
    assert all(t.get_fontsize() == 9 for t in figures[-1].axes[0].get_legend().get_texts())
    next(x for x in app.checkbox if x.label == "Show unfiltered reference data").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert not any("Reference (unfiltered):" in text.get_text() for text in figures[-1].texts)


def test_custom_plot_regression_reports_rmse_and_r_squared(monkeypatch):
    """Report fit statistics for plotted data / 描画点の回帰統計量を確認する。"""
    import numpy as np
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    x = np.array([-0.3, -0.2, -0.1])
    y = np.array([-3., -1., 2.])
    app = _run_page("35_Custom_Parameter_Plot.py", {"d18O": x, "dD": y})
    next(item for item in app.sidebar.multiselect if item.label == "Choose datasets").set_value(["Uploaded data"])
    next(item for item in app.checkbox if item.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    predicted = np.polyval(np.polyfit(x, y, 1), x)
    rmse = np.sqrt(np.mean((y - predicted) ** 2))
    r2 = 1 - np.sum((y - predicted) ** 2) / np.sum((y - y.mean()) ** 2)
    note = " ".join(t.get_text() for t in figures[-1].texts)
    assert f"RMSE = {rmse:.3f}" in note
    assert f"R² = {r2:.2f}" in note
    assert "N = 3" in note


def test_custom_plot_independent_regression_line_and_statistics(monkeypatch):
    """Toggle line and statistics separately / 直線と統計量を独立に切り替える。"""
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {"d18O": [-0.3, -0.2], "dD": [-2., -1.]})
    next(x for x in app.checkbox if x.label == "Show unfiltered reference data").set_value(True)
    line = next(x for x in app.checkbox if x.label == "Regression line")
    stats = next(x for x in app.checkbox if x.label == "Show regression equation and statistics")
    assert not line.value and not stats.value
    stats.set_value(True)
    app.run(timeout=60)
    assert not app.exception
    fig = figures[-1]
    assert len(fig.axes[0].lines) == 0
    assert any("Reference (unfiltered):" in x.get_text() for x in fig.texts)
    assert any("Fit (plotted points):" in x.get_text() for x in fig.texts)
    next(x for x in app.checkbox if x.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    fig = figures[-1]
    assert len(fig.axes[0].lines) == 2
    assert not any("Reference (unfiltered):" in x.get_text() or "Fit (plotted points):" in x.get_text() for x in fig.texts)


def test_custom_plot_legend_positions_and_outside_export(monkeypatch):
    """Legend location and export / 凡例位置と画像出力を確認する。"""
    import io
    import streamlit as st
    from PIL import Image
    figures, images, extra_artists = [], [], []
    original_plot, original_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        extra_artists.append(kwargs.get("bbox_extra_artists"))
        return original_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if label == "Download image":
            images.append(data.getvalue())
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture_plot)
    monkeypatch.setattr(st, "download_button", capture_download)
    app = _run_page("35_Custom_Parameter_Plot.py", {"d18O": [-0.3, -0.2], "dD": [-2., -1.]})
    position = next(x for x in app.selectbox if x.label == "Legend position")
    assert position.value == "Upper left"
    assert position.options == ["Upper left", "Upper right", "Lower left", "Lower right", "Outside below"]
    position.set_value("Lower right")
    app.run(timeout=60)
    assert not app.exception
    assert figures[-1].axes[0].get_legend()._loc == 4
    next(x for x in app.selectbox if x.label == "Legend position").set_value("Outside below")
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    fig = figures[-1]
    legend = fig.axes[0].get_legend()
    assert extra_artists[-1] is None
    assert legend.get_in_layout()
    assert not any("Passing Matplotlib" in str(item.value) for item in app.warning)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    note = next(text for text in fig.texts if "Fit (plotted points):" in text.get_text())
    assert legend.get_window_extent(renderer).y0 > note.get_window_extent(renderer).y1
    assert legend.get_window_extent(renderer).y1 < fig.axes[0].xaxis.label.get_window_extent(renderer).y0
    assert Image.open(io.BytesIO(images[-1])).height > 0


def test_custom_plot_regression_excludes_missing_size(monkeypatch):
    """Regression uses plotted points / 描画点と回帰の対象を一致させる。"""
    import re
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, "pyplot", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "d18O": [-0.3, -0.2, -0.1], "dD": [-3., -1., 2.],
        "SizeTest": [1., None, 3.],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.selectbox if x.label == "Size by").set_value("SizeTest")
    next(x for x in app.checkbox if x.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    note = " ".join(x.get_text() for x in figures[-1].texts)
    assert re.search(r"N = 2\b", note)
    assert any("Filtered plot: 2 / 3 plotted" in str(x.value) for x in app.markdown)
    next(x for x in app.selectbox if x.label == "Size by").set_value("Fixed size")
    app.run(timeout=60)
    assert not app.exception
    note = " ".join(x.get_text() for x in figures[-1].texts)
    assert re.search(r"N = 3\b", note)
    assert any("Filtered plot: 3 / 3 plotted" in str(x.value) for x in app.markdown)


def test_custom_plot_hides_internal_overlap_provenance_columns_from_axes():
    """Custom Plot must not offer internal overlap row identifiers as axes.

    Custom Parameter Plotの軸候補には、内部用の重複監査来歴列を出さない。
    """
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {"d18O": [0.1, 0.2], "dD": [1.0, 2.0]},
    )

    x_axis = next(
        item for item in app.selectbox if item.label == "X axis"
    )
    assert envgeo_utils.OVERLAP_SOURCE_COLUMN not in x_axis.options
    assert envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN not in x_axis.options


def test_custom_plot_keeps_uploaded_rows_separate_when_file_has_dataset_column():
    """An uploaded Dataset column must not make its rows look bundled.

    アップロード表にDataset列があっても、Custom Plotで前景アップロード系列として扱う。
    """
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {
            "Dataset": ["Around Japan", "Around Japan"],
            "d18O": [0.1, 0.2],
            "dD": [1.0, 2.0],
        },
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    app.run(timeout=60)

    assert not app.exception
    assert any(
        "Uploaded overlay: 2 / 2 plotted" in value for value in _visible_text(app)
    )


def test_custom_plot_reports_missing_uploaded_axis_values():
    """Custom Plot should identify the unavailable selected upload axis.

    Custom Parameter Plotは、アップロード表で不足する選択軸を明示する。
    """
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {"d18O": [0.1, 0.2], "dD": [None, None]},
    )

    assert not app.exception
    assert any(
        "Selected values available in uploaded data" in value
        and "δ¹⁸O (‰): 2/2" in value
        and "δD (‰): 0/2" in value
        for value in _visible_text(app)
    )


def test_custom_plot_shows_locations_for_plotted_uploaded_rows():
    """Custom plot location map should accept selected uploaded coordinates.

    Custom Parameter Plotの地点地図が、選択済みアップロード行の座標を受け付けることを確認する。
    """
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {
            "Longitude_degE": [135.0, 136.0, 137.0],
            "Latitude_degN": [35.0, 36.0, 37.0],
            "Experimental_X": [1.0, 2.0, 3.0],
            "Experimental_Y": [10.0, 20.0, "missing"],
        },
    )
    next(item for item in app.sidebar.multiselect if item.label == "Choose datasets").set_value(
        ["Uploaded data"]
    )
    app.run(timeout=60)
    next(item for item in app.selectbox if item.label == "X axis").set_value(
        "Experimental_X"
    )
    next(item for item in app.selectbox if item.label == "Y axis").set_value(
        "Experimental_Y"
    )
    app.run(timeout=60)
    next(item for item in app.selectbox if item.label == "Color parameter").set_value(
        "Experimental_X"
    )
    app.run(timeout=60)

    assert not app.exception
    assert any(item.value == "Sampling Location Map" for item in app.subheader)
    # The location map uses common-filtered rows, not only rows valid for X/Y.
    # 地点地図はX/Y描画行だけでなく、共通フィルター後の座標有効行を示す。
    assert any("Uploaded locations: 3 / 3" in value for value in _visible_text(app))
    assert any("Map locations: 3 / 3 filtered rows (0 reference; 3 uploaded)" in value for value in _visible_text(app))
    assert any("including rows not shown in the scatter plot" in value for value in _visible_text(app))
    map_spec = json.loads(app.get("plotly_chart")[-1].proto.spec)
    trace_names = [trace.get("name") for trace in map_spec["data"]]
    assert trace_names.count("Uploaded data") == 1
    assert trace_names.count("Uploaded data outline") == 1
    # The coastline overlay is expected; no selected upload row may be drawn
    # again as a reference/base-data trace.
    # 海岸線traceは許容するが、アップロード行を参照・ベースtraceとして
    # 重ねて描画してはならない。
    data_trace_names = [
        name for name in trace_names if name != "_coastline_overlay"
    ]
    assert all(name and name.startswith("Uploaded data") for name in data_trace_names)
    assert any("colorscale" in trace.get("marker", {}) for trace in map_spec["data"])


def test_custom_plot_map_and_csv_when_no_scatter_points():
    """Keep valid locations when no XY-size pairs exist / 散布図が空でも地図とCSVを表示。"""
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136.], "Latitude_degN": [35., 36.],
        "d18O": [-0.3, -0.2], "dD": [None, -1.], "SizeTest": [1., None],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    app.run(timeout=60)
    next(x for x in app.selectbox if x.label == "Size by").set_value("SizeTest")
    app.run(timeout=60)
    assert not app.exception
    assert any("Filtered plot: 0 / 2 plotted" in x for x in _visible_text(app))
    assert any("Map locations: 2 / 2 filtered rows (0 reference; 2 uploaded)" in x for x in _visible_text(app))
    assert any("No valid data are available for the selected plot settings" in x for x in _visible_text(app))
    assert app.get("plotly_chart")
    assert any(x.label == "Filtered uploaded dataset (CSV)" for x in app.expander)


def test_custom_plot_map_counts_and_csv_exclusion_reasons(monkeypatch):
    """Compare map rows and separate CSV flags / 地図件数とCSV理由を照合する。"""
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("custom_parameter_plot_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136., 137., None], "Latitude_degN": [35., 36., 37., 38.],
        "d18O": [-0.3, -0.2, -0.1, 0.1], "dD": [-3., None, 2., 3.],
        "Depth_m": [0., 10., None, 20.], "ColorTest": [1., 2., 3., None],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.selectbox if x.label == "Color parameter").set_value("ColorTest")
    next(x for x in app.selectbox if x.label == "Size by").set_value("Depth_m")
    app.run(timeout=60)
    assert not app.exception
    assert any("Map locations: 3 / 4 filtered rows (0 reference; 3 uploaded)" in x for x in _visible_text(app))
    assert any("Filtered plot: 2 / 4 plotted" in x for x in _visible_text(app))
    up = exports["custom_parameter_plot_filtered_uploaded_csv"]
    assert up["Plotted"].tolist() == [True, False, False, True]
    assert "dD" in up.loc[1, "Plot exclusion reason"]
    assert "Depth_m" in up.loc[2, "Plot exclusion reason"]
    spec = json.loads(app.get("plotly_chart")[-1].proto.spec)
    outline = next(trace for trace in spec["data"] if trace.get("name") == "Uploaded data outline")
    assert len(outline["lat"]) == 3
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert any("Map locations: 3 / 4 filtered rows" in x for x in _visible_text(app))
    assert any("Filtered plot: 1 / 4 plotted" in x for x in _visible_text(app))
    up = exports["custom_parameter_plot_filtered_uploaded_csv"]
    assert up["Plotted"].tolist() == [True, False, False, False]
    assert "ColorTest" in up.loc[3, "Plot exclusion reason"]
    assert "hidden by plot settings" in up.loc[3, "Plot exclusion reason"]


def test_custom_plot_infinite_axis_and_size_match_csv(monkeypatch):
    """Exclude both signs of infinity / 正負の無限大をCSVでも除外する。"""
    import io
    import numpy as np
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("custom_parameter_plot_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "Longitude_degE": [135., 136., 137., 138., 139.],
        "Latitude_degN": [35., 36., 37., 38., 39.],
        "Experimental_X": [1., np.inf, -np.inf, 4., 5.],
        "Experimental_Y": [2., 3., 4., 5., 6.],
        "SizeTest": [1., 2., 3., np.inf, 4.],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.selectbox if x.label == "X axis").set_value("Experimental_X")
    next(x for x in app.selectbox if x.label == "Y axis").set_value("Experimental_Y")
    next(x for x in app.selectbox if x.label == "Size by").set_value("SizeTest")
    app.run(timeout=60)
    assert not app.exception
    up = exports["custom_parameter_plot_filtered_uploaded_csv"]
    assert up["Plotted"].tolist() == [True, False, False, False, True]
    assert "Experimental_X" in up.loc[1, "Plot exclusion reason"]
    assert "Experimental_X" in up.loc[2, "Plot exclusion reason"]
    assert "SizeTest" in up.loc[3, "Plot exclusion reason"]
    assert any("Filtered plot: 2 / 5 plotted" in x for x in _visible_text(app))


def test_custom_plot_infinite_colors_follow_missing_toggle(monkeypatch):
    """Treat infinite colors as missing / 無限大の色値を欠損値として扱う。"""
    import io
    import numpy as np
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get("key", "")
        if key.startswith("custom_parameter_plot_filtered_"):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", capture)
    app = _run_page("35_Custom_Parameter_Plot.py", {
        "d18O": [-0.3, -0.2, -0.1, 0.1], "dD": [-3., -1., 2., 3.],
        "ColorTest": [1., np.inf, -np.inf, 3.],
    })
    next(x for x in app.sidebar.multiselect if x.label == "Choose datasets").set_value(["Uploaded data"])
    next(x for x in app.selectbox if x.label == "Color parameter").set_value("ColorTest")
    app.run(timeout=60)
    assert not app.exception
    assert any("Filtered plot: 4 / 4 plotted" in x for x in _visible_text(app))
    next(x for x in app.checkbox if x.label == "Show uploaded points without ColorTest values").set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert any("Filtered plot: 2 / 4 plotted" in x for x in _visible_text(app))
    up = exports["custom_parameter_plot_filtered_uploaded_csv"]
    assert up["Plotted"].tolist() == [True, False, False, True]
    assert all("ColorTest" in up.loc[i, "Plot exclusion reason"] for i in (1, 2))


def test_custom_plot_regression_accepts_uploaded_only_selected_rows():
    app = _run_page(
        "35_Custom_Parameter_Plot.py",
        {"d18O": [0.1, 0.2], "dD": [1.0, 2.0]},
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    next(item for item in app.checkbox if item.label == "Regression line").set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)

    assert not app.exception
    assert not any(
        "Regression line was skipped" in value for value in _visible_text(app)
    )


def test_custom_plot_regression_note_below_axes_and_in_png(monkeypatch):
    """Place fit statistics below the plot / 近似式を図の下に表示する。"""
    import streamlit as st
    figures, images = [], []
    old_pyplot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return old_pyplot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if label == 'Download image':
            images.append(data.getvalue())
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('35_Custom_Parameter_Plot.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'd18O': [-0.3, -0.2], 'dD': [-2., -1.],
    })
    next(item for item in app.checkbox if item.label == 'Regression line').set_value(True)
    next(x for x in app.checkbox if x.label == "Show regression equation and statistics").set_value(True)
    app.run(timeout=60)
    assert not app.exception
    fig = figures[-1]
    note = next(text for text in fig.texts if 'Fit (plotted points):' in text.get_text())
    assert 'N = ' in note.get_text()
    assert note.get_position()[1] < fig.axes[0].get_position().y0
    assert images[-1].startswith(b'\x89PNG\r\n\x1a\n')


def test_custom_plot_embedded_mode_uses_integrated_upload_owner():
    app = _app_test().from_file(
        str(ROOT / "pages" / "35_Custom_Parameter_Plot.py")
    )
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = (
        envgeo_utils.prepare_uploaded_data(
            pd.DataFrame({"d18O": [0.1], "dD": [1.0]})
        )
    )
    app.session_state[envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY] = (
        "35_Custom_Parameter_Plot.py"
    )
    app.run(timeout=45)

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data overlay" not in expander_labels
    assert "Uploaded data columns" in expander_labels


def test_vertical_section_includes_selected_uploaded_subdataset_in_interpolation():
    app = _run_page(
        "53_Vertical_Section_Visualizer.py",
        {
            "Longitude_degE": [124.249483, 144.003],
            "Latitude_degN": [30.500233, 42.573483],
            "Depth_m": [10.0, 20.0],
            "d18O": [0.1, 0.2],
        },
    )
    next(item for item in app.radio if item.label == "A-B input").set_value(
        "Manual"
    )
    app.run(timeout=60)
    endpoint_values = {
        "A lat": 30.500233,
        "A lon": 124.249483,
        "B lat": 42.573483,
        "B lon": 144.003,
    }
    for label, value in endpoint_values.items():
        next(
            item for item in app.number_input if item.label == label
        ).set_value(value)
    app.run(timeout=60)

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data columns" in expander_labels
    assert "Uploaded marker style" in expander_labels
    assert "Uploaded data quality check" in expander_labels
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.value
    text = "\n".join(_visible_text(app))
    assert "2 uploaded" in text
    assert "Uploaded: Filtered 2 → Required values and month setting 2 → In corridor 2." in text
    assert "Uploaded points are included in interpolation." in text
    assert "Uploaded section overlay: 2 / 2" in text
    assert any(item.label == "Colormap" for item in app.selectbox)
    assert {"Colorbar thickness", "Colorbar length"}.issubset(
        {item.label for item in app.number_input}
    )
    assert len(app.get("plotly_chart")) >= 3


def test_vertical_section_accepts_uploaded_subdataset_without_reference_rows():
    app = _run_page(
        "53_Vertical_Section_Visualizer.py",
        {
            "Longitude_degE": [135.0, 136.0],
            "Latitude_degN": [35.0, 36.0],
            "Depth_m": [10.0, 20.0],
            "d18O": [0.1, 0.2],
        },
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    next(item for item in app.radio if item.label == "Section mode").set_value(
        "Axis-based"
    )
    app.run(timeout=60)

    assert not app.exception
    assert not any("no data found" in str(item.value).lower() for item in app.warning)
    text = "\n".join(_visible_text(app))
    assert "2 interpolation candidates (0 reference; 2 uploaded)" in text
    assert "Uploaded: Filtered 2 → Required values and month setting 2 → In section 2." in text
    assert "section has insufficient data for interpolation" in text


def test_vertical_section_colorbar_uses_neat_horizontal_ticks():
    vertical_section = _vertical_section_module()
    tickvals, ticktext = vertical_section.build_neat_colorbar_ticks(
        -5.0,
        2.0,
        5,
    )
    colorbar = vertical_section.build_section_colorbar(
        "d18O",
        -5.0,
        2.0,
        70,
        20,
        11,
        5,
    )

    assert tickvals == [-4.0, -2.0, 0.0, 2.0]
    assert ticktext == ["-4.0", "-2.0", "0.0", "2.0"]
    assert colorbar["tickangle"] == 0
    assert colorbar["len"] == 0.7
    assert colorbar["thickness"] == 20


def test_vertical_section_draws_uploaded_trace_last():
    vertical_section = _vertical_section_module()
    points = pd.DataFrame(
        {
            "SectionDistance_km": [0.0, 1.0],
            "Depth_m": [10.0, 20.0],
            "d18O": [0.1, 0.2],
            "Longitude_degE": [135.0, 136.0],
            "Latitude_degN": [35.0, 36.0],
            "CrossTrack_km": [0.0, 0.0],
        }
    )
    style = {
        "size": 36,
        "marker": "Diamond",
        "alpha": 1.0,
        "outline_color": "#000000",
        "outline_width": 1.0,
        "color_mode": "Single color",
        "color": "#ff0000",
    }

    figure = vertical_section.create_section_plot(
        z_grid=[[0.1, 0.2], [0.1, 0.2]],
        xi=[0.0, 1.0],
        yi=[0.0, 20.0],
        df_points=points,
        target_col="d18O",
        z_min=-1.0,
        z_max=1.0,
        uploaded_points=points,
        uploaded_style=style,
    )

    assert figure.data[-1].name == "Uploaded data"


def test_vertical_section_sidebar_uses_shared_upload_and_filter_layout():
    app = _app_test().from_file(
        str(ROOT / "pages" / "53_Vertical_Section_Visualizer.py")
    )
    app.run(timeout=60)

    assert not app.exception
    data_source_radio = next(
        item for item in app.radio if item.label == "Select Data Source:"
    )
    assert data_source_radio.proto.horizontal
    sidebar_expanders = [item.label for item in app.sidebar.expander]
    # Restore comes first, followed by the shared upload controls.
    # 復元欄の後に共通アップロード欄が並ぶことを確認する。
    assert sidebar_expanders[:4] == [
        "Restore vertical section settings (JSON)",
        "Uploaded data overlay",
        "Uploaded data columns",
        "Uploaded marker style",
    ]
    assert "Uploaded data" not in sidebar_expanders
    assert [item.value for item in app.sidebar.subheader] == ["Load settings", "Uploaded data"]
    assert [item.value for item in app.sidebar.header] == ["Data filtering"]
    assert "Missing-value handling" in sidebar_expanders
    policy = next(item for item in app.sidebar.radio if item.label == "Unknown filter values")
    assert policy.value == envgeo_utils.MISSING_FILTER_INCLUDE
    assert [item.label for item in app.sidebar.multiselect] == [
        "Choose datasets",
        "Reference",
        "Cruise / Area / Transect",
        "Fields for the missing-value policy",
    ]
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.options
    assert any(
        item.label == "Area filter preset" for item in app.sidebar.selectbox
    )
    assert any(
        item.label == "Month" for item in app.sidebar.get("button_group")
    )
    assert [item.label for item in app.sidebar.button] == [
        "Apply settings",
        "Apply settings!",
    ]


def test_vertical_section_embedded_mode_uses_integrated_upload_owner():
    app = _app_test().from_file(
        str(ROOT / "pages" / "53_Vertical_Section_Visualizer.py")
    )
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = (
        envgeo_utils.prepare_uploaded_data(
            pd.DataFrame(
                {
                    "Longitude_degE": [135.0],
                    "Latitude_degN": [35.0],
                    "Depth_m": [10.0],
                    "d18O": [0.1],
                }
            )
        )
    )
    app.session_state[envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY] = (
        "53_Vertical_Section_Visualizer.py"
    )
    app.run(timeout=60)

    assert not app.exception
    expander_labels = [item.label for item in app.expander]
    assert "Uploaded data overlay" not in expander_labels
    assert "Uploaded data columns" in expander_labels
    dataset_selector = next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    )
    assert "Uploaded data" in dataset_selector.value


def test_bering_sea_area_preset_filters_by_or_condition_end_to_end():
    # Regression test for the Bering Sea Data-filtering bug: selecting the
    # "Bering Sea" area preset used to leave the Longitude slider at the
    # full data range (a single range slider cannot express a span
    # crossing the antimeridian), so North Atlantic points at the same
    # latitude leaked through. Two Bering Sea points (one on each arm of
    # the dateline) must survive; a same-latitude North America point and
    # a same-latitude North Atlantic point must not.
    app = _run_page(
        "53_Vertical_Section_Visualizer.py",
        {
            "Longitude_degE": [170.0, -170.0, -150.0, -30.0],
            "Latitude_degN": [55.0, 55.1, 55.2, 55.3],
            "Depth_m": [10.0, 10.0, 10.0, 10.0],
            "d18O": [0.1, 0.1, 0.1, 0.1],
        },
    )
    next(
        item for item in app.sidebar.multiselect if item.label == "Choose datasets"
    ).set_value(["Uploaded data"])
    next(
        item for item in app.sidebar.selectbox if item.label == "Area filter preset"
    ).set_value("Bering Sea")
    app.run(timeout=60)

    assert not app.exception
    visible = [str(item.value) for item in app.markdown]
    assert any("2 data found" in text for text in visible), visible


@pytest.mark.parametrize('region', ['Sea of Japan', 'Southern Ocean - Indian sector'])
def test_area_preset_without_overlap_does_not_return_all_data(region):
    """Exclude unrelated regions / 対象外の地域で全データが残らないことを確認する。"""
    app = _run_page('53_Vertical_Section_Visualizer.py', {
        'Longitude_degE': [140.0, 141.0], 'Latitude_degN': [20.0, 21.0],
        'Depth_m': [10.0, 20.0], 'd18O': [0.1, 0.2],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value(region)
    app.run(timeout=60)
    assert not app.exception
    assert any('no data found' in str(item.value).lower() for item in app.warning)


# ---------------------------------------------------------------------------
# Tests for the robust _valid_coords_df coordinate guard (pages 31, 34, 37)
# ---------------------------------------------------------------------------
_MAP_PAGES = [
    "31_Salinity-d18O_Relationship.py",
    "34_T-S_diagram.py",
    "37_Depth_Profile.py",
]
_MAP_PAGE_IDS = ["p31", "p34", "p37"]

_INFO_MSG = (
    "Map view is unavailable because the selected data contain no valid "
    "latitude/longitude coordinates."
)


def test_ts_map_excludes_invalid_uploaded_longitudes():
    app = _run_page("34_T-S_diagram.py", {
        "Longitude_degE": [135.0, 136.0, float("inf"), float("-inf"), 361.0],
        "Latitude_degN": [35.0] * 5,
        "Salinity": [34.0] * 5,
        "Temperature_degC": [10.0] * 5,
    })
    assert not app.exception
    assert any("Uploaded locations: 2 / 5 plotted on the map." in text
               for text in _visible_text(app))


def _base_row():
    """Minimal row with required columns so non-map analyses run."""
    return {
        "Salinity": [35.0],
        "d18O": [-0.5],
        "Temperature_degC": [10.0],
        "Depth_m": [100.0],
    }


def _run_page_uploaded_only(page_name, data, timeout=60):
    """Run a page with uploaded data only (EnvGeo reference data excluded)."""
    app = _run_page(page_name, data)
    try:
        next(
            item for item in app.sidebar.multiselect
            if item.label == "Choose datasets"
        ).set_value(["Uploaded data"])
    except StopIteration:
        pass  # page may not have this widget; proceed as-is
    app.run(timeout=timeout)
    return app


@pytest.mark.parametrize("page_name", _MAP_PAGES, ids=_MAP_PAGE_IDS)
def test_map_degrades_when_only_latitude_present(page_name):
    """Lat-only (no lon): page must not raise an exception.

    The map info message is not required because some pages (e.g. p31, p37)
    may degrade and call st.stop() before reaching the map section when the
    uploaded data lacks a required column, so the info message may never be
    rendered.
    """
    data = _base_row()
    data["Latitude_degN"] = [35.0]
    # Longitude_degE intentionally absent
    app = _run_page_uploaded_only(page_name, data)
    assert not app.exception


@pytest.mark.parametrize("page_name", _MAP_PAGES, ids=_MAP_PAGE_IDS)
def test_map_degrades_when_only_longitude_present(page_name):
    """Lon-only (no lat): page must not raise an exception.

    Same caveat as test_map_degrades_when_only_latitude_present — info
    message is not required because the page may stop before the map section.
    """
    data = _base_row()
    data["Longitude_degE"] = [135.0]
    # Latitude_degN intentionally absent
    app = _run_page_uploaded_only(page_name, data)
    assert not app.exception


@pytest.mark.parametrize("page_name", _MAP_PAGES, ids=_MAP_PAGE_IDS)
def test_map_degrades_when_coords_are_non_numeric_strings(page_name):
    """Non-numeric lat/lon: page must not raise an exception.

    pd.to_numeric coerces the strings to NaN so the guard correctly treats
    them as invalid, but the info message is not required (page may stop
    earlier for unrelated reasons).
    """
    data = _base_row()
    data["Latitude_degN"] = ["north"]
    data["Longitude_degE"] = ["east"]
    app = _run_page_uploaded_only(page_name, data)
    assert not app.exception


@pytest.mark.parametrize("page_name", _MAP_PAGES, ids=_MAP_PAGE_IDS)
def test_map_degrades_when_all_coords_out_of_range(page_name):
    """Out-of-range coords only (lat=999, lon=999): page must not raise an exception.

    Info message is not required — the page may stop before the map section.
    """
    data = _base_row()
    data["Latitude_degN"] = [999.0]
    data["Longitude_degE"] = [999.0]
    app = _run_page_uploaded_only(page_name, data)
    assert not app.exception


@pytest.mark.parametrize("page_name", _MAP_PAGES, ids=_MAP_PAGE_IDS)
def test_map_renders_when_one_valid_row_exists(page_name):
    """One valid row + one NaN row + one out-of-range row: map must render."""
    data = {
        "Latitude_degN": [35.0, None, 999.0],
        "Longitude_degE": [135.0, None, 999.0],
        "Salinity": [35.0, 34.5, 33.0],
        "d18O": [-0.5, -0.3, -0.1],
        "Temperature_degC": [10.0, 12.0, 15.0],
        "Depth_m": [100.0, 50.0, 10.0],
    }
    app = _run_page_uploaded_only(page_name, data)
    if page_name == "37_Depth_Profile.py":
        assert any("No profiles or points are available for the map" in t for t in _visible_text(app))
        next(item for item in app.checkbox if item.label == "Show points without connecting lines").check()
        app.run(timeout=60)
    assert not app.exception
    # The info message must NOT appear when a valid row exists
    assert not any(_INFO_MSG in t for t in _visible_text(app)), _visible_text(app)
    # At least one Plotly map figure must have been rendered
    assert len(app.get("plotly_chart")) >= 1, "Expected at least one plotly_chart"


@pytest.mark.usefixtures("direct_mapping_observation_csv_for_data_tests")
def test_mapping_upload_only_color_preserves_reference_and_csv(monkeypatch):
    """Use uploaded values for color while keeping reference points / 独自列の色分けでも同梱地点を保持する。"""
    import io
    import streamlit as st
    figures, exports = [], {}
    old_chart, old_download = st.plotly_chart, st.download_button

    def capture_chart(fig, *args, **kwargs):
        if str(kwargs.get('key', '')).startswith('parameter_map_'):
            figures.append(fig)
        return old_chart(fig, *args, **kwargs)

    def capture_download(label, data, *args, **kwargs):
        if str(kwargs.get('key', '')).startswith('isotope_hydrographic_map_filtered_'):
            exports[kwargs['key']] = pd.read_csv(io.BytesIO(data()))
        return old_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'plotly_chart', capture_chart)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [0., 5., 10.], 'Salinity': [33., 34., 34.5],
        'd18O': [-0.5, -0.2, -0.1], 'Year': [2020] * 3, 'Month': [6] * 3,
        '独自値': [0.2, 1.3, None], 'Label': ['a', 'b', 'c'],
    }, open_sampling_map=True)
    selector = next(x for x in app.sidebar.selectbox if x.label == 'Uploaded column for color mapping')
    assert '独自値' in selector.options and 'Label' not in selector.options
    selector.set_value('独自値')
    app.run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Mapped parameter').set_value('Uploaded: 独自値')
    app.run(timeout=90)
    assert not app.exception
    assert any(t.name == 'Reference data' and t.marker.color == '#8C8C8C' for t in figures[-1].data)
    assert any(t.name == 'Uploaded data' and t.marker.showscale for t in figures[-1].data)
    assert figures[-1].layout.showlegend is True
    assert any(t.name == 'Uploaded data' and t.marker.showscale and t.marker.colorbar.x == 0.98 for t in figures[-1].data)
    assert any(t.name == 'Uploaded data (no color value)' for t in figures[-1].data)
    assert exports and all('__mapping_upload_color' not in df for df in exports.values())
    import re
    def check_counts():
        reference_csv = exports['isotope_hydrographic_map_filtered_reference_csv']
        uploaded_csv = exports['isotope_hydrographic_map_filtered_uploaded_csv']
        total = len(reference_csv) + len(uploaded_csv)
        plotted = int(reference_csv['Plotted'].sum() + uploaded_csv['Plotted'].sum())
        captions = [x.value for x in app.markdown]
        match = next(re.search(r'Filtered plot: ([\d,]+) / ([\d,]+) plotted', text) for text in captions if 'Filtered plot:' in text)
        assert int(match[1].replace(',', '')) == plotted
        assert int(match[2].replace(',', '')) == total
        assert any(f"Uploaded overlay: {int(uploaded_csv['Plotted'].sum()):,} / {len(uploaded_csv):,}" in text for text in captions)
    check_counts()
    next(x for x in app.checkbox if x.label == 'Show uploaded points without 独自値 values').set_value(False)
    app.run(timeout=90)
    assert not app.exception
    upload_csv = exports['isotope_hydrographic_map_filtered_uploaded_csv']
    assert int(upload_csv['Plotted'].sum()) == 2
    assert '独自値' in upload_csv['Plot exclusion reason'].fillna('').iloc[2]
    check_counts()
    # A region change must not re-enable missing-value points.
    # 地域切替によって欠損地点が再表示されないことを確認する。
    next(x for x in app.selectbox if x.label == 'Region preset').set_value('Sea of Japan')
    app.run(timeout=90)
    assert not app.exception
    assert not next(x for x in app.checkbox if x.label == 'Show uploaded points without 独自値 values').value
    check_counts()
    next(x for x in app.checkbox if x.label == 'Show uploaded points without 独自値 values').set_value(True)
    app.run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Region preset').set_value('Dataset default')
    app.run(timeout=90)
    assert not app.exception
    assert next(x for x in app.checkbox if x.label == 'Show uploaded points without 独自値 values').value
    check_counts()
    next(x for x in app.radio if x.label == 'Map type').set_value('Contour Map')
    app.run(timeout=90)
    assert not app.exception
    assert 'Uploaded: 独自値' not in next(x for x in app.selectbox if x.label == 'Mapped parameter').options


def test_mapping_upload_color_input_precision():
    """Keep narrow uploaded ranges distinguishable / 狭い色範囲でも入力値を区別する。"""
    path = ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"
    spec = importlib.util.spec_from_file_location("mapping_precision_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for bounds in [(0.001, 0.002), (0.000001, 0.000002), (1e-15, 2e-15)]:
        step, fmt = module.upload_color_input_format(bounds)
        assert 0 < step < bounds[1] - bounds[0]
        assert fmt % bounds[0] != fmt % bounds[1]
    assert module.upload_color_input_format((0.2, 1.3)) == (0.01, "%.2f")


@pytest.mark.parametrize("values, expected_format, expected_step", [([0.001, 0.002], "%.4f", 0.0001), ([1e-15, 2e-15], "%.6e", 1e-16)])
def test_mapping_tiny_uploaded_color_range(values, expected_format, expected_step):
    """Render small values in the actual controls / 小さな値を入力欄で表示する。"""
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Salinity': [33., 34.], 'd18O': [-0.5, -0.2],
        'Year': [2020, 2020], 'Month': [6, 6], 'tiny': values,
    })
    next(x for x in app.sidebar.selectbox if x.label == 'Uploaded column for color mapping').set_value('tiny')
    app.run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Mapped parameter').set_value('Uploaded: tiny')
    app.run(timeout=90)
    assert not app.exception
    lo = next(x for x in app.number_input if x.label == 'Color minimum')
    hi = next(x for x in app.number_input if x.label == 'Color maximum')
    assert lo.value == pytest.approx(values[0])
    assert hi.value == pytest.approx(values[1])
    assert lo.proto.format == expected_format
    assert lo.proto.step == pytest.approx(expected_step)


def test_mapping_constant_upload_color_range():
    """Constant values receive a nonzero color range / 同一値でも色範囲を確保する。"""
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Salinity': [33., 34.], 'd18O': [-0.5, -0.2],
        'Year': [2020, 2020], 'Month': [6, 6], 'constant': [0.001, 0.001],
    })
    next(x for x in app.sidebar.selectbox if x.label == 'Uploaded column for color mapping').set_value('constant')
    app.run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Mapped parameter').set_value('Uploaded: constant')
    app.run(timeout=90)
    assert not app.exception
    lo = next(x.value for x in app.number_input if x.label == 'Color minimum')
    hi = next(x.value for x in app.number_input if x.label == 'Color maximum')
    assert lo < 0.001 < hi


def test_mapping_filter_dateline_initial_view_and_manual_override(monkeypatch):
    """Link dateline filters to both maps / 日付変更線のフィルターを両地図に連動する。"""
    import streamlit as st
    maps = []
    original = st.plotly_chart

    def capture(fig, *args, **kwargs):
        if hasattr(fig.layout, 'mapbox') and fig.layout.mapbox.center.lon is not None:
            maps.append(fig)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(st, 'plotly_chart', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [170., -170., -150.], 'Latitude_degN': [55., 55.1, 55.2],
        'Depth_m': [10., 20., 30.], 'Salinity': [33., 34., 34.5],
        'd18O': [-0.5, -0.2, -0.1], 'Year': [2020] * 3, 'Month': [6] * 3,
    }, open_sampling_map=True)
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value('Bering Sea')
    app.run(timeout=90)
    assert not app.exception
    assert next(x for x in app.radio if 'Map center' in x.label).value == 'Pacific (180°)'
    assert next(x for x in app.selectbox if x.label == 'Region preset').value == 'Bering Sea'
    assert maps[-1].layout.mapbox.center.lon == pytest.approx(179.0)
    next(x for x in app.radio if 'Map center' in x.label).set_value('Atlantic (0°)')
    app.run(timeout=90)
    assert next(x for x in app.radio if 'Map center' in x.label).value == 'Atlantic (0°)'
    next(x for x in app.sidebar.selectbox if x.label == 'Area filter preset').set_value('Global')
    app.run(timeout=90)
    assert not app.exception
    assert next(x for x in app.radio if 'Map center' in x.label).value == 'Atlantic (0°)'
    assert next(x for x in app.selectbox if x.label == 'Region preset').value == 'Global'
    assert maps[-1].layout.mapbox.center.lon == 0.0
    assert maps[-1].layout.mapbox.zoom == 0.0


def test_mapping_location_view_fits_reference_and_upload_across_dateline():
    """Fit all displayed coordinates instead of forcing a Japan-centered view."""
    pytest.importorskip('cartopy')
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [-170.], 'Latitude_degN': [40.], 'd18O': [-0.2],
    }, open_sampling_map=True)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    traces = [trace for trace in fig['data'] if trace.get('name') in ('Reference data', 'Uploaded data')]
    coordinates = pd.DataFrame({
        'Longitude_degE': [lon for trace in traces for lon in trace['lon']],
        'Latitude_degN': [lat for trace in traces for lat in trace['lat']],
    })
    lat, lon, zoom = envgeo_utils.sampling_map_view(coordinates)
    assert fig['layout']['mapbox']['center']['lon'] == pytest.approx(lon)
    assert fig['layout']['mapbox']['center']['lat'] == pytest.approx(lat)
    assert fig['layout']['mapbox']['zoom'] == pytest.approx(max(0., zoom - 1.))


def test_mapping_region_preset_selects_center_at_seams():
    """Switch center only for split regions / 地域が分断される場合だけ中心を切り替える。"""
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [10., 20., 30.], 'Salinity': [33., 34., 34.5],
        'd18O': [-0.5, -0.2, -0.1], 'Year': [2020] * 3, 'Month': [6] * 3,
    })
    region = lambda: next(x for x in app.selectbox if x.label == 'Region preset')
    center = lambda: next(x for x in app.radio if 'Map center' in x.label)
    center().set_value('Atlantic (0°)')
    app.run(timeout=90)
    region().set_value('North Pacific')
    app.run(timeout=90)
    assert not app.exception
    assert center().value == 'Pacific (180°)'
    assert next(x for x in app.slider if x.label == 'Map Longitude').value == (120, 240)
    region().set_value('North Atlantic')
    app.run(timeout=90)
    assert not app.exception
    assert center().value == 'Atlantic (0°)'
    assert next(x for x in app.slider if x.label == 'Map Longitude').value == (-85, 20)
    for name, longitude, latitude, expected_center in [
        ('Indo-Pacific', (20, 290), (-45, 35), 'Pacific (180°)'),
        ('Southern Ocean - Indian sector', (20, 150), (-80, -40), 'Pacific (180°)'),
        ('Arctic Ocean', (0, 360), (65, 90), 'Pacific (180°)'),
    ]:
        region().set_value(name)
        app.run(timeout=90)
        assert not app.exception
        assert center().value == expected_center
        assert next(x for x in app.slider if x.label == 'Map Longitude').value == longitude
        assert next(x for x in app.slider if x.label == 'Map Latitude').value == latitude
    center().set_value('Atlantic (0°)')
    app.run(timeout=90)
    assert center().value == 'Atlantic (0°)'


def test_mapping_grid_tick_controls_scatter_and_contour(monkeypatch):
    """Apply geographic tick controls to both maps / 両方の地図で経緯度の目盛り設定を確認する。"""
    import streamlit as st
    from cartopy.mpl.gridliner import Gridliner
    from matplotlib.ticker import FixedLocator
    figures = []
    original = st.pyplot

    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(st, 'pyplot', capture)
    app = _run_page('32_Isotope_Hydrographic_Mapping.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [10., 20., 30.], 'Salinity': [33., 34., 34.5],
        'd18O': [-0.5, -0.2, -0.1], 'Year': [2020] * 3, 'Month': [6] * 3,
    })
    for label, value in [('Longitude grid spacing (°)', 30.0), ('Latitude grid spacing (°)', 10.0), ('Map tick font size', 11)]:
        next(item for item in app.number_input if item.label == label).set_value(value)
    app.run(timeout=90)
    assert not app.exception
    for map_type in ['Scatter Map', 'Contour Map']:
        if map_type == 'Contour Map':
            next(item for item in app.radio if item.label == 'Map type').set_value(map_type)
            app.run(timeout=90)
            assert not app.exception
        grid = next(artist for artist in figures[-1].axes[0].get_children() if isinstance(artist, Gridliner))
        assert isinstance(grid.xlocator, FixedLocator)
        assert isinstance(grid.ylocator, FixedLocator)
        assert all(value in grid.xlocator.locs for value in [-180, -150, 120, 150, 180])
        assert all(value in grid.ylocator.locs for value in [0, 10, 20, 30])
        assert grid.xlabel_style['size'] == grid.ylabel_style['size'] == 11


def test_depth_profile_global_inference_unified_switch():
    """A single default-on control toggles both supported Global sources.

    Globalの共通設定で対応する両データセットを切り替える。
    """
    app = _app_test().from_file(str(ROOT / 'pages' / '37_Depth_Profile.py'))
    app.run(timeout=90)
    next(x for x in app.radio if x.label == 'Data source (see Home > About):').set_value(envgeo_utils.data_source_GLOBAL)
    app.run(timeout=120)
    assert not app.exception
    matches = [x for x in app.checkbox if x.label == 'Show inferred bundled profiles']
    assert len(matches) == 1 and matches[0].value is True
    assert not any(x.label in ('Show inferred NASA GISS profiles', 'Show inferred CoralHydro2k profiles') for x in app.checkbox)
    matches[0].set_value(False)
    app.run(timeout=120)
    assert not app.exception
    assert next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles').value is False
    assert not any('Profile lines may be inferred' in text for text in _visible_text(app))


def test_depth_profile_numeric_axis_ranges(monkeypatch, direct_settings_download_for_existing_tests):
    """Check defaults, precise inputs, and invalid limits.

    初期値・細かい指定・上下限エラーを確認する。
    """
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture)
    downloads = {}
    maps = []
    original_download = st.download_button
    original_map = st.plotly_chart
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') in ('depth_profile_settings_json', 'depth_profile_filtered_uploaded_csv'):
            downloads[kwargs['key']] = data
        return original_download(label, data, *args, **kwargs)
    def capture_map(fig, *args, **kwargs):
        maps.append(fig)
        return original_map(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(st, 'plotly_chart', capture_map)
    app = _run_page('37_Depth_Profile.py', {
        'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
        'Cruise': ['A', 'A'], 'Depth_m': [0., 100.], 'd18O': [-.5, -.2],
    })
    assert not app.exception
    def field(label):
        return next(item for item in app.number_input if item.label == label)
    assert [field(x).value for x in ('Depth minimum (m)', 'Depth maximum (m)', 'X-axis minimum', 'X-axis maximum')] == [0, 500, -1.4, 0.6]
    field('Depth maximum (m)').set_value(125)
    field('X-axis minimum').set_value(-1.35)
    app.run(timeout=60)
    assert not app.exception
    assert field('Depth maximum (m)').value == 125
    assert field('X-axis minimum').value == -1.35
    assert figures[-1].axes[0].get_ylim() == (125., 0.)
    assert figures[-1].axes[0].get_xlim() == (-1.35, 0.6)
    prior_figures = len(figures)
    prior_maps = len(maps)
    field('X-axis minimum').set_value(2.0)
    app.run(timeout=60)
    assert not app.exception
    assert any('minimum must be less than the maximum' in str(item.value) for item in app.warning)
    assert field('X-axis maximum').value == 0.6
    assert len(figures) == prior_figures
    assert len(maps) > prior_maps
    assert any('profile figure cannot be drawn' in str(item.value) for item in app.warning)
    assert any(item.value == 'Filtered Datasets (CSV Download)' for item in app.subheader)
    assert any(item.value == 'Save profile settings' for item in app.subheader)
    assert 'depth_profile_filtered_uploaded_csv' in downloads
    saved = json.loads(downloads['depth_profile_settings_json'])
    assert saved['display']['x_limits'] == [-1.4, 0.6]
    assert saved['display']['depth_limits_m'] == [0, 125]
    assert any('JSON will use the default range' in str(item.value) for item in app.warning)
    field('X-axis minimum').set_value(-1.35)
    field('Depth maximum (m)').set_value(0)
    app.run(timeout=60)
    assert not app.exception
    saved = json.loads(downloads['depth_profile_settings_json'])
    assert saved['display']['x_limits'] == [-1.35, 0.6]
    assert saved['display']['depth_limits_m'] == [0, 500]
    field('Depth maximum (m)').set_value(125)
    app.run(timeout=60)
    assert not app.exception
    assert len(figures) > prior_figures
    assert not any('profile figure cannot be drawn' in str(item.value) for item in app.warning)


def test_depth_profile_around_japan_inference_switch_matches_reference_csv(monkeypatch):
    """Around Japan inference changes the same rows in count and CSV.

    Around Japanの推定線切替と参照CSVの描画状態を照合する。
    """
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_filtered_reference_csv':
            exports['reference'] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _app_test().from_file(str(ROOT / 'pages' / '37_Depth_Profile.py'))
    app.run(timeout=90)
    next(x for x in app.radio if x.label == 'Data source (see Home > About):').set_value(envgeo_utils.data_source_AROUND_JAPAN)
    app.run(timeout=120)
    assert not app.exception
    toggle = next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles')
    assert toggle.value is True
    on = exports['reference']['Plotted'].sum()
    toggle.set_value(False)
    app.run(timeout=120)
    assert not app.exception
    points = next(x for x in app.checkbox if x.label == 'Show points without connecting lines')
    assert points.value is True
    shown = exports['reference']['Plotted'].sum()
    assert shown >= on
    assert any(f'Selected profile: {shown:,} /' in text for text in _visible_text(app))
    assert any('Map profiles and points:' in text for text in _visible_text(app))
    points.set_value(False).run(timeout=120)
    assert not app.exception
    off = exports['reference']['Plotted'].sum()
    assert on > off
    assert any(f'Selected profile: {off:,} /' in text for text in _visible_text(app))
    assert any('Inferred bundled profiles and unconnected points are off' in text for text in _visible_text(app))
    assert next(x for x in app.checkbox if x.label == 'Show points without connecting lines').value is False
    next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles').set_value(True).run(timeout=120)
    assert next(x for x in app.checkbox if x.label == 'Show points without connecting lines').value is False


def test_depth_profile_title_legend_switches_and_png(monkeypatch):
    """Check independent title and legend switches in plot and PNG.

    タイトルと凡例の独立切替が図とPNGに反映されることを確認する。
    """
    import io
    import streamlit as st
    from PIL import Image
    figures, images = [], []
    old_plot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        if fig._suptitle is not None:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            assert 'Filter: Lon:' in fig._suptitle.get_text()
            assert fig._suptitle.get_window_extent(renderer).y0 > fig.axes[0].get_window_extent(renderer).y1
        figures.append((fig._suptitle is not None, fig.axes[0].get_legend() is not None))
        return old_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if label == 'Download image':
            images.append(Image.open(io.BytesIO(data.getvalue())).convert('RGB').copy())
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
        'Cruise': ['A', 'A'], 'Depth_m': [0., 100.], 'd18O': [-.5, -.2],
    })
    assert not app.exception and figures[-1] == (True, True)
    title = next(x for x in app.checkbox if x.label == 'Show figure title')
    legend = next(x for x in app.checkbox if x.label == 'Show legend')
    assert title.value and legend.value
    title.set_value(False)
    app.run(timeout=60)
    assert not app.exception and figures[-1] == (False, True)
    legend = next(x for x in app.checkbox if x.label == 'Show legend')
    legend.set_value(False)
    app.run(timeout=60)
    assert not app.exception and figures[-1] == (False, False)
    title = next(x for x in app.checkbox if x.label == 'Show figure title')
    title.set_value(True)
    app.run(timeout=60)
    assert not app.exception and figures[-1] == (True, False)
    assert len(images) == 4 and all(image.width > 0 and image.height > 0 for image in images)
    assert images[0].tobytes() != images[1].tobytes()
    assert images[1].tobytes() != images[2].tobytes()


def test_depth_profile_legend_positions_and_export(monkeypatch):
    """Check corners and an unclipped below-figure legend.

    四隅と図の下の凡例、および画像の余白を確認する。
    """
    import io
    import streamlit as st
    from PIL import Image
    observed, pngs, legend_sizes = [], [], []
    old_plot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = fig.axes[0].get_legend()
        if legend is not None:
            legend_sizes.append(legend.get_texts()[0].get_fontsize())
            bbox = legend.get_window_extent(renderer)
            xlabel = fig.axes[0].xaxis.label.get_window_extent(renderer)
            observed.append((legend._loc, bbox.x0, bbox.y0, bbox.x1, bbox.y1, fig.bbox.width, fig.bbox.height, xlabel.y0))
        return old_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if label == 'Download image':
            pngs.append(Image.open(io.BytesIO(data.getvalue())).size)
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
        'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
        'Cruise': ['A', 'A'], 'Depth_m': [0., 100.], 'd18O': [-.5, -.2],
    })
    assert not app.exception
    select = next(x for x in app.selectbox if x.label == 'Legend position')
    assert select.value == 'Automatic'
    assert next(x for x in app.number_input if x.label == 'Legend font size').value == 16
    next(x for x in app.number_input if x.label == 'Tick font size').set_value(11)
    app.run(timeout=60)
    assert not app.exception and legend_sizes[-1] == 16
    next(x for x in app.number_input if x.label == 'Legend font size').set_value(12)
    app.run(timeout=60)
    assert not app.exception and legend_sizes[-1] == 12
    for label, location in [('Upper left', 2), ('Upper right', 1), ('Lower left', 3), ('Lower right', 4)]:
        next(x for x in app.selectbox if x.label == 'Legend position').set_value(label)
        app.run(timeout=60)
        assert not app.exception and observed[-1][0] == location
    next(x for x in app.selectbox if x.label == 'Legend position').set_value('Outside below')
    app.run(timeout=60)
    assert not app.exception
    _, x0, y0, x1, y1, width, height, xlabel_y0 = observed[-1]
    assert legend_sizes[-1] == 12
    assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 < xlabel_y0
    assert pngs[-1][1] > pngs[0][1]


def test_depth_profile_line_styles_and_upload_match(monkeypatch):
    """Reference and matched upload styles change together, including points.

    同梱と一致表示の線・点が設定に連動することを確認する。
    """
    import streamlit as st
    figures = []
    original = st.pyplot
    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return original(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture)
    app = _run_page('37_Depth_Profile.py', {
        'Longitude_degE': [135., 135., 135.], 'Latitude_degN': [35., 35., 35.],
        'Year': [2020, 2020, 2020], 'Month': [5, 5, 5], 'Day': [1, 1, 2],
        'Cruise': ['A', 'A', 'A'], 'Depth_m': [0., 100., 20.], 'd18O': [-.5, -.2, -.1],
    })
    assert not app.exception
    assert next(x for x in app.number_input if x.label == 'Line width' and x.key == 'depth_profile_reference_line_width').value == 0.6
    assert next(x for x in app.number_input if x.label == 'Point size').value == 3.0
    assert not next(x for x in app.checkbox if x.label == 'Show markers on profile lines').value
    next(x for x in app.checkbox if x.label == 'Match reference data appearance').set_value(True)
    next(x for x in app.checkbox if x.label == 'Show points without connecting lines').set_value(True)
    next(x for x in app.checkbox if x.label == 'Show markers on profile lines').set_value(True)
    next(x for x in app.number_input if x.key == 'depth_profile_reference_line_width').set_value(2.0)
    next(x for x in app.number_input if x.label == 'Point size').set_value(6.0)
    next(x for x in app.selectbox if x.key == 'depth_profile_reference_line_style').set_value('Dashed')
    next(x for x in app.slider if x.label == 'Transparency (Filtered Plot)').set_value(0.45)
    app.run(timeout=60)
    assert not app.exception
    lines = figures[-1].axes[0].lines
    for name in ('4-6', 'Uploaded 4-6'):
        line = next(line for line in lines if line.get_label() == name)
        assert line.get_linewidth() == 2.0 and line.get_linestyle() == '--'
        assert line.get_alpha() == 0.45 and line.get_marker() == 'o' and line.get_markersize() == 6.0
    points = [line for line in lines if line.get_linestyle() == 'None' and any(abs(float(x) + .1) < .0001 for x in line.get_xdata())]
    assert points and points[-1].get_markersize() == 6.0 and points[-1].get_alpha() == 0.45
    next(x for x in app.checkbox if x.label == 'Show markers on profile lines').set_value(False)
    app.run(timeout=60)
    assert not app.exception
    for name in ('4-6', 'Uploaded 4-6'):
        line = next(line for line in figures[-1].axes[0].lines if line.get_label() == name)
        assert line.get_marker() == 'None'


def test_depth_profile_profile_mean_color_and_csv(monkeypatch):
    """Check upload means, missing values, circular longitude and CSV counts.

    アップロードの平均・欠損・日付変更線・CSVを確認する。
    """
    import io
    import numpy as np
    import streamlit as st
    from matplotlib.collections import LineCollection
    figures, exports = [], {}
    old_plot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return old_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        if label == 'Download image':
            exports['png'] = data.getvalue()
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID': ['A','A','B','B','C','C'], 'Station': ['S1','S1','S2','S2','S3','S3'],
        'Longitude_degE': [179.,-179.,140.,140.,130.,130.], 'Latitude_degN': [35.] * 6,
        'Year': [2020]*6, 'Month': [5]*6, 'Day': [1]*6, 'Cruise': ['A']*6,
        'Depth_m': [0.,100.,0.,100.,0.,100.], 'd18O': [0.,.1,.2,.3,.4,.5],
        'Salinity': [30.,34.,34.,36.,None,None], 'Tracer': [1.,3.,2.,4.,None,None],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    # Apply the dataset before changing the color, as in the interactive UI.
    # データセットの変更を反映してから色分けを変更する。
    app.run(timeout=60)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Salinity')
    app.run(timeout=60)
    assert not app.exception
    assert next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').value == ['Uploaded data']
    assert next(x for x in app.selectbox if x.label == 'Color parameter').value == 'Salinity'
    assert figures[-1].axes[-1].get_ylabel() == 'Mean Salinity'
    assert exports['uploaded']['Plotted'].tolist() == [True] * 6
    collections = [x for x in figures[-1].axes[0].collections if isinstance(x, LineCollection)]
    assert sum(len(x.get_segments()) for x in collections) == 3
    colors = np.concatenate([x.get_colors() for x in collections])
    assert any(np.allclose(c[:3], [0.6, 0.6, 0.6]) for c in colors)
    assert exports['png'].startswith(b'\x89PNG')
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Tracer')
    app.run(timeout=60)
    assert not app.exception and figures[-1].axes[-1].get_ylabel() == 'Mean Tracer'
    assert exports['uploaded']['Plotted'].sum() == 6
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Longitude_degE')
    app.run(timeout=60)
    assert not app.exception
    assert figures[-1].axes[-1].get_ylabel() == 'Mean Longitude_degE'
    assert exports['uploaded']['Plotted'].sum() == 6
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Category: Dataset')
    app.run(timeout=60)
    assert not app.exception
    assert figures[-1].axes[-1].get_ylabel() == 'Dataset'
    assert exports['uploaded']['Plotted'].sum() == 6


def test_depth_profile_custom_color_reference_upload_and_fixed(monkeypatch):
    """Check common mean scale, upload-only colors and fixed-color mode.

    同梱・アップロード共通尺度、独自列、固定色とCSVを照合する。
    """
    import io
    import numpy as np
    import streamlit as st
    from matplotlib.collections import LineCollection
    figures, exports = [], {}
    old_plot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return old_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key in ('depth_profile_filtered_uploaded_csv', 'depth_profile_filtered_reference_csv'):
            exports[key] = pd.read_csv(io.BytesIO(data))
        if label == 'Download image':
            exports['png'] = data.getvalue()
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID': ['A','A','B','B'], 'Station': ['S1','S1','S2','S2'],
        'Longitude_degE': [135.,135.,136.,136.], 'Latitude_degN': [35.] * 4,
        'Year': [2020]*4, 'Month': [5]*4, 'Day': [1]*4, 'Cruise': ['A']*4,
        'Depth_m': [0.,100.,0.,100.], 'd18O': [0.,.1,.2,.3],
        'Salinity': [30.,34.,34.,36.], 'Tracer': [1.,3.,None,None],
    })
    ds = next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets')
    ds.set_value(ds.options)
    app.run(timeout=60)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Salinity')
    app.run(timeout=60)
    assert not app.exception and figures[-1].axes[-1].get_ylabel() == 'Mean Salinity'
    assert exports['depth_profile_filtered_uploaded_csv']['Plotted'].tolist() == [True] * 4
    assert exports['png'].startswith(b'\x89PNG')
    lines = [x for x in figures[-1].axes[0].collections if isinstance(x, LineCollection)]
    assert any(x.get_label() == 'Reference data' for x in lines)
    assert any(x.get_label() == 'Uploaded data' for x in lines)
    norm = figures[-1].axes[-1]._colorbar.mappable.norm
    assert norm.vmin <= 32. <= norm.vmax and norm.vmin <= 35. <= norm.vmax
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Tracer')
    app.run(timeout=60)
    assert not app.exception and figures[-1].axes[-1].get_ylabel() == 'Mean Tracer'
    lines = [x for x in figures[-1].axes[0].collections if isinstance(x, LineCollection)]
    ref_colors = np.concatenate([x.get_colors() for x in lines if x.get_label() == 'Reference data'])
    assert np.allclose(ref_colors[:, :3], [.6, .6, .6])
    upload_colors = np.concatenate([x.get_colors() for x in lines if x.get_label() == 'Uploaded data'])
    assert any(np.allclose(c[:3], [.6, .6, .6]) for c in upload_colors)
    assert exports['depth_profile_filtered_uploaded_csv']['Plotted'].tolist() == [True] * 4
    next(x for x in app.selectbox if x.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=60)
    assert not app.exception
    lines = [x for x in figures[-1].axes[0].lines if x.get_label() == 'Uploaded data']
    assert lines and lines[0].get_color().lower() == '#d4d4d4'
    assert len(figures[-1].axes) == 1  # No finite reference means in this mode.
    assert exports['depth_profile_filtered_uploaded_csv']['Plotted'].tolist() == [True] * 4


def test_depth_profile_category_colors_missing_conflicts_and_csv(monkeypatch):
    """Color Dataset/Cruise and show missing or conflicting categories in gray.

    Dataset・航海名と分類欠損・不一致、CSVの描画状態を確認する。
    """
    import io
    import numpy as np
    import streamlit as st
    from matplotlib.collections import LineCollection
    figures, exports = [], {}
    old_plot, old_download = st.pyplot, st.download_button
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return old_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        if label == 'Download image':
            exports['png'] = data.getvalue()
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID': ['A','A','B','B','C','C','D','D'],
        'Station': ['S1','S1','S2','S2','S3','S3','S4','S4'],
        'Longitude_degE': [135.,135.,136.,136.,137.,137.,138.,138.],
        'Latitude_degN': [35.]*8, 'Year': [2020]*8, 'Month': [5]*8,
        'Day': [1]*8, 'Cruise': ['CR']*8, 'Depth_m': [0.,100.]*4,
        'd18O': [0.,.1,.2,.3,.4,.5,.6,.7],
        'CategoryTest': ['alpha','alpha',None,None,'alpha','beta','alpha',None],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=60)
    assert not app.exception
    for category in ('Dataset', 'Cruise', 'CategoryTest'):
        next(x for x in app.selectbox if x.label == 'Color parameter').set_value(f'Category: {category}')
        app.run(timeout=60)
        assert not app.exception
        assert figures[-1].axes[-1].get_ylabel() == category
        assert exports['uploaded']['Plotted'].tolist() == [True] * 8
        assert any('Uploaded overlay: 8 / 8 plotted' in text for text in _visible_text(app))
        assert exports['png'].startswith(b'\x89PNG')
        labels = [t.get_text() for t in figures[-1].axes[-1].get_yticklabels()]
        value = {'Dataset': envgeo_utils.UPLOADED_DATA_LABEL, 'Cruise': 'CR', 'CategoryTest': 'alpha'}[category]
        scalar = figures[-1].axes[-1]._colorbar.mappable
        expected_rgb = scalar.cmap(scalar.norm(labels.index(value)))[:3]
        colored_lines = [x for x in figures[-1].axes[0].collections if isinstance(x, LineCollection) and x.get_label() == 'Uploaded data']
        assert np.allclose(colored_lines[0].get_colors()[0][:3], expected_rgb)
    ticklabels = [t.get_text() for t in figures[-1].axes[-1].get_yticklabels()]
    assert ticklabels == ['alpha']
    lines = [x for x in figures[-1].axes[0].collections if isinstance(x, LineCollection) and x.get_label() == 'Uploaded data']
    colors = np.concatenate([x.get_colors() for x in lines])
    gray = np.isclose(colors[:, :3], [.6, .6, .6]).all(axis=1)
    assert gray.tolist() == [False, True, True, False]



def test_depth_profile_map_shared_scale_and_profile_representatives(monkeypatch):
    """Match map representatives to plotted profiles and preserve map colorscale.

    図と同じ対象から地図の代表点を選び、地図色の尺度を揃える。
    """
    import io
    import streamlit as st
    figures, exports = [], {}
    old_plotly, old_download = st.plotly_chart, st.download_button
    def capture_map(fig, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile': figures.append(fig)
        return old_plotly(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture_map)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID': ['A','A','B','C'], 'Station': ['S1','S1','S2','S3'],
        'Longitude_degE': [135.,135.,136.,137.], 'Latitude_degN': [None,35.,35.,35.],
        'Year': [2020]*4, 'Month': [5,5,5,None], 'Day': [1]*4, 'Cruise': ['A']*4,
        'Depth_m': [0.,100.,20.,20.], 'd18O': [0.,.1,None,.5],
    })
    ds = next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets')
    ds.set_value(ds.options)
    next(x for x in app.checkbox if x.label == 'Show points without connecting lines').set_value(True)
    app.run(timeout=60)
    assert not app.exception
    def check_map(fig, count):
        ref = next(t for t in fig.data if t.name == 'Reference data')
        uploads = [t for t in fig.data if t.name in ('Uploaded data', 'Uploaded data (no color value)')]
        assert sum(len(t.lat) for t in uploads) == count
        assert len(ref.lat) > 0
        assert all(color == '#008000' for upload in uploads for color in upload.marker.color if color != '#d4d4d4')
    check_map(figures[-1], 2)
    uploads = [t for t in figures[-1].data if t.name in ('Uploaded data', 'Uploaded data (no color value)')]
    assert sum(len(t.marker.color) for t in uploads) == 2
    assert any('shallower' in text.lower() or 'shallowest' in text.lower() for text in _visible_text(app))
    assert any('Plotted refers to the depth profile' in text for text in _visible_text(app))
    assert exports['uploaded']['Plotted'].tolist() == [True, True, False, True]
    assert any('2 uploaded' in text and 'Map profiles and points:' in text for text in _visible_text(app))
    next(x for x in app.checkbox if x.label == 'Show uploaded data without Month information').set_value(False)
    app.run(timeout=60)
    assert not app.exception
    check_map(figures[-1], 1)
    assert exports['uploaded']['Plotted'].tolist() == [True, True, False, False]
    next(x for x in app.number_input if x.label == 'X-axis minimum').set_value(-0.5)
    next(x for x in app.number_input if x.label == 'X-axis maximum').set_value(0.7)
    app.run(timeout=60)
    assert not app.exception
    check_map(figures[-1], 1)
    next(x for x in app.checkbox if x.label == 'Match reference data appearance').set_value(True)
    app.run(timeout=60)
    assert not app.exception
    matched = [t for t in figures[-1].data if t.name == 'Uploaded data']
    assert sum(len(t.lat) for t in matched) == 1
    assert len(matched[0].marker.color) == 1


def test_depth_profile_map_colors_match_profile_lines(monkeypatch):
    """Map colors follow lines, missing categories, fixed colors and scales.

    地図の色が線・欠損・固定色・共通尺度に一致することを確認する。
    """
    import streamlit as st
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_hex
    plots, maps = [], []
    old_plot, old_map = st.pyplot, st.plotly_chart
    def capture_plot(fig, *args, **kwargs):
        plots.append(fig)
        return old_plot(fig, *args, **kwargs)
    def capture_map(fig, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile': maps.append(fig)
        return old_map(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'plotly_chart', capture_map)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID': ['A','A','B','B','C','C'], 'Station': ['S1','S1','S2','S2','S3','S3'],
        'Longitude_degE': [135.,135.,136.,136.,137.,137.], 'Latitude_degN': [35.]*6,
        'Year': [2020]*6, 'Month': [5]*6, 'Day': [1]*6, 'Cruise': ['A']*6,
        'Depth_m': [0.,100.,0.,100.,0.,100.], 'd18O': [0.,.1,.2,.3,.4,.5],
        'Tracer': [1.,3.,2.,4.,None,None], 'CategoryTest': ['a','a','a','b',None,None],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=60)
    for parameter in ('Tracer', 'Category: CategoryTest', 'Longitude_degE'):
        next(x for x in app.selectbox if x.label == 'Color parameter').set_value(parameter)
        app.run(timeout=60)
        assert not app.exception
        lines = [x for x in plots[-1].axes[0].collections if isinstance(x, LineCollection) and x.get_label() == 'Uploaded data']
        expected = [to_hex(c) for c in np.concatenate([line.get_colors() for line in lines])]
        actual = [color for t in maps[-1].data if t.name in ('Uploaded data', 'Uploaded data (no color value)') for color in t.marker.color]
        assert sorted(actual) == sorted(expected)
        if parameter in ('Tracer', 'Category: CategoryTest'):
            normal = next(t for t in maps[-1].data if t.name == 'Uploaded data')
            missing = next(t for t in maps[-1].data if t.name == 'Uploaded data (no color value)')
            assert normal.showlegend and missing.showlegend
            assert normal.legendgroup != missing.legendgroup
            outlines = [t for t in maps[-1].data if t.name == 'Uploaded data outline']
            assert {t.legendgroup for t in outlines} == {normal.legendgroup, missing.legendgroup}
            for outline in outlines:
                matching = next(t for t in (normal, missing) if t.legendgroup == outline.legendgroup)
                assert list(outline.lat) == list(matching.lat) and list(outline.lon) == list(matching.lon)
        colorbar = next(t.marker.colorbar for t in maps[-1].data if t.type == 'scattermapbox' and t.marker.showscale)
        assert colorbar.title.text == (parameter.removeprefix('Category: ') if parameter.startswith('Category: ') else 'Mean '+parameter)
    next(x for x in app.selectbox if x.label == 'Marker color mode').set_value('Fixed marker color')
    app.run(timeout=60)
    assert not app.exception
    trace = next(t for t in maps[-1].data if t.name == 'Uploaded data')
    assert set(trace.marker.color) == {'#d4d4d4'}
    assert not any(t.name == 'Uploaded data (no color value)' for t in maps[-1].data)
    assert next(line for line in plots[-1].axes[0].lines if line.get_label() == 'Uploaded data').get_color().lower() == '#d4d4d4'
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('3-month groups')
    app.run(timeout=60)
    assert not app.exception
    assert set(next(t for t in maps[-1].data if t.name == 'Uploaded data').marker.color) == {'#d4d4d4'}
    assert next(line for line in plots[-1].axes[0].lines if line.get_label() == 'Uploaded 4-6').get_color().lower() == '#d4d4d4'
    assert {'Month 1–3', 'Month 4–6', 'Month 7–9', 'Month 10–12'} <= {t.name for t in maps[-1].data}
    next(x for x in app.selectbox if x.label == 'Marker color mode').set_value('Use current colorbar when possible')
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Single color')
    app.run(timeout=60)
    assert not app.exception
    line = next(line for line in plots[-1].axes[0].lines if line.get_label() == 'Uploaded data')
    assert set(next(t for t in maps[-1].data if t.name == 'Uploaded data').marker.color) == {to_hex(line.get_color())}


def test_depth_profile_dateline_map_view(monkeypatch):
    """Fit mapped profiles at the dateline and preserve their coordinates.

    日付変更線をまたぐ代表点の座標を維持し、表示範囲に収める。
    """
    import streamlit as st
    maps = []
    old = st.plotly_chart
    def capture(fig, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile':
            maps.append(fig)
        return old(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture)
    app = _run_page('37_Depth_Profile.py', {
        'Profile_ID':['A','A','B','B'], 'Station':['A','A','B','B'],
        'Longitude_degE':[179.,179.,-179.,-179.], 'Latitude_degN':[35.,35.,36.,36.],
        'Year':[2020]*4, 'Month':[5]*4, 'Day':[1]*4, 'Cruise':['X']*4,
        'Depth_m':[10.,100.,10.,100.], 'd18O':[0.,.1,.2,.3],
    })
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=60)
    assert not app.exception
    fig = maps[-1]
    upload = next(t for t in fig.data if t.name == 'Uploaded data')
    assert list(upload.lon) == [179., -179.]
    assert list(upload.lat) == [35., 36.]
    assert abs(abs(fig.layout.mapbox.center.lon) - 180.) < .01
    assert 35. < fig.layout.mapbox.center.lat < 36.1
    assert fig.layout.mapbox.zoom > 2.
    assert any('Map profiles and points: 2 / 2' in text for text in _visible_text(app))


def test_vertical_section_pending_draw_does_not_claim_uploads_are_plotted():
    """A blocked map leaves the A–B section pending / 測線未確定では描画済みにしない。"""
    app = _run_page("53_Vertical_Section_Visualizer.py", {
        "Longitude_degE": [135.0], "Latitude_degN": [35.0],
        "Depth_m": [10.0], "d18O": [0.1],
    })
    app.session_state["vertical_section_max_rows"] = 100
    app.run(timeout=60)
    assert not app.exception
    text = "\n".join(_visible_text(app))
    assert "Section input: pending" in text
    assert "apply a drawn A-B line" in text
    assert "section exceeds the row limit" not in text
    assert "Section plotting is disabled because" not in text
    assert "filtered uploaded rows plotted in the section" not in text
    assert len(app.get("plotly_chart")) == 0


def test_vertical_section_axis_limit_does_not_claim_uploads_are_plotted():
    """Rows above the plot limit are candidates / 上限超過では候補数のみ示す。"""
    app = _run_page("53_Vertical_Section_Visualizer.py", {
        "Longitude_degE": [135.0], "Latitude_degN": [35.0],
        "Depth_m": [10.0], "d18O": [0.1],
    })
    next(item for item in app.radio if item.label == "Section mode").set_value("Axis-based")
    app.session_state["vertical_section_max_rows"] = 100
    app.run(timeout=60)
    assert not app.exception
    text = "\n".join(_visible_text(app))
    assert "2,223 interpolation candidates (2,222 reference; 1 uploaded)" in text
    assert "Uploaded points are not plotted because the section exceeds the row limit" in text
    assert "filtered uploaded rows plotted in the section" not in text


def test_depth_profile_reference_csv_unaffected_by_uploaded_metadata(monkeypatch):
    import io
    import streamlit as st
    exports = {}
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        key = kwargs.get('key')
        if key in ('depth_profile_filtered_reference_csv', 'depth_profile_filtered_uploaded_csv'):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    data = {'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
            'year': [2020, 2020], 'month': [5, 5], 'day': [1, 1],
            'Cruise': ['A', 'A'], 'Station': ['S', 'S'],
            'Depth_m': [0., 100.], 'd18O': [-.3, -.1],
            'EnvGeo source': ['fictional source', 'fictional source'],
            'EnvGeo profile group ID': ['one', 'one'],
            'EnvGeo profile grouping method': ['source inferred', 'source inferred'],
            'EnvGeo profile display state': ['profile line', 'profile line'],
            'Custom_note': ['alpha', 'beta']}
    app = _run_page('37_Depth_Profile.py', data)
    assert not app.exception
    reference = exports['depth_profile_filtered_reference_csv']
    uploaded = exports['depth_profile_filtered_uploaded_csv']
    for name in ('EnvGeo source', 'EnvGeo profile group ID',
                 'EnvGeo profile grouping method', 'EnvGeo profile display state'):
        assert name in reference and reference[name].notna().any()
        assert f'{name} (2)' not in reference
    assert 'Custom_note' not in reference
    assert uploaded['Custom_note'].tolist() == ['alpha', 'beta']
    assert uploaded['Year'].tolist() == [2020, 2020]
    assert uploaded['Day'].tolist() == [1, 1]
    assert uploaded['Plotted'].tolist() == [True, True]


def test_depth_profile_restore_preserves_explicitly_disabled_points(monkeypatch, direct_settings_download_for_existing_tests):
    """A saved inference-off, points-off choice must survive restoration."""
    import streamlit as st
    state = {}
    old_upload, old_download = st.file_uploader, st.download_button
    class Upload:
        name = 'settings.json'
        file_id = 'saved-settings'
        def __init__(self, data):
            self.data, self.size = data, len(data)
        def getvalue(self):
            return self.data
    def uploader(*args, **kwargs):
        if kwargs.get('key', '').startswith('depth_profile_restore_file_'):
            return state.get('upload')
        return old_upload(*args, **kwargs)
    def download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_settings_json':
            state['json'] = bytes(data)
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    data = {'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
            'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1],
            'Depth_m': [0., 100.], 'd18O': [-.5, -.2]}
    app = _run_page('37_Depth_Profile.py', data)
    next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles').set_value(False).run(timeout=90)
    assert next(x for x in app.checkbox if x.label == 'Show points without connecting lines').value is True
    next(x for x in app.checkbox if x.label == 'Show points without connecting lines').set_value(False).run(timeout=90)
    saved = state['json']
    manifest = json.loads(saved)
    assert manifest['grouping']['bundled_inference_enabled'] is False
    assert manifest['display']['show_unconnected'] is False
    next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles').set_value(True).run(timeout=90)
    state['upload'] = Upload(saved)
    app.run(timeout=90)
    assert not app.exception
    assert next(x for x in app.checkbox if x.label == 'Show inferred bundled profiles').value is False
    assert next(x for x in app.checkbox if x.label == 'Show points without connecting lines').value is False


def test_depth_profile_restored_filters_and_fingerprint_follow_new_upload(monkeypatch, caplog, direct_settings_download_for_existing_tests):
    import io
    import streamlit as st
    class FakeUpload:
        def __init__(self, name, data, file_id='initial'):
            self.name, self.data, self.size, self.file_id = name, data, len(data), file_id
        def getvalue(self):
            return self.data
    state = {'settings': None, 'settings_generation': 0, 'upload': None, 'manifest': None}
    old_file, old_download = st.file_uploader, st.download_button
    def uploader(*args, **kwargs):
        key = kwargs.get('key', '')
        if key.startswith('depth_profile_restore_file_'):
            return state['settings'] if key == f"depth_profile_restore_file_{state['settings_generation']}" else None
        if key.startswith('depth_profile_uploaded_file_') and state['upload']:
            return state['upload']
        return old_file(*args, **kwargs)
    def download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_settings_json':
            state['manifest'] = bytes(data)
        return old_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    data = {'reference': ['Fictional A'] * 2, 'Cruise': ['A'] * 2, 'Station': ['S'] * 2,
            'Year': [2020] * 2, 'Month': [5] * 2, 'Day': [1] * 2,
            'Longitude_degE': [135.] * 2, 'Latitude_degN': [35.] * 2,
            'Depth_m': [0., 100.], 'd18O': [-.3, -.1]}
    app = _run_page('37_Depth_Profile.py', data)
    marker = next(x for x in app.color_picker if x.label == 'Fixed marker color')
    assert marker.value.lower() == '#d4d4d4'
    marker.set_value('#123456').run(timeout=90)
    size = next(x for x in app.number_input if x.label == 'Marker size')
    assert size.value == 10
    size.set_value(37).run(timeout=90)
    outline = next(x for x in app.number_input if x.label == 'Outline width')
    assert outline.value == pytest.approx(1.2)
    outline.set_value(2.5).run(timeout=90)
    opacity = next(x for x in app.slider if x.label == 'Opacity')
    assert opacity.value == pytest.approx(0.95)
    opacity.set_value(0.65).run(timeout=90)
    line = next(x for x in app.number_input if x.key == 'depth_profile_uploaded_line_width')
    assert line.value == pytest.approx(2.0)
    line.set_value(3.3).run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Marker shape').select('Square').run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Line style').select('Dashed').run(timeout=90)
    assert state['manifest']
    manifest = json.loads(state['manifest'])
    manifest['display'].update(show_background=False, show_title=False, show_legend=False,
                               depth_limits_m=[10, 400], figure_size_inches=[9, 11],
                               tick_font_size=13, axis_label_font_size=18,
                               legend_font_size=12, tick_counts=[7, 8])
    no_upload_manifest = json.loads(json.dumps(manifest))
    no_upload_manifest['inputs']['upload_prepared_rows'] = 0
    no_upload_manifest['inputs']['upload_prepared_sha256_csv_utf8'] = None
    state['settings'] = FakeUpload('without-upload.json', json.dumps(no_upload_manifest).encode('utf-8'))
    app.run(timeout=90)
    texts = _visible_text(app)
    assert any('No uploaded data was used when these settings were saved' in text and 'Clear shared uploaded data' in text and 'select this settings JSON again' in text for text in texts)
    assert not any('load the original data to automatically apply' in text for text in texts)
    assert not any(x.label == 'Clear restored filters' for x in app.button)
    unavailable_manifest = json.loads(json.dumps(manifest))
    unavailable_manifest['filters']['selected_dataset'] = ['Dataset that does not exist']
    state['settings'] = FakeUpload('missing-dataset.json', json.dumps(unavailable_manifest).encode('utf-8'))
    app.run(timeout=90)
    assert any('Saved datasets are unavailable' in text for text in _visible_text(app))
    assert not any(x.label == 'Clear restored filters' for x in app.button)
    changed_manifest = json.loads(json.dumps(manifest))
    changed_manifest['inputs']['reference_prepared_sha256_csv_utf8'] = 'different-data'
    changed_manifest['code_sha256']['37_Depth_Profile.py'] = 'different-code'
    state['settings'] = FakeUpload('changed-data.json', json.dumps(changed_manifest).encode('utf-8'))
    app.run(timeout=90)
    assert any('differs from the current version' in text for text in _visible_text(app))
    assert any('Code differs from the saved run, so results may differ' in text for text in _visible_text(app))
    assert not any('Settings can be applied' in text for text in _visible_text(app))
    assert not any(x.label == 'Clear restored filters' for x in app.button)
    state['settings'] = FakeUpload('settings.json', json.dumps(manifest).encode('utf-8'))
    new = pd.DataFrame(data).assign(reference='Fictional B', Cruise='B')
    state['upload'] = FakeUpload('missing.csv', new.drop(columns=['Depth_m']).to_csv(index=False).encode('utf-8'))
    app.run(timeout=90)
    assert any('Saved uploaded columns are unavailable' in text for text in _visible_text(app))
    assert not any(x.label == 'Clear restored filters' for x in app.button)
    state['upload'] = FakeUpload('b.csv', new.to_csv(index=False).encode('utf-8'))
    app.run(timeout=90)
    assert any('Uploaded input differs from the saved data' in text for text in _visible_text(app))
    assert not any(x.label == 'Clear restored filters' for x in app.button)
    next(x for x in app.number_input if x.label == 'Marker size').set_value(19).run(timeout=90)
    assert next(x for x in app.number_input if x.label == 'Marker size').value == 19
    next(x for x in app.number_input if x.label == 'Outline width').set_value(0.5).run(timeout=90)
    assert next(x for x in app.number_input if x.label == 'Outline width').value == pytest.approx(0.5)
    next(x for x in app.slider if x.label == 'Opacity').set_value(0.4).run(timeout=90)
    next(x for x in app.number_input if x.key == 'depth_profile_uploaded_line_width').set_value(1.1).run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Marker shape').select('Circle').run(timeout=90)
    next(x for x in app.selectbox if x.label == 'Line style').select('Solid').run(timeout=90)
    state['upload'] = FakeUpload('a.csv', pd.DataFrame(data).to_csv(index=False).encode('utf-8'))
    import streamlit.elements.lib.policies as widget_policies
    monkeypatch.setattr(widget_policies, '_shown_default_value_warning', False)
    caplog.clear()
    app.run(timeout=90)
    assert any('Uploaded input and column mapping match' in text for text in _visible_text(app))
    assert not app.exception
    assert not any('was created with a default value but also had its value set' in record.message for record in caplog.records)
    assert not next(x for x in app.checkbox if x.key == 'depth_profile_show_background').value
    assert not next(x for x in app.checkbox if x.key == 'depth_profile_show_title').value
    assert not next(x for x in app.checkbox if x.key == 'depth_profile_show_legend').value
    assert next(x for x in app.number_input if x.label == 'Depth minimum (m)').value == 10
    assert next(x for x in app.number_input if x.label == 'Depth maximum (m)').value == 400
    assert next(x for x in app.number_input if x.label == 'Figure width').value == pytest.approx(9)
    assert next(x for x in app.number_input if x.label == 'Figure height').value == pytest.approx(11)
    assert next(x for x in app.color_picker if x.label == 'Fixed marker color').value.lower() == '#123456'
    assert next(x for x in app.number_input if x.label == 'Marker size').value == 37
    assert not any('depth_profile_uploaded_marker_size' in record.message and 'default value' in record.message for record in caplog.records)
    assert next(x for x in app.number_input if x.label == 'Outline width').value == pytest.approx(2.5)
    assert next(x for x in app.slider if x.label == 'Opacity').value == pytest.approx(0.65)
    assert next(x for x in app.number_input if x.key == 'depth_profile_uploaded_line_width').value == pytest.approx(3.3)
    assert next(x for x in app.selectbox if x.label == 'Marker shape').value == 'Square'
    assert next(x for x in app.selectbox if x.label == 'Line style').value == 'Dashed'
    assert not any('depth_profile_uploaded_' in record.message and 'default value' in record.message for record in caplog.records)
    assert not any('depth_profile_uploaded_outline_width' in record.message and 'default value' in record.message for record in caplog.records)
    assert not any('depth_profile_uploaded_marker_color' in record.message and 'default value' in record.message for record in caplog.records)
    assert any('Filters were previously restored from a settings file' in text for text in _visible_text(app))
    state['settings'] = FakeUpload('blocked-after-restore.json', json.dumps(unavailable_manifest).encode('utf-8'), file_id='blocked-after-restore')
    app.run(timeout=90)
    texts = _visible_text(app)
    assert any('Saved datasets are unavailable' in text for text in texts)
    assert any('selected JSON was not applied' in text and 'previous restoration remain in effect' in text for text in texts)
    assert next(x for x in app.number_input if x.label == 'Marker size').value == 37
    assert next(x for x in app.multiselect if x.label == 'Choose datasets').value == manifest['filters']['selected_dataset']
    state['settings'] = FakeUpload('settings.json', json.dumps(manifest).encode('utf-8'), file_id='restored-again')
    app.run(timeout=90)
    assert not any('selected JSON was not applied' in text for text in _visible_text(app))
    next(x for x in app.radio if x.label == 'Data source (see Home > About):').set_value(envgeo_utils.data_source_AROUND_JAPAN).run(timeout=90)
    assert any('Current bundled data' in text and 'differs from the saved selection' in text for text in _visible_text(app))
    assert not any('Current bundled data (' in text and 'matches the saved data' in text for text in _visible_text(app))
    state['settings'] = FakeUpload('settings.json', json.dumps(manifest).encode('utf-8'), file_id='new-selection')
    app.run(timeout=90)
    assert next(x for x in app.radio if x.label == 'Data source (see Home > About):').value == manifest['inputs']['reference_source_selection']
    assert next(x for x in app.multiselect if x.label == 'Choose datasets').value == manifest['filters']['selected_dataset']
    assert any('Saved settings applied. Bundled data:' in text for text in _visible_text(app))
    new = pd.DataFrame(data).assign(reference='Fictional B', Cruise='B')
    state['upload'] = FakeUpload('b.csv', new.to_csv(index=False).encode('utf-8'))
    app.run(timeout=90)
    texts = _visible_text(app)
    assert any('Uploaded input differs from the saved data' in text for text in texts)
    assert not any('Uploaded input and column mapping match' in text for text in texts)
    assert any('Uploaded data: 0' in text for text in texts)
    assert any('Filters were previously restored from a settings file' in text for text in texts)
    assert any('Uploaded data is selected under Select sub-dataset' in text for text in texts)
    next(x for x in app.button if x.label == 'Clear restored filters').click().run(timeout=90)
    assert not app.exception
    assert not any('Filters were previously restored from a settings file' in text for text in _visible_text(app))
    assert any('Restored filters and the selected settings file were cleared' in text for text in _visible_text(app))
    assert next(x for x in app.color_picker if x.label == 'Fixed marker color').value.lower() == '#123456'
    assert not any('matches the saved data' in text for text in _visible_text(app))
    assert any('Uploaded data: 2' in text for text in _visible_text(app))
    state['upload'] = FakeUpload('a.csv', pd.DataFrame(data).to_csv(index=False).encode('utf-8'))
    app.run(timeout=90)
    assert not any('Filters were previously restored from a settings file' in text for text in _visible_text(app))
    state['settings_generation'] = 1
    state['settings'] = FakeUpload('settings.json', state['settings'].data, file_id='reselected')
    app.run(timeout=90)
    assert any('Filters were previously restored from a settings file' in text for text in _visible_text(app))
