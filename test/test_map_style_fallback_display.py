"""Check that map captions and warnings describe the rendered map."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import envgeo_utils


ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    '03_[Interactive]_2Dplus_Visualizer.py',
    '04_[Interactive]_3D_4D_Visualizer.py',
    '31_Salinity-d18O_Relationship.py',
    '32_Isotope_Hydrographic_Mapping.py',
    '34_T-S_diagram.py',
    '35_Custom_Parameter_Plot.py',
    '37_Depth_Profile.py',
    '53_Vertical_Section_Visualizer.py',
]


def map_styles(app):
    specs = [json.loads(chart.proto.spec) for chart in app.get('plotly_chart')]
    return [spec['layout']['mapbox'].get('style') for spec in specs
            if 'mapbox' in spec.get('layout', {})]


@pytest.mark.parametrize('page', PAGES)
def test_unavailable_tiles_show_warning_and_effective_style(page, monkeypatch):
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda *_: False)
    app = AppTest.from_file(str(ROOT / 'pages' / page), default_timeout=180)
    if page.startswith('32_'):
        app.session_state["mapping_sampling_location_panel"] = True
    app.run()
    assert not app.exception
    assert any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert any('Map style: Coastline (offline)' in str(c.value) for c in app.caption)
    assert 'white-bg' in map_styles(app)
    assert any(r.label == 'Map style' and r.value == 'Standard' for r in app.radio)


def test_available_and_manually_offline_modes_on_ts_page(monkeypatch):
    connectivity = {'online': False}
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda *_: connectivity['online'])
    app = AppTest.from_file(str(ROOT / 'pages' / '34_T-S_diagram.py'), default_timeout=180).run()
    assert not app.exception
    assert any('Map style: Coastline (offline)' in str(c.value) for c in app.caption)
    assert any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert next(r for r in app.radio if r.label == 'Map style').value == 'Standard'
    assert 'white-bg' in map_styles(app)

    connectivity['online'] = True
    app.run()
    assert not app.exception
    assert next(r for r in app.radio if r.label == 'Map style').value == 'Standard'
    assert any('Map style: Standard' in str(c.value) for c in app.caption)
    assert not any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert 'open-street-map' in map_styles(app)

    next(r for r in app.radio if r.label == 'Map style').set_value('Coastline (offline)')
    app.run()
    assert not app.exception
    assert any('Map style: Coastline (offline)' in str(c.value) for c in app.caption)
    assert not any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert 'white-bg' in map_styles(app)


@pytest.mark.parametrize('plot_type', [
    'dD-δ18O relationship',
    'Temperature–Salinity (T–S) diagram',
    'Custom 2D/2.5D plot',
])
def test_interactive_2d_views_report_fallback(plot_type, monkeypatch):
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda *_: False)
    app = AppTest.from_file(str(ROOT / 'pages' / PAGES[0]), default_timeout=180).run()
    next(r for r in app.radio if r.label == 'Plot type').set_value(plot_type)
    app.run()
    assert not app.exception
    assert any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert any('Map style: Coastline (offline)' in str(c.value) for c in app.caption)
    assert 'white-bg' in map_styles(app)


def test_quick_visualizer_reports_fallback_with_uploaded_data(monkeypatch):
    import io
    import streamlit as st

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'Longitude_degE,Latitude_degN,Depth_m,Year,Month,Salinity,Temperature_degC,d18O\n'
            b'130,30,10,2020,6,32,20,-1\n131,31,50,2020,6,33,18,0\n')
    original_upload = st.file_uploader
    monkeypatch.setattr(
        st, 'file_uploader',
        lambda label, *args, **kwargs: Upload(data) if label == 'Upload user data'
        else original_upload(label, *args, **kwargs),
    )
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda *_: False)
    app = AppTest.from_file(
        str(ROOT / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py'),
        default_timeout=180,
    ).run()
    assert not app.exception
    assert any('Online map tiles are unavailable' in str(w.value) for w in app.warning)
    assert any('Map style: Coastline (offline)' in str(c.value) for c in app.caption)
    assert 'white-bg' in map_styles(app)
