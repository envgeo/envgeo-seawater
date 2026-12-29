"""Color reversal remains consistent in plots and sampling maps."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import envgeo_utils

ROOT = Path(__file__).resolve().parents[1]
DATA = {'Longitude_degE': [135., 136., 137., 138.], 'Latitude_degN': [35., 36., 37., 38.],
        'Depth_m': [10., 20., 30., 40.], 'Salinity': [33., 34., 34.5, 35.],
        'Temperature_degC': [18., 17., 16., 15.], 'd18O': [-.5, -.3, -.1, .1],
        'dD': [-4., -2., -1., 0.], 'Year': [2020]*4, 'Month': [6]*4}


def make_app(page, monkeypatch):
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda mode='Standard': True)
    app = AppTest.from_file(str(ROOT / 'pages' / page), default_timeout=120)
    if page.startswith("32_"):
        app.session_state["mapping_sampling_location_panel"] = True
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(pd.DataFrame(DATA))
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    assert not app.exception
    return app


def endpoints(scale):
    return (scale[0][1], scale[-1][1])


@pytest.mark.parametrize('page', ['32_Isotope_Hydrographic_Mapping.py', '34_T-S_diagram.py', '35_Custom_Parameter_Plot.py'])
def test_static_pages_reverse_figure_and_map(page, monkeypatch):
    if page.startswith('32_'):
        pytest.importorskip('cartopy')
    plots, maps = [], []
    old_plot, old_map = st.pyplot, st.plotly_chart
    def plot(fig, *a, **kw):
        plots.append(fig)
        return old_plot(fig, *a, **kw)
    def map_plot(fig, *a, **kw):
        maps.append(fig)
        return old_map(fig, *a, **kw)
    monkeypatch.setattr(st, 'pyplot', plot)
    monkeypatch.setattr(st, 'plotly_chart', map_plot)
    app = make_app(page, monkeypatch)
    if page.startswith('34_'):
        next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Depth_m')
        app.run(timeout=120)
    toggle = next(x for x in app.checkbox if x.label == 'Reverse colormap')
    assert toggle.value is False
    fig = plots[-1]
    colorbars = [ax for ax in fig.axes if getattr(ax, '_colorbar', None) is not None]
    assert colorbars
    old_cmap = colorbars[0]._colorbar.mappable.cmap
    old_colors = (old_cmap(0.), old_cmap(1.))
    old_scale = maps[-1].layout.coloraxis.colorscale
    assert old_scale
    old_map_colors = endpoints(old_scale)
    toggle.set_value(True)
    app.run(timeout=120)
    assert not app.exception
    colorbars = [ax for ax in plots[-1].axes if getattr(ax, '_colorbar', None) is not None]
    new_cmap = colorbars[0]._colorbar.mappable.cmap
    assert np.allclose(new_cmap(0.), old_colors[1]) and np.allclose(new_cmap(1.), old_colors[0])
    assert endpoints(maps[-1].layout.coloraxis.colorscale) == old_map_colors[::-1]


def test_interactive_2d_reverses_plot_and_location_map(monkeypatch):
    app = make_app('03_[Interactive]_2Dplus_Visualizer.py', monkeypatch)
    before = [json.loads(c.proto.spec) for c in app.get('plotly_chart')[:2]]
    reverse = next(x for x in app.checkbox if x.label == 'Reverse colormap')
    assert reverse.value is False
    reverse.set_value(True)
    app.run(timeout=120)
    assert not app.exception
    after = [json.loads(c.proto.spec) for c in app.get('plotly_chart')[:2]]
    for old, new in zip(before, after):
        oldscale = old['layout']['coloraxis']['colorscale']
        newscale = new['layout']['coloraxis']['colorscale']
        assert endpoints(newscale) == endpoints(oldscale)[::-1]
