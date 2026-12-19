"""Depth Profile color scale and JSON / 色範囲と設定JSONの往復。"""
import copy
import io
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import envgeo_settings_compat
import envgeo_utils


PAGE = Path(__file__).resolve().parents[1] / 'pages' / '37_Depth_Profile.py'


@pytest.mark.parametrize('color,width,height,legend_position', [
    ('Salinity', 8.0, 12.0, 'Automatic'),
    ('d18O', 6.0, 8.0, 'Outside below'),
])
def test_downloaded_png_contains_labels_title_and_legend(monkeypatch, color, width, height, legend_position):
    """Keep figure decorations within the downloaded image / 保存画像に文字と凡例を収める。"""
    from PIL import Image

    captured = {}
    original_pyplot, original_download = st.pyplot, st.download_button

    def capture_figure(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = fig.get_tightbbox(renderer)
        canvas = fig.bbox_inches
        captured['required_size'] = (
            math.ceil((max(canvas.x1, bbox.x1) - min(canvas.x0, bbox.x0)) * fig.dpi),
            math.ceil((max(canvas.y1, bbox.y1) - min(canvas.y0, bbox.y0)) * fig.dpi),
        )
        captured['labels'] = [axis.yaxis.label.get_text() for axis in fig.axes]
        captured['title'] = fig._suptitle.get_text() if fig._suptitle else ''
        captured['title_gap'] = (fig._suptitle.get_window_extent(renderer).y0
                                 - fig.axes[0].get_window_extent(renderer).y1) if fig._suptitle else 0
        captured['legend'] = fig.axes[0].get_legend()
        return original_pyplot(fig, *args, **kwargs)

    def capture_download(label, data, *args, **kwargs):
        if label == 'Download image':
            captured['png_size'] = Image.open(io.BytesIO(data.getvalue())).size
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'pyplot', capture_figure)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = AppTest.from_file(str(PAGE), default_timeout=150).run(timeout=150)
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value(color)
    next(w for w in app.number_input if w.label == 'Figure width').set_value(width)
    next(w for w in app.number_input if w.label == 'Figure height').set_value(height)
    if width < 8:
        next(w for w in app.number_input if w.label == 'X tick count').set_value(6)
    next(w for w in app.selectbox if w.label == 'Legend position').set_value(legend_position)
    app.run(timeout=150)
    assert not app.exception
    assert any(label.startswith('Mean ') for label in captured['labels'])
    assert captured['title'] and captured['legend'] is not None
    assert captured['title_gap'] > 0
    assert all(actual >= required - 1 for actual, required in zip(captured['png_size'], captured['required_size']))


@pytest.mark.parametrize('with_upload', [False, True])
def test_color_range_roundtrip_and_validation(monkeypatch, with_upload):
    """Keep figure, map and saved range together / 図・地図・保存範囲を照合。"""
    selected = {'data': None}
    captured = {}
    original_uploader, original_figure = st.file_uploader, st.pyplot

    class Upload(io.BytesIO):
        name = 'settings.json'
        file_id = 'fake-settings'
        @property
        def size(self):
            return len(self.getvalue())

    def uploader(label, *args, **kwargs):
        if label == 'Saved profile settings':
            return Upload(selected['data']) if selected['data'] else None
        return original_uploader(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['json'] = json.loads(data)
        st.button('Prepare settings JSON', key=key + '_prepare')

    def figure(fig, *args, **kwargs):
        if len(fig.axes) > 1:
            captured['figure_range'] = list(fig.axes[-1].get_ylim())
            captured['bar_height'] = fig.axes[-1].get_position().height / fig.axes[0].get_position().height
        return original_figure(fig, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'pyplot', figure)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda mode='Standard': True)
    app = AppTest.from_file(str(PAGE), default_timeout=120)
    if with_upload:
        data = pd.DataFrame({'Longitude_degE': [135., 135.], 'Latitude_degN': [35., 35.],
            'Year': [2020, 2020], 'Month': [5, 5], 'Day': [1, 1], 'Cruise': ['A', 'A'],
            'Station': ['A', 'A'], 'Depth_m': [0., 100.], 'd18O': [-.5, -.2], 'Salinity': [32., 34.]})
        app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(data)
        app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value('Salinity')
    app.run(timeout=120)
    assert not app.exception
    def field(label):
        return next(w for w in app.number_input if w.label == label)
    field('Color minimum').set_value(30.)
    field('Color maximum').set_value(36.)
    app.run(timeout=120)
    assert not app.exception
    saved = copy.deepcopy(captured['json'])
    assert saved['schema'] == 'envgeo-depth-profile-settings/2'
    assert saved['display']['color_range'] == [30., 36.]
    assert captured['figure_range'] == pytest.approx([30., 36.])
    assert .6 < captured['bar_height'] < .9
    chart = json.loads(app.get('plotly_chart')[-1].proto.spec)
    scale = next(t['marker'] for t in chart['data'] if t.get('marker', {}).get('showscale'))
    assert [scale['cmin'], scale['cmax']] == [30., 36.]

    field('Color maximum').set_value(40.)
    app.run(timeout=120)
    selected['data'] = json.dumps(saved).encode()
    app.run(timeout=120)
    assert not app.exception
    assert field('Color minimum').value == 30.
    assert field('Color maximum').value == 36.
    assert captured['figure_range'] == pytest.approx([30., 36.])
    chart = json.loads(app.get('plotly_chart')[-1].proto.spec)
    scale = next(t['marker'] for t in chart['data'] if t.get('marker', {}).get('showscale'))
    assert [scale['cmin'], scale['cmax']] == [30., 36.]

    # Invalid JSON is rejected before any saved widget state is changed.
    # 不正JSONは設定を部分適用せずに拒否する。
    bad = copy.deepcopy(saved)
    bad['display']['color_range'] = [40., 30.]
    bad['display']['line_width'] = 4.
    selected['data'] = json.dumps(bad).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Invalid color range' in str(item.value) for item in app.error)
    assert field('Color maximum').value == 36.
    assert field('Line width').value != 4.

    # Version 1 restores with a data-derived default / 旧形式はデータ由来の初期値を使う。
    old = copy.deepcopy(saved)
    old['schema'] = 'envgeo-depth-profile-settings/1'
    del old['display']['color_range']
    selected['data'] = json.dumps(old).encode()
    app.run(timeout=120)
    assert not app.exception
    assert field('Color maximum').value != 36.

    # Invalid interactive bounds do not prevent the map or allow a settings download.
    # 入力範囲が不正な場合も地図は残り、設定は保存できない。
    selected['data'] = None
    app.run(timeout=120)
    captured.pop('json', None)
    field('Color minimum').set_value(50.)
    field('Color maximum').set_value(40.)
    app.run(timeout=120)
    assert not app.exception
    assert any('Correct the color range' in str(item.value) for item in app.warning)
    assert 'json' not in captured
    assert app.get('plotly_chart')
