"""Check the location map when no scatter points are drawable.

散布図の有効な点がない場合の地点地図を確認する。
"""

import io
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest


def test_empty_scatter_keeps_map_csv_and_settings(monkeypatch, direct_settings_download_for_existing_tests):
    """Upload-only color and missing Y values must not hide later outputs.

    アップロード独自の色列と欠損したY値でも、後続の出力を表示する。
    """
    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = b'Longitude,Latitude,Depth,Salinity,d18O,tracer,Year,Month\n130,30,10,32,-1,2,2020,6\n131,31,20,33,0,4,2020,6\n'
    captured = {'downloads': {}, 'maps': []}
    old_upload, old_download, old_plotly = st.file_uploader, st.download_button, st.plotly_chart

    def upload(label, *args, **kwargs):
        return Upload(content) if label == 'Upload user data' else old_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        captured['downloads'][label] = data
        return old_download(label, data, *args, **kwargs)

    def plotly(figure, *args, **kwargs):
        captured['maps'].append(figure)
        return old_plotly(figure, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', upload)
    monkeypatch.setattr(st, 'download_button', download)
    monkeypatch.setattr(st, 'plotly_chart', plotly)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    next(w for w in app.selectbox if w.label == 'X axis').set_value('tracer')
    next(w for w in app.selectbox if w.label == 'Y axis').set_value('dD')
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value('tracer')
    captured['maps'].clear()
    app.run(timeout=120)
    assert not app.exception
    assert any('No valid data are available' in w.value for w in app.warning)
    assert captured['maps']
    assert 'Download filtered uploaded data (CSV)' in captured['downloads']
    assert 'Download custom plot settings (JSON)' in captured['downloads']
