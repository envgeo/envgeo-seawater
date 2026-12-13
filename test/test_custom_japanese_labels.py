"""Japanese uploaded column labels use a font before figure layout and export."""
import io
import warnings
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from matplotlib.figure import Figure
from PIL import Image
from streamlit.testing.v1 import AppTest

import envgeo_utils

ROOT = Path(__file__).resolve().parents[1]


def test_japanese_color_label_is_laid_out_without_missing_glyph_warnings(monkeypatch):
    sample = Figure()
    sample.text(.1, .5, '独自測定')
    if not envgeo_utils.apply_japanese_font_fallback(sample):
        pytest.skip('A Japanese font is required to verify rendered Japanese labels')
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda mode='Standard': True)
    exports, figures = [], []
    original_download, original_pyplot = st.download_button, st.pyplot
    def capture_download(label, data, *args, **kwargs):
        if label == 'Download image':
            exports.append(data.getvalue())
        return original_download(label, data, *args, **kwargs)
    def capture_figure(fig, *args, **kwargs):
        figures.append(fig)
        return original_pyplot(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(st, 'pyplot', capture_figure)
    app = AppTest.from_file(str(ROOT / 'pages' / '35_Custom_Parameter_Plot.py'), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(pd.DataFrame({
        'Longitude_degE':[135.,136.], 'Latitude_degN':[35.,36.],
        'd18O':[-.3,-.2], 'dD':[-2.,-1.], '独自測定':[.1,.2],
    }))
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('独自測定')
    next(x for x in app.selectbox if x.label == 'Legend position').set_value('Outside below')
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        app.run(timeout=120)
    assert not app.exception
    assert not [w for w in recorded if 'Glyph' in str(w.message) and 'missing from font' in str(w.message)]
    assert exports and Image.open(io.BytesIO(exports[-1])).format == 'PNG'
    assert figures and any('独自測定' in text.get_text() for text in figures[-1].findobj(match=__import__('matplotlib').text.Text))
    assert figures[-1].axes[0].get_legend() is not None
