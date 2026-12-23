"""The 3D HTML becomes downloadable only after preparation."""
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

import envgeo_utils


def test_3d_figure_export_requires_prepare(monkeypatch):
    monkeypatch.setattr(envgeo_utils, "check_online_connectivity", lambda mode="Standard": True)
    downloads = []
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get("key") == "p1_html_dl_prepared":
            downloads.append(data)
        return original(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    page = Path(__file__).resolve().parents[1] / "pages" / "04_[Interactive]_3D_4D_Visualizer.py"
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert downloads == []

    prepare = next(button for button in app.button if button.key == "p1_html_dl")
    assert prepare.label == "Prepare 3D figure HTML"
    prepare.click().run(timeout=120)
    assert not app.exception
    assert len(downloads) == 1
    assert "Plotly.newPlot" in str(downloads[0])
