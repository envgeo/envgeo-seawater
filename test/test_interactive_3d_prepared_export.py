"""The 3D HTML becomes downloadable only after preparation."""
import json
import re
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

import envgeo_utils


def test_3d_figure_export_requires_prepare(monkeypatch):
    monkeypatch.setattr(envgeo_utils, "check_online_connectivity", lambda mode="Standard": True)
    downloads = []
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get("key") in {"p1_html_dl_prepared", "p3_html_dl_prepared"}:
            downloads.append((kwargs["key"], data))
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
    initial_key, initial_html = downloads[0]
    assert initial_key == "p1_html_dl_prepared"

    next(radio for radio in app.radio if radio.label == "Plot type").set_value("Map-depth-δ18O (Fig.3)").run(timeout=120)
    assert not app.exception
    assert len(downloads) == 1
    expected = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    app.button(key="p3_html_dl").click().run(timeout=120)
    assert not app.exception
    updated_key, updated_html = downloads[1]
    assert updated_key == "p3_html_dl_prepared"

    def traces(html):
        payload = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*(\[)', html.decode())
        return json.JSONDecoder().raw_decode(html.decode()[payload.start(1):])[0]

    assert traces(updated_html) == expected
    assert traces(initial_html) != expected
