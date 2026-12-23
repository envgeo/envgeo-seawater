"""Export content is available only after the preparation action."""
import envgeo_utils


def test_export_requires_preparation(monkeypatch):
    exports = []
    clicked = [False]
    monkeypatch.setattr(envgeo_utils.st, "button", lambda *a, **k: clicked[0])
    monkeypatch.setattr(envgeo_utils.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, "dialog", lambda title: lambda fn: fn)
    monkeypatch.setattr(envgeo_utils.st, "download_button", lambda *a, **k: exports.append((a, k)))

    envgeo_utils.render_prepared_export("Download CSV", b"old", "x.csv", "text/csv", key="export")
    assert exports == []

    clicked[0] = True
    envgeo_utils.render_prepared_export("Download CSV", b"current", "x.csv", "text/csv", key="export")
    assert exports[0][0][1] == b"current"
    assert exports[0][1] == {"key": "export_prepared", "on_click": "ignore"}


def test_prepared_png_uses_native_download_and_fresh_key(monkeypatch):
    import base64
    from contextlib import nullcontext
    from pathlib import Path

    import plotly.graph_objects as go
    import streamlit.components.v1 as components

    st = envgeo_utils.st
    png = b"\x89PNG\r\n\x1a\nexample"
    results = iter([None, "invalid", base64.b64encode(png).decode()])
    keys, downloads, errors = [], [], []

    def declare(name, path):
        assert (Path(path) / "index.html").is_file()

        def prepare(**kwargs):
            keys.append(kwargs["key"])
            return next(results)
        return prepare

    monkeypatch.setattr(components, "declare_component", declare)
    monkeypatch.setattr(st, "button", lambda *a, **kw: True)
    monkeypatch.setattr(st, "dialog", lambda *a, **kw: lambda fn: fn)
    monkeypatch.setattr(st, "empty", lambda: nullcontext_placeholder)
    nullcontext_placeholder = nullcontext()
    nullcontext_placeholder.empty = lambda: None
    for name in ("warning", "caption", "image"):
        monkeypatch.setattr(st, name, lambda *a: None)
    monkeypatch.setattr(st, "error", errors.append)
    monkeypatch.setattr(st, "download_button", lambda *a, **kw: downloads.append((a, kw)))
    for _ in range(3):
        envgeo_utils.render_prepared_plotly_image(go.Figure(), key="section")
    assert len(set(keys)) == 3
    assert len(errors) == len(downloads) == 1
    import re
    label, data, filename, mime = downloads[0][0]
    assert (label, data, mime) == ("Download PNG", png, "image/png")
    assert re.fullmatch(r"section_\d{8}_\d{6}\.png", filename)
    assert downloads[0][1]["on_click"] == "ignore"


def test_camera_timestamp_stays_stable_until_figure_changes(monkeypatch):
    import plotly.graph_objects as go

    monkeypatch.setattr(envgeo_utils.st, "session_state", {})
    names = iter(["plot_20261223_101010.png", "plot_20261223_101015.png"])
    monkeypatch.setattr(envgeo_utils, "build_figure_filename", lambda prefix: next(names))
    fig = go.Figure(go.Scatter(x=[1], y=[2]))
    options = {"scrollZoom": False}
    first = envgeo_utils.plotly_image_config("plot", fig, options)
    assert first["toImageButtonOptions"]["filename"] == "plot_20261223_101010"
    assert first["scrollZoom"] is False
    assert envgeo_utils.plotly_image_config("plot", fig, options) == first
    fig.update_layout(title="Changed")
    updated = envgeo_utils.plotly_image_config("plot", fig, options)
    assert updated["toImageButtonOptions"]["filename"] == "plot_20261223_101015"
