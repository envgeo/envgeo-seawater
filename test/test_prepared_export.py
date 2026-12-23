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
    assert exports[0][1]["key"] == "export_prepared"
