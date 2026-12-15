"""Invalid settings files must not crash or apply partial filters."""
import importlib.util
import json
from pathlib import Path

import pytest
import pandas as pd


PAGE = Path(__file__).resolve().parents[1] / "pages" / "37_Depth_Profile.py"
spec = importlib.util.spec_from_file_location("depth_profile_invalid_settings", PAGE)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


class FakeUI:
    def __init__(self, data):
        self.data = data
        self.size = len(data)
        self.file_id = "test-file"
        self.session_state = {}
        self.errors = []
        self.infos = []

    def expander(self, *args, **kwargs):
        self.expanded = kwargs.get("expanded", False)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def caption(self, *args, **kwargs):
        pass

    def file_uploader(self, *args, **kwargs):
        return self

    def getvalue(self):
        return self.data

    def error(self, message):
        self.errors.append(message)

    def info(self, message):
        self.infos.append(message)


def settings(filters=None, distance=100):
    return {
        "schema": "envgeo-depth-profile-settings/1",
        "inputs": {"reference_source_selection": page.envgeo_utils.data_source_ENVGEO},
        "grouping": {"distance_m": distance},
        "filters": filters or {},
        "display": {"parameter_label": "Salinity", "parameter_column": "Salinity"},
    }


@pytest.mark.parametrize("data", [
    b"{",
    b"[" * 10000 + b"0" + b"]" * 10000,
    json.dumps(settings(distance=10**400)).encode(),
    *(json.dumps(settings(filters=value)).encode() for value in [
        {"selected_references": [{"bad": "value"}]},
        {"selected_months": [13]},
        {"depth_range": [0, 10**400]},
        {"year_range": [2025, 2020]},
        {"show": "false"},
        {"area_filter_preset": "unknown"},
    ]),
])
def test_invalid_settings_are_rejected_without_applying(monkeypatch, data):
    ui = FakeUI(data)
    monkeypatch.setattr(page, "st", ui)
    page.render_profile_restore({})
    assert len(ui.errors) == 1
    assert ui.errors[0].startswith("Cannot read settings:")
    assert "depth_profile_pending_restore" not in ui.session_state


def test_valid_filter_values_are_accepted():
    page.validate_profile_filters({
        "selected_dataset": ["EnvGeo"], "selected_references": ["Example"],
        "selected_cruise": ["Cruise A", 12], "selected_months": [1, 12],
        "year_range": [2020, 2025], "depth_range": [0.0, 1000.0],
        "show": True, "area_filter_preset": page.envgeo_utils.AREA_FILTER_MANUAL,
    })


def test_restore_section_opens_when_file_is_selected(monkeypatch):
    ui = FakeUI(b"{")
    ui.session_state["depth_profile_restore_file_0"] = ui
    monkeypatch.setattr(page, "st", ui)
    page.render_profile_restore({})
    assert ui.expanded
    assert ui.errors


@pytest.mark.parametrize("data", [b"{", b" " * (1024 * 1024 + 1)])
def test_rejected_file_reports_previous_filters(monkeypatch, data):
    ui = FakeUI(data)
    ui.session_state["depth_profile_restored_filters"] = {"selected_months": [5]}
    monkeypatch.setattr(page, "st", ui)
    page.render_profile_restore({})
    assert ui.errors
    assert any("selected JSON was not applied" in message and "previous restoration" in message for message in ui.infos)
    assert ui.session_state["depth_profile_restored_filters"] == {"selected_months": [5]}


def test_saved_dataset_availability():
    reference = pd.DataFrame({"Dataset": ["EnvGeo", None]})
    assert page.unavailable_profile_datasets(reference, {"selected_dataset": ["EnvGeo", "no_name", page.envgeo_utils.UPLOADED_DATA_LABEL]}) == []
    assert page.unavailable_profile_datasets(reference, {"selected_dataset": ["missing"]}) == ["missing"]
