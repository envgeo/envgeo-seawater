"""Settings downloads are prepared only after current widgets are processed.

現在の入力が反映されてから設定JSONを準備することを確認する。
"""
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('page,field,value,is_depth', [
    ('34_T-S_diagram.py', 'Salinity minimum', 26.0, False),
    ('37_Depth_Profile.py', 'Profile distance limit (m)', 600.0, True),
])
def test_prepare_uses_updated_settings(monkeypatch, page, field, value, is_depth):
    original = st.download_button
    captured = {}
    def download(label, data, *args, **kwargs):
        if kwargs.get('key') in ('ts_settings_json', 'depth_profile_settings_json'):
            captured['json'] = json.loads(data)
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', download)
    app = AppTest.from_file(str(ROOT / 'pages' / page)).run(timeout=120)
    assert not app.exception
    assert 'json' not in captured
    next(x for x in app.number_input if x.label == field).set_value(value)
    next(x for x in app.button if x.label == 'Export current settings as JSON').click()
    app.run(timeout=120)
    assert not app.exception
    assert len(app.get('dialog')) == 1
    saved = captured['json']
    if is_depth:
        assert saved['grouping']['distance_m'] == value
    else:
        assert next(v for k, v in saved['display'].items() if k.endswith('::sal_min')) == value
