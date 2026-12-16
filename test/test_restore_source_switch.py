"""Restored dataset filters must not prevent switching reference sources.

復元したフィルターが参照データの切替を妨げないことを確認する。
"""
from pathlib import Path
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('page_name,is_depth', [('34_T-S_diagram.py', False), ('37_Depth_Profile.py', True)])
def test_restored_dataset_filter_does_not_block_source_switch(monkeypatch, page_name, is_depth, direct_settings_download_for_existing_tests):
    original_upload, original_download = st.file_uploader, st.download_button
    captured = {}
    state = {'file': None}

    class Upload:
        name = 'settings.json'
        file_id = 'source-switch-test'
        def __init__(self, data):
            self.data, self.size = data, len(data)
        def getvalue(self):
            return self.data

    def uploader(label, *args, **kwargs):
        if label == ('Saved profile settings' if is_depth else 'Saved T–S settings'):
            return state['file']
        return original_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if (is_depth and kwargs.get('key') == 'depth_profile_settings_json') or (not is_depth and label == 'Download T–S settings (JSON)'):
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    app = AppTest.from_file(str(ROOT / 'pages' / page_name)).run(timeout=120)
    source = next(x for x in app.radio if x.label.startswith('Data source'))
    source.set_value(source.options[1]).run(timeout=120)
    datasets = next(x for x in app.multiselect if x.label == 'Choose datasets')
    datasets.set_value(['Around Japan'])
    next(x for x in app.button if x.label == 'Apply settings!').click().run(timeout=120)
    assert not app.exception
    saved = captured['json']
    state['file'] = Upload(saved)
    app.run(timeout=120)
    assert not app.exception
    source = next(x for x in app.radio if x.label.startswith('Data source'))
    source.set_value(source.options[0]).run(timeout=120)
    assert not app.exception
    assert not any('no data found' in str(x.value).lower() for x in app.warning)
    assert any('restored filters were cleared' in str(x.value) for x in app.info)
    assert next(x for x in app.multiselect if x.label == 'Choose datasets').value
    source = next(x for x in app.radio if x.label.startswith('Data source'))
    source.set_value(source.options[1]).run(timeout=120)
    assert not app.exception
    assert not any('no data found' in str(x.value).lower() for x in app.warning)
    assert next(x for x in app.multiselect if x.label == 'Choose datasets').value
    state['file'] = None
    app.run(timeout=120)
    state['file'] = Upload(saved)
    app.run(timeout=120)
    assert not app.exception
    assert next(x for x in app.multiselect if x.label == 'Choose datasets').value == ['Around Japan']


@pytest.mark.parametrize('saved_version,expected', [
    ('other-version', 'The app version differs'),
    (None, 'do not record the app version'),
])
def test_depth_profile_version_notice_preserves_restore(monkeypatch, saved_version, expected, direct_settings_download_for_existing_tests):
    original_upload, original_download = st.file_uploader, st.download_button
    captured = {}
    selected = {'file': None}

    class Upload:
        name = 'settings.json'
        file_id = 'version-test'
        def __init__(self, data):
            self.data, self.size = data, len(data)
        def getvalue(self):
            return self.data

    def uploader(label, *args, **kwargs):
        if label == 'Saved profile settings':
            return selected['file']
        return original_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'depth_profile_settings_json':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    app = AppTest.from_file(str(ROOT / 'pages/37_Depth_Profile.py')).run(timeout=120)
    next(x for x in app.number_input if x.label == 'Profile distance limit (m)').set_value(500.0).run(timeout=120)
    settings = json.loads(captured['json'])
    if saved_version is None:
        settings.pop('displayed_app_version')
    else:
        settings['displayed_app_version'] = saved_version
    next(x for x in app.number_input if x.label == 'Profile distance limit (m)').set_value(100.0).run(timeout=120)
    selected['file'] = Upload(json.dumps(settings).encode())
    app.run(timeout=120)
    assert not app.exception
    assert any(expected in str(x.value) for x in [*app.warning, *app.info])
    assert next(x.value for x in app.number_input if x.label == 'Profile distance limit (m)') == 500.0
