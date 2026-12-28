"""Test T–S settings validation, restoration and upload isolation.

T–S設定の検証・復元とアップロード解除の独立性を確認する。
"""
import io
import json
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_existing_widget_values_are_resent(monkeypatch):
    import envgeo_ts_settings as ts_settings

    class RecordingState(dict):
        def __setitem__(self, key, value):
            self.writes.append((key, value))
            super().__setitem__(key, value)

    state = RecordingState({'axis': 25.0, 'contour': 0.5})
    state.writes = []
    monkeypatch.setattr(ts_settings.st, 'session_state', state)
    ts_settings.widget_default('axis', 20.0)
    ts_settings.select_default('contour', 0, [1.0, 0.5])
    assert state.writes == [('axis', 25.0), ('contour', 0.5)]


def test_bundled_settings_roundtrip(monkeypatch, direct_settings_download_for_existing_tests):
    captured = {}
    upload = {'bytes': None}
    original_download = st.download_button
    original_uploader = st.file_uploader

    def capture(label, data, *args, **kwargs):
        if label == 'Download T–S settings (JSON)':
            captured['json'] = data
            captured['filename'] = kwargs['file_name']
        return original_download(label, data, *args, **kwargs)

    def fake_upload(label, *args, **kwargs):
        if label == 'Saved T–S settings':
            return io.BytesIO(upload['bytes']) if upload['bytes'] is not None else None
        return original_uploader(label, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    monkeypatch.setattr(st, 'file_uploader', fake_upload)
    app = AppTest.from_file(str(ROOT / 'pages/34_T-S_diagram.py')).run(timeout=120)
    assert not app.exception
    restore_panel = next(x for x in app.get('expander') if x.label == 'Restore T–S settings (JSON)')
    assert not restore_panel.proto.expanded
    assert captured.get('json')
    assert re.fullmatch(r'ts_settings_\d{8}T\d{6}_\d{6}Z\.json', captured['filename'])
    assert json.loads(captured['json'])['settings_prepared_at_utc'].endswith('+00:00')
    datasets = next(x for x in app.multiselect if x.label == 'Choose datasets')
    datasets.set_value([datasets.value[0]])
    next(x for x in app.button if x.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Depth_m')
    next(x for x in app.selectbox if x.label == 'Density contour interval (approx. σ0)').set_value(0.5)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(25.0)
    next(x for x in app.number_input if x.label == 'Temperature maximum').set_value(25.0)
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Colormap').set_value('EnvGeo shallow depth')
    next(x for x in app.checkbox if x.label == 'Reverse colormap').set_value(True)
    next(x for x in app.number_input if x.label == 'Color minimum').set_value(1.0)
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    import envgeo_utils
    assert saved['app_version'] == envgeo_utils.APP_VERSION
    assert {'34_T-S_diagram.py', 'envgeo_ts_settings.py', 'envgeo_utils.py', 'envgeo_user_data.py'} == set(saved['code_sha256'])
    assert saved['display']['ts_diagram_contour_interval'] == 0.5
    assert saved['display']['ts_color_parameter'] == 'Depth_m'
    assert saved['display']['ts_reverse_colormap'] is True
    assert saved['filters']['selected_dataset']
    assert len(saved['filters']['selected_dataset']) == 1
    count_before = [x.value for x in app.markdown if 'Filtered plot:' in str(x.value)]
    assert count_before
    saved_bytes = captured['json']
    next(x for x in app.selectbox if x.label == 'Density contour interval (approx. σ0)').set_value(2.0)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(22.0)
    app.run(timeout=120)
    source = next(x for x in app.radio if x.label.startswith('Data source'))
    source.set_value(source.options[1])
    app.run(timeout=120)
    assert not app.exception
    upload['bytes'] = saved_bytes
    app.run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.radio if x.label.startswith('Data source')) == saved['source']
    assert next(x.value for x in app.selectbox if x.label == 'Color parameter') == 'Depth_m'
    assert next(x.value for x in app.selectbox if x.label == 'Density contour interval (approx. σ0)') == 0.5
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    assert next(x.value for x in app.number_input if x.label == 'Temperature maximum') == 25.0
    assert next(x.value for x in app.selectbox if x.label == 'Colormap') == 'EnvGeo shallow depth'
    assert next(x.value for x in app.checkbox if x.label == 'Reverse colormap') is True
    assert next(x.value for x in app.number_input if x.label == 'Color minimum') == 1.0
    assert json.loads(captured['json'])['filters'] == saved['filters']
    assert [x.value for x in app.markdown if 'Filtered plot:' in str(x.value)] == count_before
    changed = dict(saved, app_version='different-version')
    upload['bytes'] = json.dumps(changed).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('another version or environment' in item.value and 'If you updated the code' in item.value for item in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    changed = dict(saved, code_sha256={**saved['code_sha256'], 'envgeo_ts_settings.py': '0' * 64})
    upload['bytes'] = json.dumps(changed).encode()
    app.run(timeout=120)
    assert any('app version or code differs' in item.value for item in app.warning)
    legacy_code = dict(saved['code_sha256'])
    legacy_code['ts_settings.py'] = legacy_code.pop('envgeo_ts_settings.py')
    upload['bytes'] = json.dumps(dict(saved, code_sha256=legacy_code)).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('app version or code differs' in item.value for item in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    old = {key: value for key, value in saved.items() if key not in ('app_version', 'code_sha256')}
    upload['bytes'] = json.dumps(old).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('information is unavailable' in item.value for item in app.info)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    # Invalid hashes are rejected before any figure setting is applied.
    # 不正な照合値は図の設定を変更する前に拒否する。
    for field in ('fingerprint', 'code_sha256'):
        malformed = json.loads(saved_bytes)
        malformed['display'][f"ts_axis::{saved['source']}::sal_min"] = 22.0
        if field == 'fingerprint':
            malformed[field] = 'z' * 64
        else:
            malformed[field]['envgeo_utils.py'] = 'z' * 64
        upload['bytes'] = json.dumps(malformed).encode()
        app.run(timeout=120)
        assert not app.exception
        assert any('Cannot read settings' in item.value for item in app.error)
        assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    # Unknown fields must not partly apply a different figure setting.
    # 未知の項目を含むJSONは図の設定を部分適用しない。
    for section in ('top', 'filters', 'display'):
        unknown = json.loads(saved_bytes)
        unknown['display'][f"ts_axis::{saved['source']}::sal_min"] = 22.0
        target = unknown if section == 'top' else unknown[section]
        target['future_field'] = 'unknown'
        upload['bytes'] = json.dumps(unknown).encode()
        app.run(timeout=120)
        assert not app.exception
        assert any('fields not supported by this app version' in item.value for item in app.error)
        assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    upload['bytes'] = b'{broken'
    app.run(timeout=120)
    assert not app.exception
    assert any('Cannot read settings' in item.value for item in app.error)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    saved['fingerprint'] = '0' * 64
    upload['bytes'] = json.dumps(saved).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('bundled data differ' in item.value for item in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(26.0)
    app.run(timeout=120)
    upload['bytes'] = saved_bytes
    app.run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0


def test_validation_rejects_invalid_values():
    import envgeo_ts_settings as ts_settings
    source = ts_settings.envgeo_utils.data_source_ENVGEO
    filters = {name: [] for name in ('selected_dataset', 'selected_references', 'selected_cruise', 'selected_months')}
    filters.update({name: [0, 1] for name in ('year_range', 'longitude_range', 'latitude_range', 'depth_range', 'salinity_range', 'd18o_range', 'temperature_range')})
    display = {'ts_color_parameter': 'Single color', 'ts_diagram_contour_interval': 1.0, 'ts_transparency': 0.9}
    display.update({f'ts_axis::{source}::{name}': val for name, val in [('sal_min', 20), ('sal_max', 36), ('temp_min', -1), ('temp_max', 30)]})
    saved = {'format': 'envgeo-ts-settings', 'version': 1, 'source': source, 'fingerprint': '0' * 64, 'filters': filters, 'display': display}
    assert ts_settings.validate(saved) == saved
    with pytest.raises(ValueError):
        ts_settings.validate(dict(saved, version=2))
    for key, value in [('selected_months', [13]), ('depth_range', [2, 1]), ('year_range', [0, float('nan')])]:
        bad = json.loads(json.dumps(saved))
        bad['filters'][key] = value
        with pytest.raises(ValueError):
            ts_settings.validate(bad)
    for key, value in [('ts_diagram_contour_interval', 0.7), ('ts_transparency', 2), ('ts_color_parameter', 'unknown'), ('unexpected', 1)]:
        bad = json.loads(json.dumps(saved))
        bad['display'][key] = value
        with pytest.raises(ValueError):
            ts_settings.validate(bad)


def test_upload_and_settings_clear_independently(monkeypatch, direct_settings_download_for_existing_tests):
    import envgeo_utils

    class Upload(io.BytesIO):
        def __init__(self, content, name):
            super().__init__(content)
            self.name = name

    files, captured = {}, {}
    original_download = st.download_button

    def uploader(label, *args, **kwargs):
        return files.get(kwargs.get('key'))

    def download(label, data, *args, **kwargs):
        if label == 'Download T–S settings (JSON)':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    app = AppTest.from_file(str(ROOT / 'pages/34_T-S_diagram.py')).run(timeout=120)
    saved_json = captured['json']
    files['ts_settings_upload::0'] = Upload(saved_json, 'settings.json')
    app.run(timeout=120)
    assert not app.exception
    assert app.session_state['ts_restored_filters'] is not None
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(25.0).run(timeout=120)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0

    csv = b'Latitude,Longitude,Salinity,Temperature_degC\n35,135,34,15\n'
    files['ts_uploaded_file_0'] = Upload(csv, 'synthetic.csv')
    app.run(timeout=120)
    assert not app.exception
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    next(x for x in app.button if x.label == 'Clear shared uploaded data').click().run(timeout=120)
    assert not app.exception
    assert app.session_state['ts_upload_generation'] == 1
    assert 'ts_settings_upload_generation' not in app.session_state
    assert any('will not be applied automatically' in x.value for x in app.info)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    files.pop('ts_settings_upload::0')
    app.run(timeout=120)
    files['ts_settings_upload::0'] = Upload(saved_json, 'settings.json')
    app.run(timeout=120)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 20.0


    files['ts_uploaded_file_1'] = Upload(csv, 'synthetic.csv')
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(26.0)
    next(x for x in app.number_input if x.label == 'Scatter marker size').set_value(150)
    next(x for x in app.selectbox if x.label == 'Density contour interval (approx. σ0)').select(0.5).run(timeout=120)
    next(x for x in app.button if x.label == 'Clear restored filters and selected JSON').click().run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 26.0
    assert next(x.value for x in app.number_input if x.label == 'Scatter marker size') == 150
    assert next(x.value for x in app.selectbox if x.label == 'Density contour interval (approx. σ0)') == 0.5
    assert 'ts_restored_filters' not in app.session_state
    assert app.session_state['ts_settings_upload_generation'] == 1
    assert app.session_state['ts_upload_generation'] == 1
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(26.0).run(timeout=120)
    files['ts_settings_upload::1'] = Upload(saved_json, 'settings.json')
    app.run(timeout=120)
    assert any('saved without uploaded data' in x.value for x in app.warning)
    next(x for x in app.button if x.label == 'Clear shared uploaded data').click().run(timeout=120)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 26.0
    assert any('will not be applied automatically' in x.value for x in app.info)
    files.pop('ts_settings_upload::1')
    app.run(timeout=120)
    files['ts_settings_upload::1'] = Upload(saved_json, 'settings.json')
    app.run(timeout=120)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 20.0

def test_uploaded_settings_roundtrip_and_mismatch(monkeypatch, direct_settings_download_for_existing_tests):
    class Upload(io.BytesIO):
        def __init__(self, content, name):
            super().__init__(content)
            self.name = name

    files, captured = {}, {}
    original_download = st.download_button

    def uploader(label, *args, **kwargs):
        return files.get(kwargs.get('key'))

    def download(label, data, *args, **kwargs):
        if label == 'Download T–S settings (JSON)':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    csv = b'Latitude,Longitude,Xsal,Ytemp,tracer\n35,135,34,15,10\n36,136,33,12,20\n'
    files['ts_uploaded_file_0'] = Upload(csv, 'synthetic.csv')
    app = AppTest.from_file(str(ROOT / 'pages/34_T-S_diagram.py')).run(timeout=120)
    assert not app.exception
    assert any('Assign different columns for uploaded salinity and temperature' in x.value for x in app.warning)
    next(x for x in app.selectbox if x.label == 'Salinity column').set_value('Xsal')
    next(x for x in app.selectbox if x.label == 'Temperature column').set_value('Ytemp')
    next(x for x in app.selectbox if x.label == 'Uploaded column for color mapping').set_value('tracer')
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Uploaded: tracer')
    next(x for x in app.number_input if x.label == 'Marker size').set_value(180)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(25.0)
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['version'] == 2
    assert saved['upload']['settings']['ts_uploaded_column_Salinity'] == 'Xsal'
    assert saved['upload']['settings']['ts_uploaded_column_Temperature_degC'] == 'Ytemp'
    assert saved['upload']['settings']['ts_uploaded_marker_size'] == 180
    assert saved['display']['ts_color_parameter'] == 'Uploaded: tracer'
    saved_bytes = captured['json']
    next(x for x in app.number_input if x.label == 'Marker size').set_value(120)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(22.0)
    app.run(timeout=120)
    bad = json.loads(saved_bytes)
    bad['upload']['fingerprint'] = '0' * 64
    files['ts_settings_upload::0'] = Upload(json.dumps(bad).encode(), 'wrong.json')
    app.run(timeout=120)
    assert any('Uploaded data differ' in x.value and 'Values, columns, or row order' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 22.0
    files['ts_settings_upload::0'] = Upload(saved_bytes, 'settings.json')
    app.run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.selectbox if x.label == 'Salinity column') == 'Xsal'
    assert next(x.value for x in app.selectbox if x.label == 'Temperature column') == 'Ytemp'
    assert next(x.value for x in app.selectbox if x.label == 'Color parameter') == 'Uploaded: tracer'
    assert next(x.value for x in app.number_input if x.label == 'Marker size') == 180
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    missing_column = json.loads(saved_bytes)
    missing_column['upload']['settings']['ts_uploaded_column_Salinity'] = 'missing column'
    files['ts_settings_upload::0'] = Upload(json.dumps(missing_column).encode(), 'missing.json')
    app.run(timeout=120)
    assert not app.exception
    assert any('uploaded-data column is unavailable' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Marker size') == 180
    next(x for x in app.button if x.label == 'Clear shared uploaded data').click().run(timeout=120)
    files['ts_settings_upload::0'] = Upload(saved_bytes, 'settings.json')
    app.run(timeout=120)
    assert not app.exception
    assert any('Load the original uploaded data' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    files['ts_uploaded_file_0'] = Upload(csv.replace(b'34,15,10', b'34,15,11'), 'different.csv')
    fresh = AppTest.from_file(str(ROOT / 'pages/34_T-S_diagram.py')).run(timeout=120)
    assert not fresh.exception
    assert any('Uploaded data differ' in x.value for x in fresh.warning)
    assert next(x.value for x in fresh.number_input if x.label == 'Salinity minimum') == 20.0
