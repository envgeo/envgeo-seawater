"""Salinity settings page round trip / 塩分–同位体設定の画面往復。"""
import io
import json
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest


def test_bundled_roundtrip_and_mismatch(monkeypatch, direct_settings_download_for_existing_tests):
    from matplotlib.figure import Figure
    import envgeo_salinity_settings as sal_settings
    from streamlit.elements.lib import policies

    captured = {}
    notes = []
    selected = {'bytes': None}
    original_download = st.download_button
    original_upload = st.file_uploader
    original_text = Figure.text

    def capture_text(self, x, y, text, *args, **kwargs):
        if 'N=' in str(text) or 'RMSE=' in str(text):
            notes.append(str(text))
        return original_text(self, x, y, text, *args, **kwargs)

    def capture(label, data, *args, **kwargs):
        if label == 'Download salinity–δ¹⁸O settings (JSON)':
            captured['json'] = data
        return original_download(label, data, *args, **kwargs)

    def fake_upload(label, *args, **kwargs):
        if label == 'Saved salinity–δ¹⁸O settings':
            return io.BytesIO(selected['bytes']) if selected['bytes'] is not None else None
        return original_upload(label, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    monkeypatch.setattr(st, 'file_uploader', fake_upload)
    monkeypatch.setattr(Figure, 'text', capture_text)
    page = Path(__file__).resolve().parents[1] / 'pages/31_Salinity-d18O_Relationship.py'
    app = AppTest.from_file(str(page)).run(timeout=120)
    assert not app.exception
    assert any(x.label == 'Restore Sal–δ¹⁸O settings (JSON)' for x in app.get('expander'))
    assert 'json' in captured, [item.value for item in app.warning]
    source = next(x for x in app.radio if x.label.startswith('Data source'))
    source.set_value(source.options[1])
    app.run(timeout=120)
    datasets = next(x for x in app.multiselect if x.label == 'Choose datasets')
    assert len(datasets.value) > 1
    selected_dataset = datasets.value[0]
    datasets.set_value([selected_dataset])
    next(x for x in app.button if x.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(23.0)
    next(x for x in app.checkbox if x.label == 'Include uploaded data in regression').set_value(False)
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Depth_m')
    notes.clear()
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['display']['sal_d18o_include_uploaded_regression'] is False
    assert saved['filters']['selected_dataset'] == [selected_dataset]
    saved_notes = notes.copy()
    assert any('N=' in text for text in saved_notes)
    assert any('RMSE=' in text for text in saved_notes)
    selected['bytes'] = captured['json']
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(25.0)
    datasets = next(x for x in app.multiselect if x.label == 'Choose datasets')
    datasets.set_value(datasets.options)
    next(x for x in app.button if x.label == 'Apply settings!').click()
    notes.clear()
    monkeypatch.setattr(policies, '_shown_default_value_warning', False)
    app.run(timeout=120)
    assert not app.exception
    assert not policies._shown_default_value_warning
    assert not any('was created with a default value' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 23.0
    assert next(x.value for x in app.selectbox if x.label == 'Color parameter') == 'Depth_m'
    assert next(x.value for x in app.checkbox if x.label == 'Include uploaded data in regression') is False
    assert notes[-len(saved_notes):] == saved_notes
    assert json.loads(captured['json'])['filters'] == saved['filters']
    assert any('saved input data match' in x.value for x in app.success)
    missing = dict(saved)
    missing.pop('app_version')
    missing.pop('code_sha256')
    selected['bytes'] = json.dumps(missing).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('information is unavailable' in x.value for x in app.info)
    assert not any('app version or code differs' in x.value for x in app.warning)
    selected['bytes'] = json.dumps(saved).encode()
    with monkeypatch.context() as m:
        m.setattr(sal_settings, 'code_fingerprints', lambda: None)
        app.run(timeout=120)
        assert any('information is unavailable' in x.value for x in app.info)
        assert not any('app version or code differs' in x.value for x in app.warning)
    selected['bytes'] = None
    app.run(timeout=120)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(26.0)
    app.run(timeout=120)
    saved['fingerprint'] = '0' * 64
    selected['bytes'] = json.dumps(saved).encode()
    app.run(timeout=120)
    assert not app.exception
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 26.0
    assert any('bundled data differ' in x.value for x in app.warning)
    selected['bytes'] = b'{invalid'
    app.run(timeout=120)
    assert not app.exception
    assert any('Cannot read settings' in x.value for x in app.error)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 26.0


def test_uploaded_roundtrip_and_mismatch(monkeypatch, direct_settings_download_for_existing_tests):
    from matplotlib.figure import Figure
    from streamlit.elements.lib import policies

    class Upload(io.BytesIO):
        def __init__(self, content, name):
            super().__init__(content)
            self.name = name

    files, captured = {}, {}
    notes = []
    original_download = st.download_button
    original_text = Figure.text

    def capture_text(self, x, y, text, *args, **kwargs):
        if 'N=' in str(text) or 'RMSE=' in str(text):
            notes.append(str(text))
        return original_text(self, x, y, text, *args, **kwargs)

    def uploader(label, *args, **kwargs):
        return files.get(kwargs.get('key'))

    def download(label, data, *args, **kwargs):
        if label == 'Download salinity–δ¹⁸O settings (JSON)':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    monkeypatch.setattr(Figure, 'text', capture_text)
    csv = b'Latitude,Longitude,Xsal,Yiso,tracer\n35,135,34,-0.5,10\n36,136,33,-1,20\n'
    files['sal_d18o_uploaded_file_0'] = Upload(csv, 'synthetic.csv')
    page = Path(__file__).resolve().parents[1] / 'pages/31_Salinity-d18O_Relationship.py'
    app = AppTest.from_file(str(page)).run(timeout=120)
    assert not app.exception
    assert any('Assign different uploaded columns for salinity and δ¹⁸O' in x.value and 'clear shared uploaded data' in x.value for x in app.warning)
    next(x for x in app.selectbox if x.label == 'Salinity column').set_value('Xsal')
    next(x for x in app.selectbox if x.label == 'd18O column').set_value('Yiso')
    next(x for x in app.selectbox if x.label == 'Uploaded column for color mapping').set_value('tracer')
    app.run(timeout=120)
    assert not app.exception
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('Uploaded: tracer')
    next(x for x in app.number_input if x.label == 'Marker size').set_value(180)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(25.0)
    notes.clear()
    app.run(timeout=120)
    assert not app.exception
    assert 'json' in captured, [x.value for x in app.warning]
    saved_bytes = captured['json']
    saved_notes = notes.copy()
    assert any('N=' in text for text in saved_notes)
    assert any('RMSE=' in text for text in saved_notes)
    next(x for x in app.number_input if x.label == 'Marker size').set_value(120)
    next(x for x in app.number_input if x.label == 'Salinity minimum').set_value(22.0)
    app.run(timeout=120)
    bad = json.loads(saved_bytes)
    bad['upload']['fingerprint'] = '0' * 64
    files['sal_d18o_settings_upload::0'] = Upload(json.dumps(bad).encode(), 'wrong.json')
    app.run(timeout=120)
    assert not app.exception
    assert any('Uploaded data differ' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 22.0
    assert next(x.value for x in app.number_input if x.label == 'Marker size') == 120
    files['sal_d18o_settings_upload::0'] = Upload(saved_bytes, 'settings.json')
    notes.clear()
    monkeypatch.setattr(policies, '_shown_default_value_warning', False)
    app.run(timeout=120)
    assert not app.exception
    assert not policies._shown_default_value_warning
    assert not any('was created with a default value' in x.value for x in app.warning)
    assert next(x.value for x in app.selectbox if x.label == 'Salinity column') == 'Xsal'
    assert next(x.value for x in app.selectbox if x.label == 'd18O column') == 'Yiso'
    assert next(x.value for x in app.selectbox if x.label == 'Color parameter') == 'Uploaded: tracer'
    assert next(x.value for x in app.number_input if x.label == 'Marker size') == 180
    assert next(x.value for x in app.number_input if x.label == 'Salinity minimum') == 25.0
    assert notes[-len(saved_notes):] == saved_notes
    assert json.loads(captured['json'])['filters'] == json.loads(saved_bytes)['filters']
    bad = json.loads(saved_bytes)
    bad['upload']['settings']['sal_d18o_uploaded_column_Salinity'] = 'missing column'
    files['sal_d18o_settings_upload::0'] = Upload(json.dumps(bad).encode(), 'missing.json')
    app.run(timeout=120)
    assert not app.exception
    assert any('missing column' in x.value and 'Settings were not applied' in x.value for x in app.warning)
    assert next(x.value for x in app.number_input if x.label == 'Marker size') == 180
    files['sal_d18o_settings_upload::0'] = Upload(saved_bytes, 'settings.json')
    app.run(timeout=120)
    next(x for x in app.button if x.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    assert any('column assignments and color settings may have reset' in x.value and 'select the JSON again' in x.value for x in app.info)
