"""Exercise shared browser uploads, Excel sheet choice, and failure messages."""
from io import BytesIO
from pathlib import Path
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import envgeo_utils
import envgeo_user_data

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py'

class Upload(BytesIO):
    def __init__(self, value, name):
        super().__init__(value)
        self.name = name


@pytest.mark.parametrize(('content', 'expected'), [
    (b'Latitude;Longitude;Salinity\n35;135;34\n', True),
    (b'Latitude;Longitude;Salinity\n35,1;135,2;34,5\n', True),
    (b'Latitude,Longitude,Remarks\n35,135,"sample; note"\n', False),
    (b'"header; text"\n"sample; note"\n', False),
    (b'Latitude,Longitude,Salinity\n35,135,34\n', False),
])
def test_semicolon_header_detection(content, expected):
    assert envgeo_user_data.possibly_semicolon_delimited(content) is expected


def test_semicolon_upload_warns_without_automatic_conversion(monkeypatch):
    data = b'Latitude;Longitude;Salinity\n35;135;34\n'
    monkeypatch.setattr(st, 'file_uploader', lambda *a, **kw: Upload(data, 'synthetic.csv'))
    app = AppTest.from_file(str(PAGE), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert any('may use semicolons' in str(item.value) for item in app.warning)
    assert any('UTF-8' in str(item.value) and 'decimal separator' in str(item.value) for item in app.caption)
    uploaded = app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]
    assert 'Latitude;Longitude;Salinity' in uploaded.columns


def excel_data():
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        pd.DataFrame({'Notes': ['explanation']}).to_excel(writer, sheet_name='Notes', index=False)
        pd.DataFrame({'Latitude': [35., 36.], 'Longitude': [135., 136.],
                      'Salinity': [34., 35.], 'd18O': [-.3, .1]}).to_excel(writer, sheet_name='Samples', index=False)
    return buf.getvalue()


def test_excel_sheet_selection_changes_shared_uploaded_data(monkeypatch):
    upload = Upload(excel_data(), 'synthetic.xlsx')
    monkeypatch.setattr(st, 'file_uploader', lambda *a, **kw: upload)
    app = AppTest.from_file(str(PAGE), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert app.sidebar.selectbox(key=next(x.key for x in app.sidebar.selectbox if x.label == 'Excel sheet')).value == 'Notes'
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    assert any(x.label == 'Clear shared uploaded data' for x in app.sidebar.button)
    next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet').select('Samples')
    app.run(timeout=120)
    assert not app.exception
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 2
    assert any('Samples' in str(x.value) and '2' in str(x.value) for x in app.success)


@pytest.mark.parametrize(('value','name','message'), [(b'', 'synthetic.csv', 'empty or has no readable columns'), (b'Latitude,Longitude,Salinity,d18O\n', 'synthetic.csv', 'no data rows'), (b'not an Excel file', 'broken.xlsx', 'Could not read uploaded file')])
def test_empty_upload_reports_reason_and_clears_previous(monkeypatch, value, name, message):
    monkeypatch.setattr(st, 'file_uploader', lambda *a, **kw: Upload(value, name))
    app = AppTest.from_file(str(PAGE), default_timeout=120)
    previous = envgeo_utils.prepare_uploaded_data(pd.DataFrame({'Latitude': [35.], 'Longitude': [135.], 'Salinity': [34.], 'd18O': [-.3]}))
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = previous
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'previous.csv'
    app.run(timeout=120)
    assert not app.exception
    assert any(message in str(x.value) for x in [*app.warning, *app.error])
    assert any('No uploaded data are currently in use' in str(x.value) for x in app.caption)
    assert envgeo_utils.UPLOAD_SESSION_DATA_KEY not in app.session_state
    assert envgeo_utils.UPLOAD_SESSION_FILENAME_KEY not in app.session_state
    assert any(x.label == 'Clear shared uploaded data' for x in app.sidebar.button)


def test_header_only_without_previous_data_reports_no_rows(monkeypatch):
    monkeypatch.setattr(st, 'file_uploader', lambda *a, **kw: Upload(b'Latitude,Longitude,Salinity,d18O\n', 'synthetic.csv'))
    app = AppTest.from_file(str(PAGE), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert any('no data rows' in str(x.value) for x in app.warning)
    assert any('No uploaded data rows are available' in str(x.value) for x in app.info)


def test_clear_button_works_on_first_upload_and_invalidates_other_page_widget(monkeypatch):
    data = b'Latitude,Longitude,Salinity,d18O\n35,135,34,-0.3\n'
    def upload_for_generation(*args, **kwargs):
        return Upload(data, 'new.csv') if kwargs.get('key', '').endswith('_0') else None
    monkeypatch.setattr(st, 'file_uploader', upload_for_generation)
    app = AppTest.from_file(str(PAGE), default_timeout=120)
    app.session_state['interactive_2d_uploaded_file_0'] = 'stale'
    app.run(timeout=120)
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    next(x for x in app.sidebar.button if x.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    assert envgeo_utils.UPLOAD_SESSION_DATA_KEY not in app.session_state
    assert 'interactive_2d_uploaded_file_0' not in app.session_state


def test_empty_sheet_clears_data_without_hiding_sheet_selector(monkeypatch):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        pd.DataFrame({'Latitude': [35.], 'Longitude': [135.], 'Salinity': [34.], 'd18O': [-.3]}).to_excel(writer, sheet_name='Samples', index=False)
        pd.DataFrame(columns=['Latitude', 'Longitude']).to_excel(writer, sheet_name='Empty', index=False)
    monkeypatch.setattr(st, 'file_uploader', lambda *a, **kw: Upload(buf.getvalue(), 'sheets.xlsx'))
    app = AppTest.from_file(str(PAGE), default_timeout=120).run(timeout=120)
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet').select('Empty')
    app.run(timeout=120)
    assert not app.exception
    assert envgeo_utils.UPLOAD_SESSION_DATA_KEY not in app.session_state
    assert next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet').value == 'Empty'
    assert any('no data rows' in str(x.value) for x in app.warning)
    next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet').select('Samples')
    app.run(timeout=120)
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
