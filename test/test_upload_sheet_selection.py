"""Exercise shared browser uploads, Excel sheet choice, and failure messages."""
from io import BytesIO
import base64
import csv
import gzip
from io import StringIO
from pathlib import Path
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import envgeo_utils
import envgeo_user_data

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py'


@pytest.fixture
def streamlit_142_segmented_control_apptest(monkeypatch):
    """Serialize the quick-plot selection correctly in Streamlit 1.42 AppTest.

    Streamlit 1.42のAppTestで単一選択値を正しく送信する。
    """
    if st.__version__ != '1.42.0':
        return
    from streamlit.proto.WidgetStates_pb2 import WidgetState
    from streamlit.testing.v1.element_tree import ButtonGroup

    original = ButtonGroup._widget_state.fget

    def widget_state(widget):
        if widget.key == 'quick_visualizer_2d_mode' and isinstance(widget.value, str):
            value = widget.value
            state = WidgetState()
            state.id = widget.id
            label = widget.format_func(value)
            state.int_array_value.data.append(widget.options.index(label))
            return state
        return original(widget)

    monkeypatch.setattr(ButtonGroup, '_widget_state', property(widget_state))

class Upload(BytesIO):
    def __init__(self, value, name):
        super().__init__(value)
        self.name = name


def test_upload_quality_values_and_year_filter(monkeypatch):
    """Keep invalid source values before filtering / 絞り込み前に不正値の原値を残す。"""
    content = (
        "SampleID,Longitude_degE,Latitude_degN,Depth_m,Year,Month,Salinity,d18O,dD\n"
        "normal,138,35,10,2026,6,34,-0.4,-2\n"
        "d18o_pos,138,35,10,2020,6,34,+inf,-2\n"
        "d18o_neg,138,35,10,2020,6,34,-inf,-2\n"
        "dd_pos,138,35,10,2020,6,34,-0.4,+inf\n"
        "dd_neg,138,35,10,2020,6,34,-0.4,-inf\n"
        "year_2026_1,138,35,10,2026.1,6,34,-0.4,-2\n"
        "year_2020_1,138,35,10,2020.1,6,34,-0.4,-2\n"
        "year_negative,138,35,10,−1,6,34,-0.4,-2\n"
        "blank_control,138,35,10,2020,6,34,,-2\n"
    ).encode()
    exports = {}
    download = st.download_button

    def capture_download(label, data, *args, **kwargs):
        if label == "Download upload quality report (CSV)":
            exports["quality"] = data
        if label == "Download missing-value decisions (CSV)":
            exports["decisions"] = data
        return download(label, data, *args, **kwargs)

    def csv_rows(key):
        return list(csv.DictReader(StringIO(exports[key]().decode("utf-8-sig"))))

    monkeypatch.setattr(st, "file_uploader", lambda label, **kwargs: Upload(content, "quality.csv")
                        if label == "Upload user data" else None)
    monkeypatch.setattr(st, "download_button", capture_download)
    page = ROOT / "pages" / "32_Isotope_Hydrographic_Mapping.py"
    app = AppTest.from_file(str(page), default_timeout=120).run()
    next(w for w in app.sidebar.multiselect if w.label == "Choose datasets").set_value(["Uploaded data"])
    next(b for b in app.button if b.label == "Apply settings!").click()
    app.session_state["iso_map_upload_quality_panel"] = True
    app.run()
    assert not app.exception
    assert next(slider for slider in app.slider if slider.label == "Year").value == (2020, 2026)
    quality_panel = next(
        panel for panel in app.expander
        if panel.label == "Uploaded data quality (before filtering) — 7 flagged"
    )
    assert any(item.value == "Quality-flagged rows: 7 / 9." for item in quality_panel.caption)
    quality = {row["SampleID"]: row for row in csv_rows("quality")}
    assert len(quality) == 7
    for sample, column, raw in (
        ("d18o_pos", "d18O", "inf"), ("d18o_neg", "d18O", "-inf"),
        ("dd_pos", "dD", "inf"), ("dd_neg", "dD", "-inf"),
        ("year_2026_1", "Year", "2026.1"), ("year_2020_1", "Year", "2020.1"),
        ("year_negative", "Year", "−1"),
    ):
        row = quality[sample]
        assert row[column] == ""
        assert row["Quality_Flags"].startswith(column + " ")
        assert f"original={raw}" in row["Quality_Original_Values"]
        if column != "Year":
            assert row["d-excess"] == ""
    assert [row["Accepted by data filters"] for row in csv_rows("decisions")] == ["True"] * 9

    next(w for w in app.radio if w.label == "Unknown filter values").set_value(envgeo_utils.MISSING_FILTER_REQUIRE)
    next(w for w in app.multiselect if w.label == "Fields for the missing-value policy").set_value(["Year"])
    next(b for b in app.button if b.label == "Apply settings!").click()
    app.session_state["iso_map_upload_quality_panel"] = True
    app.run()
    assert not app.exception
    decisions = csv_rows("decisions")
    assert len(decisions) == 9
    assert [row["Filter decision reason"] for row in decisions if row["Accepted by data filters"] == "False"] == [
        "Excluded: unknown Year"
    ] * 3
    assert len(csv_rows("quality")) == 7


@pytest.mark.parametrize(("content", "automatic", "manual_source", "manual_value", "notice"), [
    (b"lon,longitude\n135,140\n", None, "longitude", 140, "Automatic assignment is on hold"),
    (b"Longitude_degE,lon,longitude\n138,135,140\n", 138, "lon", 135,
     "Automatic assignment uses the standard column Longitude_degE"),
    (b"lon\n135\n", 135, None, None, None),
])
def test_upload_longitude_column_resolution(monkeypatch, content, automatic, manual_source, manual_value, notice):
    """Check automatic and explicit assignments / 自動・手動の列割り当てを確認する。"""
    def upload_file(label, *args, **kwargs):
        return Upload(content, "coordinates.csv") if label == "Upload user data" else None

    monkeypatch.setattr(st, "file_uploader", upload_file)
    app = AppTest.from_string("""
import streamlit as st
from envgeo_user_data import render_column_controls, render_upload_panel

data = render_upload_panel("alias_test", "Upload coordinates.", clear_with_callback=True)
mapped = render_column_controls(data, {}, "alias_test", {"Longitude column": "Longitude_degE"})
if "Longitude_degE" in mapped:
    st.write(f"Active longitude: {mapped['Longitude_degE'].iloc[0]}")
""").run()
    assert not app.exception
    choice = next(widget for widget in app.selectbox if widget.label == "Longitude column")
    if automatic is None:
        assert choice.value == envgeo_user_data.COLUMN_NOT_ASSIGNED
        assert not any(item.value.startswith("Active longitude:") for item in app.markdown)
    else:
        assert choice.value == "Longitude_degE"
        assert any(item.value == f"Active longitude: {automatic}" for item in app.markdown)
        source = "Longitude_degE" if notice else "lon"
        assert any(f"Source column: {source}." in item.value for item in app.caption)
    if notice:
        assert any("Conflicting values in " in item.value and notice in item.value for item in app.warning)
        assert {"lon", "longitude"} <= set(choice.options)
        choice.set_value(manual_source)
        app.run()
        assert not app.exception
        assert any(item.value == f"Active longitude: {manual_value}" for item in app.markdown)
        assert any(f"Manually selected. Source column: {manual_source}." in item.value for item in app.caption)
    else:
        assert not app.warning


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


# A synthetic BIFF8 workbook with Notes and Samples sheets, compressed in the
# test so no user data or external XLS-writing dependency is required.
# 架空の旧形式XLSを埋め込み、外部の書き込み依存や利用者データを使わない。
_SYNTHETIC_XLS_GZIP_BASE64 = (
    'H4sIAAAAAAACE+1YTWgTQRT+ZrPbtLVpk9oKrRBCwaptL8VLL22qoD1Ya7UHRQS7TRZdGjchWQ8VwWrNRVFET4qXQi9eql78QQW9'
    'eRAqehAEIdGjJ0HBQ9v1zcsmpppDA1pa2W+Zb968ebMzO2/mze6+WQjlZh+05/EbBuDDslOHmjKdoFRXLARB9Y4jxWJeS8nxsKFQ'
    'V0uOrNHwNPDaL30o/Z2HgvvqS2LgE6XjSGEkaRmRNcQeHoMu5Bj6hUprT8EdSo1o43E1M8eYNzPfY9tnzIOsucrcT7Y5cQwL0ZGu'
    'PncdH1U6uK6RWOARt/nAml604pVcx+evi4Ktht1pU0+sz4qw2oA5kOeGDMtI64kcWsiFc/juRIBvxb36IuLp11YvQPofK/X+Cvqb'
    'igpMwxkXciFmEYCqyhqNNpxtZLJowjlNKvwY00+nEkZmEft5k8q0CYgbmVjaTNlm0qLQnJmy7FOGbcYoFA/rtmmfiRukHk5aJ1km'
    '9ZieMC3TnqJu4r19B+tlTOcYEFwRAwK8MxqI4zQGKYd4fwQpyi/e/fr2wMRo9ARrpjnuF06HbfJx4OCCbEGNG7lGKdV3sdzNfJHv'
    'upXlduYWemzKO0dbXWHfDNtc4tpO6mcX4110e5m8g+Tsl0OPw9nP0Z0kzw/lz7bMv4/OooNOqzi1l9cMekSPuH1L4km0mAs3jnxk'
    'bvsjptQqQXfsjnsENmEJ9SyGmKWFqGAh2ELygNKMhzwFg2Vn6VrMu49Z3cDzrlacd2lRKMnZ8ZVKCpXUUslHJa3MQ+X3eo6w66Fr'
    'zGFF8mWWr9Cp6ONWSoVWCtvcYO5Qft2hm3tkX6OSrz148ODBgwcPHtYLhPt+7nPfFDX3PdTv/tdZorTs/Sb5b3EYSbps+izdC4vy'
    'NKaqWj9boInivcQq2xT/F0ocod7TmMQEj2Oy6vVL3xGi/HlW3TD497ZQtf0vVzPOf9z/T4JNixcAFgAA'
)


def test_xls_sheet_selection_changes_shared_uploaded_data(monkeypatch, streamlit_142_segmented_control_apptest):
    data = gzip.decompress(base64.b64decode(_SYNTHETIC_XLS_GZIP_BASE64))
    assert data.startswith(bytes.fromhex('d0cf11e0a1b11ae1'))
    monkeypatch.setattr(st, 'file_uploader', lambda *args, **kwargs: Upload(data, 'synthetic.xls'))
    app = AppTest.from_file(str(PAGE), default_timeout=120).run(timeout=120)
    assert not app.exception
    sheet = next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet')
    assert sheet.value == 'Notes'
    sheet.select('Samples')
    app.run(timeout=120)
    assert not app.exception
    uploaded = app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]
    assert len(uploaded) == 2
    assert uploaded['Salinity'].tolist() == [34.0, 35.0]
    assert next(x for x in app.sidebar.selectbox if x.label == 'Excel sheet').value == 'Samples'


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


def test_clear_button_works_on_first_upload_and_invalidates_other_page_widget(monkeypatch, streamlit_142_segmented_control_apptest):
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


def test_empty_sheet_clears_data_without_hiding_sheet_selector(monkeypatch, streamlit_142_segmented_control_apptest):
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
