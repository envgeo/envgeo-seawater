"""Invalid coordinates do not distort shared filters or discard observations."""
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import envgeo_utils

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(autouse=True)
def online_map(monkeypatch):
    monkeypatch.setattr(envgeo_utils, 'check_online_connectivity', lambda mode='Standard': True)


def synthetic_rows():
    return pd.DataFrame({
        'Longitude_degE': [135., 999., 999., np.inf],
        'Latitude_degN': [35., 999., 36., 37.],
        'Depth_m': [10., 20., 30., 40.], 'Salinity': [34., 33., 32., 31.],
        'Temperature_degC': [15., 12., 10., 9.], 'd18O': [-.3, -.5, -.7, -.9],
        'dD': [-2., -4., -6., -8.], 'Year': [2020]*4, 'Month': [6]*4,
        'Profile_ID': ['P1', 'P2', 'P3', 'P4'],
    })


def test_invalid_coordinate_quality_preserves_values_and_flags():
    source = synthetic_rows()
    result = envgeo_utils.prepare_uploaded_data(source)
    assert result['Longitude_degE'].tolist()[:3] == [135., 999., 999.]
    assert np.isinf(result['Longitude_degE'].iloc[3])
    assert result['Latitude_degN'].iloc[1] == 999.
    assert 'Longitude_degE' in result['Quality_Flags'].iloc[1]
    assert 'Latitude_degN' in result['Quality_Flags'].iloc[1]
    assert 'Longitude_degE' in result['Quality_Flags'].iloc[3]
    assert '999' in result['Quality_Original_Values'].iloc[1]
    assert source.loc[1, 'Longitude_degE'] == 999.
    converted = envgeo_utils.prepare_uploaded_data(pd.DataFrame({'Longitude_degE': [190., -181.], 'Latitude_degN': [35., 36.]}))
    assert converted['Longitude_degE'].tolist() == [-170., 179.]
    assert not converted['Quality_Flags'].str.contains('Longitude').any()


@pytest.mark.parametrize(('page', 'export_key'), [
    ('31_Salinity-d18O_Relationship.py', 'sal_d18o_download_uploaded'),
    ('34_T-S_diagram.py', 'ts_diagram_filtered_uploaded_csv'),
    ('03_[Interactive]_2Dplus_Visualizer.py', 'interactive_2d_salinity_d18o_filtered_uploaded_csv'),
    ('04_[Interactive]_3D_4D_Visualizer.py', 'interactive_3d_filtered_uploaded_csv'),
])
def test_shared_filter_preserves_invalid_coordinate_rows(page, export_key, monkeypatch):
    exports = {}
    prepared = page.startswith(('03_', '04_'))
    download_key = f'{export_key}_prepared' if prepared else export_key
    original_download = st.download_button
    original_pyplot = st.pyplot
    def capture_figure(fig, *args, **kwargs):
        if fig._suptitle is not None:
            exports['title'] = fig._suptitle.get_text()
        return original_pyplot(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'pyplot', capture_figure)
    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == download_key:
            exports['upload'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'pages' / page), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(synthetic_rows())
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=120)
    assert not app.exception
    slider = lambda label: next(x for x in app.sidebar.slider if x.label == label)
    assert slider('Longitude').value == (135, 136)
    assert slider('Latitude').value == (35, 37)
    if page.startswith('31_'):
        assert '999' not in exports['title']
        assert '135' in exports['title'] and '136' in exports['title']
    if prepared:
        app.button(key=export_key).click().run(timeout=120)
        assert not app.exception
    result = exports['upload']
    assert len(result) == 4
    assert result['Longitude_degE'].iloc[1:3].tolist() == [999., 999.]
    assert np.isinf(result['Longitude_degE'].iloc[3])
    assert result['Plotted'].tolist() == [True]*4
    assert 'Longitude_degE' in result['Quality_Flags'].iloc[1]
    messages = [str(item.value) for item in [*app.markdown, *app.caption]]
    assert any('1 / 4' in text and ('map' in text.lower() or 'locations' in text.lower()) for text in messages), messages
    map_fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    uploads = [t for t in map_fig['data'] if t.get('name') in ('Uploaded data', 'Uploaded data (no color value)')]
    assert sum(len(t.get('lat', [])) for t in uploads) == 1


def test_single_pole_and_entirely_invalid_coordinates_do_not_create_invalid_slider_bounds():
    for rows, expected_lat in [
        (pd.DataFrame({'Longitude_degE':[180.], 'Latitude_degN':[90.], 'Salinity':[34.], 'd18O':[-.3]}), (89, 90)),
        (pd.DataFrame({'Longitude_degE':[999.], 'Latitude_degN':[999.], 'Salinity':[34.], 'd18O':[-.3]}), (-90, 90)),
    ]:
        app = AppTest.from_file(str(ROOT / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'), default_timeout=120)
        app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(rows)
        app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
        app.run(timeout=120)
        next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
        app.run(timeout=120)
        assert not app.exception
        assert next(x for x in app.sidebar.slider if x.label == 'Latitude').value == expected_lat


def test_location_extraction_csv_excludes_invalid_coordinates(monkeypatch):
    exports = {}
    original_download = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == 'interactive_2d_locations_filtered_uploaded_csv_prepared':
            exports['upload'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(synthetic_rows())
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.radio if x.label == 'Plot type').set_value('Extract sampling data from map')
    app.run(timeout=120)
    assert not app.exception
    app.button(key='interactive_2d_locations_filtered_uploaded_csv').click().run(timeout=120)
    assert not app.exception
    result = exports['upload']
    assert result['Plotted'].tolist() == [True, False, False, False]
    assert 'longitude outside valid range' in result.loc[2, 'Plot exclusion reason']
    assert 'invalid Longitude_degE' in result.loc[3, 'Plot exclusion reason']


def test_location_extraction_worldwide_colorbar_is_outside_plot():
    rows = synthetic_rows().iloc[:3].copy()
    rows['Longitude_degE'] = [-170., 20., 160.]
    rows['Latitude_degN'] = [-45., 10., 55.]
    app = AppTest.from_file(str(ROOT / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(rows)
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic_world.csv'
    app.run(timeout=120)
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    next(x for x in app.radio if x.label == 'Plot type').set_value('Extract sampling data from map')
    app.run(timeout=120)
    assert not app.exception
    fig = json.loads(app.get('plotly_chart')[0].proto.spec)
    colorbar = fig['layout']['coloraxis']['colorbar']
    assert colorbar['orientation'] == 'h' and colorbar['y'] < 0
    assert fig['layout']['margin']['b'] >= 130
    assert fig['layout']['dragmode'] == 'zoom'
    assert fig['layout']['xaxis']['range'][1] - fig['layout']['xaxis']['range'][0] > 100
    assert fig['layout']['width'] - fig['layout']['margin']['l'] - fig['layout']['margin']['r'] == fig['layout']['height'] - fig['layout']['margin']['t'] - fig['layout']['margin']['b']
    assert fig['layout']['xaxis']['constrain'] == 'range'
    assert fig['layout']['yaxis']['constrain'] == 'range'
    assert not any(x.label == 'Figure height (px)' for x in app.number_input)


def test_upload_unreadable_coordinates_and_invalid_dates_preserve_quality_details():
    source = pd.DataFrame({
        'Longitude_degE': ['139°46′01″', None, 135, 135, 135],
        'Latitude_degN': ['35°40′52″', ' ', 35, 35, 35],
        'Year': [2020] * 5, 'Month': [6, None, 13, 6, 6],
        'Day': [15, None, 15, 40, 31],
    })
    prepared = envgeo_utils.prepare_uploaded_data(source)
    assert pd.isna(prepared.loc[0, 'Longitude_degE'])
    assert pd.isna(prepared.loc[0, 'Latitude_degN'])
    assert '139°46′01″' in prepared.loc[0, 'Quality_Original_Values']
    assert '35°40′52″' in prepared.loc[0, 'Quality_Original_Values']
    assert 'could not be read' in prepared.loc[0, 'Quality_Flags']
    assert prepared.loc[1, 'Quality_Flags'] == ''
    assert prepared.loc[2, 'Month'] == 13 and 'Month' in prepared.loc[2, 'Quality_Flags']
    assert prepared.loc[3, 'Day'] == 40 and 'Day' in prepared.loc[3, 'Quality_Flags']
    assert prepared.loc[4, 'Quality_Flags'] == ''
    assert source.loc[0, 'Longitude_degE'] == '139°46′01″'


def test_invalid_month_warning_and_csv_filter(monkeypatch):
    source = pd.DataFrame({
        'Case': ['valid', 'invalid', 'missing'], 'Longitude_degE': [135.] * 3,
        'Latitude_degN': [35.] * 3, 'Year': [2020] * 3, 'Month': [6, 13, None],
        'Day': [15, 15, 40], 'Depth_m': [10.] * 3, 'Salinity': [34.] * 3,
        'Temperature_degC': [20.] * 3, 'd18O': [-0.3] * 3,
    })
    exports = {}
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        mime = kwargs.get('mime', args[1] if len(args) > 1 else None)
        if mime == 'text/csv':
            frame = pd.read_csv(io.BytesIO(data), low_memory=False)
            if 'Case' in frame.columns:
                exports['excluded' if 'Data source' in frame.columns else 'csv'] = frame
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py'), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(source)
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    assert not app.exception
    assert any('Excluded by month filter: 1 rows with invalid month values' in str(x.value) for x in app.warning)
    app.button(key='quick_visualizer_download_filtered').click().run(timeout=120)
    assert not app.exception
    assert exports['csv']['Case'].tolist() == ['valid', 'missing']
    assert 'Day' in exports['csv'].loc[1, 'Quality_Flags']
    app.button(key='invalid_month_excluded_rows_csv').click().run(timeout=120)
    assert not app.exception
    assert exports['excluded']['Case'].tolist() == ['invalid']
    assert exports['excluded'].loc[0, 'Month'] == 13
    assert exports['excluded'].loc[0, 'Data source'] == 'Uploaded data'
    assert 'Month' in exports['excluded'].loc[0, 'Quality_Flags']
    assert 'original=13' in exports['excluded'].loc[0, 'Quality_Original_Values']


def test_upload_fractional_month_is_flagged_without_crashing():
    source = pd.DataFrame({'Longitude_degE': [135.], 'Latitude_degN': [35.],
                           'Month': [6.5], 'Day': [15]})
    result = envgeo_utils.prepare_uploaded_data(source)
    assert result.loc[0, 'Month'] == 6.5
    assert 'Month' in result.loc[0, 'Quality_Flags']
    assert '6.5' in result.loc[0, 'Quality_Original_Values']


def test_invalid_month_exclusion_table_identifies_sources_without_internal_fields():
    rows = pd.DataFrame({'Dataset': ['Around Japan', 'Uploaded data'],
                         envgeo_utils.OVERLAP_SOURCE_COLUMN: ['NASA GISS global', None],
                         envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN: [12, None],
                         'Month': [13, 14], 'Case': ['reference', 'upload']})
    table = envgeo_utils.invalid_month_exclusion_table(rows)
    assert table['Data source'].tolist() == ['NASA GISS global', 'Uploaded data']
    assert envgeo_utils.OVERLAP_SOURCE_COLUMN not in table
    assert envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN not in table
    assert table['Case'].tolist() == ['reference', 'upload']


def test_invalid_month_details_available_when_all_rows_are_excluded(monkeypatch):
    source = pd.DataFrame({'Case': ['invalid'], 'Longitude_degE': [135.],
                           'Latitude_degN': [35.], 'Year': [2020], 'Month': [13],
                           'Day': [15], 'Depth_m': [10.], 'Salinity': [34.],
                           'Temperature_degC': [20.], 'd18O': [-0.3]})
    exports = {}
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        if label == 'Download excluded rows (CSV)':
            exports['excluded'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = AppTest.from_file(str(ROOT / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py'), default_timeout=120)
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(source)
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.run(timeout=120)
    assert not app.exception
    app.button(key='invalid_month_excluded_rows_csv').click().run(timeout=120)
    assert not app.exception
    assert exports['excluded']['Month'].tolist() == [13]
    assert any('Rows excluded for invalid month' == x.label for x in app.sidebar.expander)
