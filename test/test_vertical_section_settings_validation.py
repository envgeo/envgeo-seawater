"""Validate Vertical Section settings without applying them.

鉛直断面の設定を適用せずに検証する。
"""

import copy
import importlib.util
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from scipy.io import netcdf_file

import envgeo_assets
import envgeo_user_data
import envgeo_utils
import envgeo_vertical_section_settings as section


@pytest.fixture
def snapshot():
    """Representative applied A-B line / 確定済みA-B測線の設定例。"""
    return {
        'format': section.FORMAT, 'version': 1, 'source': envgeo_utils.data_source_ENVGEO,
        'fingerprint': 'a' * 64, 'upload': None, 'app_version': '1.3.6.dev0',
        'filters': {'selected_dataset': ['EnvGeo Dataset'], 'selected_references': [],
            'selected_cruise': [], 'selected_months': [1, 6, 12], 'year_range': [2015, 2021],
            'longitude_range': [120, 145], 'latitude_range': [20, 45], 'depth_range': [0, 1000],
            'salinity_range': [20, 36], 'd18o_range': [-5, 2], 'temperature_range': [0, 30]},
        'section': {'mode': 'A-B section', 'input': 'Manual', 'vertices': [[30.0, 130.0], [31.0, 131.0]]},
        'bathymetry': {'show': True, 'source': 'Built-in GEBCO', 'bottom_fill_limit': 250.0,
                       'fingerprint': None, 'file_type': None, 'dataset_id': 'GEBCO_2025_6min.nc'},
        'display': {'target': 'd18O', 'corridor_km': 30.0, 'show_corridor': True,
            'include_unknown_month': True, 'include_uploaded_interpolation': False, 'max_rows': 5000,
            'resolution': 70, 'smoothing': 1.0, 'max_depth': 500.0, 'color_range': [-2.0, 1.0],
            'colormap': envgeo_utils.recommended_plotly_colormap_label('d18O'), 'reverse_colormap': False,
            'show_color_labels': False, 'show_line_labels': True, 'contour_interval': 0.0,
            'figure_height': 620, 'legend_position': 'Above', 'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0],
            'map_style': envgeo_utils.MAP_MODE_OPTIONS[0], 'colorbar_thickness': 20,
            'colorbar_length': 70, 'colorbar_font_size': 11, 'colorbar_tick_count': 5},
    }


@pytest.fixture
def upload():
    """Synthetic uploaded observation settings / 架空観測データの設定。"""
    return {'fingerprint': 'b' * 64, 'mapping': {'Longitude_degE': 'lon', 'Latitude_degN': 'lat',
            'Depth_m': 'depth', 'target': 'isotope'},
        'marker': {'match_reference': False, 'color_mode': 'Use current colorbar when possible',
            'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
            'size': 140, 'outline_width': 1.2, 'opacity': 0.95, 'outline_color': '#111111'}}


def test_valid_section_modes_and_roundtrip(snapshot, upload):
    """Accept straight, applied dateline polyline, axis and bathymetry cases without mutation.

    直線・日付変更線をまたぐ確定折れ線・軸指定・海底設定を変更せず検証する。
    """
    before = copy.deepcopy(snapshot)
    assert section.validate(json.loads(json.dumps(snapshot))) == before
    assert snapshot == before
    snapshot['section'] = {'mode': 'A-B section', 'input': 'Draw on map',
                           'vertices': [[50, 170], [51, 179], [52, -175]]}
    snapshot['bathymetry'] = {'show': True, 'source': 'Upload bathymetry CSV/Excel',
                              'bottom_fill_limit': 100, 'fingerprint': 'c' * 64,
                              'file_type': 'csv', 'dataset_id': None}
    snapshot['upload'] = upload
    snapshot['display']['include_uploaded_interpolation'] = True
    assert section.validate(snapshot) == snapshot
    snapshot['section'] = {'mode': 'Axis-based', 'axis': 'Distance_km'}
    snapshot['bathymetry'] = {'show': False}
    assert section.validate(snapshot) == snapshot


@pytest.mark.parametrize('key', ['format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'section', 'bathymetry', 'display'])
def test_missing_required_field_is_rejected(snapshot, key):
    """Required fields cannot silently disappear / 必須項目の不足を拒否する。"""
    del snapshot[key]
    with pytest.raises(ValueError):
        section.validate(snapshot)


@pytest.mark.parametrize('group,key,value', [
    ('root', 'format', 'other'), ('root', 'version', True), ('root', 'version', 2),
    ('root', 'fingerprint', 'bad'), ('root', 'source', []), ('root', 'extra', 1),
    ('filters', 'selected_months', [0]), ('filters', 'depth_range', [2, 1]),
    ('filters', 'year_range', [float('nan'), 1]), ('filters', 'extra', 1),
    ('filters', 'apply_upload_geography', False), ('filters', 'uploaded_dataset_mode', False),
    ('filters', 'include_uploaded_dataset', True),
    ('section', 'vertices', []), ('section', 'vertices', [[91, 130], [30, 131]]),
    ('section', 'vertices', [[30, 180], [30, -180]]), ('section', 'vertices', [[30, 130], [31, 131], [32, 132]]),
    ('bathymetry', 'source', 'other'), ('bathymetry', 'bottom_fill_limit', float('inf')),
    ('bathymetry', 'fingerprint', 'c' * 64),
    ('bathymetry', 'dataset_id', None), ('bathymetry', 'file_type', 'csv'),
    ('display', 'target', 'unknown'), ('display', 'color_range', [3, 3]),
    ('display', 'color_range', [0, float('nan')]), ('display', 'resolution', True),
    ('display', 'resolution', 71), ('display', 'max_rows', 10001),
    ('display', 'smoothing', 6), ('display', 'max_depth', -1),
    ('display', 'include_unknown_month', 1), ('display', 'include_uploaded_interpolation', True),
    ('display', 'colormap', 'unknown'), ('display', 'colorbar_length', 101),
    ('display', 'extra', 1),
])
def test_invalid_values_are_rejected_without_mutation(snapshot, group, key, value):
    """Reject malformed settings before application / 不正な設定を適用前に拒否する。"""
    target = snapshot if group == 'root' else snapshot[group]
    target[key] = value
    before = copy.deepcopy(snapshot)
    with pytest.raises(ValueError):
        section.validate(snapshot)
    assert repr(snapshot) == repr(before)


def test_upload_and_bathymetry_incomplete_settings_are_rejected(snapshot, upload):
    """Both observation and bathymetry input metadata must be complete.

    観測と海底データの情報不足を拒否する。
    """
    snapshot['upload'] = upload
    upload['mapping']['Latitude_degN'] = 'lon'
    with pytest.raises(ValueError, match='Duplicate'):
        section.validate(snapshot)
    upload['mapping']['Latitude_degN'] = 'lat'
    snapshot['bathymetry'] = {'show': True, 'source': 'Upload bathymetry CSV/Excel',
                              'bottom_fill_limit': 250, 'fingerprint': None,
                              'file_type': 'xlsx', 'dataset_id': None}
    with pytest.raises(ValueError, match='bathymetry fingerprint'):
        section.validate(snapshot)
    snapshot['bathymetry']['fingerprint'] = 'c' * 64
    del snapshot['display']['target']
    with pytest.raises(ValueError, match='incomplete'):
        section.validate(snapshot)


@pytest.fixture
def inputs(snapshot, upload, tmp_path):
    """Prepared synthetic tables and a small built-in grid / 架空の表と内蔵格子。"""
    bundled = pd.DataFrame({'Dataset': ['EnvGeo Dataset', 'EnvGeo Dataset'],
                            'Longitude_degE': [130., 131.], 'd18O': [-1., 0.]})
    uploaded = pd.DataFrame({'lon': [130., 131.], 'lat': [30., 31.],
                             'depth': [10., 20.], 'isotope': [-0.5, 0.1]})
    snapshot['fingerprint'] = section.fingerprint(bundled)
    snapshot['upload'] = upload
    upload['fingerprint'] = section.fingerprint(uploaded)
    grid_path = tmp_path / 'GEBCO_2025_6min.nc'
    with netcdf_file(str(grid_path), 'w') as grid:
        grid.createDimension('lon', 2)
        grid.createDimension('lat', 2)
        grid.createVariable('lon', 'f', ('lon',))[:] = [130, 131]
        grid.createVariable('lat', 'f', ('lat',))[:] = [30, 31]
        grid.createVariable('elevation', 'f', ('lat', 'lon'))[:] = [[-10, -20], [-30, -40]]
    return bundled, uploaded, grid_path


def _file(name, raw):
    """Small stand-in for Streamlit's uploaded file / アップロードファイルの代用。"""
    return SimpleNamespace(name=name, getvalue=lambda: raw)


def _uploaded_bathy(snapshot, raw, file_type='csv'):
    snapshot['bathymetry'] = {'show': True, 'source': 'Upload bathymetry CSV/Excel',
        'bottom_fill_limit': 250, 'fingerprint': section.bathymetry_fingerprint(raw),
        'file_type': file_type, 'dataset_id': None}


def test_inputs_match_without_mutating_inputs(snapshot, inputs):
    """Match observations and built-in bathymetry without changing the inputs.

    観測データと内蔵海底格子を、入力を変更せず照合する。
    """
    bundled, uploaded, grid_path = inputs
    original_settings = copy.deepcopy(snapshot)
    original_bundled = bundled.copy(deep=True)
    original_uploaded = uploaded.copy(deep=True)
    assert section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source'], gebco_path=grid_path) is None
    assert snapshot == original_settings
    pd.testing.assert_frame_equal(bundled, original_bundled)
    pd.testing.assert_frame_equal(uploaded, original_uploaded)


def test_bundled_gebco_is_readable(snapshot, inputs):
    """Check the actual packaged GEBCO grid as well as the synthetic grid.

    架空格子に加え、実際に同梱されるGEBCO格子を確認する。
    """
    bundled, uploaded, _ = inputs
    path = envgeo_assets.asset_path('bathymetry/GEBCO_2025_6min.nc')
    assert section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source'], gebco_path=path) is None


@pytest.mark.parametrize('change,expected', [
    ('source', 'source differs'), ('missing_bundled', 'bundled data are unavailable'),
    ('missing_dataset_column', 'Dataset column'), ('changed_bundled', 'bundled data differ'),
    ('unknown_dataset', 'Saved datasets are unavailable'), ('missing_upload', 'Load the original uploaded data'),
    ('unexpected_upload', 'Clear shared uploaded data'), ('missing_column', 'columns are missing: lon'),
    ('changed_upload', 'Uploaded data differ'), ('row_order', 'Uploaded data differ'),
    ('column_order', 'Uploaded data differ'), ('missing_gebco', 'grid is unavailable'),
    ('wrong_gebco', 'grid differs'), ('broken_gebco', 'unavailable or unreadable'),
])
def test_input_mismatch_is_explained_without_application(snapshot, inputs, tmp_path, change, expected):
    """Explain each mismatch and retain settings and input tables.

    不一致の理由を示し、設定と入力表を変更しない。
    """
    bundled, uploaded, grid_path = inputs
    source = snapshot['source']
    if change == 'source': source = envgeo_utils.data_source_GLOBAL
    elif change == 'missing_bundled': bundled = None
    elif change == 'missing_dataset_column': bundled = bundled.drop(columns=['Dataset'])
    elif change == 'changed_bundled': bundled.loc[0, 'd18O'] = -2
    elif change == 'unknown_dataset': snapshot['filters']['selected_dataset'] = ['missing dataset']
    elif change == 'missing_upload': uploaded = None
    elif change == 'unexpected_upload': snapshot['upload'] = None
    elif change == 'missing_column': uploaded = uploaded.drop(columns=['lon'])
    elif change == 'changed_upload': uploaded.loc[0, 'isotope'] = 0.8
    elif change == 'row_order': uploaded = uploaded.iloc[::-1].reset_index(drop=True)
    elif change == 'column_order': uploaded = uploaded[uploaded.columns[::-1]]
    elif change == 'missing_gebco': grid_path = None
    elif change == 'wrong_gebco': grid_path = tmp_path / 'other.nc'
    elif change == 'broken_gebco': grid_path.write_bytes(b'not a NetCDF grid')
    before = copy.deepcopy(snapshot)
    old_bundled = None if bundled is None else bundled.copy(deep=True)
    old_uploaded = None if uploaded is None else uploaded.copy(deep=True)
    result = section.check_inputs(snapshot, bundled, uploaded, source=source, gebco_path=grid_path)
    assert expected in result and 'Settings were not applied.' in result
    assert snapshot == before
    if bundled is not None:
        pd.testing.assert_frame_equal(bundled, old_bundled)
    if uploaded is not None:
        pd.testing.assert_frame_equal(uploaded, old_uploaded)


def test_bathymetry_file_matching_and_rejection(snapshot, inputs):
    """Accept the exact file and reject absent, changed or invalid bathymetry.

    一致する海底ファイルを受け付け、欠落・変更・不正ファイルを拒否する。
    """
    bundled, uploaded, _ = inputs
    raw = b'lon,lat,depth_m\n130,30,100\n131,31,200\n'
    _uploaded_bathy(snapshot, raw)
    kwargs = {'source': snapshot['source']}
    assert section.check_inputs(snapshot, bundled, uploaded, bathymetry_file=_file('renamed.csv', raw), **kwargs) is None
    missing = section.check_inputs(snapshot, bundled, uploaded, **kwargs)
    assert 'Load the original bathymetry' in missing
    assert 'Bathymetry source → Upload bathymetry CSV/Excel' in missing
    assert 'Settings were not applied.' in missing
    for file in (_file('data.csv', raw + b'\n'), _file('data.txt', raw)):
        result = section.check_inputs(snapshot, bundled, uploaded, bathymetry_file=file, **kwargs)
        assert 'differs from the saved file' in result and 'Settings were not applied.' in result
    for invalid in (b'lon,lat\n130,30\n', b'lon,lat,depth_m\nno,no,no\n', b'\xff'):
        _uploaded_bathy(snapshot, invalid)
        result = section.check_inputs(snapshot, bundled, uploaded, bathymetry_file=_file('data.csv', invalid), **kwargs)
        assert 'unreadable or lacks usable' in result and 'Settings were not applied.' in result


def test_excel_bathymetry_and_inactive_bathymetry(snapshot, inputs):
    """Check XLSX content; do not require a file for inactive bathymetry.

    XLSX内容を確認し、使用しない海底データは要求しない。
    """
    bundled, uploaded, _ = inputs
    buffer = BytesIO()
    pd.DataFrame({'longitude': [130], 'latitude': [30], 'elevation_m': [-80]}).to_excel(buffer, index=False)
    raw = buffer.getvalue()
    _uploaded_bathy(snapshot, raw, 'xlsx')
    assert section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source'], bathymetry_file=_file('data.xlsx', raw)) is None
    _uploaded_bathy(snapshot, b'not an excel file', 'xlsx')
    result = section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source'], bathymetry_file=_file('data.xlsx', b'not an excel file'))
    assert 'unreadable or lacks usable' in result
    snapshot['section'] = {'mode': 'Axis-based', 'axis': 'Latitude_degN'}
    snapshot['bathymetry'] = {'show': True, 'source': 'Upload bathymetry CSV/Excel',
        'bottom_fill_limit': 250, 'fingerprint': None, 'file_type': None, 'dataset_id': None}
    assert section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source']) is None


def test_bathymetry_column_check_agrees_with_page_loader(snapshot, inputs):
    """Match the actual page loader for supported and missing column names.

    対応列と必須列不足について、実際のページ読込処理と判定を合わせる。
    """
    page_path = Path(__file__).resolve().parents[1] / 'pages' / '53_Vertical_Section_Visualizer.py'
    spec = importlib.util.spec_from_file_location('vertical_section_loader_check', page_path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    bundled, uploaded, _ = inputs
    for raw, usable in ((b'lon,lat,depth_m\n130,30,80\n', True),
                        (b'lon,lat,depth\n130,30,80\n', False)):
        file = _file('data.csv', raw)
        loaded, error = page.load_bathymetry_table(file)
        _uploaded_bathy(snapshot, raw)
        result = section.check_inputs(snapshot, bundled, uploaded, source=snapshot['source'], bathymetry_file=file)
        assert (loaded is not None and error is None) is usable
        assert (result is None) is usable


def test_filter_preview_rejects_mismatched_inputs(snapshot, inputs):
    """Reject input mismatch before filtering and preserve the caller's data.

    データ不一致は試算前に拒否し、入力を変更しない。
    """
    bundled, uploaded, grid_path = inputs
    uploaded.loc[0, 'isotope'] = 99
    before = copy.deepcopy(snapshot)
    original = uploaded.copy(deep=True)
    reason, reference, user = section.preview_saved_filter_rows(
        snapshot, bundled, uploaded, source=snapshot['source'], gebco_path=grid_path)
    assert 'Uploaded data differ' in reason and 'Settings were not applied.' in reason
    assert reference is None and user is None
    assert snapshot == before
    pd.testing.assert_frame_equal(uploaded, original)


@pytest.mark.parametrize('mode', ['axis', 'drawn'])
def test_restore_axis_and_applied_polyline(monkeypatch, mode):
    """Restore an axis section or an already applied polyline.

    軸指定または確定済み折れ線の測線を復元する。
    """
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest
    original = st.file_uploader
    selected = [None]
    captured = {}
    def uploader(label, *args, **kwargs):
        if label == 'Saved vertical section settings' and selected[0] is not None:
            return _file('settings.json', selected[0])
        return original(label, *args, **kwargs)
    def download(_label, data, _filename, *, key):
        captured['snapshot'] = json.loads(data)
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    monkeypatch.setattr(envgeo_utils, 'resolve_map_mode', lambda *_args, **_kwargs: ('Coastline (offline)', False))
    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=180).run(timeout=180)
    assert not app.exception, app.exception
    if mode == 'axis':
        next(widget for widget in app.radio if widget.label == 'Section mode').set_value('Axis-based')
    else:
        app.session_state['vertical_section_active_drawn_line'] = True
        app.session_state['v003_submitted_section_vertices'] = [[30., 125.], [32., 127.], [34., 130.]]
    captured.clear()
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert 'snapshot' in captured, [item.value for item in app.warning]
    saved = copy.deepcopy(captured['snapshot'])
    assert saved['section']['mode'] == ('Axis-based' if mode == 'axis' else 'A-B section')
    if mode == 'drawn':
        assert saved['section']['input'] == 'Draw on map'
        assert len(saved['section']['vertices']) == 3
    next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(800)
    app.run(timeout=180)
    selected[0] = json.dumps(saved).encode()
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert any('Settings were applied once' in item.value for item in app.success)
    assert captured['snapshot']['section'] == saved['section']
    assert captured['snapshot']['display'] == saved['display']


@pytest.mark.parametrize('with_upload', [False, True])
@pytest.mark.parametrize('use_global', [False, True], ids=['envgeo', 'global'])
def test_filter_preview_matches_vertical_section_sidebar(snapshot, upload, monkeypatch, with_upload, use_global):
    """Compare preview rows with the live page's sidebar and required-role mapping.

    試算した行を実ページのサイドバーと必須列対応の結果に照合する。
    """
    import io
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'east,north,level,isotope,Salinity,Temperature_degC,Year,Month\n'
            b'130,30,10,-1,32,20,2020,6\n'
            b'131,31,300,0,33,18,2020,6\n'
            b',,30,0.5,34,15,2020,6\n')
    captured = {}
    original_upload = st.file_uploader
    original_columns = envgeo_user_data.render_column_controls
    original_sidebar = envgeo_utils.sidebar_filter_and_display

    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(data)
        return original_upload(label, *args, **kwargs)

    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy(deep=True)
        return original_columns(frame, *args, **kwargs)

    def sidebar(*args, **kwargs):
        result = original_sidebar(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    if use_global:
        next(widget for widget in app.radio if widget.label == 'Select Data Source:').set_value(envgeo_utils.data_source_GLOBAL)
        app.run(timeout=300)
        assert not app.exception
        snapshot['source'] = envgeo_utils.data_source_GLOBAL

    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = section.fingerprint(bundled)
    snapshot['bathymetry'] = {'show': False}
    raw = captured['raw'] if with_upload else None
    if with_upload:
        upload['fingerprint'] = section.fingerprint(raw)
        snapshot['upload'] = upload

    def compare():
        filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('vertical_section')])
        snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
        if with_upload:
            snapshot['upload']['mapping'] = {
                role: app.session_state[f'vertical_section_uploaded_column_{target}']
                for role, target in (('Longitude_degE', 'Longitude_degE'), ('Latitude_degN', 'Latitude_degN'),
                                     ('Depth_m', 'Depth_m'), ('target', snapshot['display']['target']))}
        old_settings = copy.deepcopy(snapshot)
        old_bundled = bundled.copy(deep=True)
        old_raw = raw.copy(deep=True) if raw is not None else None
        reason, reference, user = section.preview_saved_filter_rows(snapshot, bundled, raw, source=snapshot['source'])
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        # The shared preview may represent missing values as pd.NA rather than NaN.
        # 共通試算では欠損値がNaNではなくpd.NAになる場合がある。
        def comparable(frame):
            frame = frame.reset_index(drop=True).astype(object)
            return frame.where(frame.notna(), None)
        pd.testing.assert_frame_equal(comparable(reference), comparable(actual_ref), check_dtype=False)
        pd.testing.assert_frame_equal(comparable(user), comparable(actual_user), check_dtype=False)
        assert snapshot == old_settings
        pd.testing.assert_frame_equal(bundled, old_bundled)
        if raw is not None:
            pd.testing.assert_frame_equal(raw, old_raw)

    # An incomplete assignment must behave like the actual column panel.
    # 必須列が未割当の状態も、実際の列対応欄と同じ結果にする。
    compare()
    if with_upload:
        for label, value in [('Longitude (Longitude_degE)', 'east'), ('Latitude (Latitude_degN)', 'north'),
                             ('Depth (Depth_m)', 'level'), ('Target parameter (d18O)', 'isotope')]:
            next(widget for widget in app.selectbox if widget.label == label).set_value(value)
        app.run(timeout=150)
        assert not app.exception
        compare()

    next(widget for widget in app.selectbox if widget.label == 'Area filter preset').set_value('East China Sea')
    next(widget for widget in app.radio if widget.label == 'Bundled-data overlap display').set_value(envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE)
    next(widget for widget in app.button if widget.label == 'Apply settings!').click()
    app.run(timeout=150)
    assert not app.exception
    compare()


def test_invalid_bathymetry_excel_shows_message_and_page_recovers(monkeypatch):
    """A malformed Excel upload must not stop the page; a valid replacement works.

    不正なExcelで画面を停止せず、正しい地形データへの差し替えで回復する。
    """
    import io
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class File(io.BytesIO):
        def __init__(self, name, content):
            super().__init__(content)
            self.name = name

    current = [File('broken.xlsx', b'lon,lat,depth_m\n130,30,80\n')]
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == 'Upload bathymetry CSV/Excel':
            return current[0]
        return original(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=180).run(timeout=180)
    input_choice = next((widget for widget in app.radio if widget.label == 'A-B input'), None)
    if input_choice is not None:
        input_choice.set_value('Manual')
        app.run(timeout=180)
    next(widget for widget in app.selectbox if widget.label == 'Bathymetry source').set_value('Upload bathymetry CSV/Excel')
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert any('Bathymetry file could not be read' in item.value for item in app.info)
    assert any(item.label == 'Figure height (px)' for item in app.number_input)

    current[0] = File('valid.csv', b'lon,lat,depth_m\n130,30,80\n131,31,100\n')
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert not any('Bathymetry file could not be read' in item.value for item in app.info)


@pytest.mark.parametrize('with_upload', [False, True], ids=['bundled', 'uploaded'])
def test_page_saves_current_settings_with_bathymetry(monkeypatch, with_upload):
    """Capture actual page export for bundled and synthetic uploaded inputs.

    実ページの保存内容を同梱・架空アップロードと海底地形で確認する。
    """
    import io
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    class Bathymetry(io.BytesIO):
        name = 'bottom.csv'

    observations = (b'east,north,level,isotope,Year,Month\n'
                    b'130,30,10,-1,2020,6\n131,31,300,0,2020,6\n')
    bottom = b'lon,lat,depth_m\n130,30,400\n131,31,500\n'
    original = st.file_uploader
    captured = {}
    provide_bathymetry = [True]
    provide_observations = [True]
    selected_json = [None]

    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(observations) if provide_observations[0] else None
        if with_upload and label == 'Upload bathymetry CSV/Excel':
            return Bathymetry(bottom) if provide_bathymetry[0] else None
        if label == 'Saved vertical section settings' and selected_json[0] is not None:
            return _file('settings.json', selected_json[0])
        return original(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['snapshot'] = json.loads(data)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=180).run(timeout=180)
    assert not app.exception, app.exception
    input_choice = next((widget for widget in app.radio if widget.label == 'A-B input'), None)
    if input_choice is not None:
        input_choice.set_value('Manual')
        app.run(timeout=180)
        assert not app.exception, app.exception
    next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(720)
    next(widget for widget in app.slider if widget.label == 'Half-width of section corridor (km)').set_value(80.0)
    if with_upload:
        for label, value in [('Longitude (Longitude_degE)', 'east'), ('Latitude (Latitude_degN)', 'north'),
                             ('Depth (Depth_m)', 'level'), ('Target parameter (d18O)', 'isotope')]:
            next(widget for widget in app.selectbox if widget.label == label).set_value(value)
        next(widget for widget in app.selectbox if widget.label == 'Bathymetry source').set_value('Upload bathymetry CSV/Excel')
    captured.clear()
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert 'snapshot' in captured, [item.value for item in app.warning]
    saved = captured['snapshot']
    section.validate(saved)
    assert saved['section']['input'] == 'Manual'
    assert saved['display']['target'] == 'd18O'
    assert saved['display']['figure_height'] == 720
    assert saved['display']['corridor_km'] == 80.0
    assert saved['filters']['selected_dataset'] == list(app.session_state[envgeo_utils._uploaded_filter_state_key('vertical_section')]['selected_dataset'])
    next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(800)
    app.run(timeout=180)
    assert not app.exception, app.exception
    if not with_upload:
        # A rejected JSON must not switch the current bundled-data source.
        # 不一致の場合、同梱データの選択も変更しない。
        next(widget for widget in app.radio if widget.label == 'Select Data Source:').set_value(envgeo_utils.data_source_AROUND_JAPAN)
        app.run(timeout=180)
        assert not app.exception, app.exception
        bad_source = copy.deepcopy(saved)
        bad_source['fingerprint'] = 'a' * 64
        selected_json[0] = json.dumps(bad_source).encode()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.radio if widget.label == 'Select Data Source:').value == envgeo_utils.data_source_AROUND_JAPAN
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        assert any('Settings were not applied' in item.value for item in app.warning)
        selected_json[0] = None
        app.run(timeout=180)
    selected_json[0] = json.dumps(saved).encode()
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert next(widget for widget in app.radio if widget.label == 'Select Data Source:').value == saved['source']
    assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 720
    assert any('Settings were applied once' in item.value for item in app.success)
    assert not any('was created with a default value' in item.value for item in app.warning)
    for group in ('filters', 'section', 'bathymetry', 'display', 'upload'):
        assert captured['snapshot'][group] == saved[group], group
    if not with_upload:
        # A subsequent manual source change stays in effect until JSON is reselected.
        # 復元後に手動で切り替えたソースは、再選択まで維持する。
        next(widget for widget in app.radio if widget.label == 'Select Data Source:').set_value(envgeo_utils.data_source_AROUND_JAPAN)
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.radio if widget.label == 'Select Data Source:').value == envgeo_utils.data_source_AROUND_JAPAN
        assert any('select it again' in item.value for item in app.info)
        selected_json[0] = None
        app.run(timeout=180)
        selected_json[0] = json.dumps(saved).encode()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.radio if widget.label == 'Select Data Source:').value == saved['source']
    if with_upload:
        for role, source in saved['upload']['mapping'].items():
            target = saved['display']['target'] if role == 'target' else role
            assert app.session_state[f'vertical_section_uploaded_column_{target}'] == source
        # Clearing observations must not discard figure widgets or the bathymetry.
        # 観測データの解除・再追加で図や海底地形を初期化しない。
        next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(800)
        app.run(timeout=180)
        app.session_state['vertical_section_bathy_upload'] = Bathymetry(bottom)
        provide_observations[0] = False
        next(widget for widget in app.button if widget.label == 'Clear shared uploaded data').click()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        assert app.session_state['vertical_section_saved_bathy_file'].getvalue() == bottom
        assert any('Settings were not applied' in item.value for item in app.warning)
        provide_observations[0] = True
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        assert app.session_state['vertical_section_saved_bathy_file'].getvalue() == bottom
        assert any('select it again' in item.value for item in app.info)
        assert not any('Load the original bathymetry' in item.value for item in app.warning)
        selected_json[0] = None
        app.run(timeout=180)
        selected_json[0] = json.dumps(saved).encode()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 720
        # Changing bathymetry requires reselecting JSON and never reapplies it implicitly.
        # 地形の解除・再追加ではJSONを自動再適用せず、選び直しを案内する。
        next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(800)
        provide_bathymetry[0] = False
        app.session_state['vertical_section_bathy_upload'] = None
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert any('Load the original bathymetry' in item.value for item in app.warning)
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        provide_bathymetry[0] = True
        app.session_state['vertical_section_bathy_upload'] = Bathymetry(bottom)
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert not any('Load the original bathymetry' in item.value for item in app.warning)
        assert any('select it again' in item.value for item in app.info)
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        selected_json[0] = None
        app.run(timeout=180)
        selected_json[0] = json.dumps(saved).encode()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 720
    # Reject mismatched data before changing the currently selected figure setting.
    # データ不一致は、現在の図の設定を変更する前に拒否する。
    next(widget for widget in app.number_input if widget.label == 'Figure height (px)').set_value(800)
    bad = copy.deepcopy(saved)
    bad['fingerprint'] = 'a' * 64
    selected_json[0] = json.dumps(bad).encode()
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
    assert any('Settings were not applied' in item.value for item in app.warning)
    cases = []
    bad_depth = copy.deepcopy(saved)
    bad_depth['display']['max_depth'] = 9999999.0
    cases.append(bad_depth)
    if with_upload:
        bad_upload = copy.deepcopy(saved)
        bad_upload['upload']['fingerprint'] = 'b' * 64
        cases.append(bad_upload)
        bad_bathy = copy.deepcopy(saved)
        bad_bathy['bathymetry']['fingerprint'] = 'c' * 64
        cases.append(bad_bathy)
    for bad in cases:
        selected_json[0] = json.dumps(bad).encode()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
        assert any('Settings were not applied' in item.value for item in app.warning)
    selected_json[0] = b'{broken'
    app.run(timeout=180)
    assert not app.exception, app.exception
    assert next(widget for widget in app.number_input if widget.label == 'Figure height (px)').value == 800
    assert any('Settings were not applied' in item.value for item in app.error)
    selected_json[0] = None
    if with_upload:
        assert saved['upload']['mapping'] == {'Longitude_degE': 'east', 'Latitude_degN': 'north',
                                              'Depth_m': 'level', 'target': 'isotope'}
        assert saved['bathymetry']['fingerprint'] == section.bathymetry_fingerprint(bottom)
        assert saved['bathymetry']['file_type'] == 'csv'
        # The upload panel normalizes the data before storing it in the session.
        # アップロード欄はデータを正規化してからセッションに保存する。
        assert saved['upload']['fingerprint'] == section.fingerprint(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY])
        provide_bathymetry[0] = False
        captured.clear()
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert 'snapshot' not in captured
        assert any('Select the original bathymetry file before saving' in item.value for item in app.warning)
    else:
        assert saved['upload'] is None
        assert saved['bathymetry']['source'] == 'Built-in GEBCO'


@pytest.mark.parametrize('use_global', [False, True], ids=['envgeo', 'global'])
def test_filter_preview_matches_sidebar_with_out_of_range(snapshot, monkeypatch, use_global):
    """Compare saved-range fallbacks and empty selections with the real sidebar.

    範囲外の保存値と0件の条件を、実際の共通サイドバーと比較する。
    """
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=300).run(timeout=300)
    assert not app.exception
    if use_global:
        next(widget for widget in app.radio if widget.label == 'Select Data Source:').set_value(envgeo_utils.data_source_GLOBAL)
        app.run(timeout=300)
        assert not app.exception
        snapshot['source'] = envgeo_utils.data_source_GLOBAL
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = section.fingerprint(bundled)
    snapshot['bathymetry'] = {'show': False}
    saved = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('vertical_section')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in saved.items()}
    captured = {}
    original_sidebar = envgeo_utils.sidebar_filter_and_display

    def sidebar(*args, **kwargs):
        kwargs['restored_filters'] = snapshot['filters']
        kwargs['restore_prefix'] = captured['prefix']
        result = original_sidebar(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    for outside in (False, True):
        if outside:
            for key in ('year_range', 'longitude_range', 'latitude_range', 'depth_range',
                        'salinity_range', 'd18o_range', 'temperature_range'):
                snapshot['filters'][key] = [-100000, 100000]
        captured['prefix'] = f'vertical_preview_{use_global}_{outside}'
        app.run(timeout=300)
        assert not app.exception, app.exception
        if outside:
            assert any('outside the available range' in item.value for item in app.warning)
        before = copy.deepcopy(snapshot)
        reason, reference, user = section.preview_saved_filter_rows(snapshot, bundled, None, source=snapshot['source'])
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_ref.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)
        assert snapshot == before

    # The current sidebar stops before returning a frame when no dataset is selected.
    # Datasetが未選択で0件の場合、現在のサイドバーは表を返す前に停止する。
    snapshot['filters']['selected_dataset'] = []
    snapshot['filters']['include_uploaded_dataset'] = False
    captured.pop('filtered', None)
    captured['prefix'] = f'vertical_preview_{use_global}_empty'
    app.run(timeout=300)
    assert not app.exception, app.exception
    assert any('no data found' in item.value.lower() for item in app.warning)
    assert 'filtered' not in captured
    reason, reference, user = section.preview_saved_filter_rows(snapshot, bundled, None, source=snapshot['source'])
    assert 'select no data' in reason and 'Settings were not applied.' in reason
    assert reference.empty and user.empty


@pytest.mark.parametrize('empty_filter', ['selected_references', 'longitude_range', 'depth_range', 'temperature_range'])
def test_filter_preview_matches_sidebar_when_a_later_filter_selects_no_rows(snapshot, monkeypatch, empty_filter):
    """Reject zero rows at intermediate and final filtering stages.

    フィルター途中と最後で0件になる場合も、サイドバーと同様に拒否する。
    """
    from streamlit.testing.v1 import AppTest

    bundled = pd.DataFrame({
        'Dataset': ['EnvGeo Dataset', 'EnvGeo Dataset'], 'reference': ['Test', 'Test'],
        'Transect': ['Test', 'Test'], 'Year': [2020, 2020], 'Month': [6, 6],
        'Longitude_degE': [120., 140.], 'Latitude_degN': [30., 31.], 'Depth_m': [10., 30.],
        'Salinity': [32., 34.], 'd18O': [-1., 0.], 'Temperature_degC': [10., 20.],
    })
    snapshot['fingerprint'] = section.fingerprint(bundled)
    snapshot['bathymetry'] = {'show': False}
    snapshot['filters'] = {
        'selected_dataset': ['EnvGeo Dataset'], 'selected_references': ['Test'], 'selected_cruise': ['Test'],
        'selected_months': [6], 'year_range': [2020, 2020], 'longitude_range': [120, 140],
        'latitude_range': [30, 31], 'depth_range': [10, 30], 'salinity_range': [32, 34],
        'd18o_range': [-1, 0], 'temperature_range': [10, 20],
    }
    snapshot['filters'][empty_filter] = {
        'selected_references': [], 'longitude_range': [130, 130],
        'depth_range': [20, 20], 'temperature_range': [15, 15],
    }[empty_filter]
    monkeypatch.setattr(envgeo_utils, 'load_isotope_data', lambda *args, **kwargs: bundled.copy(deep=True))
    captured = {}
    original_sidebar = envgeo_utils.sidebar_filter_and_display

    def sidebar(*args, **kwargs):
        kwargs['restored_filters'] = snapshot['filters']
        kwargs['restore_prefix'] = f'vertical_empty_{empty_filter}'
        result = original_sidebar(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    page = Path(__file__).resolve().parents[1] / 'pages/53_Vertical_Section_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception, app.exception
    assert any('no data found' in item.value.lower() for item in app.warning)
    assert 'filtered' not in captured
    reason, reference, user = section.preview_saved_filter_rows(snapshot, bundled, None, source=snapshot['source'])
    assert 'select no data' in reason and 'Settings were not applied.' in reason
    assert reference.empty and user.empty
