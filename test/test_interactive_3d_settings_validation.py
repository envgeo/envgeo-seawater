"""Validate 3D/4D settings / 3D/4D設定の検証を確認する。"""

import copy
import json

import pandas as pd
import pytest

import envgeo_interactive_3d_settings as settings
import envgeo_user_data
import envgeo_utils


def test_unreadable_json_reports_no_settings_applied(monkeypatch):
    """Explain that malformed JSON was not applied / 不正JSONは未適用と案内する。"""
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    original = st.file_uploader
    selected = {'json': None}

    def uploader(label, *args, **kwargs):
        if label == 'Saved interactive 3D/4D settings' and selected['json'] is not None:
            return io.BytesIO(selected['json'])
        return original(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    plot_type = next(w for w in app.radio if w.label == 'Plot type')
    plot_type.set_value(settings.VIEW_LABELS[2])
    app.run(timeout=150)
    selected['json'] = b'{ invalid json'
    app.run(timeout=150)
    assert not app.exception
    assert any('Cannot read settings:' in e.value and 'Settings were not applied.' in e.value for e in app.error)
    assert next(w.value for w in app.radio if w.label == 'Plot type') == settings.VIEW_LABELS[2]


def test_source_switch_notice_and_reselection(monkeypatch):
    """Show one reselection instruction after a source switch and allow restoration.

    データソース切替後の再選択案内は一度だけ表示し、再復元できる。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    selected, captured = {'json': None}, {}
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == 'Saved interactive 3D/4D settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Prepare settings JSON', key=f'{key}_prepare')

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    saved = captured['json']
    selected['json'] = saved
    app.run(timeout=150)
    assert any('Settings were applied once' in item.value for item in app.success)
    next(w for w in app.radio if w.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_AROUND_JAPAN)
    app.run(timeout=150)
    assert not app.exception
    notices = [item.value for item in app.info]
    assert sum('select it again' in value for value in notices) == 1
    assert any('data source changed' in value and 'filters were cleared' in value for value in notices)
    assert not any('Settings were applied once' in item.value for item in app.success)
    app.run(timeout=150)
    assert not app.exception
    assert sum('select it again' in item.value for item in app.info) == 1
    selected['json'] = None
    app.run(timeout=150)
    selected['json'] = saved
    app.run(timeout=150)
    assert not app.exception
    assert any('Settings were applied once' in item.value for item in app.success)
    assert next(w.value for w in app.radio if w.label == 'Data source (see Home > About)') == envgeo_utils.data_source_ENVGEO


def test_out_of_range_restored_depth_is_rejected_atomically(monkeypatch):
    """Reject a depth range beyond the effective sidebar bound before applying it.

    サイドバーの実際の上限を超える水深設定は適用前に拒否する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'Longitude,Latitude,Depth,Salinity,d18O,dD,Temperature,Year,Month\n'
            b'130,30,20,32,-1,-8,20,2020,6\n'
            b'131,31,80,33,0,1,18,2020,6\n')
    selected, captured = {'json': None}, {}
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(data)
        if label == 'Saved interactive 3D/4D settings':
            return io.BytesIO(selected['json']) if selected['json'] else None
        return original(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Prepare settings JSON', key=f'{key}_prepare')

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    next(w for w in app.radio if w.label == 'Plot type').set_value(settings.VIEW_LABELS[2])
    app.run(timeout=150)
    saved = json.loads(captured['json'])
    saved['filters']['selected_dataset'] = [envgeo_utils.UPLOADED_DATA_LABEL]
    saved['filters']['depth_range'] = [0, 1000]
    saved['display']['depth_range'] = [0, 500]
    saved['display']['marker_size'] = 9
    before = next(w.value for w in app.number_input if w.label == 'Marker size')
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=150)
    assert not app.exception, app.exception
    assert any('figure depth range' in w.value and 'not applied' in w.value for w in app.warning), [w.value for w in app.warning] + [e.value for e in app.error]
    assert next(w.value for w in app.number_input if w.label == 'Marker size') == before
    assert 'interactive_3d_pending_display' not in app.session_state
    app.run(timeout=150)
    assert not app.exception
    # The actual boundary remains restorable / 実際の上限値は復元できる。
    saved['display']['depth_range'] = [0, 180]
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=150)
    assert not app.exception, app.exception
    assert any('Settings were applied once' in w.value for w in app.success)
    assert next(w.value for w in app.number_input if w.label == 'Depth maximum (m)') == 180


def test_uploaded_restore_and_mismatch_are_atomic(monkeypatch, caplog):
    """Restore upload mapping, style and plot; reject mismatched data atomically.

    アップロード列・点・図を復元し、データ不一致時は途中まで適用しない。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'east,north,level,Salinity,d18O,dD,Temperature,Year,Month,tracer\n'
            b'130,30,10,32,-1,-8,20,2020,6,2\n'
            b'131,31,300,33,0,1,18,2020,6,4\n')
    uploaded_content = {'data': data}
    selected, captured = {'json': None}, {}
    original = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(uploaded_content['data'])
        if label == 'Saved interactive 3D/4D settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Prepare settings JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    for label, value in [('Longitude column (optional)', 'east'),
                         ('Latitude column (optional)', 'north'),
                         ('Depth column (optional)', 'level')]:
        next(w for w in app.selectbox if w.label == label).set_value(value)
    next(w for w in app.selectbox if w.label == 'Marker shape').set_value('Circle')
    next(w for w in app.number_input if w.key == 'interactive_3d_uploaded_marker_size').set_value(22)
    next(w for w in app.radio if w.label == 'Plot type').set_value(settings.VIEW_LABELS[-1])
    app.run(timeout=150)
    assert not app.exception
    next(w for w in app.selectbox if w.label == 'X axis').set_value('tracer')
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value('tracer')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').check()
    app.run(timeout=150)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['upload']['mapping'] == {'Longitude_degE': 'east', 'Latitude_degN': 'north', 'Depth_m': 'level'}
    assert saved['display']['axes']['x'] == 'tracer'
    next(w for w in app.selectbox if w.label == 'Longitude column (optional)').set_value('Not assigned')
    next(w for w in app.selectbox if w.label == 'Marker shape').set_value('Diamond')
    next(w for w in app.number_input if w.key == 'interactive_3d_uploaded_marker_size').set_value(10)
    next(w for w in app.selectbox if w.label == 'X axis').set_value('Salinity')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    app.run(timeout=150)
    selected['json'] = json.dumps(saved).encode()
    caplog.clear()
    app.run(timeout=150)
    assert not app.exception, app.exception
    assert not any('default value' in record.message and 'Session State' in record.message
                   for record in caplog.records)
    assert not any('default value' in warning.value and 'Session State' in warning.value
                   for warning in app.warning), [warning.value for warning in app.warning]
    restored = json.loads(captured['json'])
    assert restored['upload'] == saved['upload']
    assert restored['filters'] == saved['filters']
    assert restored['display'] == saved['display']
    assert any('Settings were applied once' in item.value for item in app.success)
    next(w for w in app.selectbox if w.label == 'Longitude column (optional)').set_value('Not assigned')
    next(w for w in app.selectbox if w.label == 'Marker shape').set_value('Diamond')
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    app.run(timeout=150)
    for section in ('upload', 'fingerprint'):
        bad = copy.deepcopy(saved)
        if section == 'upload':
            bad['upload']['fingerprint'] = '0' * 64
        else:
            bad['fingerprint'] = '0' * 64
        selected['json'] = json.dumps(bad).encode()
        app.run(timeout=150)
        assert not app.exception
        assert any('data differ' in item.value for item in app.warning)
        assert next(w.value for w in app.selectbox if w.label == 'Longitude column (optional)') == 'Not assigned'
        assert next(w.value for w in app.selectbox if w.label == 'Marker shape') == 'Diamond'
        assert not next(w.value for w in app.checkbox if w.label == 'Reverse colormap')
    # Change the actual uploaded values, while supplying the original JSON.
    # 元のJSONを維持し、アップロードデータそのものを変更する。
    uploaded_content['data'] = data.replace(b'33,0,1,18', b'34,0,1,18')
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=150)
    assert not app.exception
    assert any('Uploaded data differ' in item.value for item in app.warning)
    assert next(w.value for w in app.selectbox if w.label == 'Marker shape') == 'Diamond'
    assert not next(w.value for w in app.checkbox if w.label == 'Reverse colormap')


@pytest.mark.parametrize(('view', 'mode'), [
    ('fig1', None), ('fig3', None),
    *[('custom', mode) for mode in ('salinity_d18o', 'ts', 'map_depth', 'full')],
])
def test_bundled_restore_and_mismatch_are_atomic(monkeypatch, caplog, view, mode):
    """Restore bundled settings and reject a changed fingerprint without applying it.

    同梱データの設定を復元し、照合値が異なる場合は途中まで適用しない。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    selected, captured = {'json': None}, {}
    original = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Saved interactive 3D/4D settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Prepare settings JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    next(w for w in app.radio if w.label == 'Plot type').set_value(
        settings.VIEW_LABELS[{'fig1': 0, 'fig3': 2, 'custom': 6}[view]])
    app.run(timeout=150)
    if view == 'fig3':
        next(w for w in app.slider if w.label == 'Water Depth (m)').set_value((0, 300))
        next(w for w in app.button if w.label == 'Apply settings!').click()
        app.run(timeout=150)
    next(w for w in app.checkbox if w.label == 'Reverse colormap').check()
    next(w for w in app.number_input if w.label == 'Marker size').set_value(7)
    if view == 'fig3':
        color_min = next(w for w in app.number_input if w.label == 'Minimum')
        color_min.set_value(color_min.value - 0.1)
    if view == 'custom':
        next(w for w in app.radio if w.label == 'Custom view type').set_value(settings.MODE_LABELS[mode])
        app.run(timeout=150)
        next(w for w in app.selectbox if w.label == 'Color parameter').set_value('d18O')
    if view == 'fig3':
        next(w for w in app.number_input if w.label == 'Longitude minimum').set_value(125)
    app.run(timeout=150)
    assert not app.exception
    saved = json.loads(captured['json'])
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    next(w for w in app.number_input if w.label == 'Marker size').set_value(3)
    app.run(timeout=150)
    selected['json'] = json.dumps(saved).encode()
    caplog.clear()
    app.run(timeout=150)
    assert not app.exception, app.exception
    if view == 'custom':
        assert next(w.value for w in app.radio if w.label == 'Custom view type') == settings.MODE_LABELS[mode]
    assert not any('default value' in record.message and 'Session State' in record.message
                   for record in caplog.records)
    assert not any('default value' in warning.value and 'Session State' in warning.value
                   for warning in app.warning), [warning.value for warning in app.warning]
    assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap')
    assert next(w.value for w in app.number_input if w.label == 'Marker size') == 7
    restored = json.loads(captured['json'])
    assert restored['display'] == saved['display']
    assert restored['filters'] == saved['filters']
    if view == 'fig3':
        assert next(w.value for w in app.number_input if w.label == 'Longitude minimum') == 125
    assert any('Settings were applied once' in item.value for item in app.success)
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    app.run(timeout=150)
    bad = copy.deepcopy(saved)
    bad['fingerprint'] = '0' * 64
    selected['json'] = json.dumps(bad).encode()
    app.run(timeout=150)
    assert not app.exception
    assert any('data differ' in item.value for item in app.warning)
    assert not next(w.value for w in app.checkbox if w.label == 'Reverse colormap')


@pytest.fixture
def snapshot():
    """Representative bundled-data settings / 同梱データの代表的な設定。"""
    return {'format': settings.FORMAT, 'version': 1, 'source': envgeo_utils.data_source_ENVGEO,
            'fingerprint': 'a' * 64, 'upload': None,
            'filters': {'selected_dataset': ['EnvGeo Dataset'], 'selected_references': [],
                        'selected_cruise': [], 'selected_months': [1, 12], 'year_range': [2015, 2021],
                        'longitude_range': [120, 150], 'latitude_range': [20, 45],
                        'depth_range': [0, 1000], 'salinity_range': [20, 36],
                        'd18o_range': [-5, 2], 'temperature_range': [0, 30]},
            'display': {'view': 'fig1', 'axes': {'x': 'Salinity', 'y': 'd18O', 'z': 'Depth_m'},
                        'color_parameter': 'Temperature_degC', 'colormap': 'EnvGeo variable default',
                        'reverse_colormap': False, 'show_reference_missing_color': True,
                        'show_uploaded_missing_color': True, 'marker_size': 3,
                        'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0],
                        'map_style': envgeo_utils.MAP_MODE_OPTIONS[0],
                        'color_range_3d': [-2, 30], 'color_range_map': [0, 25], 'depth_range': [0, 1000]}}


@pytest.mark.parametrize('view', list(settings.STANDARD_AXES))
@pytest.mark.parametrize('with_upload', [False, True])
def test_standard_views_validate_without_mutation(snapshot, view, with_upload):
    """Accept each standard view and preserve input / 各標準図と入力の不変性を確認。"""
    d = snapshot['display']
    d['view'] = view
    d['axes'] = dict(zip(('x', 'y', 'z'), settings.STANDARD_AXES[view]))
    if view in {'fig3', 'fig4', 'fig5', 'fig6'}:
        d.update(region_preset='Bering Sea', map_center='Pacific (180°)',
                 longitude_range=[160, 200], latitude_range=[45, 70])
    if with_upload:
        snapshot['upload'] = {'fingerprint': 'b' * 64,
            'mapping': {role: envgeo_user_data.COLUMN_NOT_ASSIGNED for role in settings.UPLOAD_ROLES},
            'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                       'color': '#D4D4D4', 'shape': 'Diamond', 'size': 10,
                       'outline_width': 0.01, 'opacity': 0.95, 'outline_color': '#111111'}}
    before = copy.deepcopy(snapshot)
    assert settings.validate(json.loads(json.dumps(snapshot))) == before
    assert snapshot == before


@pytest.mark.parametrize('mode,axes', [
    ('salinity_d18o', ('Salinity', 'd18O', 'tracer')),
    ('ts', ('Salinity', 'Temperature_degC', 'Depth_m')),
    ('map_depth', ('Longitude_degE', 'Latitude_degN', 'Depth_m')),
    ('full', ('tracer', 'd18O', 'Depth_m')),
])
def test_custom_views(snapshot, mode, axes):
    """Validate each custom mode / 各カスタム表示を検証する。"""
    d = snapshot['display']
    d.update(view='custom', custom_mode=mode, axes=dict(zip(('x', 'y', 'z'), axes)))
    if axes[2] != 'Depth_m':
        del d['depth_range']
    if mode == 'map_depth':
        d.update(region_preset='Dataset default', map_center='Atlantic (0°)',
                 longitude_range=[-180, 180], latitude_range=[-90, 90])
    assert settings.validate(snapshot) == snapshot


@pytest.mark.parametrize('field', ['format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'])
def test_required_top_level_fields(snapshot, field):
    """Reject missing fields / 必須項目の欠落を拒否する。"""
    del snapshot[field]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


@pytest.mark.parametrize('field', sorted(settings.DISPLAY_KEYS | {'depth_range'}))
def test_required_figure_fields(snapshot, field):
    """Reject missing figure fields / 図の必須項目の欠落を拒否する。"""
    del snapshot['display'][field]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


def test_invalid_upload_marker_and_duplicate_mapping(snapshot):
    """Reject invalid upload settings / 不正なアップロード設定を拒否する。"""
    snapshot['upload'] = {'fingerprint': 'b' * 64,
        'mapping': {'Longitude_degE': 'coord', 'Latitude_degN': 'coord', 'Depth_m': 'depth'},
        'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                   'color': '#D4D4D4', 'shape': 'Diamond', 'size': 10,
                   'outline_width': 0.01, 'opacity': 0.95, 'outline_color': '#111111'}}
    with pytest.raises(ValueError, match='Duplicate'):
        settings.validate(snapshot)
    snapshot['upload']['mapping']['Latitude_degN'] = 'latitude'
    snapshot['upload']['marker']['shape'] = 'Triangle'
    with pytest.raises(ValueError, match='marker'):
        settings.validate(snapshot)


@pytest.mark.parametrize('group,key,value', [
    ('root', 'version', True), ('root', 'version', 2), ('root', 'fingerprint', 'x'),
    ('root', 'code_sha256', {'page': 'z' * 64}), ('root', 'extra', 1),
    ('filters', 'selected_months', [13]), ('filters', 'depth_range', [10, 0]),
    ('filters', 'temperature_range', [0, float('inf')]), ('filters', 'extra', 1),
    ('display', 'view', 'bad'), ('display', 'marker_size', True),
    ('display', 'color_range_3d', [0, 0]), ('display', 'color_range_map', [0, float('nan')]),
    ('display', 'depth_range', [100, 0]), ('display', 'colormap', 'bad'),
    ('display', 'extra', 1), ('display', 'axes', {'x': 'Salinity', 'y': 'bad', 'z': 'Depth_m'}),
])
def test_invalid_values_rejected_without_mutation(snapshot, group, key, value):
    """Reject bad inputs without changing them / 不正な入力を変更せず拒否する。"""
    target = snapshot if group == 'root' else snapshot[group]
    target[key] = value
    before = copy.deepcopy(snapshot)
    with pytest.raises(ValueError):
        settings.validate(snapshot)
    # NaN does not compare equal to itself; compare the other cases directly.
    # NaNは自身と等しくならないため、それ以外で入力の不変性を確認する。
    if key != 'color_range_map':
        assert snapshot == before


def test_custom_axes_and_geographic_ranges_are_checked(snapshot):
    """Reject duplicate axes and invalid map windows / 軸重複と不正な地図範囲を拒否。"""
    d = snapshot['display']
    d.update(view='custom', custom_mode='full', axes={'x': 'd18O', 'y': 'd18O', 'z': 'Depth_m'})
    with pytest.raises(ValueError, match='different'):
        settings.validate(snapshot)
    d.update(custom_mode='map_depth', axes={'x': 'Longitude_degE', 'y': 'Latitude_degN', 'z': 'Depth_m'},
             region_preset='Bering Sea', map_center='Pacific (180°)', longitude_range=[-180, 180], latitude_range=[45, 70])
    with pytest.raises(ValueError, match='longitude'):
        settings.validate(snapshot)
    d['longitude_range'] = [160, 200]
    del d['latitude_range']
    with pytest.raises(ValueError, match='incomplete'):
        settings.validate(snapshot)


@pytest.fixture
def matching_inputs(snapshot):
    """Invented inputs with matching fingerprints / 架空の入力と一致する照合値。"""
    bundled = pd.DataFrame({'Dataset': ['EnvGeo Dataset', 'EnvGeo Dataset'],
        'Salinity': [33., 34.], 'd18O': [-1., 0.], 'Depth_m': [10., 20.],
        'Temperature_degC': [12., 15.]})
    uploaded = pd.DataFrame({'east': [130., 131.], 'north': [30., 31.], 'tracer': ['2', '4']})
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    snapshot['upload'] = {'fingerprint': settings.fingerprint(uploaded),
        'mapping': {'Longitude_degE': 'east', 'Latitude_degN': 'north',
                    'Depth_m': envgeo_user_data.COLUMN_NOT_ASSIGNED},
        'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                   'color': '#D4D4D4', 'shape': 'Diamond', 'size': 10,
                   'outline_width': 0.01, 'opacity': 0.95, 'outline_color': '#111111'}}
    return bundled, uploaded


def test_matching_inputs_preserve_originals(snapshot, matching_inputs):
    """Accept matching inputs without mutation / 一致する入力を変更せず受理する。"""
    bundled, uploaded = matching_inputs
    saved = copy.deepcopy(snapshot)
    before_bundled, before_uploaded = bundled.copy(deep=True), uploaded.copy(deep=True)
    assert settings.check_inputs(snapshot, bundled, uploaded) is None
    assert snapshot == saved
    pd.testing.assert_frame_equal(bundled, before_bundled)
    pd.testing.assert_frame_equal(uploaded, before_uploaded)
    snapshot['upload'] = None
    assert 'Clear shared uploaded data' in settings.check_inputs(snapshot, bundled, uploaded)
    assert settings.check_inputs(snapshot, bundled, None) is None


@pytest.mark.parametrize('case,phrase', [
    ('missing_upload', 'Load the original uploaded data'),
    ('missing_upload_column', 'Saved uploaded-data columns are missing: east'),
    ('changed_upload', 'Uploaded data differ'),
    ('upload_order', 'Uploaded data differ'),
    ('missing_bundled', 'bundled data are unavailable'),
    ('missing_dataset_column', 'required Dataset column'),
    ('changed_bundled', 'bundled data differ'),
    ('missing_dataset', 'Saved datasets are unavailable'),
])
def test_input_mismatches_explain_rejection(snapshot, matching_inputs, case, phrase):
    """Explain mismatches without applying them / 不一致を適用せず理由を案内する。"""
    bundled, uploaded = matching_inputs
    if case == 'missing_upload': uploaded = None
    elif case == 'missing_upload_column': uploaded = uploaded.drop(columns=['east'])
    elif case == 'changed_upload': uploaded.loc[0, 'tracer'] = '9'
    elif case == 'upload_order': uploaded = uploaded.iloc[::-1]
    elif case == 'missing_bundled': bundled = bundled.iloc[0:0]
    elif case == 'missing_dataset_column': bundled = bundled.drop(columns=['Dataset'])
    elif case == 'changed_bundled': bundled.loc[0, 'Salinity'] = 30
    elif case == 'missing_dataset': snapshot['filters']['selected_dataset'] = ['missing']
    before = copy.deepcopy(snapshot)
    message = settings.check_inputs(snapshot, bundled, uploaded)
    assert phrase in message and 'Settings were not applied' in message
    assert snapshot == before


def test_filtered_custom_columns_and_standard_defaults(snapshot, matching_inputs):
    """Follow page choices for filtered columns / 絞り込み後の列候補を画面に合わせる。"""
    bundled, uploaded = matching_inputs
    filtered = pd.concat([bundled, uploaded], ignore_index=True)
    d = snapshot['display']
    d.update(view='custom', custom_mode='full', axes={'x': 'Salinity', 'y': 'd18O', 'z': 'tracer'},
             color_parameter='Temperature_degC')
    del d['depth_range']
    assert settings.check_selected_columns(snapshot, filtered, uploaded) is None
    d['axes']['z'] = 'missing'
    assert 'Z axis column missing' in settings.check_selected_columns(snapshot, filtered, uploaded)
    d['axes']['z'] = 'tracer'
    d['color_parameter'] = 'missing'
    assert 'color column missing' in settings.check_selected_columns(snapshot, filtered, uploaded)
    assert 'no data' in settings.check_selected_columns(snapshot, filtered.iloc[0:0], uploaded)
    d.update(view='fig1', axes={'x': 'Salinity', 'y': 'd18O', 'z': 'Depth_m'},
             color_parameter='Temperature_degC', depth_range=[0, 1000])
    del d['custom_mode']
    assert 'Salinity' in settings.check_selected_columns(snapshot, bundled.drop(columns=['Salinity']), None)
    assert 'color column Temperature_degC' in settings.check_selected_columns(snapshot, bundled.drop(columns=['Temperature_degC']), None)


def test_custom_requires_four_available_numeric_columns(snapshot, matching_inputs):
    """Require the same minimum as the custom UI / Custom画面と同じ数値列数を要求する。"""
    bundled, _ = matching_inputs
    d = snapshot['display']
    d.update(view='custom', custom_mode='full', axes={'x': 'Salinity', 'y': 'd18O', 'z': 'Depth_m'})
    assert 'fewer than four' in settings.check_selected_columns(snapshot, bundled.drop(columns=['Temperature_degC']), None)


def test_preview_stops_before_filtering_when_input_differs(snapshot, matching_inputs):
    """Reject changed inputs before preview / 不一致の入力は試算前に拒否する。"""
    bundled, uploaded = matching_inputs
    uploaded.loc[0, 'tracer'] = 'changed'
    before = copy.deepcopy(snapshot)
    reason, reference, user = settings.preview_saved_filter_rows(snapshot, bundled, uploaded)
    assert 'Uploaded data differ' in reason
    assert reference is None and user is None
    assert snapshot == before


@pytest.mark.parametrize('with_upload', [False, True])
def test_preview_matches_3d_sidebar(snapshot, monkeypatch, with_upload):
    """Compare actual 3D sidebar rows with the saved-filter preview.

    3Dページの共通サイドバーの実際の行と保存フィルターの試算を比較する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'east,north,level,Salinity,d18O,dD,Temperature,Year,Month,tracer\n'
            b'130,30,10,32,-1,-8,20,2020,6,2\n'
            b'131,31,300,33,0,1,18,2020,6,4\n'
            b',,30,34,0.5,5,15,2020,6,6\n')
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
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    if with_upload:
        for label, value in [('Longitude column (optional)', 'east'),
                             ('Latitude column (optional)', 'north'),
                             ('Depth column (optional)', 'level')]:
            next(w for w in app.selectbox if w.label == label).set_value(value)
        app.run(timeout=150)
        assert not app.exception

    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    raw = captured['raw'] if with_upload else None
    if with_upload:
        snapshot['upload'] = {'fingerprint': settings.fingerprint(raw),
            'mapping': {role: app.session_state[f'interactive_3d_uploaded_column_{role}'] for role in settings.UPLOAD_ROLES},
            'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                       'color': '#D4D4D4', 'shape': 'Diamond', 'size': 10,
                       'outline_width': 0.01, 'opacity': 0.95, 'outline_color': '#111111'}}

    def compare():
        filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('interactive_3d')])
        snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
        # Match the active figure's valid depth range before checking its filters.
        # フィルター比較前に、実際の図で有効な水深表示範囲を反映する。
        snapshot['display']['depth_range'] = [
            next(w.value for w in app.number_input if w.label == label)
            for label in ('Depth minimum (m)', 'Depth maximum (m)')
        ]
        saved = copy.deepcopy(snapshot)
        original_bundled = bundled.copy(deep=True)
        original_raw = raw.copy(deep=True) if raw is not None else None
        reason, reference, user = settings.preview_saved_filter_rows(snapshot, bundled, raw)
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_ref.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)
        assert snapshot == saved
        pd.testing.assert_frame_equal(bundled, original_bundled)
        if raw is not None:
            pd.testing.assert_frame_equal(raw, original_raw)

    compare()
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value('East China Sea')
    next(w for w in app.radio if w.label == 'Bundled-data overlap display').set_value(envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE)
    if with_upload:
        next(w for w in app.checkbox if w.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=150)
    assert not app.exception
    compare()


@pytest.mark.parametrize('use_global', [False, True], ids=['envgeo', 'global'])
def test_preview_matches_3d_sidebar_with_out_of_range(snapshot, monkeypatch, use_global):
    """Compare restored range fallbacks with the 3D page's shared sidebar.

    3Dページの共通サイドバーと範囲外復元の試算を比較する。
    """
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=240).run(timeout=240)
    assert not app.exception
    if use_global:
        next(w for w in app.radio if w.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_GLOBAL)
        app.run(timeout=240)
        assert not app.exception
        snapshot['source'] = envgeo_utils.data_source_GLOBAL
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    saved = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('interactive_3d')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in saved.items()}
    captured = {}
    original = envgeo_utils.sidebar_filter_and_display

    def sidebar(*args, **kwargs):
        kwargs['restored_filters'] = snapshot['filters']
        kwargs['restore_prefix'] = captured['prefix']
        result = original(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    for outside in (False, True):
        if outside:
            for key in ('year_range', 'longitude_range', 'latitude_range', 'depth_range',
                        'salinity_range', 'd18o_range', 'temperature_range'):
                snapshot['filters'][key] = [-100000, 100000]
        captured['prefix'] = f'3d_preview_{use_global}_{outside}'
        app.run(timeout=240)
        assert not app.exception, app.exception
        if outside:
            assert any('outside the available range' in item.value for item in app.warning)
        before = copy.deepcopy(snapshot)
        reason, reference, user = settings.preview_saved_filter_rows(snapshot, bundled, None)
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_ref.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)
        assert snapshot == before


@pytest.mark.parametrize('with_upload', [False, True])
def test_page_saves_active_3d_settings(monkeypatch, with_upload):
    """Capture the current view with bundled and synthetic uploaded inputs.

    同梱・架空アップロードを使い、表示中の図の保存内容を確認する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import envgeo_settings_compat

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    captured = {}
    original_upload = st.file_uploader

    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(b'east,north,level,Salinity,d18O,dD,Temperature,Year,Month,tracer\n'
                          b'130,30,10,32,-1,-8,20,2020,6,2\n'
                          b'131,31,300,33,0,1,18,2020,6,4\n')
        return original_upload(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['data'] = json.loads(data)
        captured['filename'] = filename
        st.button('Prepare settings JSON', key=f'{key}_prepare')

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/04_[Interactive]_3D_4D_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    if with_upload:
        for label, value in [('Longitude column (optional)', 'east'),
                             ('Latitude column (optional)', 'north'),
                             ('Depth column (optional)', 'level')]:
            next(w for w in app.selectbox if w.label == label).set_value(value)
        next(w for w in app.number_input if w.label == 'Marker size' and 'uploaded' in w.key).set_value(75)
        app.run(timeout=150)
        assert not app.exception
    next(w for w in app.checkbox if w.label == 'Reverse colormap').check()
    next(w for w in app.number_input if w.key and w.key.startswith('p04_3d_color_') and w.label == 'Minimum').set_value(6.0)
    next(w for w in app.number_input if w.key and w.key.startswith('p04_3d_color_') and w.label == 'Maximum').set_value(27.0)
    next(w for w in app.number_input if w.key and w.key.startswith('p04_map_color_') and w.label == 'Minimum').set_value(1.0)
    next(w for w in app.number_input if w.key and w.key.startswith('p04_map_color_') and w.label == 'Maximum').set_value(28.0)
    next(w for w in app.radio if w.label == 'Map style').set_value(envgeo_utils.MAP_MODE_OPTIONS[-1])
    captured.clear()
    app.run(timeout=150)
    assert not app.exception
    assert captured, [warning.value for warning in app.warning]
    first = captured['data']
    assert first['display']['view'] == 'fig1'
    assert first['display']['axes'] == {'x': 'Salinity', 'y': 'd18O', 'z': 'Depth_m'}
    assert first['display']['reverse_colormap'] is True
    assert first['display']['marker_size'] == 3
    assert first['display']['color_range_3d'] == [6.0, 27.0]
    assert first['display']['color_range_map'] == [1.0, 28.0]
    assert first['display']['map_style'] == envgeo_utils.MAP_MODE_OPTIONS[-1]
    assert settings.validate(first) == first
    assert captured['filename'].startswith('interactive_3d_settings_') and captured['filename'].endswith('Z.json')
    assert first['code_sha256'] is not None and first['app_version']
    if with_upload:
        assert first['upload']['mapping'] == {'Longitude_degE': 'east', 'Latitude_degN': 'north', 'Depth_m': 'level'}
        assert first['upload']['marker']['size'] == 75
    else:
        assert first['upload'] is None

    # Verify a map-depth view and its geographic display controls.
    # 地図–深度表示と地理範囲の保存も確認する。
    next(w for w in app.radio if w.label == 'Plot type').set_value('Map-depth-δ18O (Fig.3)')
    captured.clear()
    app.run(timeout=150)
    assert not app.exception
    assert captured, [warning.value for warning in app.warning]
    saved = captured['data']
    assert saved['display']['view'] == 'fig3'
    assert saved['display']['region_preset'] == 'Dataset default'
    assert saved['display']['longitude_range'][0] < saved['display']['longitude_range'][1]
    assert saved['display']['latitude_range'][0] < saved['display']['latitude_range'][1]
    assert settings.validate(saved) == saved
    if with_upload:
        # Upload-only numeric columns can be selected as Custom axes.
        # アップロード独自の数値列をCustomの軸として保存できる。
        next(w for w in app.radio if w.label == 'Plot type').set_value('Custom 4D view beta')
        app.run(timeout=150)
        assert not app.exception
        next(w for w in app.selectbox if w.label == 'X axis').set_value('tracer')
        captured.clear()
        app.run(timeout=150)
        assert not app.exception
        assert captured, [warning.value for warning in app.warning]
        custom = captured['data']
        assert custom['display']['view'] == 'custom'
        assert custom['display']['custom_mode'] == 'full'
        assert custom['display']['axes']['x'] == 'tracer'
        assert custom['upload']['mapping']['Longitude_degE'] == 'east'
        assert settings.validate(custom) == custom
