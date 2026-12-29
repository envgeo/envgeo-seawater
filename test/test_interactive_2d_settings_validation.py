"""Exercise interactive 2D+ settings validation / 2D+設定の検証を確認する。"""
import copy
import json

import pandas as pd
import pytest

import envgeo_interactive_2d_settings as settings
import envgeo_user_data
import envgeo_utils


@pytest.fixture
def snapshot():
    """Representative settings / 代表的な設定。"""
    return {'format': settings.FORMAT, 'version': 1, 'source': envgeo_utils.data_source_ENVGEO,
            'fingerprint': 'a' * 64, 'upload': None,
            'filters': {'selected_dataset': ['EnvGeo Dataset'], 'selected_references': [],
                        'selected_cruise': [], 'selected_months': [1, 12], 'year_range': [2015, 2021],
                        'longitude_range': [120, 150], 'latitude_range': [20, 45],
                        'depth_range': [0, 1000], 'salinity_range': [20, 36],
                        'd18o_range': [-5, 2], 'temperature_range': [0, 30]},
            'display': {'view': 'salinity_d18o', 'color_parameter': 'Depth_m',
                        'colormap': 'EnvGeo variable default', 'reverse_colormap': False,
                        'show_reference_missing_color': True, 'show_uploaded_missing_color': True,
                        'marker_size': 6, 'tick_font_size': 12, 'label_font_size': 14,
                        'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0], 'height': 600,
                        'map_style': envgeo_utils.MAP_MODE_OPTIONS[0], 'regression': False}}


@pytest.mark.parametrize('view', sorted(settings.VIEWS))
@pytest.mark.parametrize('with_upload', [False, True])
def test_all_views_roundtrip_without_mutation(snapshot, view, with_upload):
    """Validate all views with or without uploads / 全図とアップロードの有無を検証。"""
    display = snapshot['display']
    display['view'] = view
    if view not in {'salinity_d18o', 'dd_d18o', 'custom'}:
        del display['regression']
    if view == 'custom':
        display.update(x_column='Salinity', y_column='tracer')
    if view == 'ts':
        display.update(show_density_contours=False, density_interval=1.0)
    if view == 'locations':
        del display['height']
        del display['map_style']
        display.update(color_parameter='Single color', colormap=None)
    if with_upload:
        snapshot['upload'] = {'fingerprint': 'c' * 64,
            'mapping': {role: envgeo_user_data.COLUMN_NOT_ASSIGNED for role in settings.ROLES},
            'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                       'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
                       'size': 50, 'outline_width': 1.0, 'opacity': 0.95, 'outline_color': '#111111'}}
    before = copy.deepcopy(snapshot)
    assert settings.validate(json.loads(json.dumps(snapshot))) == before
    assert snapshot == before


@pytest.mark.parametrize('field', ['format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'])
def test_missing_required_fields(snapshot, field):
    """Reject missing required fields / 必須項目の欠落を拒否する。"""
    del snapshot[field]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


@pytest.mark.parametrize('group,key,value', [
    ('root', 'version', True), ('root', 'version', 3), ('root', 'fingerprint', 'x'),
    ('root', 'code_sha256', {'page': 'z' * 64}), ('root', 'unknown', 1),
    ('filters', 'selected_months', [13]), ('filters', 'depth_range', [2, 1]),
    ('filters', 'depth_range', [0, float('inf')]), ('filters', 'extra', 1),
    ('display', 'view', []), ('display', 'marker_size', True), ('display', 'height', 200),
    ('display', 'colormap', 'invalid'), ('display', 'regression', 1), ('display', 'extra', 1),
])
def test_invalid_settings_are_rejected(snapshot, group, key, value):
    """Reject invalid types, values and fields / 不正な型・値・項目を拒否する。"""
    target = snapshot if group == 'root' else snapshot[group]
    target[key] = value
    before = copy.deepcopy(snapshot)
    with pytest.raises(ValueError):
        settings.validate(snapshot)
    assert snapshot == before


def test_view_specific_fields_are_required(snapshot):
    """A view must carry its own controls / 図ごとの設定を必須とする。"""
    del snapshot['display']['regression']
    with pytest.raises(ValueError):
        settings.validate(snapshot)


@pytest.mark.parametrize('bounds', [[2, 2], [4, 1], [0, float('inf')], [True, 5], [1], 'auto'])
def test_invalid_manual_color_ranges(snapshot, bounds):
    """Reject invalid color bounds / 不正な色範囲を拒否する。"""
    snapshot['version'] = 2
    snapshot['display']['color_range'] = bounds
    with pytest.raises(ValueError):
        settings.validate(snapshot)


def test_v1_and_v2_color_ranges(snapshot):
    """Read old JSON and validate new color bounds / 旧JSONと新しい色範囲を検証。"""
    assert settings.validate(snapshot)['version'] == 1
    newer = copy.deepcopy(snapshot)
    newer['version'] = 2
    newer['display']['color_range'] = [-2., 8.]
    assert settings.validate(newer)['display']['color_range'] == [-2., 8.]
    del newer['display']['color_range']
    with pytest.raises(ValueError):
        settings.validate(newer)


@pytest.mark.parametrize('values', [[1.234, 5.678], [-2.351, -0.002], [5.0, 5.0], [0.0, 0.0], [1e-15, 2e-15]])
def test_color_defaults_enclose_data(values):
    """Round outwards, including small and constant data / 小さい値や定数も含む範囲に丸める。"""
    low, high = envgeo_utils.readable_color_range(pd.Series(values))
    assert low <= min(values) <= max(values) <= high
    assert low < high


@pytest.fixture
def matching_inputs(snapshot):
    """Use invented tables and matching hashes / 架空データと一致する照合値。"""
    bundled = pd.DataFrame({'Dataset': ['EnvGeo Dataset', 'EnvGeo Dataset'],
                            'Salinity': [33., 34.], 'd18O': [-1., 0.], 'Depth_m': [0., 20.]})
    uploaded = pd.DataFrame({'salt': [30., 31.], 'tracer': [1., 2.]})
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    mapping = {role: envgeo_user_data.COLUMN_NOT_ASSIGNED for role in settings.ROLES}
    mapping['Salinity'] = 'salt'
    snapshot['upload'] = {'fingerprint': settings.fingerprint(uploaded), 'mapping': mapping,
        'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                   'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
                   'size': 50, 'outline_width': 1., 'opacity': 0.95, 'outline_color': '#111111'}}
    return bundled, uploaded


def test_inputs_match_without_modification(snapshot, matching_inputs):
    """Accept matching inputs and preserve all inputs / 一致時に元データを変更しない。"""
    bundled, uploaded = matching_inputs
    old_settings, old_bundled, old_uploaded = copy.deepcopy(snapshot), bundled.copy(), uploaded.copy()
    assert settings.check_inputs(snapshot, bundled, uploaded) is None
    assert snapshot == old_settings
    pd.testing.assert_frame_equal(bundled, old_bundled)
    pd.testing.assert_frame_equal(uploaded, old_uploaded)
    snapshot['upload'] = None
    assert 'Clear shared uploaded data' in settings.check_inputs(snapshot, bundled, uploaded)
    assert settings.check_inputs(snapshot, bundled, None) is None


@pytest.mark.parametrize('case,phrase', [
    ('no_upload', 'original uploaded data'), ('missing_column', 'salt'),
    ('changed_upload', 'Uploaded data differ'), ('reordered_upload', 'Uploaded data differ'),
    ('no_bundled', 'bundled data are unavailable'), ('no_dataset_column', 'Dataset column'),
    ('changed_bundled', 'bundled data differ'), ('missing_dataset', 'Saved datasets are unavailable'),
])
def test_input_mismatches_are_explained(snapshot, matching_inputs, case, phrase):
    """Reject mismatches before restore / 不一致を復元前に案内する。"""
    bundled, uploaded = matching_inputs
    if case == 'no_upload': uploaded = None
    elif case == 'missing_column': uploaded = uploaded.drop(columns=['salt'])
    elif case == 'changed_upload': uploaded.loc[0, 'salt'] = 29.
    elif case == 'reordered_upload': uploaded = uploaded.iloc[::-1]
    elif case == 'no_bundled': bundled = None
    elif case == 'no_dataset_column': bundled = bundled.drop(columns=['Dataset'])
    elif case == 'changed_bundled': bundled.loc[0, 'd18O'] = 4.
    elif case == 'missing_dataset': snapshot['filters']['selected_dataset'] = ['missing']
    before = copy.deepcopy(snapshot)
    message = settings.check_inputs(snapshot, bundled, uploaded)
    assert phrase in message and 'Settings were not applied' in message
    assert snapshot == before


def test_saved_column_choices(snapshot, matching_inputs):
    """Check the filtered/mapped choices without changing them / 列候補を変更せず確認する。"""
    bundled, uploaded = matching_inputs
    filtered = pd.concat([bundled, uploaded], ignore_index=True)
    snapshot['display'].update(view='custom', x_column='Salinity', y_column='tracer',
                               color_parameter='tracer')
    assert settings.check_selected_columns(snapshot, filtered, uploaded) is None
    snapshot['display']['y_column'] = 'missing'
    assert 'Y axis column missing' in settings.check_selected_columns(snapshot, filtered, uploaded)
    snapshot['display'].update(y_column='tracer', color_parameter='missing')
    assert 'color column missing' in settings.check_selected_columns(snapshot, filtered, uploaded)
    assert 'no data' in settings.check_selected_columns(snapshot, filtered.iloc[0:0], uploaded)


def test_fixed_view_requires_axis_columns(snapshot, matching_inputs):
    """Missing fixed axes are reported / 固定軸の列不足を案内する。"""
    bundled, uploaded = matching_inputs
    assert 'Salinity' in settings.check_selected_columns(snapshot, bundled.drop(columns='Salinity'), uploaded)


@pytest.mark.parametrize('with_upload', [False, True])
def test_preview_matches_interactive_sidebar(snapshot, monkeypatch, with_upload):
    """Compare saved-condition preview with the actual 2D+ shared sidebar.

    保存条件の試算を2D+ページの共通サイドバーの実際の結果と比較する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'east,north,salt,oxygen,Depth,Year,Month,tracer\n'
            b'130,30,32,-1,10,2020,6,2\n131,31,33,0,300,2020,6,4\n'
            b',,34,0.5,30,2020,6,6\n')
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
        result = original_columns(frame, *args, **kwargs)
        captured['mapped'] = result.copy(deep=True)
        return result

    def sidebar(*args, **kwargs):
        result = original_sidebar(*args, **kwargs)
        captured['filtered'] = result[0].copy(deep=True)
        return result

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    if with_upload:
        for label, value in [('Longitude column (optional)', 'east'),
                             ('Latitude column (optional)', 'north'),
                             ('Salinity column (optional)', 'salt'),
                             ('δ¹⁸O column (optional)', 'oxygen')]:
            next(w for w in app.selectbox if w.label == label).set_value(value)
        app.run(timeout=120)
        assert not app.exception

    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    raw = captured['raw'] if with_upload else None
    if with_upload:
        snapshot['upload'] = {'fingerprint': settings.fingerprint(raw),
            'mapping': {role: app.session_state[f'interactive_2d_uploaded_column_{role}'] for role in settings.ROLES},
            'marker': {'match_reference': False, 'color_mode': 'Fixed marker color',
                       'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
                       'size': 50, 'outline_width': 1., 'opacity': 0.95, 'outline_color': '#111111'}}

    def compare():
        filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('interactive_2d')])
        snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
        reason, reference, user = settings.preview_saved_filter_rows(snapshot, bundled, raw)
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_ref.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)

    compare()
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value('East China Sea')
    next(w for w in app.radio if w.label == 'Bundled-data overlap display').set_value(envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE)
    if with_upload:
        next(w for w in app.checkbox if w.label == 'Apply geographic filters to uploaded data').set_value(False)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    compare()


@pytest.mark.parametrize('use_global', [False, True], ids=['envgeo', 'global'])
def test_preview_matches_sidebar_with_global_and_out_of_range(snapshot, monkeypatch, use_global):
    """Compare Global and out-of-range restore defaults with the real sidebar.

    Globalと保存範囲外の復元時に試算と実サイドバーの結果を比較する。
    """
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=180).run(timeout=180)
    assert not app.exception
    if use_global:
        next(w for w in app.radio if w.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_GLOBAL)
        app.run(timeout=180)
        assert not app.exception
        snapshot['source'] = envgeo_utils.data_source_GLOBAL
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    saved = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('interactive_2d')])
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
        captured['prefix'] = f'2d_preview_{use_global}_{outside}'
        app.run(timeout=180)
        assert not app.exception
        if outside:
            warnings = [item.value for item in app.warning]
            assert any('outside the available range' in value for value in warnings)
        reason, reference, user = settings.preview_saved_filter_rows(snapshot, bundled, None)
        assert reason is None, reason
        actual_ref, actual_user = envgeo_utils.split_uploaded_rows(captured['filtered'], envgeo_utils.UPLOADED_DATA_LABEL)
        pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_ref.reset_index(drop=True), check_dtype=False)
        pd.testing.assert_frame_equal(user.reset_index(drop=True), actual_user.reset_index(drop=True), check_dtype=False)


@pytest.mark.parametrize('with_upload', [False, True])
def test_page_saves_active_view_settings(monkeypatch, with_upload):
    """Capture prepared JSON for each view with bundled and synthetic uploaded data.

    同梱・架空アップロードを使い、各図の準備済みJSONの内容を確認する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    captured = {}
    old_uploader = st.file_uploader
    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(b'east,north,salt,oxygen,tracer,Year,Month\n130,30,32,-1,2,2020,6\n131,31,33,0,4,2020,6\n')
        return old_uploader(label, *args, **kwargs)

    def download(label, data, filename, *, key):
        captured['data'] = json.loads(data)
        captured['filename'] = filename
        st.button('Export current settings as JSON', key=f'{key}_prepare')

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Salinity column (optional)').set_value('salt')
        next(w for w in app.selectbox if w.label == 'δ¹⁸O column (optional)').set_value('oxygen')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(75)
        app.run(timeout=120)
        assert not app.exception
    views = [('d18O-Salinity relationship', 'salinity_d18o'),
             ('dD-δ18O relationship', 'dd_d18o'), ('Temperature–Salinity (T–S) diagram', 'ts'),
             ('Custom 2D/2.5D plot', 'custom'), ('Extract sampling data from map', 'locations')]
    for label, view in views:
        captured.clear()
        next(w for w in app.radio if w.label == 'Plot type').set_value(label)
        app.run(timeout=120)
        assert not app.exception
        if with_upload and view == 'custom':
            next(w for w in app.selectbox if w.label == 'X axis').set_value('tracer')
            next(w for w in app.number_input if w.label == 'Scatter marker size (px)').set_value(12)
            app.run(timeout=120)
            assert not app.exception
        assert captured, [warning.value for warning in app.warning]
        saved = captured['data']
        assert saved['display']['view'] == view
        assert saved['filters']['selected_dataset']
        assert settings.validate(saved) == saved
        assert captured['filename'].startswith('interactive_2d_settings_') and captured['filename'].endswith('Z.json')
        assert saved['filters']['missing_value_policy'] == envgeo_utils.MISSING_FILTER_INCLUDE
        if with_upload:
            assert saved['uploaded_filename'] == 'synthetic.csv'
            assert saved['upload']['mapping']['Salinity'] == 'salt'
            assert saved['upload']['mapping']['d18O'] == 'oxygen'
            assert saved['upload']['marker']['size'] == 75
            if view == 'custom':
                assert saved['display']['x_column'] == 'tracer'
                assert saved['display']['marker_size'] == 12
        else:
            assert saved['upload'] is None


@pytest.mark.parametrize('view', ['d18O-Salinity relationship', 'dD-δ18O relationship', 'Custom 2D/2.5D plot'])
def test_regression_statistics_follow_figure(monkeypatch, view):
    """Render regression after the figure / 回帰統計を図の後に表示する。"""
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    order = []
    original_plot, original_markdown = st.plotly_chart, st.markdown
    def plot(*args, **kwargs):
        if str(kwargs.get('key', '')).endswith('_native_selection'):
            order.append('figure')
        return original_plot(*args, **kwargs)
    def markdown(body, *args, **kwargs):
        if 'Regression' in str(body) and 'border:' in str(body):
            order.append('regression')
        return original_markdown(body, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', plot)
    monkeypatch.setattr(st, 'markdown', markdown)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    next(w for w in app.radio if w.label == 'Plot type').set_value(view)
    app.run(timeout=120)
    next(w for w in app.checkbox if w.label == 'Regression line').check()
    order.clear()
    app.run(timeout=120)
    assert not app.exception
    assert order == ['figure', 'regression']


@pytest.mark.parametrize('with_upload', [False, True])
def test_restore_and_mismatch_are_atomic(monkeypatch, with_upload):
    """Round-trip saved settings and reject mismatches without partial application.

    保存設定を復元し、不一致時に途中まで適用されないことを確認する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = (b'east,north,salt,oxygen,tracer,Year,Month\n'
               b'130,30,32,-1,2,2020,6\n131,31,33,0,4,2020,6\n')
    selected, captured = {'json': None}, {}
    original_upload = st.file_uploader
    def uploader(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(content)
        if label == 'Saved interactive 2D+ settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original_upload(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Export current settings as JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Salinity column (optional)').set_value('salt')
        next(w for w in app.selectbox if w.label == 'δ¹⁸O column (optional)').set_value('oxygen')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(75)
    depth = next(w for w in app.slider if w.label == 'Water Depth (m)')
    low, high = depth.value
    depth.set_value((low, min(high, low + 300)))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    next(w for w in app.checkbox if w.label == 'Regression line').check()
    next(w for w in app.checkbox if w.label == 'Reverse colormap').check()
    next(w for w in app.number_input if w.label == 'Scatter marker size (px)').set_value(11)
    app.run(timeout=120)
    next(w for w in app.number_input if w.label == 'Color minimum').set_value(0.0)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(500.0)
    app.run(timeout=120)
    assert not app.exception
    charts = [json.loads(chart.proto.spec) for chart in app.get('plotly_chart')]
    scales = [chart['layout']['coloraxis'] for chart in charts if 'coloraxis' in chart.get('layout', {})]
    assert scales and all(axis.get('cmin') == 0.0 and axis.get('cmax') == 500.0 for axis in scales)
    saved_json = captured['json']
    saved = json.loads(saved_json)
    assert saved['display']['regression'] and saved['display']['marker_size'] == 11
    assert saved['display']['color_range'] == [0.0, 500.0]
    next(w for w in app.checkbox if w.label == 'Regression line').uncheck()
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    next(w for w in app.number_input if w.label == 'Scatter marker size (px)').set_value(6)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(700.0)
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Salinity column (optional)').set_value('Not assigned')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(40)
    app.run(timeout=120)
    selected['json'] = saved_json
    app.run(timeout=120)
    assert not app.exception, app.exception
    assert next(w.value for w in app.checkbox if w.label == 'Regression line') is True
    assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap') is True
    assert next(w.value for w in app.number_input if w.label == 'Scatter marker size (px)') == 11
    assert next(w.value for w in app.number_input if w.label == 'Color minimum') == 0.0
    assert next(w.value for w in app.number_input if w.label == 'Color maximum') == 500.0
    assert list(next(w.value for w in app.slider if w.label == 'Water Depth (m)')) == saved['filters']['depth_range']
    if with_upload:
        assert next(w.value for w in app.selectbox if w.label == 'Salinity column (optional)') == 'salt'
        assert next(w.value for w in app.number_input if w.label == 'Marker size') == 75
    assert any('Settings were applied once' in item.value for item in app.success)
    next(w for w in app.checkbox if w.label == 'Reverse colormap').uncheck()
    app.run(timeout=120)
    for target in (['fingerprint', 'upload'] if with_upload else ['fingerprint']):
        bad = copy.deepcopy(saved)
        if target == 'upload': bad['upload']['fingerprint'] = '0' * 64
        else: bad['fingerprint'] = '0' * 64
        bad['display']['reverse_colormap'] = True
        selected['json'] = json.dumps(bad).encode()
        app.run(timeout=120)
        assert not app.exception
        assert any('data differ' in item.value for item in app.warning)
        assert next(w.value for w in app.checkbox if w.label == 'Reverse colormap') is False

    # Legacy JSON restores automatic bounds after a manual range was selected.
    # 旧JSONの復元では手動範囲を解除して自動範囲に戻す。
    old = copy.deepcopy(saved)
    old['version'] = 1
    del old['display']['color_range']
    del old['filters']['missing_value_policy']
    del old['filters']['missing_value_fields']
    old.pop('uploaded_filename', None)
    selected['json'] = json.dumps(old).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Settings were applied once' in item.value for item in app.success)
    assert next(w.value for w in app.number_input if w.label == 'Color maximum') != 500.0
    assert next(w.value for w in app.radio if w.label == 'Unknown filter values') == envgeo_utils.MISSING_FILTER_INCLUDE


@pytest.mark.parametrize('view', ['dD-δ18O relationship', 'Temperature–Salinity (T–S) diagram',
                                  'Custom 2D/2.5D plot', 'Extract sampling data from map'])
def test_restore_other_view_settings(monkeypatch, view):
    """Restore each view's controls / 各図の設定を復元する。"""
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest
    selected, captured = {'json': None}, {}
    original = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Saved interactive 2D+ settings':
            return io.BytesIO(selected['json']) if selected['json'] else None
        return original(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Export current settings as JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    next(w for w in app.radio if w.label == 'Plot type').set_value(view)
    app.run(timeout=120)
    if view == 'Temperature–Salinity (T–S) diagram':
        next(w for w in app.selectbox if w.label == 'Density contour interval (approx. σ0)').set_value(0.5)
    if view == 'Custom 2D/2.5D plot':
        next(w for w in app.selectbox if w.label == 'X axis').set_value('Salinity')
    next(w for w in app.number_input if w.label == 'Scatter marker size (px)').set_value(14)
    app.run(timeout=120)
    next(w for w in app.number_input if w.label == 'Color minimum').set_value(0.0)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(500.0)
    app.run(timeout=120)
    assert not app.exception, app.exception
    charts = [json.loads(chart.proto.spec) for chart in app.get('plotly_chart')]
    scales = [chart['layout']['coloraxis'] for chart in charts if 'coloraxis' in chart.get('layout', {})]
    assert scales and all(axis.get('cmin') == 0.0 and axis.get('cmax') == 500.0 for axis in scales)
    saved_json = captured['json']
    saved = json.loads(saved_json)
    next(w for w in app.radio if w.label == 'Plot type').set_value('d18O-Salinity relationship')
    app.run(timeout=120)
    selected['json'] = saved_json
    app.run(timeout=120)
    assert not app.exception, app.exception
    assert next(w.value for w in app.radio if w.label == 'Plot type') == view
    assert next(w.value for w in app.number_input if w.label == 'Scatter marker size (px)') == 14
    assert next(w.value for w in app.number_input if w.label == 'Color maximum') == 500.0
    assert json.loads(captured['json'])['display'] == saved['display']


def test_clear_upload_does_not_reapply_selected_json(monkeypatch):
    """Clearing and reloading uploaded data requires JSON reselection.

    アップロード解除と再追加では設定を再適用せず、JSONの再選択を必要とする。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'
    content = b'Salinity,d18O,Longitude,Latitude,Year,Month\n32,-1,130,30,2020,6\n33,0,131,31,2020,6\n'
    selected, captured, reload_upload = {'json': None}, {}, {'active': False}
    original_upload = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            if st.session_state.get('interactive_2d_upload_generation', 0) == 0 or reload_upload['active']:
                return Upload(content)
            return None
        if label == 'Saved interactive 2D+ settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original_upload(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Export current settings as JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    saved = captured['json']
    selected['json'] = saved
    app.run(timeout=120)
    assert any('Settings were applied once' in item.value for item in app.success)
    next(w for w in app.number_input if w.label == 'Scatter marker size (px)').set_value(12)
    app.run(timeout=120)
    next(w for w in app.button if w.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    assert any('Load the original uploaded data' in item.value and 'not applied' in item.value for item in app.warning)
    assert next(w.value for w in app.number_input if w.label == 'Scatter marker size (px)') == 12
    reload_upload['active'] = True
    app.run(timeout=120)
    assert not app.exception
    assert any('select it again' in item.value for item in app.info)
    assert next(w.value for w in app.number_input if w.label == 'Scatter marker size (px)') == 12
    selected['json'] = None
    app.run(timeout=120)
    selected['json'] = saved
    app.run(timeout=120)
    assert not app.exception
    assert next(w.value for w in app.number_input if w.label == 'Scatter marker size (px)') == 6


def test_restore_notices_prioritize_input_and_avoid_source_switch_duplication(monkeypatch):
    """Show the data mismatch first and give a single reselection instruction.

    データ不一致を優先し、切替時の再選択案内を重複させない。
    """
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    selected, captured = {'json': None}, {}
    original_upload = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Saved interactive 2D+ settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original_upload(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = bytes(data)
        st.button('Export current settings as JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=150).run(timeout=150)
    assert not app.exception
    saved = json.loads(captured['json'])
    saved['app_version'] = '0.0.0'
    bad = copy.deepcopy(saved)
    bad['fingerprint'] = '0' * 64
    selected['json'] = json.dumps(bad).encode()
    app.run(timeout=150)
    assert not app.exception
    assert any('bundled data differ' in w.value for w in app.warning)
    assert not any('app version or code differs' in w.value for w in app.warning)
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=150)
    assert not app.exception
    assert any('app version or code differs' in w.value for w in app.warning)
    assert any('Settings were applied once' in s.value for s in app.success)
    next(w for w in app.radio if w.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_AROUND_JAPAN)
    app.run(timeout=150)
    assert not app.exception
    notices = [item.value for item in app.info]
    assert any('data source changed' in text and 'filters were cleared' in text for text in notices)
    assert sum('select it again' in text for text in notices) == 1
    assert not any('app version or code differs' in w.value for w in app.warning)


def test_missing_value_policy_roundtrips_with_decision_csv(monkeypatch):
    """Round-trip strict filtering and keep CSV reasons. / 厳密抽出の復元とCSVの採否理由を確認する。"""
    import io
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import envgeo_settings_compat

    class Upload(io.BytesIO):
        name = 'missing-temperature.csv'

    content = (
        b'Longitude_degE,Latitude_degN,Salinity,d18O,Temperature_degC,Year,Month\n'
        b'130,30,32,-1,12,2020,6\n131,31,33,0,,2020,6\n'
    )
    selected, captured = {}, {}
    original_uploader = st.file_uploader
    original_export = envgeo_utils.render_prepared_export

    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(content)
        if label == 'Saved interactive 2D+ settings' and 'json' in selected:
            return io.BytesIO(selected['json'])
        return original_uploader(label, *args, **kwargs)

    def save_settings(label, data, filename, *, key):
        captured['settings'] = bytes(data)

    def export(label, data, file_name, mime, *, key, **kwargs):
        if key == 'sidebar_missing_value_decisions_csv':
            captured['decisions'] = pd.read_csv(io.BytesIO(data))
            return None
        return original_export(label, data, file_name, mime, key=key, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', save_settings)
    monkeypatch.setattr(envgeo_utils, 'render_prepared_export', export)

    def assert_decisions(expected):
        decisions = captured['decisions']
        uploaded = decisions.loc[decisions['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL)]
        assert uploaded['Accepted by data filters'].tolist() == expected
        assert uploaded['Filter decision reason'].iloc[1].endswith('Temperature_degC')

    page = Path(__file__).resolve().parents[1] / 'pages/03_[Interactive]_2Dplus_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert_decisions([True, True])
    next(w for w in app.radio if w.label == 'Unknown filter values').set_value(
        envgeo_utils.MISSING_FILTER_REQUIRE,
    )
    next(w for w in app.multiselect if w.label == 'Fields for the missing-value policy').set_value(
        ['Temperature_degC'],
    )
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    assert_decisions([True, False])
    strict = json.loads(captured['settings'])
    assert strict['filters']['missing_value_policy'] == envgeo_utils.MISSING_FILTER_REQUIRE
    assert strict['filters']['missing_value_fields'] == ['Temperature_degC']

    old = copy.deepcopy(strict)
    old.pop('uploaded_filename', None)
    old['filters'].pop('missing_value_policy')
    old['filters'].pop('missing_value_fields')
    selected['json'] = json.dumps(old).encode()
    app.run(timeout=120)
    assert not app.exception
    assert_decisions([True, True])
    assert any('Older settings use the default' in w.value for w in app.caption)

    selected['json'] = json.dumps(strict).encode()
    app.run(timeout=120)
    assert not app.exception
    assert_decisions([True, False])
