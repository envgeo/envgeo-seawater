"""Quick Visualizer settings validation / Quick Visualizer設定の検証。"""
import copy
import json
import pytest
import envgeo_quick_visualizer_settings as settings
import envgeo_user_data
import envgeo_utils


@pytest.fixture
def snapshot():
    """Representative upload settings / 代表的なアップロード設定。"""
    return {'format': settings.FORMAT, 'version': 1,
        'upload': {'fingerprint': 'a' * 64,
            'mapping': {'Longitude_degE': 'east', 'Latitude_degN': 'north', 'Depth_m': envgeo_user_data.COLUMN_NOT_ASSIGNED},
            'marker': {'color_mode': 'Fixed marker color', 'color': '#D4D4D4', 'shape': next(iter(envgeo_user_data.MARKER_OPTIONS)), 'size': 64, 'outline_width': 0.1, 'opacity': 0.6, 'outline_color': '#111111'}},
        'filters': {'selected_dataset': ['User-uploaded data'], 'selected_references': [], 'selected_cruise': [], 'selected_months': [1, 12], 'year_range': [2015, 2021], 'longitude_range': [120, 150], 'latitude_range': [20, 45], 'depth_range': [0, 1000], 'salinity_range': [20, 36], 'd18o_range': [-5, 2], 'temperature_range': [0, 30]},
        'display': {'x_column': 'salt', 'y_column': 'oxygen', 'z_column': 'depth', 'color_column': 'tracer', 'colormap': 'EnvGeo variable default', 'reverse_colormap': True, 'show_uploaded_missing_color': True, 'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0], 'maximum_rows': 5000, 'geographic_region': 'Auto from uploaded data', 'plot_mode': 'Custom 2D', 'regression': True, 'reverse_z': True, 'map_style': envgeo_utils.MAP_MODE_OPTIONS[0], 'show_coastline': True, 'longitude_center': 'Atlantic (0°)'}}


@pytest.mark.parametrize('mode', ['Custom 2D', 'Salinity-d18O', 'Temperature-Salinity'])
@pytest.mark.parametrize('color', ['tracer', 'No color'])
def test_roundtrip_and_snapshot_are_independent(snapshot, mode, color):
    """Validate each 2D mode and no color / 各2Dモードと無色設定を検証。"""
    snapshot['display'].update(plot_mode=mode, color_column=color)
    assert settings.validate(json.loads(json.dumps(snapshot))) == snapshot
    made = settings.make_snapshot(snapshot['upload'], snapshot['filters'], snapshot['display'], '1.3.6.dev0')
    made['display']['x_column'] = 'changed'
    assert snapshot['display']['x_column'] == 'salt'


@pytest.mark.parametrize('field', ['format', 'version', 'upload', 'filters', 'display'])
def test_missing_root_fields(snapshot, field):
    """Reject missing fields / 必須項目の不足を拒否。"""
    del snapshot[field]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


@pytest.mark.parametrize('group,key,value', [
    ('root', 'version', True), ('root', 'version', 3), ('root', 'extra', 1), ('root', 'code_sha256', {'page': 'X' * 64}), ('root', 'app_version', 10),
    ('upload', 'fingerprint', 'z' * 64), ('upload', 'extra', 1), ('mapping', 'Depth_m', 'east'), ('mapping', 'Latitude_degN', ''),
    ('marker', 'size', True), ('marker', 'opacity', float('nan')), ('marker', 'color', '#123'), ('marker', 'extra', 1),
    ('filters', 'selected_months', [13]), ('filters', 'depth_range', [3, 2]), ('filters', 'depth_range', [0, float('inf')]), ('filters', 'extra', 1),
    ('display', 'maximum_rows', 99), ('display', 'maximum_rows', True), ('display', 'plot_mode', 'invalid'), ('display', 'x_column', ''),
    ('display', 'regression', 1), ('display', 'colormap', 'invalid'), ('display', 'longitude_center', 'invalid'), ('display', 'extra', 1)])
def test_invalid_values_and_unknown_fields(snapshot, group, key, value):
    """Reject invalid settings without mutation / 設定を変更せず不正値を拒否。"""
    targets = {'root': snapshot, 'upload': snapshot['upload'], 'mapping': snapshot['upload']['mapping'], 'marker': snapshot['upload']['marker'], 'filters': snapshot['filters'], 'display': snapshot['display']}
    targets[group][key] = value
    before = copy.deepcopy(snapshot)
    with pytest.raises(ValueError):
        settings.validate(snapshot)
    assert snapshot == before


@pytest.mark.parametrize('bounds', [[2, 2], [5, 1], [0, float('inf')], [True, 5], [1], 'auto'])
def test_invalid_color_range(snapshot, bounds):
    """Reject malformed manual ranges / 不正な手動色範囲を拒否する。"""
    snapshot['version'] = 2
    snapshot['display']['color_range'] = bounds
    with pytest.raises(ValueError):
        settings.validate(snapshot)


def test_old_and_new_color_range_formats(snapshot):
    """Old JSON stays valid and new JSON records the range / 旧形式と新しい色範囲を検証。"""
    assert settings.validate(snapshot)['version'] == 1
    new = settings.make_snapshot(snapshot['upload'], snapshot['filters'], snapshot['display'])
    assert new['version'] == 2 and new['display']['color_range'] is None
    new['display']['color_range'] = [-2.5, 7.5]
    assert settings.validate(new)['display']['color_range'] == [-2.5, 7.5]


@pytest.mark.parametrize('group,key', [('upload', 'mapping'), ('mapping', 'Depth_m'), ('marker', 'opacity'), ('filters', 'year_range'), ('display', 'reverse_z')])
def test_missing_nested_fields(snapshot, group, key):
    """Reject missing nested fields / 内部の必須項目の不足を拒否。"""
    targets = {'upload': snapshot['upload'], 'mapping': snapshot['upload']['mapping'], 'marker': snapshot['upload']['marker'], 'filters': snapshot['filters'], 'display': snapshot['display']}
    del targets[group][key]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


@pytest.fixture
def matched_upload(snapshot):
    """Invent an upload and record its fingerprint / 架空データと照合値を用意。"""
    import pandas as pd
    from envgeo_ts_settings import fingerprint
    frame = pd.DataFrame({'east': [130., 131.], 'north': [30., 31.], 'salt': [33., 34.],
                          'oxygen': [-1., 0.], 'depth': [10., 30.], 'tracer': [4., 5.]})
    snapshot['upload']['fingerprint'] = fingerprint(frame)
    return frame


def test_matching_upload_and_columns_preserve_inputs(snapshot, matched_upload):
    """Matching upload and choices are read-only / 一致時に元データと設定を変更しない。"""
    import pandas as pd
    original_settings, original_data = copy.deepcopy(snapshot), matched_upload.copy(deep=True)
    assert settings.check_inputs(snapshot, matched_upload) is None
    assert settings.check_selected_columns(snapshot, matched_upload) is None
    snapshot['display']['color_column'] = 'No color'
    assert settings.check_selected_columns(snapshot, matched_upload) is None
    snapshot['display']['color_column'] = original_settings['display']['color_column']
    assert snapshot == original_settings
    pd.testing.assert_frame_equal(matched_upload, original_data)


@pytest.mark.parametrize('change,phrase', [('missing', 'original uploaded data'), ('missing_mapping', 'east'),
    ('value', 'Uploaded data differ'), ('row_order', 'Uploaded data differ'),
    ('column_order', 'Uploaded data differ'), ('extra_column', 'Uploaded data differ')])
def test_upload_mismatches(snapshot, matched_upload, change, phrase):
    """Explain mismatches before application / 適用前に不一致を案内。"""
    if change == 'missing': data = None
    elif change == 'missing_mapping': data = matched_upload.drop(columns=['east'])
    elif change == 'value':
        data = matched_upload.copy()
        data.loc[0, 'salt'] = 29
    elif change == 'row_order': data = matched_upload.iloc[::-1]
    elif change == 'column_order': data = matched_upload[matched_upload.columns[::-1]]
    else: data = matched_upload.assign(extra=1)
    before = copy.deepcopy(snapshot)
    message = settings.check_inputs(snapshot, data)
    assert phrase in message and 'Settings were not applied' in message
    assert snapshot == before


@pytest.mark.parametrize('column,label', [('salt', 'X axis'), ('oxygen', 'Y axis'),
                                        ('depth', 'Z axis'), ('tracer', 'color')])
def test_missing_or_nonnumeric_selected_column(snapshot, matched_upload, column, label):
    """Report unavailable selected columns / 選択列が利用不可なら案内。"""
    for data in (matched_upload.drop(columns=[column]), matched_upload.assign(**{column: ['a', 'b']})):
        message = settings.check_selected_columns(snapshot, data)
        assert label in message and column in message and 'Settings were not applied' in message


def test_empty_and_insufficient_numeric_rows(snapshot, matched_upload):
    """Empty and insufficient data are explained / 0件と数値列不足を案内。"""
    assert 'no data' in settings.check_selected_columns(snapshot, matched_upload.iloc[0:0])
    assert 'fewer than two' in settings.check_selected_columns(snapshot, matched_upload[['salt']])


def test_columns_after_saved_mapping_and_filter(snapshot, matched_upload):
    """Check mapped roles on filtered data / 対応付け後・絞り込み後の列を確認。"""
    original = matched_upload.copy(deep=True)
    assignments = {key: value for key, value in snapshot['upload']['mapping'].items()
                   if value != envgeo_user_data.COLUMN_NOT_ASSIGNED}
    mapped = envgeo_utils.apply_uploaded_column_mapping(matched_upload, assignments)
    snapshot['display']['x_column'] = 'Longitude_degE'
    snapshot['display']['z_column'] = 'Depth_m'
    assert settings.check_inputs(snapshot, matched_upload) is None
    assert settings.check_selected_columns(snapshot, mapped.iloc[:1]) is None
    mapped.loc[mapped.index[0], 'tracer'] = float('nan')
    assert 'color column tracer' in settings.check_selected_columns(snapshot, mapped.iloc[:1])
    import pandas as pd
    pd.testing.assert_frame_equal(matched_upload, original)


def test_preview_matches_quick_visualizer_sidebar(snapshot, monkeypatch):
    """Compare actual sidebar rows and saved-filter preview / 共通サイドバーと試算の行を比較。"""
    import io
    from pathlib import Path
    import pandas as pd
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from envgeo_ts_settings import fingerprint

    if st.__version__ == '1.42.0':
        # AppTest 1.42 serializes a single-select segmented value as characters.
        # 1.42のAppTestが単一選択値を文字単位で送信する問題を補正する。
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        from streamlit.testing.v1.element_tree import ButtonGroup
        original = ButtonGroup._widget_state.fget
        def widget_state(widget):
            if widget.key == 'quick_visualizer_2d_mode' and isinstance(widget.value, str):
                state = WidgetState()
                state.id = widget.id
                state.int_array_value.data.append(widget.options.index(widget.format_func(widget.value)))
                return state
            return original(widget)
        monkeypatch.setattr(ButtonGroup, '_widget_state', property(widget_state))

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = (b'east,north,Depth,Year,Month,Salinity,d18O,tracer\n'
            b'130,30,10,2020,6,32,-1,2\n131,31,300,2021,7,33,0,4\n'
            b',,30,2020,6,34,0.5,6\n')
    captured = {}
    original_upload = st.file_uploader
    original_columns = envgeo_user_data.render_column_controls
    original_sidebar = envgeo_utils.sidebar_filter_and_display

    def uploader(label, *args, **kwargs):
        return Upload(data) if label == 'Upload user data' else original_upload(label, *args, **kwargs)

    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy(deep=True)
        return original_columns(frame, *args, **kwargs)

    def sidebar(*args, **kwargs):
        if 'restore' in captured:
            kwargs['restored_filters'] = captured['restore']
            kwargs['restore_prefix'] = 'quick_preview_test_' + str(captured.get('generation', 0))
        result = original_sidebar(*args, **kwargs)
        captured['actual'] = result[0].copy(deep=True)
        captured['result'] = result
        return result

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    page = Path(__file__).resolve().parents[1] / 'pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    for label, value in [('Longitude column (optional)', 'east'), ('Latitude column (optional)', 'north')]:
        next(w for w in app.selectbox if w.label == label).set_value(value)
    app.run(timeout=120)
    assert not app.exception
    raw = captured['raw']
    snapshot['upload']['fingerprint'] = fingerprint(raw)
    snapshot['upload']['mapping'] = {role: app.session_state[f'quick_visualizer_uploaded_column_{role}'] for role in settings.ROLES}
    snapshot['display'].update(x_column='Salinity', y_column='d18O', z_column='Depth_m', color_column='tracer')

    def compare():
        result = captured['result']
        snapshot['filters'] = {'selected_dataset': list(captured['actual']['Dataset'].unique()),
            'selected_references': list(captured['actual']['reference'].unique()),
            'selected_cruise': list(result[16]), 'selected_months': list(result[3]),
            'year_range': list(result[1:3]), 'longitude_range': list(result[4:6]),
            'latitude_range': list(result[6:8]), 'depth_range': list(result[8:10]),
            'salinity_range': list(result[10:12]), 'd18o_range': list(result[12:14]),
            'temperature_range': list(result[14:16]),
            'area_filter_preset': next(w.value for w in app.selectbox if w.label == 'Area filter preset')}
        if 'restore' in captured:
            snapshot['filters'] = copy.deepcopy(captured['restore'])
        reason, predicted = settings.preview_saved_filter_rows(snapshot, raw)
        assert reason is None, reason
        pd.testing.assert_frame_equal(predicted.reset_index(drop=True), captured['actual'].reset_index(drop=True), check_dtype=False)

    compare()
    captured['restore'] = copy.deepcopy(snapshot['filters'])
    captured['restore']['depth_range'] = [10, 30]
    captured['generation'] = 1
    app.run(timeout=120)
    assert not app.exception
    assert len(captured['actual']) == 2
    compare()
    captured['restore'] = copy.deepcopy(snapshot['filters'])
    captured['restore']['area_filter_preset'] = 'East China Sea'
    captured['generation'] = 2
    app.run(timeout=120)
    assert not app.exception
    compare()


def test_page_saves_upload_columns_filters_and_figures(monkeypatch):
    """Save real page controls with synthetic uploads / 架空アップロードで画面設定を保存する。"""
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest
    from envgeo_ts_settings import fingerprint

    if st.__version__ == '1.42.0':
        # AppTest 1.42 single-select serialization workaround / 単一選択の送信を補正。
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        from streamlit.testing.v1.element_tree import ButtonGroup
        original = ButtonGroup._widget_state.fget
        def widget_state(widget):
            if widget.key == 'quick_visualizer_2d_mode' and isinstance(widget.value, str):
                state = WidgetState()
                state.id = widget.id
                state.int_array_value.data.append(widget.options.index(widget.format_func(widget.value)))
                return state
            return original(widget)
        monkeypatch.setattr(ButtonGroup, '_widget_state', property(widget_state))

    class Upload(io.BytesIO):
        name = 'synthetic.csv'
    data = (b'east,north,Depth,Year,Month,Salinity,d18O,tracer\n'
            b'130,30,10,2020,6,32,-1,2\n131,31,300,2021,7,33,0,4\n'
            b',,30,2020,6,34,0.5,6\n')
    captured = {}
    original_upload = st.file_uploader
    original_columns = envgeo_user_data.render_column_controls
    def uploader(label, *args, **kwargs):
        return Upload(data) if label == 'Upload user data' else original_upload(label, *args, **kwargs)
    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy(deep=True)
        return original_columns(frame, *args, **kwargs)
    def download(label, content, filename, *, key):
        captured['snapshot'] = json.loads(content)
        captured['filename'] = filename
        st.button('Prepare settings JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert 'snapshot' in captured, [w.value for w in app.warning]
    # Restore appears before upload, as on the other visualization pages.
    # 復元欄は他ページと同様、アップロード欄より上に表示する。
    panels = [item.label for item in app.get('expander')]
    assert panels.index('Restore Quick Vis. settings (JSON)') < panels.index('Uploaded data overlay')
    for label, value in [('Longitude column (optional)', 'east'), ('Latitude column (optional)', 'north')]:
        next(w for w in app.selectbox if w.label == label).set_value(value)
    next(w for w in app.number_input if w.label == 'Marker size').set_value(80)
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.selectbox if w.label == 'Color / fourth dimension (optional)').set_value('tracer')
    next(w for w in app.selectbox if w.label == 'X axis').set_value('d18O')
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(True)
    next(w for w in app.checkbox if w.label == 'Show 2D linear regression').set_value(True)
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.slider if w.label == 'Water Depth (m)').set_value((10, 30))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    saved = captured['snapshot']
    assert settings.validate(saved) == saved
    assert saved['upload']['fingerprint'] == fingerprint(captured['raw'])
    assert saved['upload']['mapping']['Longitude_degE'] == 'east'
    assert saved['upload']['mapping']['Latitude_degN'] == 'north'
    assert saved['upload']['marker']['size'] == 80
    assert saved['display']['x_column'] == 'd18O'
    assert saved['display']['color_column'] == 'tracer'
    assert saved['display']['reverse_colormap'] is True
    assert saved['display']['regression'] is True
    assert saved['filters']['selected_months'] == list(range(1, 13))
    assert saved['filters']['depth_range'] == [10, 30]
    assert 'code_sha256' in saved and 'settings_prepared_at_utc' in saved
    assert captured['filename'].startswith('quick_visualizer_settings_')
    assert 'data' not in saved['upload']


def test_page_restores_upload_and_rejects_mismatch_atomically(monkeypatch):
    """Restore matching upload and reject mismatch / 一致時に復元し不一致は途中適用しない。"""
    import io
    from pathlib import Path
    import streamlit as st
    import envgeo_settings_compat
    from streamlit.testing.v1 import AppTest

    if st.__version__ == '1.42.0':
        from streamlit.proto.WidgetStates_pb2 import WidgetState
        from streamlit.testing.v1.element_tree import ButtonGroup
        original = ButtonGroup._widget_state.fget
        def widget_state(widget):
            if widget.key == 'quick_visualizer_2d_mode' and isinstance(widget.value, str):
                state = WidgetState()
                state.id = widget.id
                state.int_array_value.data.append(widget.options.index(widget.format_func(widget.value)))
                return state
            return original(widget)
        monkeypatch.setattr(ButtonGroup, '_widget_state', property(widget_state))

    class Upload(io.BytesIO):
        name = 'synthetic.csv'
    content = (b'east,north,level,Year,Month,Salinity,d18O,tracer\n'
               b'130,30,10,2020,6,32,-1,2\n131,31,50,2020,6,33,0,4\n'
               b'132,32,300,2021,7,34,0.5,6\n')
    original_upload = st.file_uploader
    selected = {'json': None, 'data': content}
    captured = {}
    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(selected['data']) if selected['data'] is not None else None
        if label == 'Saved Quick Visualizer settings':
            return io.BytesIO(selected['json']) if selected['json'] is not None else None
        return original_upload(label, *args, **kwargs)
    def download(label, data, filename, *, key):
        captured['json'] = data
        st.button('Prepare settings JSON', key=f'{key}_prepare')
    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_settings_compat, 'render_settings_download', download)
    page = Path(__file__).resolve().parents[1] / 'pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    for label, value in [('Longitude column (optional)', 'east'), ('Latitude column (optional)', 'north'), ('Depth column (optional)', 'level')]:
        next(w for w in app.selectbox if w.label == label).set_value(value)
    app.run(timeout=120)
    # Assigning depth sets the initial Z and direction; explicit choices survive restoration.
    # 水深の初期設定と手動選択・JSON復元の優先順位を確認する。
    assert app.session_state['quick_visualizer_z_axis'] == 'Depth_m'
    assert app.session_state['quick_visualizer_reverse_z'] is True
    next(w for w in app.selectbox if w.label == 'Z axis').set_value('Salinity')
    app.run(timeout=120)
    assert app.session_state['quick_visualizer_reverse_z'] is False
    next(w for w in app.checkbox if w.label == 'Reverse Z axis').set_value(True)
    app.run(timeout=120)
    assert app.session_state['quick_visualizer_reverse_z'] is True
    next(w for w in app.selectbox if w.label == 'X axis').set_value('d18O')
    next(w for w in app.selectbox if w.label == 'Color / fourth dimension (optional)').set_value('tracer')
    next(w for w in app.number_input if w.label == 'Marker size').set_value(80)
    app.run(timeout=120)
    next(w for w in app.number_input if w.label == 'Color minimum').set_value(1.0)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(8.0)
    app.run(timeout=120)
    next(w for w in app.slider if w.label == 'Water Depth (m)').set_value((10, 50))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    selected['json'] = captured['json']
    saved = json.loads(selected['json'])
    assert saved['filters']['depth_range'] == [10, 50]
    assert saved['display']['x_column'] == 'd18O'
    assert saved['display']['color_range'] == [1.0, 8.0]
    next(w for w in app.selectbox if w.label == 'X axis').set_value('Salinity')
    next(w for w in app.selectbox if w.label == 'Z axis').set_value('Depth_m')
    next(w for w in app.checkbox if w.label == 'Reverse Z axis').set_value(False)
    next(w for w in app.number_input if w.label == 'Marker size').set_value(120)
    next(w for w in app.number_input if w.label == 'Color maximum').set_value(12.0)
    next(w for w in app.slider if w.label == 'Water Depth (m)').set_value((10, 300))
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    assert any('Settings were applied once' in str(x.value) for x in app.success)
    assert app.session_state['quick_visualizer_x_axis'] == 'd18O'
    assert app.session_state['quick_visualizer_z_axis'] == 'Salinity'
    assert app.session_state['quick_visualizer_reverse_z'] is True
    assert app.session_state['quick_visualizer_color_column'] == 'tracer'
    assert app.session_state['quick_visualizer_color_min::tracer'] == 1.0
    assert app.session_state['quick_visualizer_color_max::tracer'] == 8.0
    assert app.session_state['quick_visualizer_uploaded_marker_size'] == 80
    assert app.session_state['quick_visualizer_restored_filters']['depth_range'] == [10, 50]
    # Clearing and re-adding data must not silently reapply the selected JSON.
    # アップロード解除と再追加で選択中のJSONを勝手に再適用しない。
    next(w for w in app.number_input if w.label == 'Marker size').set_value(120)
    app.run(timeout=120)
    selected['data'] = None
    next(w for w in app.button if w.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    assert any('Load the original uploaded data' in str(x.value) and 'not applied' in str(x.value) for x in app.warning)
    assert any('Column assignments and some figure settings may reset' in str(x.value) and 'Filter ranges may also change' in str(x.value) for x in app.info)
    selected['data'] = content
    app.run(timeout=120)
    assert not app.exception
    assert any('remove and select the JSON again' in str(x.value) and 'filter ranges may have changed' in str(x.value) for x in app.info)
    assert app.session_state['quick_visualizer_uploaded_marker_size'] == 120
    selected['json'] = None
    app.run(timeout=120)
    selected['json'] = json.dumps(saved).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Settings were applied once' in str(x.value) for x in app.success)
    assert app.session_state['quick_visualizer_uploaded_marker_size'] == 80
    before = (app.session_state['quick_visualizer_x_axis'], app.session_state['quick_visualizer_uploaded_marker_size'],
              copy.deepcopy(app.session_state['quick_visualizer_restored_filters']))
    bad = copy.deepcopy(saved)
    bad['upload']['fingerprint'] = 'b' * 64
    bad['display']['x_column'] = 'Salinity'
    selected['json'] = json.dumps(bad).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Uploaded data differ' in str(x.value) for x in app.warning)
    assert (app.session_state['quick_visualizer_x_axis'], app.session_state['quick_visualizer_uploaded_marker_size'],
            app.session_state['quick_visualizer_restored_filters']) == before

    # A version 1 file restores automatic color limits after manual settings.
    # 旧形式の復元では手動範囲を解除して自動範囲に戻す。
    old = copy.deepcopy(saved)
    old['version'] = 1
    del old['display']['color_range']
    selected['json'] = json.dumps(old).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Settings were applied once' in str(x.value) for x in app.success)
    assert app.session_state['quick_visualizer_color_max::tracer'] != 8.0

    # Malformed JSON also states explicitly that nothing was applied.
    # 不正なJSONでも設定を適用していないことを明示する。
    selected['json'] = b'{"format": invalid'
    app.run(timeout=120)
    assert not app.exception
    assert any('Cannot read settings:' in str(x.value) and 'Settings were not applied.' in str(x.value) for x in app.error)
    assert (app.session_state['quick_visualizer_x_axis'], app.session_state['quick_visualizer_uploaded_marker_size'],
            app.session_state['quick_visualizer_restored_filters']) == before
