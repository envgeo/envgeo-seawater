"""Validate custom plot settings before data matching or restoration.

データ照合や復元の前に任意パラメーター図の設定を検証する。
"""

from copy import deepcopy

import pytest
import pandas as pd

import envgeo_custom_plot_settings as settings
import envgeo_user_data
import envgeo_utils


@pytest.fixture
def snapshot():
    """Build a minimal complete settings example / 必須項目を含む設定例を作る。"""
    filters = {key: [0, 1] for key in settings.FILTER_REQUIRED if key.endswith('_range')}
    filters.update(selected_dataset=['Example'], selected_references=[], selected_cruise=[], selected_months=[1, 12])
    display = dict(x='custom x', y='d18O', color_by='Single color', size_by='Fixed size',
        x_range=[0, 1], y_range=[-1, 1], show_background=False, show_title=True,
        show_legend=True, show_regression=True, show_regression_statistics=True,
        regression_color='#000000', background_regression_color='#b44432',
        regression_style='Solid', background_regression_style='Dashed', marker_size=80,
        marker_outline=0.5, size_contrast=1.0, marker_alpha=0.85,
        isotope_style=envgeo_utils.ISOTOPE_LABEL_STYLES[0], figure_width=12, figure_height=9,
        tick_font_size=15, label_font_size=16, legend_font_size=12, legend_position='Upper left',
        x_tick_count=9, y_tick_count=9, map_style=envgeo_utils.MAP_MODE_OPTIONS[0])
    return dict(format=settings.FORMAT, version=1, source=envgeo_utils.data_source_ENVGEO,
        fingerprint='a' * 64, upload=None, filters=filters, display=display)


def test_valid_single_color_and_uploaded_columns(snapshot):
    """Accept valid bundled and uploaded settings / 正常な同梱・アップロード設定を受け付ける。"""
    original = deepcopy(snapshot)
    assert settings.validate(snapshot) == original
    snapshot['upload'] = {'fingerprint': 'b' * 64,
        'mapping': {role: envgeo_user_data.COLUMN_NOT_ASSIGNED for role in settings.MAPPING_ROLES},
        'marker': dict(match_reference=False, color_mode='Fixed marker color', color='#123456',
            shape=next(iter(envgeo_user_data.MARKER_OPTIONS)), size=140, outline_width=1.2,
            opacity=0.95, outline_color='#111111')}
    snapshot['display'].update(color_by='tracer', size_by='particle size', size_contrast=4,
        colormap=next(iter(envgeo_utils.get_plotly_colormap_options('tracer'))),
        reverse_colormap=True, color_range=[0, 3], show_upload_missing_color=False)
    assert settings.validate(snapshot) == snapshot


def test_make_snapshot_records_upload_and_copies_settings(matching_inputs):
    """Capture input identity and settings without data / 元データを含めず照合値と設定を記録する。"""
    saved, bundled, uploaded = matching_inputs
    marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
        'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
        'outline_width': 'outline_width', 'opacity': 'marker_opacity', 'outline_color': 'outline_color'}
    state = {f'custom_plot_uploaded_column_{key}': value for key, value in saved['upload']['mapping'].items()}
    state.update({f'custom_plot_uploaded_{suffix}': saved['upload']['marker'][key] for key, suffix in marker_keys.items()})
    filters, display = deepcopy(saved['filters']), deepcopy(saved['display'])
    filters['depth_range'] = tuple(filters['depth_range'])
    result = settings.make_snapshot(saved['source'], bundled, uploaded, filters, display, state, '1.3.6.dev0')
    assert result['upload'] == saved['upload']
    assert result['fingerprint'] == saved['fingerprint']
    assert result['filters']['depth_range'] == [0, 1]
    filters['selected_dataset'].append('Changed')
    display['x'] = 'Changed'
    assert result['filters']['selected_dataset'] == ['Example']
    assert result['display']['x'] != 'Changed'


@pytest.mark.parametrize('section,key,value', [
    (None, 'version', 2), (None, 'fingerprint', 'bad'), (None, 'unexpected', 1),
    ('filters', 'selected_months', [13]), ('filters', 'depth_range', [2, 1]),
    ('filters', 'unexpected', True), ('display', 'x', ''), ('display', 'y_range', [0, 0]),
    ('display', 'x_range', [0, float('inf')]), ('display', 'marker_size', True),
    ('display', 'figure_width', 100), ('display', 'show_title', 1),
    ('display', 'unknown', 1), ('display', 'color_by', 'tracer'),
])
def test_reject_invalid_values_without_mutation(snapshot, section, key, value):
    """Reject invalid values without changing the snapshot / 不正値を拒否し元の設定を変更しない。"""
    (snapshot if section is None else snapshot[section])[key] = value
    before = deepcopy(snapshot)
    with pytest.raises(ValueError):
        settings.validate(snapshot)
    assert snapshot == before


@pytest.mark.parametrize('section,key', [(None, 'filters'), ('filters', 'selected_dataset'),
    ('display', 'x'), ('display', 'y'), ('display', 'x_range')])
def test_reject_missing_required_fields(snapshot, section, key):
    """Reject missing required items / 必須項目の欠落を拒否する。"""
    del (snapshot if section is None else snapshot[section])[key]
    with pytest.raises(ValueError):
        settings.validate(snapshot)


def test_reject_incomplete_upload_and_invalid_code_hash(snapshot):
    """Reject incomplete upload and hashes / 不完全なアップロード情報と不正な照合値を拒否する。"""
    snapshot['upload'] = {'fingerprint': 'b' * 64, 'mapping': {}, 'marker': {}}
    with pytest.raises(ValueError, match='column assignments'):
        settings.validate(snapshot)
    snapshot['upload'] = None
    snapshot['code_sha256'] = {'page.py': 'z' * 64}
    with pytest.raises(ValueError, match='code fingerprints'):
        settings.validate(snapshot)


@pytest.fixture
def matching_inputs(snapshot):
    """Create matching synthetic tables / 一致する架空のデータ表を作る。"""
    bundled = pd.DataFrame({'Dataset': ['Example', 'Example'], 'd18O': [-1., 0.], 'Salinity': [30., 32.]})
    uploaded = pd.DataFrame({'custom x': [1., 2.], 'tracer': [5., 6.], 'depth': [10., 20.]})
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    snapshot['upload'] = {'fingerprint': settings.fingerprint(uploaded),
        'mapping': {role: envgeo_user_data.COLUMN_NOT_ASSIGNED for role in settings.MAPPING_ROLES},
        'marker': dict(match_reference=False, color_mode='Fixed marker color', color='#123456',
            shape=next(iter(envgeo_user_data.MARKER_OPTIONS)), size=140, outline_width=1.2,
            opacity=0.95, outline_color='#111111')}
    snapshot['upload']['mapping']['Depth_m'] = 'depth'
    return snapshot, bundled, uploaded


def test_matching_inputs_and_columns_do_not_modify_inputs(matching_inputs):
    """Match inputs without mutation / 入力を変更せずデータと列を照合する。"""
    snapshot, bundled, uploaded = matching_inputs
    before = deepcopy(snapshot)
    bundled_before, uploaded_before = bundled.copy(deep=True), uploaded.copy(deep=True)
    assert settings.check_inputs(snapshot, bundled, uploaded) is None
    mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded, {'Depth_m': 'depth'})
    assert settings.check_selected_columns(snapshot, bundled, mapped) is None
    assert snapshot == before
    pd.testing.assert_frame_equal(bundled, bundled_before)
    pd.testing.assert_frame_equal(uploaded, uploaded_before)


def test_upload_presence_and_bundled_changes_are_blocked(matching_inputs):
    """Block different data and upload presence / データの変更とアップロード有無の違いを検出する。"""
    snapshot, bundled, uploaded = matching_inputs
    assert 'original uploaded data' in settings.check_inputs(snapshot, bundled, None)
    without = deepcopy(snapshot)
    without['upload'] = None
    assert 'Clear shared uploaded data' in settings.check_inputs(without, bundled, uploaded)
    changed = bundled.copy()
    changed.loc[0, 'Salinity'] = 35
    assert 'bundled data differ' in settings.check_inputs(snapshot, changed, uploaded)
    assert 'bundled data differ' in settings.check_inputs(snapshot, bundled.iloc[::-1], uploaded)


def test_restore_plan_is_rejected_before_any_settings_are_applied(matching_inputs):
    """Reject a changed input without a restore plan / データ不一致時は復元用設定を作らない。"""
    snapshot, bundled, uploaded = matching_inputs
    before = deepcopy(snapshot)
    changed = uploaded.copy()
    changed.loc[0, 'tracer'] = 9
    plan, reason = settings.prepare_restore(snapshot, bundled, changed)
    assert plan is None
    assert 'Uploaded data differ' in reason
    assert snapshot == before


def test_upload_mapping_missing_modified_and_reordered(matching_inputs):
    """Block missing columns and changed tables / 列不足と内容・順序の変更を検出する。"""
    snapshot, bundled, uploaded = matching_inputs
    assert 'depth' in settings.check_inputs(snapshot, bundled, uploaded.drop(columns='depth'))
    changed = uploaded.copy()
    changed.loc[0, 'tracer'] = 9
    assert 'Uploaded data differ' in settings.check_inputs(snapshot, bundled, changed)
    assert 'Uploaded data differ' in settings.check_inputs(snapshot, bundled, uploaded.iloc[::-1])
    assert 'Uploaded data differ' in settings.check_inputs(snapshot, bundled, uploaded[['depth', 'tracer', 'custom x']])


def test_missing_dataset_and_required_dataset_column(matching_inputs):
    """Report missing dataset and Dataset column / データセットと必須列の不足を案内する。"""
    snapshot, bundled, uploaded = matching_inputs
    snapshot['filters']['selected_dataset'] = ['Missing']
    assert 'Missing' in settings.check_inputs(snapshot, bundled, uploaded)
    without_dataset = bundled.drop(columns='Dataset')
    snapshot['fingerprint'] = settings.fingerprint(without_dataset)
    assert 'Dataset column' in settings.check_inputs(snapshot, without_dataset, uploaded)


def test_selected_columns_checked_after_filters_and_mapping(matching_inputs):
    """Check choices after filtering and mapping / 絞り込みと列対応後に選択列を確認する。"""
    snapshot, bundled, uploaded = matching_inputs
    snapshot['display'].update(x='Depth_m', y='d18O', color_by='tracer', size_by='custom x', size_contrast=4,
        colormap=next(iter(envgeo_utils.get_plotly_colormap_options('tracer'))),
        reverse_colormap=False, color_range=[0, 10], show_upload_missing_color=True)
    assert 'X axis: Depth_m' in settings.check_selected_columns(snapshot, bundled, uploaded)
    mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded, {'Depth_m': 'depth'})
    assert settings.check_selected_columns(snapshot, bundled, mapped) is None
    reason = settings.check_selected_columns(snapshot, bundled, mapped.iloc[0:0])
    assert 'X axis: Depth_m' in reason and 'Color parameter: tracer' in reason and 'Size by: custom x' in reason
    nonnumeric = mapped.copy()
    nonnumeric['tracer'] = ['missing', None]
    assert 'Color parameter: tracer' in settings.check_selected_columns(snapshot, bundled, nonnumeric)


def test_reject_duplicate_mapping(matching_inputs):
    """Reject duplicate column assignments / 列の重複割り当てを拒否する。"""
    snapshot, bundled, uploaded = matching_inputs
    snapshot['upload']['mapping']['Salinity'] = 'depth'
    with pytest.raises(ValueError, match='duplicated'):
        settings.check_inputs(snapshot, bundled, uploaded)


def test_preview_uses_saved_filter_without_mutating_input(snapshot):
    """Preview saved filtering on copies / 元データを変更せず保存条件を試算する。"""
    bundled = pd.DataFrame({'Dataset': ['Example', 'Example'], 'reference': ['ref', 'ref'],
        'Transect': ['area', 'area'], 'Year': [2020, 2020], 'Month': [1, 1],
        'Longitude_degE': [130., 130.], 'Latitude_degN': [30., 30.], 'Depth_m': [10., 100.],
        'Salinity': [30., 30.], 'd18O': [-1., -1.], 'Temperature_degC': [10., 10.],
        'custom x': [2., None]})
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    snapshot['filters'].update(selected_references=['ref'], selected_cruise=['area'],
        year_range=[2019, 2021], longitude_range=[120, 140], latitude_range=[20, 40],
        depth_range=[10, 50], salinity_range=[20, 40], d18o_range=[-2, 2],
        temperature_range=[0, 20])
    before = bundled.copy(deep=True)
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert reason is None
    assert len(reference) == 1 and uploaded.empty
    snapshot['filters']['depth_range'] = [50, 100]
    reason, reference, _ = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert 'X axis: custom x' in reason
    pd.testing.assert_frame_equal(bundled, before)


def test_preview_matches_default_custom_page_sidebar(snapshot, monkeypatch):
    """Compare default and depth-filtered rows / 初期状態と深度変更後の結果を比較する。"""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    captured = {}
    original = envgeo_utils.split_uploaded_rows

    def capture(frame, *args, **kwargs):
        result = original(frame, *args, **kwargs)
        captured['result'] = tuple(item.copy() for item in result)
        return result

    monkeypatch.setattr(envgeo_utils, 'split_uploaded_rows', capture)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    actual_reference, actual_uploaded = captured['result']
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    snapshot['display'].update(x='d18O', y='dD')
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert reason is None, reason
    pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(uploaded.reset_index(drop=True), actual_uploaded.reset_index(drop=True), check_dtype=False)
    depth = next(widget for widget in app.slider if widget.label == 'Water Depth (m)')
    low, high = depth.value
    depth.set_value((low, min(high, low + 300)))
    next(widget for widget in app.button if widget.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert reason is None, reason
    actual_reference, actual_uploaded = captured['result']
    pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(uploaded.reset_index(drop=True), actual_uploaded.reset_index(drop=True), check_dtype=False)
    # Compare a geographic preset and an overlap screen together.
    # 地理プリセットと重複候補の表示設定を同時に変更して比較する。
    next(w for w in app.selectbox if w.label == 'Area filter preset').set_value('East China Sea')
    next(w for w in app.radio if w.label == 'Bundled-data overlap display').set_value(envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE)
    next(w for w in app.button if w.label == 'Apply settings!').click()
    app.run(timeout=120)
    assert not app.exception
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert reason is None, reason
    actual_reference, actual_uploaded = captured['result']
    pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(uploaded.reset_index(drop=True), actual_uploaded.reset_index(drop=True), check_dtype=False)


def test_preview_matches_sidebar_with_upload(snapshot, monkeypatch):
    """Compare sidebar rows with an upload / アップロードを含む絞り込み結果を比較する。"""
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = b'Latitude,Longitude,Depth,Salinity,d18O,tracer\n30,130,10,32,-1,2\n31,131,300,33,0,4\n'
    original_uploader = st.file_uploader
    original_columns = envgeo_user_data.render_column_controls
    original_split = envgeo_utils.split_uploaded_rows
    captured = {}

    def uploader(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(content)
        return original_uploader(label, *args, **kwargs)

    def columns(frame, *args, **kwargs):
        captured['raw'] = frame.copy()
        return original_columns(frame, *args, **kwargs)

    def split(frame, *args, **kwargs):
        result = original_split(frame, *args, **kwargs)
        captured['result'] = tuple(item.copy() for item in result)
        return result

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(envgeo_user_data, 'render_column_controls', columns)
    monkeypatch.setattr(envgeo_utils, 'split_uploaded_rows', split)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    snapshot['display'].update(x='d18O', y='dD')
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    raw = captured['raw']
    snapshot['upload'] = {'fingerprint': settings.fingerprint(raw),
        'mapping': {role: app.session_state[f'custom_plot_uploaded_column_{role}'] for role in settings.MAPPING_ROLES},
        'marker': dict(match_reference=False, color_mode='Fixed marker color', color='#123456',
            shape=next(iter(envgeo_user_data.MARKER_OPTIONS)), size=140, outline_width=1.2,
            opacity=0.95, outline_color='#111111')}
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, raw)
    assert reason is None, reason
    actual_reference, actual_uploaded = captured['result']
    pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(uploaded.reset_index(drop=True), actual_uploaded.reset_index(drop=True), check_dtype=False)


def test_preview_uses_sidebar_defaults_for_out_of_range_values(snapshot, monkeypatch):
    """Compare sidebar defaults for out-of-range settings / 範囲外の設定を既定値に戻した結果を比較する。"""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    snapshot['display'].update(x='d18O', y='dD')
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    for key in ('year_range', 'longitude_range', 'latitude_range', 'depth_range',
                'salinity_range', 'd18o_range', 'temperature_range'):
        snapshot['filters'][key] = [-100000, 100000]
    captured = {}
    original_sidebar = envgeo_utils.sidebar_filter_and_display
    original_split = envgeo_utils.split_uploaded_rows

    def sidebar(*args, **kwargs):
        kwargs['restored_filters'] = snapshot['filters']
        kwargs['restore_prefix'] = 'custom_preview_test'
        return original_sidebar(*args, **kwargs)

    def split(frame, *args, **kwargs):
        result = original_split(frame, *args, **kwargs)
        captured['result'] = tuple(item.copy() for item in result)
        return result

    monkeypatch.setattr(envgeo_utils, 'sidebar_filter_and_display', sidebar)
    monkeypatch.setattr(envgeo_utils, 'split_uploaded_rows', split)
    restored = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not restored.exception
    reason, reference, uploaded = settings.preview_saved_filter_rows(snapshot, bundled, None)
    assert reason is None, reason
    actual_reference, actual_uploaded = captured['result']
    pd.testing.assert_frame_equal(reference.reset_index(drop=True), actual_reference.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(uploaded.reset_index(drop=True), actual_uploaded.reset_index(drop=True), check_dtype=False)


def test_inspection_reports_mismatch_without_changing_page_settings(snapshot, monkeypatch):
    """Inspect invalid and mismatched JSON without changing widgets.

    不正JSONとデータ不一致を検証し、画面の設定を変更しない。
    """
    import io
    import json
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    selected = {'data': None}
    original_uploader = st.file_uploader
    original_expander = st.expander
    expanded = []

    def uploader(label, *args, **kwargs):
        if label == 'Saved custom plot settings':
            return io.BytesIO(selected['data']) if selected['data'] is not None else None
        return original_uploader(label, *args, **kwargs)

    def expander(label, *args, **kwargs):
        if label == 'Restore custom settings (JSON)':
            expanded.append(kwargs.get('expanded', False))
        return original_expander(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'expander', expander)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert expanded[-1] is False
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    snapshot['display'].update(x='d18O', y='dD')
    bundled = envgeo_utils.load_isotope_data(snapshot['source'])
    snapshot['fingerprint'] = settings.fingerprint(bundled)
    next(w for w in app.number_input if w.label == 'Base marker size').set_value(120)
    selected['data'] = json.dumps(snapshot).encode()
    # The test substitutes the upload widget; simulate its selected-file state.
    # テストではアップロード部品を差し替えるため、選択済み状態を再現する。
    app.session_state['custom_plot_settings_inspection::0'] = 'selected'
    app.run(timeout=120)
    assert not app.exception
    assert expanded[-1] is True
    assert any('Settings were applied once' in item.value for item in app.success)
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 80
    next(w for w in app.number_input if w.label == 'Base marker size').set_value(120)
    app.run(timeout=120)
    snapshot['fingerprint'] = '0' * 64
    selected['data'] = json.dumps(snapshot).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('bundled data differ' in item.value for item in app.warning)
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 120
    selected['data'] = b'{invalid'
    app.run(timeout=120)
    assert not app.exception
    assert any('Cannot read settings' in item.value for item in app.error)
    assert expanded[-1] is True
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 120


@pytest.mark.parametrize('with_upload', [False, True])
def test_page_saves_current_settings(snapshot, monkeypatch, direct_settings_download_for_existing_tests, with_upload):
    """Save bundled and uploaded settings from the page / 画面から同梱・アップロード設定を保存する。"""
    import io
    import json
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    selected = b'Latitude,Longitude,Depth,Salinity,d18O,tracer\n30,130,10,32,-1,2\n31,131,300,33,0,4\n'
    original_upload, original_download = st.file_uploader, st.download_button
    captured = {}
    settings_file = {'data': None}

    def upload(label, *args, **kwargs):
        if with_upload and label == 'Upload user data':
            return Upload(selected)
        if label == 'Saved custom plot settings' and settings_file['data'] is not None:
            return io.BytesIO(settings_file['data'])
        return original_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download custom plot settings (JSON)':
            captured['json'] = data
            captured['filename'] = kwargs.get('file_name', args[0] if args else '')
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', upload)
    monkeypatch.setattr(st, 'download_button', download)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert 'json' in captured, [w.value for w in app.warning]
    next(w for w in app.number_input if w.label == 'Base marker size').set_value(120)
    next(w for w in app.selectbox if w.label == 'X axis').set_value('Salinity')
    if with_upload:
        next(w for w in app.selectbox if w.label == 'Color parameter').set_value('tracer')
        next(w for w in app.number_input if w.label == 'Marker size').set_value(160)
    app.run(timeout=120)
    assert not app.exception
    next(w for w in app.number_input if w.label == 'X axis range min').set_value(20.0)
    next(w for w in app.number_input if w.label == 'X axis range max').set_value(45.0)
    app.run(timeout=120)
    assert not app.exception
    saved = json.loads(captured['json'])
    assert saved['app_version'] == envgeo_utils.APP_VERSION
    assert saved['code_sha256'] == settings.code_fingerprints()
    assert saved['display']['marker_size'] == 120
    assert saved['display']['x'] == 'Salinity'
    assert saved['display']['x_range'] == [20.0, 45.0]
    assert saved['filters']['selected_dataset']
    assert bool(saved['upload']) is with_upload
    assert captured['filename'].startswith('custom_plot_settings_') and captured['filename'].endswith('Z.json')
    if with_upload:
        assert saved['upload']['mapping']['Salinity'] == 'Salinity'
        assert saved['upload']['marker']['shape'] in envgeo_user_data.MARKER_OPTIONS
        assert saved['upload']['marker']['size'] == 160
        assert saved['display']['color_by'] == 'tracer'
    saved_bytes = captured['json']
    next(w for w in app.number_input if w.label == 'Base marker size').set_value(50)
    next(w for w in app.selectbox if w.label == 'X axis').set_value('d18O')
    app.run(timeout=120)
    assert not app.exception
    settings_file['data'] = saved_bytes
    app.run(timeout=120)
    assert not app.exception
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 120
    assert next(w.value for w in app.selectbox if w.label == 'X axis') == 'Salinity'
    assert next(w.value for w in app.number_input if w.label == 'X axis range min') == 20.0
    assert next(w.value for w in app.number_input if w.label == 'X axis range max') == 45.0
    if with_upload:
        assert next(w.value for w in app.selectbox if w.label == 'Color parameter') == 'tracer'
        assert next(w.value for w in app.number_input if w.label == 'Marker size') == 160
    assert any('Settings were applied once' in item.value for item in app.success)


def test_version_and_code_notices_keep_old_json_compatible(snapshot, monkeypatch):
    """Inform on changed or absent provenance without blocking restore.

    バージョン・コード情報の相違や欠落を案内し、復元は妨げない。
    """
    import io
    import json
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    selected = {'data': None}
    original_upload = st.file_uploader

    def upload(label, *args, **kwargs):
        if label == 'Saved custom plot settings':
            return io.BytesIO(selected['data']) if selected['data'] is not None else None
        return original_upload(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', upload)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    filters = dict(app.session_state[envgeo_utils._uploaded_filter_state_key('custom_plot')])
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value for key, value in filters.items()}
    snapshot['display'].update(x='d18O', y='dD')
    snapshot['fingerprint'] = settings.fingerprint(envgeo_utils.load_isotope_data(snapshot['source']))
    snapshot['app_version'] = envgeo_utils.APP_VERSION
    snapshot['code_sha256'] = settings.code_fingerprints()
    selected['data'] = json.dumps(snapshot).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('Settings were applied once' in item.value for item in app.success)
    assert not any('app version or code differs' in item.value for item in app.warning)
    assert not any('information is unavailable' in item.value for item in app.info)
    snapshot['app_version'] = '0.0.0'
    selected['data'] = json.dumps(snapshot).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('app version or code differs' in item.value for item in app.warning)
    assert any('Settings were applied once' in item.value for item in app.success)
    snapshot['app_version'] = envgeo_utils.APP_VERSION
    snapshot['code_sha256'] = {'page.py': '0' * 64}
    selected['data'] = json.dumps(snapshot).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('app version or code differs' in item.value for item in app.warning)
    assert any('Settings were applied once' in item.value for item in app.success)
    snapshot.pop('app_version')
    snapshot.pop('code_sha256')
    selected['data'] = json.dumps(snapshot).encode()
    app.run(timeout=120)
    assert not app.exception
    assert any('information is unavailable' in item.value for item in app.info)
    assert any('Settings were applied once' in item.value for item in app.success)


def test_clear_controls_keep_upload_and_figure_settings(monkeypatch, direct_settings_download_for_existing_tests):
    """Clear JSON and shared uploads independently / JSONと共有アップロードを別々に解除する。"""
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    files, captured = {}, {}
    original_upload, original_download = st.file_uploader, st.download_button

    def upload(label, *args, **kwargs):
        if label in ('Saved custom plot settings', 'Upload user data'):
            return files.get(kwargs.get('key'))
        return original_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download custom plot settings (JSON)':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', upload)
    monkeypatch.setattr(st, 'download_button', download)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception and 'json' in captured
    files['custom_plot_settings_inspection::0'] = io.BytesIO(captured['json'])
    app.run(timeout=120)
    assert not app.exception
    assert any(w.label == 'Clear restored filters and selected JSON' for w in app.button)
    next(w for w in app.number_input if w.label == 'Base marker size').set_value(125)
    next(w for w in app.number_input if w.label == 'X axis range min').set_value(-5.0)
    app.run(timeout=120)
    csv = b'Latitude,Longitude,Depth,Salinity,d18O,dD\n30,130,10,32,-1,-7\n'
    files['custom_plot_uploaded_file_0'] = Upload(csv)
    app.run(timeout=120)
    assert not app.exception
    assert any('saved without uploaded data' in item.value for item in app.warning)
    next(w for w in app.button if w.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    assert any('select it again' in item.value for item in app.info)
    assert ('custom_plot_settings_upload_generation' not in app.session_state
            or app.session_state['custom_plot_settings_upload_generation'] == 0)
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 125
    assert files['custom_plot_settings_inspection::0'] is not None
    files['custom_plot_uploaded_file_1'] = Upload(csv)
    app.run(timeout=120)
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    next(w for w in app.button if w.label == 'Clear restored filters and selected JSON').click()
    app.run(timeout=120)
    assert not app.exception
    assert 'custom_plot_restored_filters' not in app.session_state
    assert app.session_state['custom_plot_settings_upload_generation'] == 1
    assert len(app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY]) == 1
    assert next(w.value for w in app.number_input if w.label == 'Base marker size') == 125
    assert next(w.value for w in app.number_input if w.label == 'X axis range min') == -5.0


def test_upload_clear_explains_lost_column_settings(monkeypatch, direct_settings_download_for_existing_tests):
    """Explain reset upload-column choices and how to restore them again.

    アップロード列設定の初期化と、再復元の手順を案内する。
    """
    import io
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    content = b'Latitude,Longitude,Depth,Salinity,d18O,dD,tracer\n30,130,10,32,-1,-7,2\n31,131,20,33,0,1,4\n'
    files = {'custom_plot_uploaded_file_0': Upload(content)}
    captured = {}
    old_upload, old_download = st.file_uploader, st.download_button

    def uploader(label, *args, **kwargs):
        if label in ('Saved custom plot settings', 'Upload user data'):
            return files.get(kwargs.get('key'))
        return old_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download custom plot settings (JSON)':
            captured['json'] = bytes(data)
        return old_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    monkeypatch.setattr(st, 'download_button', download)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    next(w for w in app.selectbox if w.label == 'X axis').set_value('tracer')
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value('tracer')
    app.run(timeout=120)
    saved = captured['json']
    files['custom_plot_settings_inspection::0'] = io.BytesIO(saved)
    app.run(timeout=120)
    assert any('Settings were applied once' in w.value for w in app.success)
    next(w for w in app.button if w.label == 'Clear shared uploaded data').click()
    app.run(timeout=120)
    assert not app.exception
    notice = ' '.join(w.value for w in app.warning)
    assert 'axes, colors, sizes and column assignments' in notice
    assert 'Reload the original uploaded data' in notice and 'select this JSON again' in notice
    assert any('figure settings may have changed' in w.value for w in app.info)
    files['custom_plot_uploaded_file_1'] = Upload(content)
    app.run(timeout=120)
    assert any('select it again' in w.value for w in app.info)
    files.pop('custom_plot_settings_inspection::0')
    app.run(timeout=120)
    files['custom_plot_settings_inspection::0'] = io.BytesIO(saved)
    app.run(timeout=120)
    assert not app.exception
    assert next(w.value for w in app.selectbox if w.label == 'X axis') == 'tracer'
    assert next(w.value for w in app.selectbox if w.label == 'Color parameter') == 'tracer'


def test_uploaded_custom_columns_regression_and_map_roundtrip(monkeypatch, direct_settings_download_for_existing_tests):
    """Round-trip upload-only axes, colors, sizes, regression and map settings.

    アップロード固有列による軸・色・点サイズ、回帰、地図設定を往復確認する。
    """
    import io
    import json
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from matplotlib.figure import Figure

    class Upload(io.BytesIO):
        name = 'synthetic.csv'

    data = b'Latitude,Longitude,Depth,Salinity,d18O,dD,tracer\n30,130,10,32,-1,-7,2\n31,131,300,33,0,1,4\n'
    selected = {'json': None}
    captured, notes = {}, []
    original_upload, original_download, original_text = st.file_uploader, st.download_button, Figure.text

    def upload(label, *args, **kwargs):
        if label == 'Upload user data':
            return Upload(data)
        if label == 'Saved custom plot settings':
            return io.BytesIO(selected['json']) if selected['json'] else None
        return original_upload(label, *args, **kwargs)

    def download(label, data, *args, **kwargs):
        if label == 'Download custom plot settings (JSON)':
            captured['json'] = bytes(data)
        return original_download(label, data, *args, **kwargs)

    def figure_text(self, x, y, text, *args, **kwargs):
        if 'RMSE' in str(text) or 'N =' in str(text):
            notes.append(str(text))
        return original_text(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', upload)
    monkeypatch.setattr(st, 'download_button', download)
    monkeypatch.setattr(Figure, 'text', figure_text)
    page = Path(__file__).resolve().parents[1] / 'pages/35_Custom_Parameter_Plot.py'
    app = AppTest.from_file(str(page), default_timeout=120).run(timeout=120)
    assert not app.exception
    for label in ('X axis', 'Color parameter', 'Size by'):
        next(w for w in app.selectbox if w.label == label).set_value('tracer')
    next(w for w in app.checkbox if w.label == 'Regression line').set_value(True)
    next(w for w in app.checkbox if w.label == 'Show regression equation and statistics').set_value(True)
    next(w for w in app.checkbox if w.label == 'Reverse colormap').set_value(True)
    map_widget = next(w for w in app.radio if w.label == 'Map style')
    map_widget.set_value(map_widget.options[1])
    notes.clear()
    app.run(timeout=120)
    assert not app.exception, app.exception
    saved = json.loads(captured['json'])
    assert (saved['display']['x'], saved['display']['color_by'], saved['display']['size_by']) == ('tracer', 'tracer', 'tracer')
    assert saved['display']['show_regression'] and saved['display']['show_regression_statistics']
    assert saved['display']['reverse_colormap'] and saved['display']['map_style'] == map_widget.options[1]
    before = notes.copy()
    assert any('N =' in text for text in before)
    selected['json'] = captured['json']
    next(w for w in app.selectbox if w.label == 'X axis').set_value('d18O')
    next(w for w in app.checkbox if w.label == 'Regression line').set_value(False)
    notes.clear()
    app.run(timeout=120)
    assert not app.exception, app.exception
    assert next(w.value for w in app.selectbox if w.label == 'X axis') == 'tracer'
    assert next(w.value for w in app.selectbox if w.label == 'Size by') == 'tracer'
    assert next(w.value for w in app.checkbox if w.label == 'Regression line')
    assert next(w.value for w in app.radio if w.label == 'Map style') == saved['display']['map_style']
    assert notes[-len(before):] == before
