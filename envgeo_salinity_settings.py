"""Build settings snapshots for the salinity–δ¹⁸O page.

塩分–δ¹⁸Oページの設定保存用データを組み立てる。
"""

from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from pathlib import Path

import streamlit as st
import envgeo_utils
import envgeo_user_data
from envgeo_settings_compat import app_version_status, validate_uploaded_filename
from envgeo_ts_settings import FILTER_KEYS, widget_default, select_default


# Settings that describe the active figure / 現在の図を表す設定
DISPLAY_KEYS = (
    'sal_d18o_show_background', 'sal_d18o_show_figure_title',
    'sal_d18o_legend_position', 'sal_d18o_show_regression',
    'sal_d18o_show_regression_statistics', 'sal_d18o_include_uploaded_regression',
    'sal_d18o_regression_color', 'sal_d18o_reference_regression_color',
    'sal_d18o_regression_line_style', 'sal_d18o_reference_regression_line_style',
    'sal_d18o_color_parameter', 'sal_d18o_show_nodata_uploaded',
    'sal_d18o_reverse_colormap', 'sal_d18o_scatter_marker_size',
    'sal_d18o_scatter_outline_width', 'sal_d18o_transparency',
    'sal_d18o_isotope_label_style', 'sal_d18o_fig_width_x',
    'sal_d18o_fig_height_y', 'sal_d18o_tick_font_size',
    'sal_d18o_label_font_size', 'sal_d18o_x_tick_count',
    'sal_d18o_y_tick_count', 'map_style_31_auto',
)
UPLOAD_KEYS = (
    'sal_d18o_uploaded_column_Salinity', 'sal_d18o_uploaded_column_d18O',
    'sal_d18o_uploaded_column_Depth_m', 'sal_d18o_upload_color_source',
    'sal_d18o_uploaded_match_reference', 'sal_d18o_uploaded_color_mode',
    'sal_d18o_uploaded_marker_color', 'sal_d18o_uploaded_marker_shape',
    'sal_d18o_uploaded_marker_size', 'sal_d18o_uploaded_outline_width',
    'sal_d18o_uploaded_marker_opacity', 'sal_d18o_uploaded_outline_color',
)


def fingerprint(frame):
    """Identify tabular data and row order / 表の内容と行順を照合する。"""
    return sha256(frame.to_csv(index=False, lineterminator='\n').encode('utf-8')).hexdigest()


def make_snapshot(source, bundled, uploaded, filters, state, app_version):
    """Capture current settings without embedding data / 元データを含めず現在の設定を記録する。"""
    color = state.get('sal_d18o_color_parameter', 'Single color')
    color_field = '__sal_d18o_upload_color' if color.startswith('Uploaded: ') else color
    names = list(DISPLAY_KEYS)
    names += [f'sal_d18o_axis_{field}::{source}' for field in
              ('sal_min', 'sal_max', 'd18o_min', 'd18o_max')]
    names += [f'sal_d18o_colormap::{color}',
              f'sal_d18o_color_min::{color_field}', f'sal_d18o_color_max::{color_field}']
    upload = None
    if uploaded is not None and not uploaded.empty:
        upload = {'fingerprint': fingerprint(uploaded),
                  'settings': {key: deepcopy(state[key]) for key in UPLOAD_KEYS if key in state}}
    return {
        'format': 'envgeo-salinity-d18o-settings', 'version': 1,
        'source': source, 'fingerprint': fingerprint(bundled), 'upload': upload,
        'app_version': app_version, 'filters': deepcopy(filters),
        'display': {key: deepcopy(state[key]) for key in names if key in state},
    }


# Validation before restoration / 復元前の検証
# Validation does not change session state or attempt to load any data.
# 検証ではセッション状態の変更やデータの読み込みを行わない。
def _number(value, low, high, *, integer=False):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and low <= value <= high
            and (not integer or type(value) is int))


def validate(snapshot):
    """Reject unsupported or incomplete settings / 未対応・不完全な設定を拒否する。"""
    def fail(message):
        raise ValueError(message)

    top = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'}
    if not isinstance(snapshot, dict) or not top <= snapshot.keys() or set(snapshot) - (top | {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}):
        fail('Settings contain missing or unsupported fields.')
    if snapshot['format'] != 'envgeo-salinity-d18o-settings' or type(snapshot['version']) is not int or snapshot['version'] != 1:
        fail('This is not a supported salinity–δ¹⁸O settings file.')
    validate_uploaded_filename(snapshot)
    app_version_status(snapshot.get('app_version'), '')
    source = snapshot['source']
    if source not in (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
        fail('Invalid data source.')
    def valid_hash(value):
        return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None
    if not valid_hash(snapshot['fingerprint']):
        fail('Invalid bundled-data fingerprint.')
    code = snapshot.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not isinstance(key, str) or not valid_hash(value) for key, value in code.items())):
        fail('Invalid code fingerprints.')
    if 'settings_prepared_at_utc' in snapshot and not isinstance(snapshot['settings_prepared_at_utc'], str):
        fail('Invalid preparation time.')

    filters = snapshot['filters']
    required_filters = {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months',
                        'year_range', 'longitude_range', 'latitude_range', 'depth_range',
                        'salinity_range', 'd18o_range', 'temperature_range'}
    if not isinstance(filters, dict) or not required_filters <= filters.keys() or set(filters) - FILTER_KEYS:
        fail('Saved filters are incomplete or unsupported.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and type(filters[key]) is not bool:
            fail(f'Invalid filter {key}.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        values = filters[key]
        if not isinstance(values, list) or any(not isinstance(v, (str, int, float)) or isinstance(v, bool) or (isinstance(v, float) and not math.isfinite(v)) for v in values):
            fail(f'Invalid filter {key}.')
    months = filters['selected_months']
    if not isinstance(months, list) or any(type(v) is not int or not 1 <= v <= 12 for v in months):
        fail('Invalid filter selected_months.')
    for key in required_filters - {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months'}:
        values = filters[key]
        if not isinstance(values, list) or len(values) != 2 or any(not _number(v, -1e9, 1e9) for v in values) or values[0] > values[1]:
            fail(f'Invalid filter {key}.')
    if 'overlap_display_mode' in filters and filters['overlap_display_mode'] not in (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG):
        fail('Invalid overlap display mode.')
    if 'area_filter_preset' in filters and filters['area_filter_preset'] not in (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS):
        fail('Invalid area selection.')

    upload = snapshot['upload']
    upload_settings = {}
    if upload is not None:
        if not isinstance(upload, dict) or set(upload) != {'fingerprint', 'settings'} or not valid_hash(upload['fingerprint']):
            fail('Invalid uploaded-data information.')
        upload_settings = upload['settings']
        if not isinstance(upload_settings, dict) or set(upload_settings) != set(UPLOAD_KEYS):
            fail('Uploaded-data settings are incomplete or unsupported.')
        mapped = [upload_settings[f'sal_d18o_uploaded_column_{x}'] for x in ('Salinity', 'd18O', 'Depth_m')]
        if any(not isinstance(x, str) or not x for x in mapped):
            fail('Invalid uploaded-data column assignments.')
        assigned = [x for x in mapped if x != envgeo_user_data.COLUMN_NOT_ASSIGNED]
        if envgeo_user_data.COLUMN_NOT_ASSIGNED in mapped[:2] or len(assigned) != len(set(assigned)):
            fail('Required uploaded-data column assignments are missing or duplicated.')
        if not isinstance(upload_settings['sal_d18o_upload_color_source'], str) or not upload_settings['sal_d18o_upload_color_source']:
            fail('Invalid uploaded color column.')
        if type(upload_settings['sal_d18o_uploaded_match_reference']) is not bool:
            fail('Invalid uploaded marker setting.')
        marker = upload_settings['sal_d18o_uploaded_marker_shape']
        if upload_settings['sal_d18o_uploaded_color_mode'] not in ('Use current colorbar when possible', 'Fixed marker color') or not isinstance(marker, str) or marker not in envgeo_user_data.MARKER_OPTIONS:
            fail('Invalid uploaded marker setting.')
        for key in ('sal_d18o_uploaded_marker_color', 'sal_d18o_uploaded_outline_color'):
            if not isinstance(upload_settings[key], str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', upload_settings[key]):
                fail(f'Invalid {key}.')
        for key, low, high, integer in (('sal_d18o_uploaded_marker_size', 10, 600, True), ('sal_d18o_uploaded_outline_width', 0, 5, False), ('sal_d18o_uploaded_marker_opacity', 0.1, 1, False)):
            if not _number(upload_settings[key], low, high, integer=integer):
                fail(f'Invalid {key}.')

    display = snapshot['display']
    axis = {field: f'sal_d18o_axis_{field}::{source}' for field in ('sal_min', 'sal_max', 'd18o_min', 'd18o_max')}
    boolean = {'sal_d18o_show_background', 'sal_d18o_show_figure_title', 'sal_d18o_show_regression', 'sal_d18o_show_regression_statistics', 'sal_d18o_include_uploaded_regression', 'sal_d18o_show_nodata_uploaded', 'sal_d18o_reverse_colormap'}
    numeric = {'sal_d18o_scatter_marker_size': (1, 600, True), 'sal_d18o_scatter_outline_width': (0, 5, False), 'sal_d18o_transparency': (0, 1, False), 'sal_d18o_fig_width_x': (4, 24, True), 'sal_d18o_fig_height_y': (4, 24, True), 'sal_d18o_tick_font_size': (6, 32, True), 'sal_d18o_label_font_size': (6, 32, True), 'sal_d18o_x_tick_count': (3, 30, True), 'sal_d18o_y_tick_count': (3, 30, True)}
    required = set(axis.values()) | set(numeric) | {'sal_d18o_color_parameter', 'sal_d18o_legend_position', 'sal_d18o_isotope_label_style', 'map_style_31_auto'} | (boolean - {'sal_d18o_show_nodata_uploaded', 'sal_d18o_reverse_colormap'})
    if not isinstance(display, dict) or not required <= display.keys():
        fail('Saved figure settings are incomplete.')
    if display['sal_d18o_show_regression'] or display['sal_d18o_show_regression_statistics']:
        regression_keys = {'sal_d18o_regression_color', 'sal_d18o_regression_line_style'}
        if display['sal_d18o_show_background']:
            regression_keys |= {'sal_d18o_reference_regression_color', 'sal_d18o_reference_regression_line_style'}
        if not regression_keys <= display.keys():
            fail('Saved regression settings are incomplete.')
    color = display['sal_d18o_color_parameter']
    color_options = ('Single color', 'Depth_m', 'Latitude_degN', 'Longitude_degE', 'Year', 'Month', 'd18O', 'dD', 'd-excess', 'Salinity', 'Temperature_degC')
    upload_color = upload_settings.get('sal_d18o_upload_color_source')
    if not isinstance(color, str) or (color not in color_options and not (upload and upload_color != envgeo_user_data.COLUMN_NOT_ASSIGNED and color == f'Uploaded: {upload_color}')):
        fail('Invalid color parameter.')
    color_field = '__sal_d18o_upload_color' if color.startswith('Uploaded: ') else color
    color_keys = {f'sal_d18o_colormap::{color}', f'sal_d18o_color_min::{color_field}', f'sal_d18o_color_max::{color_field}'}
    if set(display) - (set(DISPLAY_KEYS) | set(axis.values()) | color_keys):
        fail('Unsupported figure settings.')
    for key in boolean & display.keys():
        if type(display[key]) is not bool: fail(f'Invalid {key}.')
    for key, (low, high, integer) in numeric.items():
        if not _number(display[key], low, high, integer=integer): fail(f'Invalid {key}.')
    for field, key in axis.items():
        low, high = (0, 42) if field.startswith('sal_') else (-25, 8)
        if not _number(display[key], low, high): fail('Invalid axis range.')
    if display[axis['sal_min']] >= display[axis['sal_max']] or display[axis['d18o_min']] >= display[axis['d18o_max']]:
        fail('Invalid axis range.')
    if display['sal_d18o_legend_position'] not in ('Automatic', 'Upper right', 'Upper left', 'Lower left', 'Lower right', 'Center right', 'Center left') or display['sal_d18o_isotope_label_style'] not in envgeo_utils.ISOTOPE_LABEL_STYLES or display['map_style_31_auto'] not in envgeo_utils.MAP_MODE_OPTIONS:
        fail('Invalid figure option.')
    for key in ('sal_d18o_regression_color', 'sal_d18o_reference_regression_color'):
        if key in display and (not isinstance(display[key], str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', display[key])): fail(f'Invalid {key}.')
    for key in ('sal_d18o_regression_line_style', 'sal_d18o_reference_regression_line_style'):
        if key in display and display[key] not in ('Solid', 'Dashed', 'Dotted', 'Dash-dot'): fail(f'Invalid {key}.')
    cmap_key = f'sal_d18o_colormap::{color}'
    if color != 'Single color' and not {cmap_key, 'sal_d18o_reverse_colormap', 'sal_d18o_show_nodata_uploaded'} <= display.keys():
        fail('Saved color settings are incomplete.')
    if cmap_key in display and (color == 'Single color' or display[cmap_key] not in envgeo_utils.get_plotly_colormap_options(upload_color if color.startswith('Uploaded: ') else color)):
        fail('Invalid colormap.')
    lo, hi = f'sal_d18o_color_min::{color_field}', f'sal_d18o_color_max::{color_field}'
    if (lo in display) != (hi in display) or (lo in display and (color == 'Single color' or not _number(display[lo], -1e9, 1e9, integer=color in ('Year', 'Month')) or not _number(display[hi], -1e9, 1e9, integer=color in ('Year', 'Month')) or display[lo] >= display[hi])):
        fail('Invalid color range.')
    return snapshot


# Input compatibility / 入力データの一致確認
def check_inputs(snapshot, bundled, uploaded):
    """Return a blocking explanation, or None when inputs match.

    一致しない理由を返し、一致時はNoneを返す。設定は適用しない。
    The bundled frame must be loaded for the source recorded in the snapshot.
    同梱データには、保存されたデータソースのデータを渡す。
    """
    import pandas as pd

    validate(snapshot)
    saved_upload = snapshot['upload']
    has_upload = uploaded is not None and not uploaded.empty
    if saved_upload is None and has_upload:
        return ('These settings were saved without uploaded data. Clear shared uploaded data '
                'and select this JSON again. Settings were not applied.')
    if saved_upload is not None and not has_upload:
        return ('Load the original uploaded data and select this JSON again. '
                'Settings were not applied.')
    if saved_upload is not None:
        upload_settings = saved_upload['settings']
        keys = ('sal_d18o_uploaded_column_Salinity', 'sal_d18o_uploaded_column_d18O',
                'sal_d18o_uploaded_column_Depth_m', 'sal_d18o_upload_color_source')
        columns = [upload_settings[key] for key in keys
                   if upload_settings[key] != envgeo_user_data.COLUMN_NOT_ASSIGNED]
        missing = list(dict.fromkeys(column for column in columns if column not in uploaded.columns))
        if missing:
            return ('Required saved uploaded-data columns are missing: '
                    + ', '.join(missing) + '. Load the original data and select this JSON again. '
                    'Settings were not applied.')
        if fingerprint(uploaded) != saved_upload['fingerprint']:
            return ('Uploaded data differ from the saved data. Values, columns, or row order may '
                    'have changed. Load the original data and select this JSON again. '
                    'Settings were not applied.')
        color_column = upload_settings['sal_d18o_upload_color_source']
        if color_column != envgeo_user_data.COLUMN_NOT_ASSIGNED and not pd.to_numeric(uploaded[color_column], errors='coerce').replace([float('inf'), float('-inf')], float('nan')).notna().any():
            return ('The saved uploaded color column has no valid numeric values. '
                    'Settings were not applied.')
    if fingerprint(bundled) != snapshot['fingerprint']:
        return ('The saved bundled data differ from the current data for the saved data source. '
                'Settings were not applied.')
    if 'Dataset' not in bundled.columns:
        return 'The saved bundled data do not contain the required Dataset column. Settings were not applied.'
    datasets = bundled['Dataset'].fillna('no_name').replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'}).tolist()
    missing_datasets = [value for value in snapshot['filters']['selected_dataset']
                        if value != envgeo_utils.UPLOADED_DATA_LABEL and value not in datasets]
    if missing_datasets:
        return ('Saved datasets are unavailable in the current bundled data: '
                + ', '.join(map(str, missing_datasets)) + '. Settings were not applied.')
    return None


# Restore settings before widgets / 入力部品を作成する前に設定を復元
def code_fingerprints():
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '31_Salinity-d18O_Relationship.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def apply_pending():
    saved = st.session_state.pop('sal_d18o_pending_settings', None)
    if saved is None:
        return
    if saved['upload'] is not None:
        st.session_state.update(saved['upload']['settings'])
    display = dict(saved['display'])
    for key, value in display.items():
        if key.startswith('sal_d18o_axis_') or key in ('sal_d18o_transparency', 'sal_d18o_scatter_outline_width'):
            display[key] = float(value)
        elif key.startswith(('sal_d18o_color_min::', 'sal_d18o_color_max::')) and display['sal_d18o_color_parameter'] not in ('Year', 'Month'):
            display[key] = float(value)
    st.session_state.update(display)
    st.session_state['sal_d18o_data_source'] = saved['source']
    st.session_state['sal_d18o_restored_filters'] = saved['filters']
    st.session_state['sal_d18o_restored_source'] = saved['source']
    st.session_state.pop('sal_d18o_source_filters_reset', None)
    st.session_state['sal_d18o_restore_generation'] = st.session_state.get('sal_d18o_restore_generation', 0) + 1


def reset_filters_on_source_change(source):
    previous = st.session_state.get('sal_d18o_restored_source')
    if previous is None or previous == source:
        return
    for key in list(st.session_state):
        if key.startswith('sal_d18o_restore::'):
            st.session_state.pop(key, None)
    for key in ('sal_d18o_restored_filters', 'sal_d18o_restore_generation', 'sal_d18o_restored_source'):
        st.session_state.pop(key, None)
    st.session_state['sal_d18o_source_filters_reset'] = True


def clear_restored_settings():
    for key in ('sal_d18o_restored_filters', 'sal_d18o_applied_json', 'sal_d18o_seen_json',
                'sal_d18o_blocked_json', 'sal_d18o_restore_generation', 'sal_d18o_restored_source',
                'sal_d18o_source_filters_reset'):
        st.session_state.pop(key, None)
    st.session_state['sal_d18o_settings_upload_generation'] = st.session_state.get('sal_d18o_settings_upload_generation', 0) + 1


def render_restore(uploaded, app_version):
    """Validate and compare before scheduling one restore / 検証・照合後に一度だけ復元する。"""
    file_key = f"sal_d18o_settings_upload::{st.session_state.get('sal_d18o_settings_upload_generation', 0)}"
    with st.expander('Restore Sal–δ¹⁸O settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        uploaded_json = st.file_uploader('Saved salinity–δ¹⁸O settings', type=['json'], key=file_key)
        if uploaded_json is None:
            for key in ('sal_d18o_applied_json', 'sal_d18o_seen_json', 'sal_d18o_blocked_json'):
                st.session_state.pop(key, None)
        else:
            rejected = False
            token = None
            try:
                raw = uploaded_json.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(uploaded_json, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('sal_d18o_seen_json') != token:
                    st.session_state['sal_d18o_seen_json'] = token
                    st.session_state.pop('sal_d18o_applied_json', None)
                    st.session_state.pop('sal_d18o_blocked_json', None)
                saved = validate(json.loads(raw.decode('utf-8'), parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite values are not allowed.'))))
                version_status = app_version_status(saved.get('app_version'), app_version)
                saved_code = saved.get('code_sha256')
                current_code = code_fingerprints() if saved_code is not None else None
                if version_status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                    st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                if version_status == 'missing' or saved_code is None or current_code is None:
                    st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                bundled = envgeo_utils.load_isotope_data(saved['source'])
                reason = check_inputs(saved, bundled, uploaded)
                if reason:
                    st.warning(reason)
                    rejected = True
                elif st.session_state.get('sal_d18o_blocked_json') == token:
                    st.info('Remove the selected JSON and select it again to restore its settings.')
                elif st.session_state.get('sal_d18o_applied_json') != token:
                    st.session_state['sal_d18o_applied_json'] = token
                    st.session_state['sal_d18o_pending_settings'] = saved
                    st.rerun()
                elif not st.session_state.get('sal_d18o_source_filters_reset'):
                    st.success('The saved input data match. Settings were applied once; current filters and figure settings are not compared.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
                st.error(f'Cannot read settings: {exc}')
                rejected = True
            if rejected:
                if token is not None:
                    st.session_state['sal_d18o_blocked_json'] = token
                if st.session_state.get('sal_d18o_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Previously restored filters may remain; review the current filters and figure settings. If the upload was removed or changed, its column assignments and color settings may have reset. Reload the original data and select the JSON again to restore them.')
        if st.session_state.get('sal_d18o_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='sal_d18o_clear_settings', on_click=clear_restored_settings)
    if st.session_state.get('sal_d18o_source_filters_reset'):
        st.info('The data source changed, so restored filters were cleared. Remove the selected JSON, then select it again to restore its saved settings.')
