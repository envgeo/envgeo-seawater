"""Save and restore T–S diagram settings.

同梱・アップロードデータを使うT–S図の設定を保存・復元する。
"""
import hashlib
import json
import math
import re
from pathlib import Path

import streamlit as st
import pandas as pd
import envgeo_utils
import envgeo_user_data
from envgeo_settings_compat import app_version_status, validate_uploaded_filename

# =============================================================================
# Supported settings and validation bounds / 対応する設定と検証範囲
# =============================================================================
COLOR_OPTIONS = ('Single color', 'Depth_m', 'Latitude_degN', 'Longitude_degE', 'Year', 'Month', 'd18O', 'dD', 'd-excess')
BOOL_KEYS = ('ts_show_background', 'ts_show_figure_title', 'ts_show_legend', 'ts_reverse_colormap', 'ts_diagram_show_nodata_uploaded')
UPLOAD_KEYS = ('ts_uploaded_match_reference', 'ts_uploaded_color_mode', 'ts_uploaded_marker_color',
               'ts_uploaded_marker_shape', 'ts_uploaded_marker_size', 'ts_uploaded_outline_width',
               'ts_uploaded_marker_opacity', 'ts_uploaded_outline_color', 'ts_upload_color_source',
               'ts_uploaded_column_Temperature_degC', 'ts_uploaded_column_Salinity')
NUMERIC_KEYS = {
    'ts_diagram_contour_interval': (0, 2), 'ts_scatter_marker_size': (1, 600),
    'ts_scatter_outline_width': (0, 5), 'ts_transparency': (0, 1),
    'ts_diagram_fig_width_x': (4, 24), 'ts_diagram_fig_height_y': (4, 24),
    'ts_diagram_tick_font_size': (6, 32), 'ts_diagram_label_font_size': (6, 32),
    'ts_diagram_x_tick_count': (3, 30), 'ts_diagram_y_tick_count': (3, 30),
}
INT_KEYS = {'ts_scatter_marker_size', 'ts_diagram_fig_width_x', 'ts_diagram_fig_height_y', 'ts_diagram_tick_font_size', 'ts_diagram_label_font_size', 'ts_diagram_x_tick_count', 'ts_diagram_y_tick_count'}

# Unknown settings can affect the reproduced figure or selected data.
# 未知の設定は再現する図や抽出データに影響する可能性がある。
UNSUPPORTED_SETTINGS_MESSAGE = (
    'This settings file contains fields not supported by this app version. '
    'Settings were not applied. It may have been saved by a newer version; '
    'open it in the original or a compatible newer version.'
)
TOP_LEVEL_KEYS = {'format', 'version', 'source', 'fingerprint', 'upload', 'app_version',
                  'code_sha256', 'filters', 'display', 'settings_prepared_at_utc', 'uploaded_filename'}
FILTER_KEYS = {'show', 'apply_reference_filters', 'uploaded_dataset_mode',
               'include_uploaded_dataset', 'apply_upload_geography', 'selected_dataset',
               'selected_references', 'overlap_display_mode', 'area_filter_preset',
               'selected_cruise', 'selected_months', 'year_range', 'longitude_range',
               'latitude_range', 'depth_range', 'salinity_range', 'd18o_range',
               'temperature_range', 'missing_value_policy', 'missing_value_fields'}

# =============================================================================
# Widget state compatibility / 入力部品の状態と互換性
# =============================================================================
def widget_default(key, value):
    # A remounted browser widget needs its current value sent again. Otherwise
    # the frontend can display its implicit default and submit that on rerun.
    # 再表示された部品が暗黙の初期値を送らないよう、現在値を再送する。
    st.session_state[key] = st.session_state.get(key, value)
    return {}

def select_default(key, index, options):
    """Retain a selected option across remounts / 再表示時も選択肢を保持する。"""
    current = st.session_state.get(key, options[index])
    st.session_state[key] = current if current in options else options[index]
    return {}

# =============================================================================
# Input and code fingerprints / 入力データとコードの照合
# =============================================================================
def fingerprint(frame):
    """Identify prepared data in row order / 整形後のデータを行順を含めて照合する。"""
    return hashlib.sha256(frame.to_csv(index=False, lineterminator='\n').encode('utf-8')).hexdigest()

def code_fingerprints():
    """Identify relevant files on disk; loaded modules may require a restart.

    ディスク上の関連コードを照合する。読込済みモジュールの更新には再起動が必要。
    """
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '34_T-S_diagram.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None

# =============================================================================
# Settings snapshot and validation / 設定の記録と検証
# =============================================================================
def make_settings(source, frame, filters, state, app_version, uploaded=None):
    """Build a settings snapshot / 設定を記録する。"""
    color = state.get('ts_color_parameter', 'Single color')
    names = [*BOOL_KEYS, *NUMERIC_KEYS, 'ts_color_parameter', 'ts_isotope_label_style', 'map_style_34_auto']
    names += [f'ts_axis::{source}::{field}' for field in ('sal_min', 'sal_max', 'temp_min', 'temp_max')]
    names += [key for key in state if key == f'ts_colormap::{color}' or key.startswith((f'ts_color_min::{color}::', f'ts_color_max::{color}::'))]
    upload = None
    if uploaded is not None and not uploaded.empty:
        upload = {'fingerprint': fingerprint(uploaded), 'settings': {key: state[key] for key in UPLOAD_KEYS if key in state}}
    return {'format': 'envgeo-ts-settings', 'version': 2 if upload else 1, 'source': source, 'fingerprint': fingerprint(frame), 'upload': upload,
            'app_version': app_version, 'code_sha256': code_fingerprints(),
            'filters': filters, 'display': {key: state[key] for key in names if key in state}}

def validate(settings):
    """Validate saved settings before applying them / 設定の適用前に内容を検証する。"""
    if not isinstance(settings, dict) or settings.get('format') != 'envgeo-ts-settings' or type(settings.get('version')) is not int or settings['version'] not in (1, 2):
        raise ValueError('This is not a supported T–S settings file.')
    if set(settings) - TOP_LEVEL_KEYS:
        raise ValueError(UNSUPPORTED_SETTINGS_MESSAGE)
    validate_uploaded_filename(settings)
    app_version_status(settings.get('app_version'), '')
    code = settings.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for k, v in code.items())):
        raise ValueError('Invalid code fingerprints.')
    source = settings.get('source')
    if source not in (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
        raise ValueError('Invalid saved data source.')
    if not isinstance(settings.get('fingerprint'), str) or not re.fullmatch(r'[0-9a-f]{64}', settings['fingerprint']):
        raise ValueError('Invalid bundled-data fingerprint.')
    filters = settings.get('filters')
    if not isinstance(filters, dict):
        raise ValueError('Invalid filters.')
    if set(filters) - FILTER_KEYS:
        raise ValueError(UNSUPPORTED_SETTINGS_MESSAGE)
    required_filters = ('selected_dataset', 'selected_references', 'selected_cruise', 'selected_months', 'year_range', 'longitude_range', 'latitude_range', 'depth_range', 'salinity_range', 'd18o_range', 'temperature_range')
    if any(key not in filters for key in required_filters):
        raise ValueError('The saved filters are incomplete.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and not isinstance(filters[key], bool):
            raise ValueError(f'Invalid filter {key}.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        if key in filters and (not isinstance(filters[key], list) or any(not isinstance(v, (str, int, float)) or isinstance(v, bool) for v in filters[key])):
            raise ValueError(f'Invalid filter {key}.')
    if 'selected_months' in filters and (not isinstance(filters['selected_months'], list) or any(type(v) is not int or v < 1 or v > 12 for v in filters['selected_months'])):
        raise ValueError('Invalid filter selected_months.')
    for key in ('year_range', 'longitude_range', 'latitude_range', 'depth_range', 'salinity_range', 'd18o_range', 'temperature_range'):
        if key in filters:
            values = filters[key]
            if not isinstance(values, list) or len(values) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values) or values[0] > values[1]:
                raise ValueError(f'Invalid filter {key}.')
    if filters.get('overlap_display_mode', envgeo_utils.OVERLAP_DISPLAY_ALL) not in (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG):
        raise ValueError('Invalid overlap display mode.')
    if filters.get('area_filter_preset', envgeo_utils.AREA_FILTER_MANUAL) not in (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS):
        raise ValueError('Invalid area selection.')
    display = settings.get('display')
    if not isinstance(display, dict):
        raise ValueError('Invalid display settings.')
    required = ('ts_color_parameter', 'ts_diagram_contour_interval', 'ts_transparency')
    required += tuple(f'ts_axis::{source}::{field}' for field in ('sal_min', 'sal_max', 'temp_min', 'temp_max'))
    if any(key not in display for key in required):
        raise ValueError('The saved figure settings are incomplete.')
    upload = settings.get('upload')
    if (settings['version'] == 2) != (upload is not None):
        raise ValueError('The saved uploaded-data information is incomplete or incompatible.')
    if upload is not None:
        if isinstance(upload, dict) and set(upload) - {'fingerprint', 'settings'}:
            raise ValueError(UNSUPPORTED_SETTINGS_MESSAGE)
        if not isinstance(upload, dict) or not isinstance(upload.get('fingerprint'), str) or not re.fullmatch(r'[0-9a-f]{64}', upload['fingerprint']):
            raise ValueError('Invalid uploaded-data fingerprint.')
        upload_settings = upload.get('settings')
        if not isinstance(upload_settings, dict):
            raise ValueError('The saved uploaded-data settings are incomplete.')
        if set(upload_settings) - set(UPLOAD_KEYS):
            raise ValueError(UNSUPPORTED_SETTINGS_MESSAGE)
        if set(UPLOAD_KEYS) - set(upload_settings):
            raise ValueError('The saved uploaded-data settings are incomplete.')
        for key, value in upload_settings.items():
            if key == 'ts_uploaded_match_reference':
                valid = type(value) is bool
            elif key == 'ts_uploaded_color_mode':
                valid = value in ('Use current colorbar when possible', 'Fixed marker color')
            elif key in ('ts_uploaded_marker_color', 'ts_uploaded_outline_color'):
                valid = isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None
            elif key == 'ts_uploaded_marker_shape':
                valid = value in envgeo_user_data.MARKER_OPTIONS
            elif key in ('ts_uploaded_marker_size', 'ts_uploaded_outline_width', 'ts_uploaded_marker_opacity'):
                bounds = {'ts_uploaded_marker_size': (10, 600), 'ts_uploaded_outline_width': (0, 5), 'ts_uploaded_marker_opacity': (0.1, 1)}
                lo, hi = bounds[key]
                valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and lo <= value <= hi and (key != 'ts_uploaded_marker_size' or type(value) is int)
            else:
                valid = isinstance(value, str) and bool(value)
            if not valid: raise ValueError(f'Invalid {key}.')
        mappings = [upload_settings['ts_uploaded_column_Temperature_degC'], upload_settings['ts_uploaded_column_Salinity']]
        if envgeo_user_data.COLUMN_NOT_ASSIGNED in mappings or len(set(mappings)) != 2:
            raise ValueError('The saved uploaded-data column assignments are incomplete or duplicated.')
    color = display.get('ts_color_parameter', 'Single color')
    upload_color = upload['settings']['ts_upload_color_source'] if upload else None
    if color not in COLOR_OPTIONS and color != f'Uploaded: {upload_color}':
        raise ValueError('Invalid color parameter.')
    if color.startswith('Uploaded: ') and (upload is None or upload_color == envgeo_user_data.COLUMN_NOT_ASSIGNED):
        raise ValueError('Invalid uploaded color parameter.')
    axes = {}
    for key, value in display.items():
        if key in BOOL_KEYS:
            if type(value) is not bool: raise ValueError(f'Invalid {key}.')
        elif key in NUMERIC_KEYS:
            lo, hi = NUMERIC_KEYS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi or (key in INT_KEYS and type(value) is not int): raise ValueError(f'Invalid {key}.')
            if key == 'ts_diagram_contour_interval' and value not in (0, 0.2, 0.5, 1, 2): raise ValueError('Invalid contour interval.')
        elif key == 'ts_color_parameter': pass
        elif key == 'ts_isotope_label_style':
            if value not in envgeo_utils.ISOTOPE_LABEL_STYLES: raise ValueError('Invalid isotope label.')
        elif key == 'map_style_34_auto':
            if value not in envgeo_utils.MAP_MODE_OPTIONS: raise ValueError('Invalid map style.')
        elif key == f'ts_colormap::{color}':
            color_field = upload_color if color.startswith('Uploaded: ') else color
            if color == 'Single color' or value not in envgeo_utils.get_plotly_colormap_options(color_field): raise ValueError('Invalid colormap.')
        elif key.startswith(f'ts_axis::{source}::'):
            field = key.split('::')[-1]
            if field not in ('sal_min', 'sal_max', 'temp_min', 'temp_max') or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e6: raise ValueError('Invalid axis range.')
            axes[field] = value
        elif key.startswith((f'ts_color_min::{color}::', f'ts_color_max::{color}::')):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e9: raise ValueError('Invalid color range.')
            if color in ('Year', 'Month') and type(value) is not int: raise ValueError('Invalid color range.')
        else:
            raise ValueError(UNSUPPORTED_SETTINGS_MESSAGE)
    if any(axes.get(a, 0) >= axes.get(b, 1) for a, b in (('sal_min', 'sal_max'), ('temp_min', 'temp_max'))):
        raise ValueError('Invalid axis range.')
    for key, value in display.items():
        if key.startswith('ts_color_min::'):
            maximum = display.get(key.replace('ts_color_min::', 'ts_color_max::', 1))
            if maximum is None or value >= maximum:
                raise ValueError('Invalid color range.')
    return settings

# =============================================================================
# Apply and restore settings / 設定の適用と復元
# =============================================================================
def apply_pending():
    """Apply validated settings before widgets render / 部品の表示前に検証済み設定を適用する。"""
    saved = st.session_state.pop('ts_pending_settings', None)
    if saved is not None:
        if saved.get('upload') is not None:
            st.session_state.update(saved['upload']['settings'])
        display = dict(saved['display'])
        for key, value in display.items():
            if key.startswith('ts_axis::') or key in ('ts_scatter_outline_width', 'ts_transparency', 'ts_diagram_contour_interval'):
                display[key] = float(value)
            elif key.startswith(('ts_color_min::', 'ts_color_max::')) and display.get('ts_color_parameter') not in ('Year', 'Month'):
                display[key] = float(value)
        st.session_state.update(display)
        st.session_state['ts_data_source'] = saved['source']
        st.session_state['ts_restored_filters'] = saved['filters']
        st.session_state['ts_restored_source'] = saved['source']
        st.session_state.pop('ts_source_filters_reset', None)
        st.session_state['ts_restore_generation'] = st.session_state.get('ts_restore_generation', 0) + 1

def reset_filters_on_source_change(source):
    """Clear restored filters after a source change / データ変更時に復元フィルターを解除する。"""
    saved_source = st.session_state.get('ts_restored_source')
    if saved_source is None or source == saved_source:
        return
    for key in list(st.session_state):
        if key.startswith('ts_restore::'):
            st.session_state.pop(key, None)
    for key in ('ts_restored_filters', 'ts_restore_generation', 'ts_restored_source'):
        st.session_state.pop(key, None)
    st.session_state['ts_source_filters_reset'] = True

def clear_restored_settings():
    """Clear before widgets render / 部品を表示する前に復元設定を解除する。"""
    for key in ('ts_restored_filters', 'ts_applied_json', 'ts_seen_json',
                'ts_blocked_json', 'ts_restore_generation', 'ts_restored_source',
                'ts_source_filters_reset'):
        st.session_state.pop(key, None)
    st.session_state['ts_settings_upload_generation'] = st.session_state.get('ts_settings_upload_generation', 0) + 1

def render_restore(uploaded, app_version):
    """Check inputs and restore once per selection / 入力を照合し、選択ごとに一度復元する。"""
    file_key = f"ts_settings_upload::{st.session_state.get('ts_settings_upload_generation', 0)}"
    with st.expander('Restore T–S settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        f = st.file_uploader('Saved T–S settings', type=['json'], key=file_key)
        if f is None:
            st.session_state.pop('ts_applied_json', None)
            st.session_state.pop('ts_seen_json', None)
            st.session_state.pop('ts_blocked_json', None)
        if f is not None:
            was_rejected = False
            token = None
            try:
                raw = f.getvalue()
                if len(raw) > 1_000_000: raise ValueError('The settings file is too large.')
                token = (str(getattr(f, 'file_id', '')), hashlib.sha256(raw).hexdigest())
                if st.session_state.get('ts_seen_json') != token:
                    st.session_state['ts_seen_json'] = token
                    st.session_state.pop('ts_applied_json', None)
                    st.session_state.pop('ts_blocked_json', None)
                saved = validate(json.loads(raw.decode('utf-8'), parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite values are not allowed.'))))
                saved_version = saved.get('app_version')
                saved_code = saved.get('code_sha256')
                current_code = code_fingerprints() if saved_code is not None else None
                version_status = app_version_status(saved_version, app_version)
                if version_status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                    st.warning('The app version or code differs from the saved settings, for example because they were saved in another version or environment. The resulting figure may differ. If you updated the code in this environment, restart the app.')
                if version_status == 'missing' or saved_code is None or current_code is None:
                    st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                frame = envgeo_utils.load_isotope_data(saved['source'])
                saved_upload = saved.get('upload')
                if saved_upload is None and not uploaded.empty:
                    st.warning('These settings were saved without uploaded data. Clear shared uploaded data and select this JSON again.')
                    was_rejected = True
                elif saved_upload is not None and uploaded.empty:
                    st.warning('Load the original uploaded data and select this JSON again to restore the settings.')
                    was_rejected = True
                elif saved_upload is not None and fingerprint(uploaded) != saved_upload['fingerprint']:
                    st.warning('Uploaded data differ from the saved data. Values, columns, or row order may have changed. Load the original data and select this JSON again.')
                    was_rejected = True
                elif saved_upload is not None and any(saved_upload['settings'][key] not in uploaded.columns for key in ('ts_uploaded_column_Temperature_degC', 'ts_uploaded_column_Salinity')):
                    st.warning('A saved uploaded-data column is unavailable. Settings were not applied.')
                    was_rejected = True
                elif saved_upload is not None and (saved_upload['settings']['ts_upload_color_source'] != envgeo_user_data.COLUMN_NOT_ASSIGNED and (saved_upload['settings']['ts_upload_color_source'] not in uploaded.columns or not pd.to_numeric(uploaded[saved_upload['settings']['ts_upload_color_source']], errors='coerce').notna().any())):
                    st.warning('The saved uploaded color column is unavailable. Settings were not applied.')
                    was_rejected = True
                elif fingerprint(frame) != saved['fingerprint']:
                    st.warning('The saved bundled data differ from the current data. Settings were not applied.')
                    was_rejected = True
                elif any(item not in frame['Dataset'].fillna('no_name').replace({'nan':'no_name', 'None':'no_name', '':'no_name'}).unique().tolist() and item != envgeo_utils.UPLOADED_DATA_LABEL for item in saved['filters'].get('selected_dataset', [])):
                    st.warning('A saved dataset is unavailable. Settings were not applied.')
                    was_rejected = True
                elif st.session_state.get('ts_blocked_json') == token:
                    # A blocked selection needs a fresh user selection, not an automatic retry.
                    # 適用を保留したJSONは自動再試行せず、利用者の再選択を待つ。
                    st.info('The selected JSON will not be applied automatically. Remove it and select it again to restore its settings.')
                else:
                    if st.session_state.get('ts_applied_json') != token:
                        st.session_state['ts_applied_json'] = token
                        st.session_state['ts_pending_settings'] = saved
                        st.rerun()
                    if not st.session_state.get('ts_source_filters_reset'):
                        st.success('The saved input data match. Settings were applied once; current filters and figure settings are not compared.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
                st.error(f'Cannot read settings: {exc}')
                was_rejected = True
            if was_rejected:
                if token is not None:
                    st.session_state['ts_blocked_json'] = token
                if st.session_state.get('ts_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Filters from a previous restoration remain in effect and may have since been changed. Current figure and uploaded-point settings also remain.')
        if st.session_state.get('ts_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='ts_clear_settings',
                      on_click=clear_restored_settings)
    if st.session_state.get('ts_source_filters_reset'):
        st.info('The data source changed, so restored filters were cleared. Remove the selected JSON if present, then select it again to restore its saved settings.')
