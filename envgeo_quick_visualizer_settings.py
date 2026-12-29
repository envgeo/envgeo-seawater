"""Validate Quick Visualizer settings without applying them.

Quick Visualizerの設定を画面に適用せず検証する。
"""
import math
import re
from copy import deepcopy

import envgeo_user_data
import envgeo_utils
from envgeo_settings_compat import app_version_status, validate_uploaded_filename
from envgeo_ts_settings import FILTER_KEYS

FORMAT = 'envgeo-quick-visualizer-settings'
VERSION = 2
ROLES = {'Longitude_degE', 'Latitude_degN', 'Depth_m'}
FILTER_REQUIRED = {'selected_dataset', 'selected_references', 'selected_cruise',
                   'selected_months', 'year_range', 'longitude_range', 'latitude_range',
                   'depth_range', 'salinity_range', 'd18o_range', 'temperature_range'}
RANGES = {'year_range', 'longitude_range', 'latitude_range', 'depth_range',
          'salinity_range', 'd18o_range', 'temperature_range'}
MARKER_KEYS = {'color_mode', 'color', 'shape', 'size', 'outline_width', 'opacity', 'outline_color'}
DISPLAY_KEYS = {'x_column', 'y_column', 'z_column', 'color_column', 'colormap',
                'reverse_colormap', 'show_uploaded_missing_color', 'isotope_style',
                'maximum_rows', 'geographic_region', 'plot_mode', 'regression',
                'reverse_z', 'map_style', 'show_coastline', 'longitude_center'}


def _name(value):
    return isinstance(value, str) and 0 < len(value) <= 1000


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and low <= value <= high
    except OverflowError:
        return False


def _choice(value, options):
    return isinstance(value, str) and value in options


def validate(settings):
    """Reject unsupported, incomplete or invalid settings without mutation.

    未対応・不足・不正な設定を、入力を変更せず拒否する。
    Data fingerprints and column availability are checked separately later.
    データの照合値と列の存在確認は後続の処理で行う。
    """
    required = {'format', 'version', 'upload', 'filters', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(settings, dict) or not required <= settings.keys() or set(settings) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if settings['format'] != FORMAT or type(settings['version']) is not int or settings['version'] not in (1, VERSION):
        raise ValueError('This is not a supported Quick Visualizer settings file.')
    validate_uploaded_filename(settings)
    app_version_status(settings.get('app_version'), '')
    code = settings.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not _name(k) or not _hash(v) for k, v in code.items())):
        raise ValueError('Invalid code fingerprints.')
    if 'settings_prepared_at_utc' in settings and not _name(settings['settings_prepared_at_utc']):
        raise ValueError('Invalid preparation time.')

    upload = settings['upload']
    if not isinstance(upload, dict) or set(upload) != {'fingerprint', 'mapping', 'marker'} or not _hash(upload['fingerprint']):
        raise ValueError('Invalid uploaded-data information.')
    mapping = upload['mapping']
    if not isinstance(mapping, dict) or set(mapping) != ROLES or any(not _name(v) for v in mapping.values()):
        raise ValueError('Invalid uploaded-data column assignments.')
    assigned = [v for v in mapping.values() if v != envgeo_user_data.COLUMN_NOT_ASSIGNED]
    if len(assigned) != len(set(assigned)):
        raise ValueError('Duplicate uploaded-data column assignments.')
    marker = upload['marker']
    if not isinstance(marker, dict) or set(marker) != MARKER_KEYS:
        raise ValueError('Uploaded marker settings are incomplete or unsupported.')
    if (not _choice(marker['color_mode'], ('Use current colorbar when possible', 'Fixed marker color'))
            or not _choice(marker['shape'], envgeo_user_data.MARKER_OPTIONS)
            or any(not isinstance(marker[k], str) or re.fullmatch(r'#[0-9a-fA-F]{6}', marker[k]) is None for k in ('color', 'outline_color'))
            or type(marker['size']) is not int or not 4 <= marker['size'] <= 600
            or not _number(marker['outline_width'], 0, 5) or not _number(marker['opacity'], 0.1, 1)):
        raise ValueError('Invalid uploaded marker setting.')

    filters = settings['filters']
    if not isinstance(filters, dict) or not FILTER_REQUIRED <= filters.keys() or set(filters) - FILTER_KEYS:
        raise ValueError('Saved filters are incomplete or unsupported.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and type(filters[key]) is not bool:
            raise ValueError(f'Invalid filter {key}.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        if not isinstance(filters[key], list) or any(isinstance(v, bool) or not isinstance(v, (str, int, float)) or (isinstance(v, float) and not math.isfinite(v)) for v in filters[key]):
            raise ValueError(f'Invalid filter {key}.')
    months = filters['selected_months']
    if not isinstance(months, list) or any(type(v) is not int or not 1 <= v <= 12 for v in months):
        raise ValueError('Invalid filter selected_months.')
    for key in RANGES:
        pair = filters[key]
        if not isinstance(pair, list) or len(pair) != 2 or any(not _number(v, -1e9, 1e9) for v in pair) or pair[0] > pair[1]:
            raise ValueError(f'Invalid filter {key}.')
    if 'area_filter_preset' in filters and not _choice(filters['area_filter_preset'], (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS)):
        raise ValueError('Invalid filter area preset.')
    if 'overlap_display_mode' in filters and not _choice(filters['overlap_display_mode'], (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG)):
        raise ValueError('Invalid overlap display mode.')

    display = settings['display']
    expected_display = DISPLAY_KEYS | ({'color_range'} if settings['version'] == 2 else set())
    if not isinstance(display, dict) or set(display) != expected_display:
        raise ValueError('Saved figure settings are incomplete or unsupported.')
    color_range = display.get('color_range')
    if color_range is not None and (not isinstance(color_range, list) or len(color_range) != 2
            or any(not _number(value, -1e100, 1e100) for value in color_range)
            or color_range[0] >= color_range[1]):
        raise ValueError('Invalid color range: the minimum must be less than the maximum.')
    if any(not _name(display[k]) for k in ('x_column', 'y_column', 'z_column', 'color_column')):
        raise ValueError('Invalid axis or color column.')
    color = display['color_column']
    if not _choice(display['colormap'], envgeo_utils.get_plotly_colormap_options(None if color == 'No color' else color)):
        raise ValueError('Invalid colormap.')
    for key in ('reverse_colormap', 'show_uploaded_missing_color', 'regression', 'reverse_z', 'show_coastline'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    if type(display['maximum_rows']) is not int or not 100 <= display['maximum_rows'] <= 50000:
        raise ValueError('Invalid maximum plotted rows.')
    if (not _choice(display['isotope_style'], envgeo_utils.ISOTOPE_LABEL_STYLES)
            or not _choice(display['geographic_region'], ('Auto from uploaded data', *envgeo_utils.MAP_REGION_PRESETS))
            or not _choice(display['plot_mode'], ('Custom 2D', 'Salinity-d18O', 'Temperature-Salinity'))
            or not _choice(display['map_style'], envgeo_utils.MAP_MODE_OPTIONS)
            or not _choice(display['longitude_center'], ('Atlantic (0°)', 'Pacific (180°)'))):
        raise ValueError('Invalid figure or map setting.')
    return settings


def make_snapshot(upload, filters, display, app_version=None):
    """Create a validated independent snapshot / 独立した検証済み設定を作る。"""
    display = deepcopy(display)
    display.setdefault('color_range', None)
    result = {'format': FORMAT, 'version': VERSION, 'upload': deepcopy(upload),
              'filters': {k: list(v) if isinstance(v, tuple) else deepcopy(v)
                          for k, v in filters.items()}, 'display': deepcopy(display)}
    if app_version is not None:
        result['app_version'] = app_version
    return validate(result)


# Input matching is read-only; filter preview is implemented separately.
# 入力照合は読み取り専用とし、フィルター試算は別途実装する。
def check_inputs(settings, uploaded):
    """Check the original prepared upload before applying saved column assignments.

    保存した列対応の適用前に、元の整形済みアップロードデータを照合する。
    Return a user-facing reason or None; neither argument is modified.
    案内文またはNoneを返し、引数は変更しない。
    """
    from envgeo_ts_settings import fingerprint

    validate(settings)
    if uploaded is None or uploaded.empty:
        return ('Load the original uploaded data and select this JSON again. '
                'Settings were not applied.')
    mapping = settings['upload']['mapping']
    missing = list(dict.fromkeys(value for value in mapping.values()
                   if value != envgeo_user_data.COLUMN_NOT_ASSIGNED and value not in uploaded.columns))
    if missing:
        return ('Saved uploaded-data columns are missing: ' + ', '.join(missing)
                + '. Load the original data and select this JSON again. Settings were not applied.')
    if fingerprint(uploaded) != settings['upload']['fingerprint']:
        return ('Uploaded data differ from the saved data. Values, columns, column order, '
                'or row order may have changed. Load the original data and select this JSON '
                'again. Settings were not applied.')
    return None


def check_selected_columns(settings, filtered):
    """Check choices on data with saved mapping and filters already applied.

    保存した列対応とフィルターを適用したデータで選択列を確認する。
    The caller must first check the original input and preview those filters.
    呼び出し側は先に元データを照合し、フィルターを試算する。
    """
    import pandas as pd

    validate(settings)
    if filtered is None or filtered.empty:
        return 'The saved filters leave no data available. Settings were not applied.'
    excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
                '_EnvGeoDataOrigin', envgeo_utils.OVERLAP_SOURCE_COLUMN,
                envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN}
    numeric = {column for column in filtered.columns if column not in excluded
               and pd.to_numeric(filtered[column], errors='coerce').notna().any()}
    if len(numeric) < 2:
        return 'The saved filters leave fewer than two numeric columns available. Settings were not applied.'
    display = settings['display']
    for label, key in (('X axis', 'x_column'), ('Y axis', 'y_column'), ('Z axis', 'z_column')):
        if display[key] not in numeric:
            return f"Saved {label} column {display[key]} is unavailable after filtering. Settings were not applied."
    if display['color_column'] != 'No color' and display['color_column'] not in numeric:
        return f"Saved color column {display['color_column']} is unavailable after filtering. Settings were not applied."
    return None


def preview_saved_filter_rows(settings, uploaded):
    """Preview saved upload mappings and filters without changing session state.

    保存した列対応とフィルターを試算し、セッション状態を変更しない。
    """
    import pandas as pd
    from envgeo_custom_plot_settings import preview_filter_rows

    reason = check_inputs(settings, uploaded)
    if reason:
        return reason, None
    assignments = {role: settings['upload']['mapping'][role]
                   for role in ('Longitude_degE', 'Latitude_degN', 'Depth_m')
                   if settings['upload']['mapping'][role] != envgeo_user_data.COLUMN_NOT_ASSIGNED}
    mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
    mapped['_EnvGeoDataOrigin'] = 'User-uploaded data'
    # Match page 05's optional common-filter columns before the shared preview.
    # 05ページと同じ任意フィルター列を補ってから共通の試算を行う。
    for column in ('Dataset', 'Transect', 'Year', 'Month', 'Longitude_degE', 'Latitude_degN',
                   'Depth_m', 'Salinity', 'd18O', 'Temperature_degC'):
        if column not in mapped.columns:
            mapped[column] = float('nan')
    mapped['Dataset'] = mapped['Dataset'].fillna(envgeo_utils.UPLOADED_DATA_LABEL)
    mapped['Transect'] = mapped['Transect'].fillna('no_name')
    reason, _, filtered = preview_filter_rows(settings['filters'], pd.DataFrame(), mapped)
    if reason:
        return reason, filtered
    return check_selected_columns(settings, filtered), filtered


def code_fingerprints():
    """Identify relevant source files / 関連コードの照合値を取得する。"""
    from hashlib import sha256
    from pathlib import Path
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '05_[Utils]_User_Data_Check_Quick_Visualizer.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


# Apply only after input and filter checks / 照合成功後だけ設定を適用する。
def apply_pending():
    """Apply one verified snapshot before widgets / 検証済み設定を部品作成前に反映。"""
    import streamlit as st
    saved = st.session_state.pop('quick_visualizer_pending_settings', None)
    if saved is None:
        return
    display = saved['display']
    st.session_state['quick_visualizer_restored_filters'] = deepcopy(saved['filters'])
    st.session_state['quick_visualizer_restore_generation'] = st.session_state.get('quick_visualizer_restore_generation', 0) + 1
    fields = {'x_column': 'quick_visualizer_x_axis', 'y_column': 'quick_visualizer_y_axis',
              'z_column': 'quick_visualizer_z_axis', 'color_column': 'quick_visualizer_color_column',
              'colormap': 'quick_visualizer_palette', 'reverse_colormap': 'quick_visualizer_reverse_colormap',
              'show_uploaded_missing_color': 'quick_upload_missing_color', 'isotope_style': 'quick_visualizer_isotope_label_style',
              'maximum_rows': 'quick_visualizer_maximum_rows', 'geographic_region': 'quick_visualizer_geographic_region',
              'plot_mode': 'quick_visualizer_2d_mode', 'regression': 'quick_visualizer_regression',
              'reverse_z': 'quick_visualizer_reverse_z', 'map_style': 'quick_visualizer_map_style',
              'show_coastline': 'quick_visualizer_show_coastline', 'longitude_center': 'quick_visualizer_longitude_center'}
    for field, key in fields.items():
        st.session_state[key] = display[field]
    color_range = display.get('color_range')
    for index, suffix in enumerate(('min', 'max')):
        key = f'quick_visualizer_color_{suffix}::{display["color_column"]}'
        if color_range is None:
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = float(color_range[index])
    # Restored choices are explicit and must not be overwritten by automatic defaults.
    # 復元値は明示的な選択として扱い、自動初期値で上書きしない。
    st.session_state['quick_visualizer_z_explicit'] = True
    st.session_state['quick_visualizer_reverse_z_explicit'] = True
    for role, source in saved['upload']['mapping'].items():
        st.session_state[f'quick_visualizer_uploaded_column_{role}'] = source
    marker_keys = {'color_mode': 'color_mode', 'color': 'marker_color', 'shape': 'marker_shape',
                   'size': 'marker_size', 'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                   'outline_color': 'outline_color'}
    for field, suffix in marker_keys.items():
        st.session_state[f'quick_visualizer_uploaded_{suffix}'] = saved['upload']['marker'][field]


def clear_restored_settings():
    """Clear restored filters and selected JSON / 復元フィルターとJSONの選択を解除。"""
    import streamlit as st
    for key in list(st.session_state):
        if key.startswith('quick_visualizer_restore::'):
            st.session_state.pop(key, None)
    for key in ('quick_visualizer_restored_filters', 'quick_visualizer_seen_json',
                'quick_visualizer_blocked_json', 'quick_visualizer_applied_json',
                'quick_visualizer_pending_settings'):
        st.session_state.pop(key, None)
    st.session_state['quick_visualizer_settings_upload_generation'] = st.session_state.get('quick_visualizer_settings_upload_generation', 0) + 1


def render_settings_inspection(uploaded, app_version):
    """Validate data and preview before scheduling restore / データと試算を確認して復元を予約。"""
    import json
    from hashlib import sha256
    import streamlit as st

    file_key = f"quick_visualizer_settings_inspection::{st.session_state.get('quick_visualizer_settings_upload_generation', 0)}"
    with st.expander('Restore Quick Vis. settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first. Compatible settings are applied automatically once.')
        selected = st.file_uploader('Saved Quick Visualizer settings', type=['json'], key=file_key)
        if selected is None:
            for key in ('quick_visualizer_seen_json', 'quick_visualizer_blocked_json', 'quick_visualizer_applied_json'):
                st.session_state.pop(key, None)
        else:
            token = None
            try:
                raw = selected.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('quick_visualizer_seen_json') != token:
                    st.session_state['quick_visualizer_seen_json'] = token
                    st.session_state.pop('quick_visualizer_blocked_json', None)
                def reject_constant(value):
                    raise ValueError('Non-finite values are not allowed.')
                saved = validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
                reason, _ = preview_saved_filter_rows(saved, uploaded)
                if reason:
                    st.session_state['quick_visualizer_blocked_json'] = token
                    st.warning(reason)
                    if st.session_state.get('quick_visualizer_restored_filters') is not None:
                        if uploaded is None or uploaded.empty:
                            st.info('Column assignments and some figure settings may reset when uploaded data are cleared. Filter ranges may also change. To restore the saved settings, load the original data, then remove and select the JSON again.')
                        else:
                            st.info('The selected JSON was not applied. Previous filters and figure settings remain; they may have been changed since restoration.')
                elif st.session_state.get('quick_visualizer_blocked_json') == token:
                    st.info('Column assignments, figure settings or filter ranges may have changed. To restore these settings, load the original uploaded data, then remove and select the JSON again.')
                else:
                    status = app_version_status(saved.get('app_version'), app_version)
                    saved_code = saved.get('code_sha256')
                    current_code = code_fingerprints() if saved_code is not None else None
                    if status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                        st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                    if status == 'missing' or saved_code is None or current_code is None:
                        st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                    if st.session_state.get('quick_visualizer_applied_json') != token:
                        st.session_state['quick_visualizer_applied_json'] = token
                        st.session_state['quick_visualizer_pending_settings'] = deepcopy(saved)
                        st.rerun()
                    else:
                        st.success('The saved input data match. Settings were applied once; current filters and figure settings are not compared.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
                if token is not None:
                    st.session_state['quick_visualizer_blocked_json'] = token
                st.error(f'Cannot read settings: {exc} Settings were not applied.')
                if st.session_state.get('quick_visualizer_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Previous filters and figure settings remain; they may have been changed since restoration.')
        if st.session_state.get('quick_visualizer_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='quick_visualizer_clear_settings', on_click=clear_restored_settings)
