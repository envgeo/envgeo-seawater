"""Validate settings for the active interactive 2D+ view.

表示中のインタラクティブ2D+図の設定を適用前に検証する。
"""
import math
import re
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import envgeo_user_data
import envgeo_utils
from envgeo_settings_compat import app_version_status, validate_uploaded_filename
from envgeo_ts_settings import FILTER_KEYS, fingerprint

# Stable format and view identifiers / 保存形式と図の識別子
FORMAT = 'envgeo-interactive-2d-settings'
VERSION = 2
VIEWS = {'salinity_d18o', 'dd_d18o', 'ts', 'custom', 'locations'}
VIEW_LABELS = {'salinity_d18o': 'd18O-Salinity relationship', 'dd_d18o': 'dD-δ18O relationship',
               'ts': 'Temperature–Salinity (T–S) diagram', 'custom': 'Custom 2D/2.5D plot',
               'locations': 'Extract sampling data from map'}
COLOR_LABELS = {'Temperature_degC': 'Temperature', 'Depth_m': 'Water Depth',
                'Latitude_degN': 'Latitude', 'Longitude_degE': 'Longitude'}
FILTER_REQUIRED = {'selected_dataset', 'selected_references', 'selected_cruise',
                   'selected_months', 'year_range', 'longitude_range', 'latitude_range',
                   'depth_range', 'salinity_range', 'd18o_range', 'temperature_range'}
ROLES = {'Longitude_degE', 'Latitude_degN', 'Depth_m', 'Salinity',
         'Temperature_degC', 'd18O', 'dD'}
MARKER_KEYS = {'match_reference', 'color_mode', 'color', 'shape', 'size',
               'outline_width', 'opacity', 'outline_color'}
DISPLAY_COMMON = {'view', 'color_parameter', 'colormap', 'reverse_colormap',
                  'show_reference_missing_color', 'show_uploaded_missing_color',
                  'marker_size', 'tick_font_size', 'label_font_size', 'isotope_style'}


# Snapshot metadata / 保存時の照合情報
def code_fingerprints():
    """Identify relevant source files / 関連するコードの照合値を取得する。"""
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def make_snapshot(source, bundled, uploaded, filters, display, state, app_version):
    """Capture settings and input fingerprints, not the original data.

    元データを含めず、設定と入力データの照合値を記録する。
    """
    upload = None
    if uploaded is not None and not uploaded.empty:
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                       'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                       'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                       'outline_color': 'outline_color'}
        try:
            mapping = {role: state[f'interactive_2d_uploaded_column_{role}'] for role in ROLES}
            marker = {key: state[f'interactive_2d_uploaded_{suffix}'] for key, suffix in marker_keys.items()}
        except KeyError as exc:
            raise ValueError('Uploaded-data settings are incomplete.') from exc
        upload = {'fingerprint': fingerprint(uploaded), 'mapping': mapping, 'marker': marker}
    display = deepcopy(display)
    display.setdefault('color_range', None)
    snapshot = {'format': FORMAT, 'version': VERSION, 'source': source,
                'fingerprint': fingerprint(bundled), 'upload': upload,
                'filters': {k: list(v) if isinstance(v, tuple) else deepcopy(v) for k, v in filters.items()},
                'display': deepcopy(display), 'app_version': app_version}
    return validate(snapshot)


# Structural and value checks / 構造と値の検証
def _name(value):
    return isinstance(value, str) and 0 < len(value) <= 1000


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _number(value, low, high, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and low <= value <= high and (not integer or type(value) is int)
    except OverflowError:
        return False


def _choice(value, options):
    return isinstance(value, str) and value in options


def validate(settings):
    """Validate without changing settings or applying widget state.

    設定や画面状態を変更せずに検証し、不正ならValueErrorを送出する。
    Data and column matching are handled separately in a later step.
    データと列の照合は後続の別処理で行う。
    """
    required = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(settings, dict) or not required <= settings.keys() or set(settings) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if settings['format'] != FORMAT or type(settings['version']) is not int or settings['version'] not in (1, VERSION):
        raise ValueError('This is not a supported interactive 2D+ settings file.')
    if not _choice(settings['source'], (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL)):
        raise ValueError('Invalid data source.')
    if not _hash(settings['fingerprint']):
        raise ValueError('Invalid bundled-data fingerprint.')
    validate_uploaded_filename(settings)
    app_version_status(settings.get('app_version'), '')
    code = settings.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not _name(k) or not _hash(v) for k, v in code.items())):
        raise ValueError('Invalid code fingerprints.')
    if 'settings_prepared_at_utc' in settings and not _name(settings['settings_prepared_at_utc']):
        raise ValueError('Invalid preparation time.')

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
    for key in FILTER_REQUIRED - {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months'}:
        pair = filters[key]
        if not isinstance(pair, list) or len(pair) != 2 or any(not _number(v, -1e9, 1e9) for v in pair) or pair[0] > pair[1]:
            raise ValueError(f'Invalid filter {key}.')
    if 'area_filter_preset' in filters and not _choice(filters['area_filter_preset'], (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS)):
        raise ValueError('Invalid filter area preset.')
    if 'overlap_display_mode' in filters and not _choice(filters['overlap_display_mode'], (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG)):
        raise ValueError('Invalid overlap display mode.')

    upload = settings['upload']
    if upload is not None:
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
        if (type(marker['match_reference']) is not bool or not _choice(marker['color_mode'], ('Use current colorbar when possible', 'Fixed marker color'))
                or not _choice(marker['shape'], envgeo_user_data.MARKER_OPTIONS)
                or any(not isinstance(marker[k], str) or re.fullmatch(r'#[0-9a-fA-F]{6}', marker[k]) is None for k in ('color', 'outline_color'))
                or not _number(marker['size'], 1, 600, integer=True)
                or not _number(marker['outline_width'], 0, 5) or not _number(marker['opacity'], 0.1, 1)):
            raise ValueError('Invalid uploaded marker setting.')

    display = settings['display']
    if not isinstance(display, dict) or not _choice(display.get('view'), VIEWS):
        raise ValueError('Invalid plot view.')
    view = display['view']
    required_display = DISPLAY_COMMON | ({'height'} if view != 'locations' else set())
    required_display |= ({'map_style'} if view != 'locations' else set())
    required_display |= ({'regression'} if view in {'salinity_d18o', 'dd_d18o', 'custom'} else set())
    required_display |= ({'x_column', 'y_column'} if view == 'custom' else set())
    required_display |= ({'show_density_contours', 'density_interval'} if view == 'ts' else set())
    if settings['version'] == 2:
        required_display.add('color_range')
    if set(display) != required_display:
        raise ValueError('Saved figure settings are incomplete or unsupported.')
    color_range = display.get('color_range')
    if color_range is not None and (not isinstance(color_range, list) or len(color_range) != 2
            or any(not _number(v, -1e100, 1e100) for v in color_range)
            or color_range[0] >= color_range[1]):
        raise ValueError('Invalid color range: the minimum must be less than the maximum.')
    if color_range is not None and display['color_parameter'] == 'Single color':
        raise ValueError('A color range requires a color parameter.')
    if not _name(display['color_parameter']):
        raise ValueError('Invalid color parameter.')
    if display['color_parameter'] == 'Single color':
        if view not in {'custom', 'locations'} or display['colormap'] is not None:
            raise ValueError('Invalid single-color settings.')
    elif not _choice(display['colormap'], envgeo_utils.get_plotly_colormap_options(display['color_parameter'])):
        raise ValueError('Invalid colormap.')
    for key in ('reverse_colormap', 'show_reference_missing_color', 'show_uploaded_missing_color'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    for key, low, high in (('marker_size', 1, 50), ('tick_font_size', 6, 40), ('label_font_size', 6, 40)):
        if not _number(display[key], low, high, integer=True):
            raise ValueError(f'Invalid {key}.')
    if not _choice(display['isotope_style'], envgeo_utils.ISOTOPE_LABEL_STYLES):
        raise ValueError('Invalid isotope label style.')
    if view != 'locations' and (not _number(display['height'], 300, 1600, integer=True) or not _choice(display['map_style'], envgeo_utils.MAP_MODE_OPTIONS)):
        raise ValueError('Invalid figure height or map style.')
    if view in {'salinity_d18o', 'dd_d18o', 'custom'} and type(display['regression']) is not bool:
        raise ValueError('Invalid regression setting.')
    if view == 'custom' and (not _name(display['x_column']) or not _name(display['y_column'])):
        raise ValueError('Invalid axis columns.')
    if view == 'ts' and (type(display['show_density_contours']) is not bool or isinstance(display['density_interval'], bool) or display['density_interval'] not in (0.2, 0.5, 1.0)):
        raise ValueError('Invalid density contour settings.')
    return settings


# Check inputs before restoration / 復元前の入力データ照合
def check_inputs(settings, bundled, uploaded):
    """Check original inputs without changing data or session state.

    列対応と絞り込み前のデータを照合し、不一致の案内またはNoneを返す。
    """
    validate(settings)
    saved_upload = settings['upload']
    has_upload = uploaded is not None and not uploaded.empty
    if saved_upload is None and has_upload:
        return ('These settings were saved without uploaded data. Clear shared uploaded data '
                'and select this JSON again. Settings were not applied.')
    if saved_upload is not None and not has_upload:
        return ('Load the original uploaded data and select this JSON again. '
                'Settings were not applied.')
    if saved_upload is not None:
        missing = list(dict.fromkeys(value for value in saved_upload['mapping'].values()
                       if value != envgeo_user_data.COLUMN_NOT_ASSIGNED and value not in uploaded.columns))
        if missing:
            return ('Saved uploaded-data columns are missing: ' + ', '.join(missing)
                    + '. Load the original data and select this JSON again. Settings were not applied.')
        if fingerprint(uploaded) != saved_upload['fingerprint']:
            return ('Uploaded data differ from the saved data. Values, columns, column order, '
                    'or row order may have changed. Load the original data and select this JSON '
                    'again. Settings were not applied.')
    if bundled is None or bundled.empty:
        return 'The saved bundled data are unavailable. Settings were not applied.'
    if 'Dataset' not in bundled.columns:
        return 'The saved bundled data do not contain the required Dataset column. Settings were not applied.'
    if fingerprint(bundled) != settings['fingerprint']:
        return ('The saved bundled data differ from the current data for the saved data source. '
                'Settings were not applied.')
    datasets = bundled['Dataset'].fillna('no_name').replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'})
    missing = [str(value) for value in settings['filters']['selected_dataset']
               if value != envgeo_utils.UPLOADED_DATA_LABEL and value not in datasets.values]
    if missing:
        return 'Saved datasets are unavailable in the current bundled data: ' + ', '.join(missing) + '. Settings were not applied.'
    return None


def check_selected_columns(settings, filtered, mapped_uploaded):
    """Check page choices on already-filtered data without applying settings.

    保存フィルター適用後の結合表と列対応済みアップロードで候補を確認する。
    The caller must first verify inputs and reproduce the sidebar's filtering.
    呼び出し側は先に入力を照合し、共通サイドバーと同じ絞り込みを行う。
    """
    validate(settings)
    if filtered is None or filtered.empty:
        return 'The saved filters leave no data available. Settings were not applied.'
    standard = ('d18O', 'dD', 'd-excess', 'Salinity', 'Temperature_degC',
                'Depth_m', 'Latitude_degN', 'Longitude_degE', 'Year', 'Month')
    numeric = {col for col in standard if col in filtered.columns
               and pd.to_numeric(filtered[col], errors='coerce').notna().any()}
    if mapped_uploaded is not None and not mapped_uploaded.empty:
        excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN}
        for col in mapped_uploaded.columns:
            if col in numeric or col not in filtered.columns or col in excluded:
                continue
            values = mapped_uploaded[col]
            if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_bool_dtype(values):
                continue
            converted = pd.to_numeric(values, errors='coerce')
            if np.isfinite(converted.to_numpy(dtype=float, na_value=np.nan)).any():
                numeric.add(col)
    display = settings['display']
    view = display['view']
    if view == 'custom':
        if len(numeric) < 2:
            return 'The saved filters leave fewer than two numeric parameters available. Settings were not applied.'
        for label, key in (('X axis', 'x_column'), ('Y axis', 'y_column')):
            if display[key] not in numeric:
                return f"Saved {label} column {display[key]} is unavailable after filtering. Settings were not applied."
    fixed_axes = {'salinity_d18o': ('Salinity', 'd18O'), 'dd_d18o': ('d18O', 'dD'),
                  'ts': ('Salinity', 'Temperature_degC'), 'locations': ('Longitude_degE', 'Latitude_degN')}
    missing = [col for col in fixed_axes.get(view, ()) if col not in filtered.columns]
    if missing:
        return 'Required plot columns are missing: ' + ', '.join(missing) + '. Settings were not applied.'
    colors = {col for col in standard[:8] if col in filtered.columns}
    if view == 'locations':
        colors.update(col for col in ('Year', 'Month') if col in filtered.columns
                      and pd.to_numeric(filtered[col], errors='coerce').notna().any())
    if mapped_uploaded is not None:
        colors.update(col for col in numeric if col in mapped_uploaded.columns and not str(col).startswith('_'))
    color = display['color_parameter']
    if color != 'Single color' and color not in colors:
        return f'Saved color column {color} is unavailable after filtering. Settings were not applied.'
    return None


def preview_saved_filter_rows(settings, bundled, uploaded):
    """Preview saved column mapping and filters without applying widget state.

    保存した列対応とフィルターを試算し、画面の設定は変更しない。
    """
    reason = check_inputs(settings, bundled, uploaded)
    if reason:
        return reason, None, None
    mapped = None
    if settings['upload'] is not None:
        assignments = {role: source for role, source in settings['upload']['mapping'].items()
                       if source != envgeo_user_data.COLUMN_NOT_ASSIGNED}
        mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
    # Shared sidebar preview; compare with the page before wiring up restoration.
    # 共通サイドバーの試算を再利用し、復元に組み込む前に画面と比較する。
    from envgeo_custom_plot_settings import preview_filter_rows
    reason, reference, user = preview_filter_rows(settings['filters'], bundled, mapped)
    if reason:
        return reason, reference, user
    filtered = pd.concat([reference, user], ignore_index=True, sort=False)
    return check_selected_columns(settings, filtered, mapped), reference, user


# Restore only after all checks / 全ての照合後に設定を復元する
def apply_pending():
    """Apply one validated snapshot before creating widgets / 検証済み設定を部品作成前に一度適用。"""
    saved = st.session_state.pop('interactive_2d_pending_settings', None)
    if saved is None:
        return
    display = saved['display']
    view, label = display['view'], VIEW_LABELS[display['view']]
    st.session_state['interactive_2d_data_source'] = saved['source']
    st.session_state['interactive_2d_plot_type_selection'] = label
    st.session_state['interactive_2d_restored_filters'] = saved['filters']
    st.session_state['interactive_2d_restored_source'] = saved['source']
    st.session_state['interactive_2d_restore_generation'] = st.session_state.get('interactive_2d_restore_generation', 0) + 1
    prefix = {'salinity_d18o': 'fig_d18O_zoom', 'dd_d18o': 'fig_dD_d18O',
              'ts': 'fig_TS_zoom', 'locations': 'fig_locations'}.get(view)
    if view == 'custom':
        st.session_state['3d_custom_xy_x'] = display['x_column']
        st.session_state['3d_custom_xy_y'] = display['y_column']
        prefix = f"fig_custom_xy_{display['x_column']}_{display['y_column']}"
    color = display['color_parameter']
    color_label = COLOR_LABELS.get(color, color)
    color_range = display.get('color_range')
    for index, suffix in enumerate(('min', 'max')):
        key = f'interactive_2d_color_{suffix}::{label}::{color}'
        if color_range is None:
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = float(color_range[index])
    st.session_state[f"{prefix}_{'color_mode' if view in ('custom', 'locations') else 'color_filtered'}"] = color_label
    if color != 'Single color':
        st.session_state[f'{prefix}_colormap'] = display['colormap']
        st.session_state[f'{prefix}_reverse_colormap'] = display['reverse_colormap']
    st.session_state[f'2d_missing_ref::{label}'] = display['show_reference_missing_color']
    st.session_state[f'2d_missing_upload::{label}'] = display['show_uploaded_missing_color']
    for field, suffix in (('marker_size', 'marker_size'), ('tick_font_size', 'tick_font'), ('label_font_size', 'label_font')):
        st.session_state[f'interactive_2d_{suffix}::{label}'] = display[field]
    st.session_state['interactive_2d_isotope_label_style'] = display['isotope_style']
    if view != 'locations':
        st.session_state[f'interactive_2d_height::{label}'] = display['height']
        map_key = {'salinity_d18o': 'ms_d18o', 'ts': 'ms_ts', 'dd_d18o': 'fig_dD_d18O_map_style'}.get(view, f'{prefix}_map_style')
        st.session_state[map_key] = display['map_style']
    if view in ('salinity_d18o', 'dd_d18o', 'custom'):
        reg_key = 'fig_d18O_zoom_regression_line' if view == 'salinity_d18o' else f'{prefix}_regression_line'
        st.session_state[reg_key] = display['regression']
    if view == 'ts':
        st.session_state['p03_ts_show_density_contours'] = display['show_density_contours']
        st.session_state['p03_ts_interval_saved'] = display['density_interval']
        st.session_state['p03_ts_contour_interval'] = display['density_interval']
    if saved['upload'] is not None:
        for role, source in saved['upload']['mapping'].items():
            st.session_state[f'interactive_2d_uploaded_column_{role}'] = source
        keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode', 'color': 'marker_color',
                'shape': 'marker_shape', 'size': 'marker_size', 'outline_width': 'outline_width',
                'opacity': 'marker_opacity', 'outline_color': 'outline_color'}
        for field, suffix in keys.items():
            st.session_state[f'interactive_2d_uploaded_{suffix}'] = saved['upload']['marker'][field]


def clear_restored_settings():
    """Clear restored filters and JSON, retaining figure settings / 復元フィルターとJSONを解除する。"""
    for key in list(st.session_state):
        if key.startswith('interactive_2d_restore::'):
            st.session_state.pop(key, None)
    for key in ('interactive_2d_restored_filters', 'interactive_2d_restored_source', 'interactive_2d_restore_generation',
                'interactive_2d_seen_json', 'interactive_2d_blocked_json', 'interactive_2d_applied_json', 'interactive_2d_pending_settings'):
        st.session_state.pop(key, None)
    st.session_state['interactive_2d_settings_upload_generation'] = st.session_state.get('interactive_2d_settings_upload_generation', 0) + 1


def render_settings_inspection(uploaded, app_version):
    """Validate all inputs before scheduling restore / 全入力を照合後に復元を予約する。"""
    file_key = f"interactive_2d_settings_inspection::{st.session_state.get('interactive_2d_settings_upload_generation', 0)}"
    with st.expander('Restore 2D+ settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        selected = st.file_uploader('Saved interactive 2D+ settings', type=['json'], key=file_key)
        if selected is None:
            for key in ('interactive_2d_seen_json', 'interactive_2d_blocked_json', 'interactive_2d_applied_json'):
                st.session_state.pop(key, None)
        else:
            token = None
            try:
                raw = selected.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('interactive_2d_seen_json') != token:
                    st.session_state['interactive_2d_seen_json'] = token
                    st.session_state.pop('interactive_2d_blocked_json', None)
                def reject_constant(value):
                    raise ValueError('Non-finite values are not allowed.')
                saved = validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
                status = app_version_status(saved.get('app_version'), app_version)
                saved_code = saved.get('code_sha256')
                current_code = code_fingerprints() if saved_code is not None else None
                bundled = envgeo_utils.load_isotope_data(saved['source'])
                reason, _, _ = preview_saved_filter_rows(saved, bundled, uploaded)
                if reason:
                    st.session_state['interactive_2d_blocked_json'] = token
                    st.warning(reason)
                    if st.session_state.get('interactive_2d_restored_filters') is not None:
                        st.info('The selected JSON was not applied. Previous filters and figure settings remain; they may have been changed since restoration.')
                elif st.session_state.get('interactive_2d_blocked_json') == token:
                    st.info('Remove the selected JSON and select it again to restore its settings.')
                else:
                    # Show compatibility information only when the input can be restored.
                    # 入力を復元できる場合にのみ版・コードの案内を表示する。
                    if status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                        st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                    if status == 'missing' or saved_code is None or current_code is None:
                        st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                    if st.session_state.get('interactive_2d_applied_json') != token:
                        st.session_state['interactive_2d_applied_json'] = token
                        st.session_state['interactive_2d_pending_settings'] = deepcopy(saved)
                        st.rerun()
                    else:
                        st.success('The saved input data match. Settings were applied once; current filters and figure settings are not compared.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
                if token is not None:
                    st.session_state['interactive_2d_blocked_json'] = token
                st.error(f'Cannot read settings: {exc}')
                if st.session_state.get('interactive_2d_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Previous filters and figure settings remain; they may have been changed since restoration.')
        if st.session_state.get('interactive_2d_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='interactive_2d_clear_settings', on_click=clear_restored_settings)
