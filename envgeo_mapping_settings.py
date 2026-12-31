"""Validate Mapping settings without changing the page or its input data.

Mappingの設定を、画面や入力データを変更せずに検証する。
"""

import math
import re
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

import envgeo_user_data
import envgeo_utils
from envgeo_settings_compat import app_version_status, validate_uploaded_filename
from envgeo_ts_settings import FILTER_KEYS, fingerprint


# Versioned settings format / バージョン付き設定形式
FORMAT = 'envgeo-mapping-settings'
VERSION = 1
EXCLUDE_NASA_X_DEFAULT = True
EXCLUDE_ENVIRONMENTAL_NOTES_DEFAULT = False
EXCLUDE_LAND_CROSSINGS_DEFAULT = True
SHOW_CONTOUR_UPLOAD_MARKERS_DEFAULT = True
SHOW_CONTOUR_REFERENCE_MARKERS_DEFAULT = True
CONTOUR_COLOR_BAND_OPTIONS = (50, 100)
DEFAULT_CONTOUR_COLOR_BANDS = CONTOUR_COLOR_BAND_OPTIONS[0]
INITIAL_DEPTH_RANGE = (0, 10)
FILTER_REVIEW_LABELS = {
    "selected_cruise": "Cruise / Area / Transect",
    "year_range": "Year",
    "selected_months": "Month",
    "longitude_range": "Longitude",
    "latitude_range": "Latitude",
    "depth_range": "Water depth",
    "salinity_range": "Salinity",
    "d18o_range": "δ¹⁸O",
    "temperature_range": "Water temperature",
}
FILTER_REQUIRED = frozenset({'selected_dataset', 'selected_references', 'selected_cruise',
    'selected_months', 'year_range', 'longitude_range', 'latitude_range', 'depth_range',
    'salinity_range', 'd18o_range', 'temperature_range'})
DISPLAY_KEYS = frozenset({'map_type', 'map_center', 'mapped_parameter', 'region_preset',
    'longitude_range', 'latitude_range', 'colormap', 'reverse_colormap', 'color_range',
    'show_upload_missing', 'show_title', 'isotope_style', 'colorbar_font_size',
    'colorbar_thickness', 'colorbar_length', 'show_legend', 'legend_position',
    'longitude_tick_spacing', 'latitude_tick_spacing', 'tick_font_size', 'map_style'})
MARKER_KEYS = frozenset({'match_reference', 'color_mode', 'color', 'shape', 'size',
    'outline_width', 'opacity', 'outline_color'})
PARAMETERS = frozenset({'d18O', 'dD', 'd-excess', 'Salinity', 'Temperature_degC'})
UNASSIGNED = envgeo_user_data.COLUMN_NOT_ASSIGNED
REQUIRED_UPLOAD_ROLES = ('Longitude_degE', 'Latitude_degN')
OPTIONAL_UPLOAD_ROLE = 'Depth_m'


# Value checks / 値の検証
def _name(value):
    return isinstance(value, str) and 0 < len(value) <= 1000


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _number(value, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and low <= value <= high and (not integer or type(value) is int)
    except OverflowError:
        return False


def _range(value, label, low, high, *, equal=False, integer=False):
    if (not isinstance(value, list) or len(value) != 2
            or any(not _number(v, low, high, integer) for v in value)
            or (value[0] > value[1] if equal else value[0] >= value[1])):
        raise ValueError(f'Invalid {label} range.')


def _choice(value, options):
    return isinstance(value, str) and value in options


def _color(value):
    return isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None


def validate(settings):
    """Validate structure and values only; data matching occurs separately.

    構造と値だけを検証し、データ照合は別の処理で行う。
    Return the unchanged settings, or raise ValueError before any application.
    設定を変更せず返し、不正な場合は適用前にValueErrorを送出する。
    """
    required = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(settings, dict) or not required <= settings.keys() or set(settings) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if settings['format'] != FORMAT or type(settings['version']) is not int or settings['version'] != VERSION:
        raise ValueError('This is not a supported Mapping settings file.')
    if not _choice(settings['source'], (envgeo_utils.data_source_ENVGEO,
            envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL)):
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
    if not isinstance(filters, dict) or not FILTER_REQUIRED <= filters.keys() or set(filters) - FILTER_KEYS - {'upload_spatial_ranges'}:
        raise ValueError('Saved filters are incomplete or unsupported.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and type(filters[key]) is not bool:
            raise ValueError(f'Invalid filter {key}.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        values = filters[key]
        if not isinstance(values, list) or any(not isinstance(v, (str, int, float)) or isinstance(v, bool)
                or (isinstance(v, float) and not math.isfinite(v)) for v in values):
            raise ValueError(f'Invalid filter {key}.')
    months = filters['selected_months']
    if not isinstance(months, list) or any(type(v) is not int or not 1 <= v <= 12 for v in months):
        raise ValueError('Invalid filter selected_months.')
    for key in FILTER_REQUIRED - {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months'}:
        _range(filters[key], key, -1e9, 1e9, equal=True)
    if 'area_filter_preset' in filters and not _choice(filters['area_filter_preset'], (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS)):
        raise ValueError('Invalid filter area preset.')
    if 'overlap_display_mode' in filters and not _choice(filters['overlap_display_mode'], (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG)):
        raise ValueError('Invalid overlap display mode.')
    if 'upload_spatial_ranges' in filters:
        ranges = filters['upload_spatial_ranges']
        if (settings['upload'] is None or not isinstance(ranges, dict)
                or set(ranges) != {'longitude_range', 'latitude_range', 'depth_range'}):
            raise ValueError('Invalid separate upload ranges.')
        _range(ranges['longitude_range'], 'uploaded longitude', -180, 180, equal=True)
        _range(ranges['latitude_range'], 'uploaded latitude', -90, 90, equal=True)
        _range(ranges['depth_range'], 'uploaded water depth', 0, 1e9, equal=True)

    upload = settings['upload']
    if upload is not None:
        if not isinstance(upload, dict) or set(upload) != {'fingerprint', 'mapping', 'color_source', 'marker'} or not _hash(upload['fingerprint']):
            raise ValueError('Invalid uploaded-data information.')
        mapping = upload['mapping']
        required_roles = set(REQUIRED_UPLOAD_ROLES)
        if (not isinstance(mapping, dict) or not required_roles <= mapping.keys()
                or mapping.keys() - required_roles - {OPTIONAL_UPLOAD_ROLE}
                or any(not _name(v) for v in mapping.values())):
            raise ValueError('Invalid uploaded-data column assignments.')
        assigned = [v for v in mapping.values() if v != UNASSIGNED]
        if len(set(assigned)) != len(assigned) or not _name(upload['color_source']):
            raise ValueError('Invalid uploaded-data column assignments.')
        marker = upload['marker']
        if not isinstance(marker, dict) or set(marker) != MARKER_KEYS:
            raise ValueError('Uploaded marker settings are incomplete or unsupported.')
        if (type(marker['match_reference']) is not bool
                or not _choice(marker['color_mode'], ('Use current colorbar when possible', 'Fixed marker color'))
                or not _choice(marker['shape'], envgeo_user_data.MARKER_OPTIONS)
                or not _color(marker['color']) or not _color(marker['outline_color'])
                or not _number(marker['size'], 10, 600, True)
                or not _number(marker['outline_width'], 0, 5)
                or not _number(marker['opacity'], 0.1, 1)):
            raise ValueError('Invalid uploaded marker setting.')

    display = settings['display']
    if (not isinstance(display, dict) or not DISPLAY_KEYS <= display.keys()
            or set(display) - DISPLAY_KEYS - {
                'exclude_nasa_x', 'exclude_environmental_notes', 'exclude_land_crossings',
                'show_contour_upload_markers', 'show_contour_reference_markers', 'contour_color_bands',
            }):
        raise ValueError('Saved map settings are incomplete or unsupported.')
    if type(display.get('exclude_nasa_x', EXCLUDE_NASA_X_DEFAULT)) is not bool:
        raise ValueError('Invalid NASA GISS (X) exclusion setting.')
    if type(display.get('exclude_environmental_notes', EXCLUDE_ENVIRONMENTAL_NOTES_DEFAULT)) is not bool:
        raise ValueError('Invalid environmental-note exclusion setting.')
    if type(display.get('exclude_land_crossings', EXCLUDE_LAND_CROSSINGS_DEFAULT)) is not bool:
        raise ValueError('Invalid land-crossing exclusion setting.')
    if type(display.get('show_contour_upload_markers', SHOW_CONTOUR_UPLOAD_MARKERS_DEFAULT)) is not bool:
        raise ValueError('Invalid contour upload marker setting.')
    if type(display.get('show_contour_reference_markers', SHOW_CONTOUR_REFERENCE_MARKERS_DEFAULT)) is not bool:
        raise ValueError('Invalid contour reference marker setting.')
    bands = display.get('contour_color_bands', DEFAULT_CONTOUR_COLOR_BANDS)
    if type(bands) is not int or bands not in CONTOUR_COLOR_BAND_OPTIONS:
        raise ValueError('Invalid contour color band count.')
    if not _choice(display['map_type'], ('Scatter Map', 'Contour Map')) or not _choice(display['map_center'], ('Atlantic (0°)', 'Pacific (180°)')):
        raise ValueError('Invalid map type or center.')
    parameter = display['mapped_parameter']
    if not _name(parameter):
        raise ValueError('Invalid mapped parameter.')
    if parameter not in PARAMETERS:
        if (upload is None or display['map_type'] != 'Scatter Map' or upload['color_source'] == UNASSIGNED
                or parameter != f"Uploaded: {upload['color_source']}"):
            raise ValueError('Invalid uploaded map parameter.')
    if not _choice(display['region_preset'], ('Dataset default', *envgeo_utils.MAP_REGION_PRESETS)):
        raise ValueError('Invalid map region preset.')
    lon_min, lon_max = (-180, 180) if display['map_center'] == 'Atlantic (0°)' else (0, 360)
    _range(display['longitude_range'], 'map longitude', lon_min, lon_max, integer=True)
    _range(display['latitude_range'], 'map latitude', -90, 90, integer=True)
    color_bounds = {'d18O': (-20.0, 5.0), 'dD': (-200.0, 100.0),
                    'd-excess': (-30.0, 40.0), 'Salinity': (0.0, 50.0),
                    'Temperature_degC': (-5.0, 45.0)}
    _range(display['color_range'], 'color', *color_bounds.get(parameter, (-1e100, 1e100)))
    color_parameter = upload['color_source'] if parameter not in PARAMETERS else parameter
    if not _choice(display['colormap'], envgeo_utils.get_plotly_colormap_options(color_parameter)):
        raise ValueError('Invalid colormap.')
    for key in ('reverse_colormap', 'show_upload_missing', 'show_title', 'show_legend'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    if (not _choice(display['isotope_style'], envgeo_utils.ISOTOPE_LABEL_STYLES)
            or not _choice(display['map_style'], envgeo_utils.MAP_MODE_OPTIONS)
            or not _choice(display['legend_position'], ('Upper right', 'Upper left', 'Lower right', 'Lower left'))):
        raise ValueError('Invalid map display option.')
    for key, low, high in (('colorbar_font_size', 8, 20), ('colorbar_thickness', 2, 10),
                           ('colorbar_length', 40, 100), ('tick_font_size', 6, 30)):
        if not _number(display[key], low, high, True):
            raise ValueError(f'Invalid {key}.')
    for key, high in (('longitude_tick_spacing', 180), ('latitude_tick_spacing', 90)):
        if not _number(display[key], 0, high) or 0 < display[key] < 0.1:
            raise ValueError(f'Invalid {key}.')
    return settings


# Input matching before restoring settings / 復元前の入力データ照合
def check_inputs(settings, bundled, uploaded):
    """Return a mismatch reason or None without changing settings or data.

    設定やデータを変更せず、不一致の理由かNoneを返す。
    Bundled and uploaded frames are the saved source and shared upload before
    page-specific mapping or filtering. Check filtered columns separately.
    同梱・共有アップロードは列対応・絞り込み前の表を使い、絞り込み後の列は別途確認する。
    """
    validate(settings)
    saved_upload = settings['upload']
    has_upload = uploaded is not None and not uploaded.empty
    if saved_upload is None and has_upload:
        return ('These settings were saved without uploaded data. Clear shared uploaded data '
                'and select this JSON again. Settings were not applied.')
    if saved_upload is not None and not has_upload:
        return 'Load the original uploaded data, then remove and select this JSON again. Settings were not applied.'
    if saved_upload is not None:
        assigned = [v for v in saved_upload['mapping'].values() if v != UNASSIGNED]
        color_source = saved_upload['color_source']
        if color_source != UNASSIGNED:
            assigned.append(color_source)
        missing = list(dict.fromkeys(v for v in assigned if v not in uploaded.columns))
        if missing:
            return ('Saved uploaded-data columns are missing: ' + ', '.join(missing)
                    + '. Load the original data and select this JSON again. Settings were not applied.')
        if color_source != UNASSIGNED and not pd.to_numeric(uploaded[color_source], errors='coerce').notna().any():
            return (f'The saved uploaded color column {color_source} has no numeric values. '
                    'Load the original data and select this JSON again. Settings were not applied.')
        if fingerprint(uploaded) != saved_upload['fingerprint']:
            return ('Uploaded data differ from the saved data. Values, columns, column order, '
                    'or row order may have changed. Load the original data and select this JSON '
                    'again. Settings were not applied.')
    if bundled is None:
        return 'The saved bundled data are unavailable. Settings were not applied.'
    if 'Dataset' not in bundled.columns:
        return 'The saved bundled data do not contain the required Dataset column. Settings were not applied.'
    if fingerprint(bundled) != settings['fingerprint']:
        return ('The saved bundled data differ from the current data for the saved data source. '
                'Settings were not applied.')
    datasets = bundled['Dataset'].fillna('no_name').replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'}).tolist()
    missing = [str(value) for value in settings['filters']['selected_dataset']
               if value != envgeo_utils.UPLOADED_DATA_LABEL and value not in datasets]
    if missing:
        return 'Saved datasets are unavailable in the current bundled data: ' + ', '.join(missing) + '. Settings were not applied.'
    return None


def check_selected_columns(settings, filtered):
    """Check map options on a caller-supplied filtered, mapped frame.

    呼び出し側が用意した列対応・絞り込み後の表で描画項目を確認する。
    This does not perform filtering or verify whether any points can be drawn.
    フィルター処理や、有効な描画点の有無の判定は行わない。
    """
    validate(settings)
    if filtered is None:
        return 'The filtered data are unavailable. Settings were not applied.'
    if not any(column in filtered.columns for column in PARAMETERS):
        return 'No mappable isotope or hydrographic columns are available. Settings were not applied.'
    parameter = settings['display']['mapped_parameter']
    if parameter in PARAMETERS and parameter not in filtered.columns:
        return f'The saved map parameter {parameter} is unavailable after filtering. Settings were not applied.'
    if parameter not in PARAMETERS and '__mapping_upload_color' not in filtered.columns:
        return f'The saved uploaded map parameter {parameter} is unavailable after filtering. Settings were not applied.'
    return None


def preview_saved_filter_rows(settings, bundled, uploaded):
    """Preview Mapping column assignments and shared filters without applying them.

    Mappingの列対応と共通フィルターを、画面に適用せず試算する。
    """
    reason = check_inputs(settings, bundled, uploaded)
    if reason:
        return reason, None, None
    saved_upload = settings['upload']
    mapped = None
    if saved_upload is not None:
        assignments = {role: source for role, source in saved_upload['mapping'].items()
                       if source != UNASSIGNED}
        if not all(role in assignments for role in REQUIRED_UPLOAD_ROLES):
            # Match the upload control when either required coordinate is unassigned.
            # 必須座標のいずれかが未割当の場合は、アップロード部品と同様に両座標を外す。
            mapped = uploaded.drop(columns=list(REQUIRED_UPLOAD_ROLES), errors='ignore').copy()
        else:
            mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
        color_source = saved_upload['color_source']
        if color_source != UNASSIGNED:
            mapped['__mapping_upload_color'] = pd.to_numeric(mapped[color_source], errors='coerce').replace([float('inf'), float('-inf')], float('nan'))
    # Reuse the previously checked shared-sidebar preview; do not write widget state.
    # 検証済みの共通サイドバー試算を再利用し、入力部品の状態は変更しない。
    from envgeo_custom_plot_settings import preview_filter_rows
    reason, reference, upload = preview_filter_rows(
        settings['filters'], bundled, mapped, initial_depth_range=INITIAL_DEPTH_RANGE
    )
    if reason:
        return reason, reference, upload
    filtered = pd.concat([reference, upload], ignore_index=True, sort=False)
    return check_selected_columns(settings, filtered), reference, upload


# Snapshot creation / 設定の記録
def code_fingerprints():
    """Identify directly related code / 直接関連するコードの照合値を記録する。"""
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '32_Isotope_Hydrographic_Mapping.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def make_snapshot(source, bundled, uploaded, filters, display, state, app_version):
    """Capture settings and data fingerprints without the original data.

    元データを含めず、設定と照合値を記録する。
    """
    upload = None
    if uploaded is not None and not uploaded.empty:
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                       'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                       'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                       'outline_color': 'outline_color'}
        try:
            columns = {role: state[f'iso_map_uploaded_column_{role}']
                       for role in REQUIRED_UPLOAD_ROLES}
            marker = {name: state[f'iso_map_uploaded_{suffix}'] for name, suffix in marker_keys.items()}
            color_source = state['mapping_upload_color_source']
        except KeyError as exc:
            raise ValueError('Uploaded-data settings are incomplete.') from exc
        # Save depth overrides only. / 水深列の既定値からの変更だけを保存する。
        default_depth = OPTIONAL_UPLOAD_ROLE if OPTIONAL_UPLOAD_ROLE in uploaded.columns else UNASSIGNED
        depth_source = state.get(f'iso_map_uploaded_column_{OPTIONAL_UPLOAD_ROLE}', default_depth)
        if depth_source != default_depth:
            columns[OPTIONAL_UPLOAD_ROLE] = depth_source
        upload = {'fingerprint': fingerprint(uploaded), 'mapping': columns,
                  'color_source': color_source, 'marker': marker}
    snapshot = {'format': FORMAT, 'version': VERSION, 'source': source,
                'fingerprint': fingerprint(bundled), 'upload': upload,
                'filters': deepcopy(filters), 'display': deepcopy(display),
                'app_version': app_version, 'code_sha256': code_fingerprints()}
    snapshot['filters'] = {key: list(value) if isinstance(value, tuple) else value
                           for key, value in snapshot['filters'].items()}
    return validate(snapshot)


# Restore validated settings before rendering widgets / 検証済み設定を入力部品の作成前に復元
def apply_pending():
    """Apply one previously checked snapshot / 検証済みの設定を一度だけ適用する。"""
    saved = st.session_state.pop('mapping_pending_settings', None)
    if saved is None:
        return
    display = saved['display']
    st.session_state['mapping_data_source'] = saved['source']
    st.session_state['mapping_restored_filters'] = saved['filters']
    st.session_state['mapping_restored_source'] = saved['source']
    for key in ('mapping_filter_review', 'mapping_filter_review_undo', 'mapping_pending_filter_review'):
        st.session_state.pop(key, None)
    st.session_state['mapping_restore_generation'] = st.session_state.get('mapping_restore_generation', 0) + 1
    # Avoid a filter-preset callback overwriting the saved map extent.
    # フィルタープリセットによる保存済み地図範囲の上書きを防ぐ。
    st.session_state['mapping_last_filter_area_preset'] = saved['filters'].get('area_filter_preset', envgeo_utils.AREA_FILTER_MANUAL)
    keys = {'map_type': 'mapping_map_type', 'map_center': 'mapping_map_center',
            'mapped_parameter': 'mapping_mapped_parameter', 'colormap': 'mapping_colormap',
            'reverse_colormap': 'mapping_reverse_colormap', 'region_preset': 'mapping_region_preset',
            'show_upload_missing': 'mapping_show_nodata_uploaded', 'show_title': 'mapping_show_figure_title',
            'isotope_style': 'mapping_isotope_label_style', 'show_legend': 'mapping_show_source_legend',
            'legend_position': 'mapping_source_legend_position', 'longitude_tick_spacing': 'mapping_longitude_tick_spacing',
            'latitude_tick_spacing': 'mapping_latitude_tick_spacing', 'tick_font_size': 'mapping_tick_font_size',
            'map_style': 'map_style_32_auto'}
    for field, key in keys.items():
        st.session_state[key] = display[field]
    st.session_state['mapping_exclude_nasa_x'] = display.get(
        'exclude_nasa_x', EXCLUDE_NASA_X_DEFAULT
    )
    st.session_state['mapping_exclude_environmental_notes'] = display.get(
        'exclude_environmental_notes', EXCLUDE_ENVIRONMENTAL_NOTES_DEFAULT
    )
    st.session_state['mapping_exclude_land_crossings'] = display.get(
        'exclude_land_crossings', EXCLUDE_LAND_CROSSINGS_DEFAULT
    )
    st.session_state['mapping_show_contour_upload_markers'] = display.get(
        'show_contour_upload_markers', SHOW_CONTOUR_UPLOAD_MARKERS_DEFAULT
    )
    st.session_state['mapping_show_contour_reference_markers'] = display.get(
        'show_contour_reference_markers', SHOW_CONTOUR_REFERENCE_MARKERS_DEFAULT
    )
    st.session_state['mapping_contour_color_bands'] = display.get(
        'contour_color_bands', DEFAULT_CONTOUR_COLOR_BANDS
    )
    center = 0 if display['map_center'] == 'Atlantic (0°)' else 180
    map_key = f"map_display::{saved['source']}::{center}::{display['region_preset']}"
    st.session_state[f'{map_key}::longitude'] = tuple(display['longitude_range'])
    st.session_state[f'{map_key}::latitude'] = tuple(display['latitude_range'])
    suffix = display['mapped_parameter']
    if suffix.startswith('Uploaded: '):
        suffix += '::exact'
    st.session_state[f'{map_key}::color_min::{suffix}'] = float(display['color_range'][0])
    st.session_state[f'{map_key}::color_max::{suffix}'] = float(display['color_range'][1])
    for field in ('colorbar_font_size', 'colorbar_thickness', 'colorbar_length'):
        st.session_state[f'{map_key}::{field}'] = display[field]
    if saved['upload'] is not None:
        # Older files restore automatic depth detection. / 旧形式では水深列の自動認識に戻す。
        st.session_state.pop(f'iso_map_uploaded_column_{OPTIONAL_UPLOAD_ROLE}', None)
        for role, source in saved['upload']['mapping'].items():
            st.session_state[f'iso_map_uploaded_column_{role}'] = source
        st.session_state['mapping_upload_color_source'] = saved['upload']['color_source']
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                       'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                       'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                       'outline_color': 'outline_color'}
        for field, suffix in marker_keys.items():
            st.session_state[f'iso_map_uploaded_{suffix}'] = saved['upload']['marker'][field]


FILTER_REVIEW_COLUMNS = {
    'selected_cruise': 'Transect',
    'longitude_range': 'Longitude_degE',
    'latitude_range': 'Latitude_degN',
    'salinity_range': 'Salinity',
    'd18o_range': 'd18O',
    'temperature_range': 'Temperature_degC',
    'year_range': 'Year',
    'selected_months': 'Month',
    'depth_range': 'Depth_m',
}


def apply_pending_filter_review():
    """Apply a confirmed filter change before the sidebar widgets are built."""
    pending = st.session_state.pop('mapping_pending_filter_review', None)
    if pending is None:
        return
    source, filters = pending
    if source != st.session_state.get('mapping_data_source'):
        return
    st.session_state['mapping_restored_filters'] = filters
    st.session_state['mapping_restored_source'] = source
    st.session_state['mapping_restore_generation'] = st.session_state.get('mapping_restore_generation', 0) + 1


def filter_review_preview(filters, bundled, mapped, widen_fields):
    """Calculate the result and freeze the widened ranges as editable values."""
    from envgeo_custom_plot_settings import preview_filter_rows

    effective = {}
    _, rows, _ = preview_filter_rows(
        filters, bundled, mapped, effective, initial_depth_range=INITIAL_DEPTH_RANGE,
        widen_fields=widen_fields,
    )
    return rows, effective


def render_filter_review(source, bundled, mapped, filtered, filters):
    """Offer one-time widening when newly selected references yield no rows."""
    reference_selection = set(filters.get('selected_references', ()))
    previous_source, previous_selection, targets = st.session_state.get(
        'mapping_filter_review', (None, set(), set())
    )
    if previous_source != source:
        targets = set()
    elif reference_selection != previous_selection:
        targets = reference_selection - previous_selection
    st.session_state['mapping_filter_review'] = (source, reference_selection, targets)

    undo = st.session_state.get('mapping_filter_review_undo')
    if undo is not None:
        undo_source, before, after = undo
        same_filters = all(filters.get(key) == value for key, value in after.items())
        if undo_source != source or not same_filters:
            st.session_state.pop('mapping_filter_review_undo', None)
        else:
            st.success(f'Filters widened. {len(filtered):,} observations selected.')
            def undo_widening():
                st.session_state.pop('mapping_filter_review_undo', None)
                st.session_state['mapping_pending_filter_review'] = (source, before)
            st.button('Undo widening', key='mapping_undo_widen', on_click=undo_widening)
            return

    if not targets or 'reference' not in filtered or filtered['reference'].isin(targets).any():
        return

    wide_rows, widened = filter_review_preview(filters, bundled, mapped, FILTER_REVIEW_COLUMNS)
    if wide_rows is None or wide_rows.empty:
        return
    recoverable = wide_rows.loc[wide_rows['reference'].isin(targets)]
    if recoverable.empty:
        return
    # Test each saved limit against the same rows so overlapping exclusions
    # are visible even if widening any one filter alone would recover none.
    blockers = []
    for field, column in FILTER_REVIEW_COLUMNS.items():
        values = recoverable[column]
        if field in ('selected_cruise', 'selected_months'):
            excluded = values.notna() & ~values.isin(filters[field])
        else:
            numeric = pd.to_numeric(values, errors='coerce')
            excluded = numeric.notna() & ~numeric.between(*filters[field])
            if field in ('longitude_range', 'latitude_range'):
                invalid = (~recoverable['Longitude_degE'].between(-180, 180)
                           & recoverable['Longitude_degE'].notna()) | (
                               ~recoverable['Latitude_degN'].between(-90, 90)
                               & recoverable['Latitude_degN'].notna())
                excluded &= ~invalid
        if excluded.any() and field in widened:
            blockers.append(field)
    if not blockers:
        return

    names = ', '.join(sorted(recoverable['reference'].unique()))
    st.warning(f'{names}: current filters exclude all {len(recoverable):,} observations '
               'that widening can recover.')
    labels = FILTER_REVIEW_LABELS
    with st.expander('Review filters to widen'):
        def describe(field, value):
            if field == 'selected_cruise':
                return ', '.join(value) if value == filters[field] else 'All available'
            if field == 'selected_months':
                return ', '.join(map(str, value))
            return f'{value[0]:.4g} to {value[1]:.4g}'

        for field in blockers:
            st.caption(f'{labels[field]}: {describe(field, filters[field])} → '
                       f'{describe(field, widened[field])}')
        choices = st.multiselect('Filters to widen', blockers, format_func=labels.__getitem__,
                                 key='mapping_widen_fields')
        if not choices:
            return
        forecast, actual_ranges = filter_review_preview(filters, bundled, mapped, choices)
        # A dependency between slider bounds can otherwise reset an unchecked
        # field. Require any such change to be selected explicitly.
        unchecked = [key for key in actual_ranges if key not in choices
                     and set(actual_ranges[key]) != set(filters[key])]
        if unchecked:
            st.info('Also select these filters to keep a valid range: '
                    + ', '.join(labels[key] for key in unchecked))
            return
        additions = 0 if forecast is None or forecast.empty else int(forecast['reference'].isin(targets).sum())
        after = {**filters, **{key: actual_ranges[key] for key in choices}}

        def widen():
            st.session_state['mapping_filter_review_undo'] = (source, filters, after)
            st.session_state['mapping_pending_filter_review'] = (source, after)
        st.button(f'Widen selected filters (+{additions:,} observations)', disabled=additions == 0,
                  key='mapping_confirm_widen', on_click=widen)


def clear_restored_settings():
    """Clear restored filters and JSON while retaining figure and upload settings.

    図とアップロードの設定を保持し、復元フィルターとJSONを解除する。
    """
    for key in list(st.session_state):
        if key.startswith('mapping_restore::'):
            st.session_state.pop(key, None)
    for key in ('mapping_restored_filters', 'mapping_restored_source', 'mapping_restore_generation',
                'mapping_seen_json', 'mapping_blocked_json', 'mapping_applied_json', 'mapping_pending_settings',
                'mapping_filter_review', 'mapping_filter_review_undo', 'mapping_pending_filter_review'):
        st.session_state.pop(key, None)
    st.session_state['mapping_settings_upload_generation'] = st.session_state.get('mapping_settings_upload_generation', 0) + 1


def render_settings_inspection(uploaded, app_version):
    """Check all inputs before scheduling a one-time restoration.

    全入力を確認してから、一度だけの復元を予約する。
    """
    file_key = f"mapping_settings_inspection::{st.session_state.get('mapping_settings_upload_generation', 0)}"
    with st.expander('Restore mapping settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        selected = st.file_uploader('Saved mapping settings', type=['json'], key=file_key)
        if selected is None:
            for key in ('mapping_seen_json', 'mapping_blocked_json', 'mapping_applied_json'):
                st.session_state.pop(key, None)
        else:
            token = None
            try:
                raw = selected.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('mapping_seen_json') != token:
                    st.session_state['mapping_seen_json'] = token
                    st.session_state.pop('mapping_blocked_json', None)
                def reject_constant(value):
                    raise ValueError('Non-finite values are not allowed.')
                snapshot = validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
                status = app_version_status(snapshot.get('app_version'), app_version)
                saved_code = snapshot.get('code_sha256')
                current_code = code_fingerprints() if saved_code is not None else None
                if status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                    st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                if status == 'missing' or saved_code is None or current_code is None:
                    st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                bundled = envgeo_utils.load_isotope_data(snapshot['source'])
                reason, _, _ = preview_saved_filter_rows(snapshot, bundled, uploaded)
                if reason:
                    st.session_state['mapping_blocked_json'] = token
                    st.warning(reason)
                    if st.session_state.get('mapping_restored_filters') is not None:
                        if snapshot['upload'] is not None and (uploaded is None or uploaded.empty):
                            st.info('Previous filters remain, but upload-dependent map settings and column assignments may have changed.')
                        else:
                            st.info('The selected JSON was not applied. Previous filters and map settings remain; they may have been changed since restoration.')
                elif st.session_state.get('mapping_blocked_json') == token:
                    st.info('Remove the selected JSON and select it again to restore its settings.')
                elif st.session_state.get('mapping_applied_json') != token:
                    st.session_state['mapping_applied_json'] = token
                    st.session_state['mapping_pending_settings'] = deepcopy(snapshot)
                    st.rerun()
                else:
                    st.success('Settings were applied once. You can edit the filters below.')
                    if 'exclude_nasa_x' not in snapshot['display']:
                        st.info('This JSON predates the NASA GISS (X) exclusion setting. '
                                'The default (On) was applied for contour interpolation. '
                                'You can change it in Static map controls.')
                    if 'exclude_land_crossings' not in snapshot['display']:
                        st.info('This JSON predates the land-crossing exclusion setting. '
                                'The default (On) was applied for contour interpolation. '
                                'You can change it in Static map controls.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
                if token is not None:
                    st.session_state['mapping_blocked_json'] = token
                st.error(f'Cannot read settings: {exc}')
                if st.session_state.get('mapping_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Previous filters and map settings remain; they may have been changed since restoration.')
        if st.session_state.get('mapping_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='mapping_clear_settings', on_click=clear_restored_settings)
