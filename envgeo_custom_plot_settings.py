"""Validate Custom Parameter Plot settings before any data or state changes.

任意パラメーター図の設定を、データ照合や状態変更の前に検証する。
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
from envgeo_ts_settings import FILTER_KEYS


# Snapshot schema / 保存形式
FORMAT = 'envgeo-custom-plot-settings'
VERSION = 1
FILTER_REQUIRED = frozenset({'selected_dataset', 'selected_references', 'selected_cruise',
    'selected_months', 'year_range', 'longitude_range', 'latitude_range', 'depth_range',
    'salinity_range', 'd18o_range', 'temperature_range'})
MAPPING_ROLES = frozenset({'Longitude_degE', 'Latitude_degN', 'Depth_m',
    'Temperature_degC', 'Salinity', 'd18O', 'dD'})
MARKER_KEYS = frozenset({'match_reference', 'color_mode', 'color', 'shape', 'size',
    'outline_width', 'opacity', 'outline_color'})
DISPLAY_KEYS = frozenset({'x', 'y', 'color_by', 'size_by', 'x_range', 'y_range',
    'show_background', 'show_title', 'show_legend', 'show_regression',
    'show_regression_statistics', 'regression_color', 'background_regression_color',
    'regression_style', 'background_regression_style', 'marker_size', 'marker_outline',
    'size_contrast', 'marker_alpha', 'isotope_style', 'figure_width', 'figure_height',
    'tick_font_size', 'label_font_size', 'legend_font_size', 'legend_position',
    'x_tick_count', 'y_tick_count', 'map_style'})
COLOR_KEYS = frozenset({'colormap', 'reverse_colormap', 'color_range', 'show_upload_missing_color'})


# Structural validation / 構造と値の検証
def _number(value, low, high, integer=False):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and low <= value <= high
            and (not integer or type(value) is int))


def _range(value, label):
    if (not isinstance(value, list) or len(value) != 2
            or any(not _number(item, -1e9, 1e9) for item in value)
            or value[0] >= value[1]):
        raise ValueError(f'Invalid {label} range.')


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _name(value):
    return isinstance(value, str) and bool(value) and len(value) <= 1000


def _color(value):
    return isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None


def validate(snapshot):
    """Validate a snapshot without loading data or changing session state.

    データを読み込まず、セッション状態を変更せずに設定を検証する。
    Column availability and data fingerprints are checked separately at restore time.
    列の存在とデータ照合は復元時の別処理で確認する。
    """
    required = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(snapshot, dict) or not required <= snapshot.keys() or set(snapshot) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if snapshot['format'] != FORMAT or type(snapshot['version']) is not int or snapshot['version'] != VERSION:
        raise ValueError('This is not a supported Custom Parameter Plot settings file.')
    validate_uploaded_filename(snapshot)
    app_version_status(snapshot.get('app_version'), '')
    if snapshot['source'] not in (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
        raise ValueError('Invalid data source.')
    if not _hash(snapshot['fingerprint']):
        raise ValueError('Invalid bundled-data fingerprint.')
    code = snapshot.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not _name(key) or not _hash(value) for key, value in code.items())):
        raise ValueError('Invalid code fingerprints.')
    if 'settings_prepared_at_utc' in snapshot and not _name(snapshot['settings_prepared_at_utc']):
        raise ValueError('Invalid preparation time.')

    filters = snapshot['filters']
    if not isinstance(filters, dict) or not FILTER_REQUIRED <= filters.keys() or set(filters) - FILTER_KEYS:
        raise ValueError('Saved filters are incomplete or unsupported.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and type(filters[key]) is not bool:
            raise ValueError(f'Invalid filter {key}.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        values = filters[key]
        if not isinstance(values, list) or any(not isinstance(v, (str, int, float)) or isinstance(v, bool) or (isinstance(v, float) and not math.isfinite(v)) for v in values):
            raise ValueError(f'Invalid filter {key}.')
    months = filters['selected_months']
    if not isinstance(months, list) or any(type(v) is not int or not 1 <= v <= 12 for v in months):
        raise ValueError('Invalid filter selected_months.')
    for key in FILTER_REQUIRED - {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months'}:
        values = filters[key]
        if not isinstance(values, list) or len(values) != 2 or any(not _number(v, -1e9, 1e9) for v in values) or values[0] > values[1]:
            raise ValueError(f'Invalid filter {key}.')
    if 'overlap_display_mode' in filters and filters['overlap_display_mode'] not in (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG):
        raise ValueError('Invalid overlap display mode.')
    if 'area_filter_preset' in filters and filters['area_filter_preset'] not in (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS):
        raise ValueError('Invalid area selection.')

    upload = snapshot['upload']
    if upload is not None:
        if not isinstance(upload, dict) or set(upload) != {'fingerprint', 'mapping', 'marker'} or not _hash(upload['fingerprint']):
            raise ValueError('Invalid uploaded-data information.')
        mapping = upload['mapping']
        if not isinstance(mapping, dict) or set(mapping) != MAPPING_ROLES or any(not _name(v) for v in mapping.values()):
            raise ValueError('Invalid uploaded-data column assignments.')
        assigned = [value for value in mapping.values() if value != envgeo_user_data.COLUMN_NOT_ASSIGNED]
        if len(assigned) != len(set(assigned)):
            raise ValueError('Uploaded-data column assignments are duplicated.')
        marker = upload['marker']
        if not isinstance(marker, dict) or set(marker) != MARKER_KEYS:
            raise ValueError('Uploaded marker settings are incomplete or unsupported.')
        if (type(marker['match_reference']) is not bool or marker['color_mode'] not in ('Use current colorbar when possible', 'Fixed marker color')
                or not isinstance(marker['shape'], str) or marker['shape'] not in envgeo_user_data.MARKER_OPTIONS
                or not _color(marker['color']) or not _color(marker['outline_color'])
                or not _number(marker['size'], 10, 600, True) or not _number(marker['outline_width'], 0, 5)
                or not _number(marker['opacity'], 0.1, 1)):
            raise ValueError('Invalid uploaded marker setting.')

    display = snapshot['display']
    if not isinstance(display, dict) or not DISPLAY_KEYS <= display.keys() or set(display) - DISPLAY_KEYS - COLOR_KEYS:
        raise ValueError('Saved figure settings are incomplete or unsupported.')
    for key in ('x', 'y', 'color_by', 'size_by'):
        if not _name(display[key]):
            raise ValueError(f'Invalid {key} parameter.')
    for key in ('x_range', 'y_range'):
        _range(display[key], key)
    for key in ('show_background', 'show_title', 'show_legend', 'show_regression', 'show_regression_statistics'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    for key in ('regression_color', 'background_regression_color'):
        if not _color(display[key]):
            raise ValueError(f'Invalid {key}.')
    for key in ('regression_style', 'background_regression_style'):
        if display[key] not in ('Solid', 'Dashed', 'Dotted', 'Dash-dot'):
            raise ValueError(f'Invalid {key}.')
    bounds = {'marker_size': (5, 300, True), 'marker_outline': (0, 5, False),
        'size_contrast': (1, 20, False), 'marker_alpha': (0.05, 1, False),
        'figure_width': (4, 24, True), 'figure_height': (4, 24, True),
        'tick_font_size': (6, 32, True), 'label_font_size': (6, 32, True),
        'legend_font_size': (6, 32, True), 'x_tick_count': (3, 30, True), 'y_tick_count': (3, 30, True)}
    for key, (low, high, integer) in bounds.items():
        if not _number(display[key], low, high, integer):
            raise ValueError(f'Invalid {key}.')
    if display['size_by'] != 'Fixed size' and display['size_contrast'] < 1.5:
        raise ValueError('Invalid size contrast.')
    if (display['isotope_style'] not in envgeo_utils.ISOTOPE_LABEL_STYLES
            or display['legend_position'] not in ('Upper left', 'Upper right', 'Lower left', 'Lower right', 'Outside below')
            or display['map_style'] not in envgeo_utils.MAP_MODE_OPTIONS):
        raise ValueError('Invalid figure option.')
    if display['color_by'] == 'Single color':
        if set(display) & COLOR_KEYS:
            raise ValueError('Unexpected color settings for single color.')
    else:
        if not COLOR_KEYS <= display.keys():
            raise ValueError('Saved color settings are incomplete.')
        if (not isinstance(display['colormap'], str)
                or display['colormap'] not in envgeo_utils.get_plotly_colormap_options(display['color_by'])):
            raise ValueError('Invalid colormap.')
        if type(display['reverse_colormap']) is not bool or type(display['show_upload_missing_color']) is not bool:
            raise ValueError('Invalid color display option.')
        _range(display['color_range'], 'color')
    return snapshot


# Input matching before applying settings / 設定適用前の入力データ照合
def fingerprint(frame):
    """Identify the table, column order and row order / 表の内容・列順・行順を照合する。"""
    return sha256(frame.to_csv(index=False, lineterminator='\n').encode('utf-8')).hexdigest()


def code_fingerprints():
    """Identify the page and its directly related code / ページと直接関連するコードを照合する。"""
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '35_Custom_Parameter_Plot.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def make_snapshot(source, bundled, uploaded, filters, display, state, app_version):
    """Capture data identity, assignments and settings, without original data.

    元データを含めず、照合値・列の対応付け・現在の設定を記録する。
    """
    upload = None
    if uploaded is not None and not uploaded.empty:
        marker_keys = {
            'match_reference': 'match_reference', 'color_mode': 'color_mode',
            'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
            'outline_width': 'outline_width', 'opacity': 'marker_opacity',
            'outline_color': 'outline_color',
        }
        try:
            mapping = {role: state[f'custom_plot_uploaded_column_{role}'] for role in MAPPING_ROLES}
            marker = {name: state[f'custom_plot_uploaded_{suffix}'] for name, suffix in marker_keys.items()}
        except KeyError as exc:
            raise ValueError('Uploaded-data settings are incomplete.') from exc
        upload = {'fingerprint': fingerprint(uploaded), 'mapping': mapping, 'marker': marker}
    result = {'format': FORMAT, 'version': VERSION, 'source': source,
              'fingerprint': fingerprint(bundled), 'upload': upload,
              'app_version': app_version, 'filters': deepcopy(filters), 'display': deepcopy(display)}
    # Filter widgets return tuples; JSON arrays are the versioned format.
    # フィルター部品のタプルは保存形式の配列に変換する。
    result['filters'] = {key: list(value) if isinstance(value, tuple) else value
                         for key, value in result['filters'].items()}
    return validate(result)


def check_inputs(snapshot, bundled, uploaded):
    """Check saved inputs without applying settings; return a reason or None.

    The bundled frame is the unfiltered saved source; uploaded is the original
    shared upload before page-specific mapping or filtering. The caller must
    then check the candidate columns against the saved-filter result using
    check_selected_columns before scheduling any restore.
    同梱データは保存時のソースの絞り込み前、アップロードは列対応前の共有データ。
    続けて保存フィルター適用後の候補を確認し、両方が成功してから復元する。
    """
    validate(snapshot)
    upload = snapshot['upload']
    has_upload = uploaded is not None and not uploaded.empty
    if upload is None and has_upload:
        return ('These settings were saved without uploaded data. Clear shared uploaded data '
                'and select this JSON again. Settings were not applied.')
    if upload is not None and not has_upload:
        return ('These settings require the original uploaded data. Removing the upload may reset '
                'axes, colors, sizes and column assignments that use uploaded columns. '
                'Reload the original uploaded data, then remove and select this JSON again. '
                'Settings were not applied.')
    if upload is not None:
        missing = list(dict.fromkeys(value for value in upload['mapping'].values()
            if value != envgeo_user_data.COLUMN_NOT_ASSIGNED and value not in uploaded.columns))
        if missing:
            return ('Saved uploaded-data columns for assignments are missing: '
                    + ', '.join(missing) + '. Load the original data and select this JSON again. '
                    'Settings were not applied.')
        if fingerprint(uploaded) != upload['fingerprint']:
            return ('Uploaded data differ from the saved data. Values, columns, column order, '
                    'or row order may have changed. Load the original data and select this JSON '
                    'again. Settings were not applied.')
    if bundled is None or fingerprint(bundled) != snapshot['fingerprint']:
        return ('The saved bundled data differ from the current data for the saved data source. '
                'Settings were not applied.')
    if 'Dataset' not in bundled.columns:
        return 'The saved bundled data do not contain the required Dataset column. Settings were not applied.'
    datasets = bundled['Dataset'].fillna('no_name').replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'}).tolist()
    missing = [value for value in snapshot['filters']['selected_dataset']
               if value != envgeo_utils.UPLOADED_DATA_LABEL and value not in datasets]
    if missing:
        return ('Saved datasets are unavailable in the current bundled data: '
                + ', '.join(map(str, missing)) + '. Settings were not applied.')
    return None


def check_selected_columns(snapshot, filtered_reference, filtered_uploaded):
    """Check plot choices using the same filtered, mapped frames as the page.

    保存されたフィルターと列対応を適用した一時データで描画項目を確認する。
    This function does not apply filters or modify either frame or session state.
    フィルター自体は適用せず、データやセッション状態を変更しない。
    """
    validate(snapshot)
    excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
                envgeo_utils.OVERLAP_SOURCE_COLUMN, envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN}
    options = set()
    for frame in (filtered_reference, filtered_uploaded):
        if frame is None or frame.empty:
            continue
        for column in frame.columns:
            if column not in excluded and pd.to_numeric(frame[column], errors='coerce').notna().any():
                options.add(column)
    if len(options) < 2:
        return ('The saved filters leave fewer than two numeric parameters available. '
                'Settings were not applied.')
    display = snapshot['display']
    roles = (('X axis', 'x', None), ('Y axis', 'y', None),
             ('Color parameter', 'color_by', 'Single color'), ('Size by', 'size_by', 'Fixed size'))
    missing = [(label, display[key]) for label, key, sentinel in roles
               if display[key] != sentinel and display[key] not in options]
    if missing:
        details = '; '.join(f'{label}: {name}' for label, name in missing)
        return ('Saved numeric columns are unavailable after applying the saved filters '
                f'and column assignments ({details}). Check the original data. Settings were not applied.')
    return None


def preview_saved_filter_rows(snapshot, bundled, uploaded):
    """Preview filtering on copies; this does not apply or restore any widgets.

    保存条件による絞り込みをコピー上で試算し、入力と画面の状態は変更しない。
    This preview must be checked against the shared sidebar before UI use.
    画面に組み込む前に共通サイドバーとの一致を確認する必要がある。
    """
    reason = check_inputs(snapshot, bundled, uploaded)
    if reason:
        return reason, None, None
    filters = snapshot['filters']
    if snapshot['upload'] is None:
        mapped = None
    else:
        assignments = {target: source for target, source in snapshot['upload']['mapping'].items()
                       if source != envgeo_user_data.COLUMN_NOT_ASSIGNED}
        mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
    reason, reference, upload = preview_filter_rows(filters, bundled, mapped)
    if reason:
        return reason, reference, upload
    return check_selected_columns(snapshot, reference, upload), reference, upload


def preview_filter_rows(filters, bundled, mapped, effective_ranges=None, *, initial_depth_range=None,
                        widen_fields=()):
    """Preview shared sidebar filters on prepared inputs without changing them.

    整形済みデータで共通フィルターを試算し、入力は変更しない。
    Optionally preview one-time widening and report the effective widget values.
    一度だけ条件を広げた場合の試算と、実際に使われる入力値の取得が可能。
    """
    frame = envgeo_utils.combine_reference_and_uploaded_for_filtering(bundled, mapped)
    frame = frame.copy()
    required = ('Dataset', 'Transect', 'Year', 'Month', 'Longitude_degE', 'Latitude_degN',
                'Depth_m', 'Salinity', 'd18O', 'Temperature_degC')
    missing = [key for key in required if key not in frame.columns]
    if missing:
        return ('Required data columns are missing: ' + ', '.join(missing) + '. Settings were not applied.'), None, None
    lon = pd.to_numeric(frame['Longitude_degE'], errors='coerce')
    valid = lon.between(-360, 360)
    frame.loc[valid, 'Longitude_degE'] = envgeo_utils.normalize_longitude_deg(lon[valid])
    frame, _ = envgeo_utils.filter_bundled_overlap_display_rows(
        frame, filters.get('overlap_display_mode', envgeo_utils.OVERLAP_DISPLAY_ALL))
    for column, fallback in (('Dataset', 'no_name'), ('reference', 'No reference recorded'), ('Transect', 'no_name')):
        if column not in frame.columns:
            frame[column] = fallback
        frame[column] = frame[column].fillna(fallback).replace({'nan': fallback, 'None': fallback, '': fallback})
    follow_data = set(widen_fields)
    for column, key in (('Dataset', 'selected_dataset'), ('reference', 'selected_references'), ('Transect', 'selected_cruise')):
        if key not in follow_data:
            frame = frame.loc[frame[column].isin(filters[key])].copy()
    if effective_ranges is not None:
        effective_ranges['selected_cruise'] = (frame['Transect'].unique().tolist()
                                               if 'selected_cruise' in follow_data else filters['selected_cruise'])
    def numeric(column):
        return pd.to_numeric(frame[column], errors='coerce').replace([float('inf'), float('-inf')], float('nan'))
    def restored_range(key, default, minimum, maximum):
        """Use the sidebar's fallback when saved bounds exceed widget limits.

        保存範囲が入力部品の範囲外ならサイドバーと同じ既定値を使う。
        """
        if key in follow_data:
            return default if key == 'd18o_range' and key in widen_fields else (minimum, maximum)
        low, high = filters[key]
        if low > high or low < minimum or high > maximum:
            return default
        return (type(minimum)(low), type(maximum)(high))

    def apply_range(column, value_range, bypass=False):
        nonlocal frame
        values = numeric(column)
        frame = frame.loc[values.between(*value_range) | values.isna() | bypass].copy()
    years = numeric('Year').dropna()
    if years.empty:
        year_range = (0, 0)
    else:
        year_min, year_max = int(years.min()), int(years.max())
        minimum = year_min - 1 if year_min == year_max else year_min
        maximum = year_max + 1 if year_min == year_max else year_max
        year_range = restored_range('year_range', (year_min, year_max), minimum, maximum)
    apply_range('Year', year_range)
    months = numeric('Month')
    months_selected = range(1, 13) if 'selected_months' in follow_data else filters['selected_months']
    if effective_ranges is not None:
        effective_ranges.update(year_range=year_range, selected_months=list(months_selected))
    frame = frame.loc[months.isin(months_selected) | months.isna()].copy()
    if frame.empty:
        return 'The saved filters select no data. Settings were not applied.', frame, frame.copy()
    lon, lat = numeric('Longitude_degE'), numeric('Latitude_degN')
    lon_values = lon.dropna().loc[lambda values: values.between(-180, 180)]
    lat_values = lat.dropna().loc[lambda values: values.between(-90, 90)]
    lon_min, lon_max = (-180, 180) if lon_values.empty else (math.floor(lon_values.min()), math.ceil(lon_values.max()))
    lat_min, lat_max = (-90, 90) if lat_values.empty else (math.floor(lat_values.min()), math.ceil(lat_values.max()))
    if lon_min == lon_max:
        lon_max, lon_min = (lon_max + 1, lon_min) if lon_max < 180 else (lon_max, lon_min - 1)
    if lat_min == lat_max:
        lat_max, lat_min = (lat_max + 1, lat_min) if lat_max < 90 else (lat_max, lat_min - 1)
    invalid = (lon.notna() & ~lon.between(-180, 180)) | (lat.notna() & ~lat.between(-90, 90))
    upload_ranges = filters.get('upload_spatial_ranges')
    bypass = (frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL)
              if upload_ranges is not None or not filters.get('apply_upload_geography', True) else False)
    preset = filters.get('area_filter_preset', envgeo_utils.AREA_FILTER_MANUAL)
    defaults = envgeo_utils.area_filter_bounds(preset, lon_min, lon_max, lat_min, lat_max)
    default_lon = (math.floor(defaults[0]), math.ceil(defaults[1]))
    default_lat = (math.floor(defaults[2]), math.ceil(defaults[3]))
    lon_range = restored_range('longitude_range', default_lon, lon_min, lon_max)
    lat_range = restored_range('latitude_range', default_lat, lat_min, lat_max)
    if effective_ranges is not None:
        effective_ranges.update(longitude_range=lon_range, latitude_range=lat_range)
    lon_mask = pd.Series(True, index=frame.index)
    if not envgeo_utils.region_preset_crosses_dateline(preset):
        lon_mask &= lon.between(*lon_range)
    if preset != envgeo_utils.AREA_FILTER_MANUAL:
        lon_mask &= envgeo_utils.region_preset_longitude_mask(lon, preset)
    lat_mask = lat.between(*lat_range)
    if preset != envgeo_utils.AREA_FILTER_MANUAL:
        _, _, low, high = envgeo_utils.MAP_REGION_PRESETS[preset]['bounds']
        lat_mask &= lat.between(low, high)
    frame = frame.loc[(lon_mask | lon.isna() | invalid | bypass) &
                      (lat_mask | lat.isna() | invalid | bypass)].copy()
    for column, key in (('Depth_m', 'depth_range'), ('Salinity', 'salinity_range'),
                        ('d18O', 'd18o_range'), ('Temperature_degC', 'temperature_range')):
        if frame.empty:
            return 'The saved filters select no data. Settings were not applied.', frame, frame.copy()
        values = numeric(column).dropna()
        if key == 'depth_range':
            default, low, maximum = envgeo_utils.water_depth_slider_limits(values, initial_depth_range)
            bounds = (low, maximum)
        elif key == 'salinity_range':
            low, high = (0, 0) if values.empty else (math.floor(values.min()), math.ceil(values.max()))
            maximum = high + 1 if low == high else high
            default = (low, maximum) if low == high else ((low, high) if low > 0 else (0, high))
            bounds = (low, maximum)
        elif key == 'd18o_range':
            low, high = (-10.0, 10.0) if values.empty else (math.floor(values.min() * 10) / 10, math.ceil(values.max() * 10) / 10)
            default, bounds = (float(low), float(high)), (float(low - 2), float(high + 2))
        else:
            low, high = (0.0, 40.0) if values.empty else (float(values.min()), float(values.max()))
            if low == high:
                low, high = low - 0.1, high + 0.1
            default, bounds = (low, high), (low, high)
        selected_range = restored_range(key, default, *bounds)
        if effective_ranges is not None:
            effective_ranges[key] = selected_range
        if key == 'depth_range' and upload_ranges is not None:
            upload_mask = frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL)
            apply_range(column, selected_range, bypass=upload_mask)
            reasons = envgeo_utils.upload_spatial_filter_reasons(frame.loc[upload_mask.loc[frame.index]], filters)
            frame = frame.drop(index=reasons.index[reasons.ne("")])
        else:
            apply_range(column, selected_range)
    if filters.get('missing_value_policy') == envgeo_utils.MISSING_FILTER_REQUIRE:
        fields = filters.get('missing_value_fields', envgeo_utils.MISSING_FILTER_FIELDS)
        frame = frame.loc[~envgeo_utils.missing_filter_flags(frame, fields).any(axis=1)].copy()
        if frame.empty:
            return 'The saved filters select no data. Settings were not applied.', frame, frame.copy()
    reference, upload = envgeo_utils.split_uploaded_rows(frame, envgeo_utils.UPLOADED_DATA_LABEL)
    return None, reference, upload


def prepare_restore(snapshot, bundled, uploaded):
    """Return an isolated restore plan only after all input checks pass.

    全ての入力検証に成功した場合のみ、独立した復元用設定を返す。
    No widgets or session state are changed by this function.
    入力部品やセッション状態は変更しない。
    """
    reason, _, _ = preview_saved_filter_rows(snapshot, bundled, uploaded)
    if reason is not None:
        return None, reason
    return deepcopy(snapshot), None


# Restore before rendering widgets / 入力部品を作る前に復元
def apply_pending():
    """Apply one validated plan before widgets exist / 検証済み設定を部品作成前に一度だけ適用する。"""
    saved = st.session_state.pop('custom_plot_pending_settings', None)
    if saved is None:
        return
    display = saved['display']
    st.session_state['custom_plot_source'] = saved['source']
    st.session_state['custom_plot_restored_filters'] = saved['filters']
    st.session_state['custom_plot_restored_source'] = saved['source']
    st.session_state['custom_plot_restore_generation'] = st.session_state.get('custom_plot_restore_generation', 0) + 1
    for key, value in display.items():
        st.session_state[f'custom_cfg_{key}'] = value
    for field, suffix in (('x', 'x_axis'), ('y', 'y_axis'), ('color_by', 'color_by'), ('size_by', 'size_by')):
        st.session_state[f'custom_plot_{suffix}::saved'] = display[field]
        st.session_state[f'custom_plot_{suffix}'] = display[field]
    st.session_state['custom_plot_map_style_auto'] = display['map_style']
    st.session_state['custom_plot_isotope_label_style'] = display['isotope_style']
    st.session_state['custom_regression_color'] = display['regression_color']
    st.session_state['custom_background_regression_color'] = display['background_regression_color']
    st.session_state['custom_regression_line_style'] = display['regression_style']
    st.session_state['custom_background_regression_line_style'] = display['background_regression_style']
    if display['color_by'] != 'Single color':
        color = display['color_by']
        st.session_state[f'custom_plot_colormap::{color}'] = display['colormap']
        st.session_state[f'custom_plot_show_upload_missing::{color}'] = display['show_upload_missing_color']
        st.session_state['custom_plot_reverse_colormap'] = display['reverse_colormap']
    st.session_state['custom_plot_pending_ranges'] = {key: display[key] for key in ('x_range', 'y_range', 'color_range') if key in display}
    if saved['upload'] is not None:
        for role, source in saved['upload']['mapping'].items():
            st.session_state[f'custom_plot_uploaded_column_{role}'] = source
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode', 'color': 'marker_color',
            'shape': 'marker_shape', 'size': 'marker_size', 'outline_width': 'outline_width',
            'opacity': 'marker_opacity', 'outline_color': 'outline_color'}
        for name, suffix in marker_keys.items():
            st.session_state[f'custom_plot_uploaded_{suffix}'] = saved['upload']['marker'][name]


# Clear restored filters / 復元したフィルターの解除
def clear_restored_settings():
    """Clear restored filters and JSON, keeping the figure and shared upload.

    図の設定と共有アップロードを保持し、復元フィルターとJSONを解除する。
    """
    current_ranges = deepcopy(st.session_state.get('custom_plot_current_ranges', {}))
    for key in list(st.session_state):
        if key.startswith('custom_plot_restore::'):
            st.session_state.pop(key, None)
    for key in ('custom_plot_restored_filters', 'custom_plot_restored_source',
                'custom_plot_restore_generation', 'custom_plot_seen_json',
                'custom_plot_blocked_json', 'custom_plot_applied_json',
                'custom_plot_pending_settings', 'custom_plot_pending_ranges'):
        st.session_state.pop(key, None)
    st.session_state['custom_plot_settings_upload_generation'] = st.session_state.get('custom_plot_settings_upload_generation', 0) + 1
    if current_ranges:
        st.session_state['custom_plot_pending_ranges'] = current_ranges


def _render_clear_button():
    """Keep the clear control available while restored filters remain.

    復元フィルターが残る間は解除ボタンを表示する。
    """
    if st.session_state.get('custom_plot_restored_filters') is not None:
        st.button('Clear restored filters and selected JSON', key='custom_plot_clear_settings',
                  on_click=clear_restored_settings)


# Read and validate before scheduling restoration / 検証後に復元を予約
def render_settings_inspection(uploaded, app_version):
    """Validate then restore once / 検証後に一度だけ復元する。"""
    file_key = f"custom_plot_settings_inspection::{st.session_state.get('custom_plot_settings_upload_generation', 0)}"
    with st.expander('Restore custom settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        selected = st.file_uploader('Saved custom plot settings', type=['json'], key=file_key)
        if selected is None:
            st.session_state.pop('custom_plot_seen_json', None)
            st.session_state.pop('custom_plot_blocked_json', None)
            st.session_state.pop('custom_plot_applied_json', None)
            _render_clear_button()
            return
        token = None
        try:
            raw = selected.getvalue()
            if len(raw) > 1_000_000:
                raise ValueError('The settings file is too large.')
            token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
            if st.session_state.get('custom_plot_seen_json') != token:
                st.session_state['custom_plot_seen_json'] = token
                st.session_state.pop('custom_plot_blocked_json', None)
            def reject_constant(value):
                raise ValueError('Non-finite values are not allowed.')
            snapshot = validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
            version_status = app_version_status(snapshot.get('app_version'), app_version)
            saved_code = snapshot.get('code_sha256')
            current_code = code_fingerprints() if saved_code is not None else None
            if version_status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
            if version_status == 'missing' or saved_code is None or current_code is None:
                st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
            bundled = envgeo_utils.load_isotope_data(snapshot['source'])
            plan, reason = prepare_restore(snapshot, bundled, uploaded)
            if reason:
                st.session_state['custom_plot_blocked_json'] = token
                st.warning(reason)
                if st.session_state.get('custom_plot_restored_filters') is not None:
                    st.info('The selected JSON was not applied. Previous filters remain; figure settings may have changed since restoration. Review the current settings.')
            elif st.session_state.get('custom_plot_blocked_json') == token:
                st.info('Remove the selected JSON and select it again to restore its settings.')
            elif plan is not None:
                if st.session_state.get('custom_plot_applied_json') != token:
                    st.session_state['custom_plot_applied_json'] = token
                    st.session_state['custom_plot_pending_settings'] = plan
                    st.rerun()
                st.success('The saved input data match. Settings were applied once; current filters and figure settings are not compared.')
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
            if token is not None:
                st.session_state['custom_plot_blocked_json'] = token
            st.error(f'Cannot read settings: {exc}')
            if st.session_state.get('custom_plot_restored_filters') is not None:
                st.info('The selected JSON was not applied. Previous filters remain; figure settings may have changed since restoration. Review the current settings.')
        _render_clear_button()
