"""Validate a Vertical Section settings snapshot without applying it.

鉛直断面の設定を画面へ適用せずに検証する。
"""

import math
import re
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

import envgeo_user_data
import envgeo_utils
from envgeo_settings_compat import app_version_status, validate_uploaded_filename
from envgeo_ts_settings import FILTER_KEYS, fingerprint


FORMAT = 'envgeo-vertical-section-settings'
VERSION = 1
FILTER_REQUIRED = frozenset({'selected_dataset', 'selected_references', 'selected_cruise',
    'selected_months', 'year_range', 'longitude_range', 'latitude_range', 'depth_range',
    'salinity_range', 'd18o_range', 'temperature_range'})
ROLES = frozenset({'Longitude_degE', 'Latitude_degN', 'Depth_m', 'target'})
MARKER_KEYS = frozenset({'match_reference', 'color_mode', 'color', 'shape', 'size',
    'outline_width', 'opacity', 'outline_color'})
PARAMETERS = frozenset({'d18O', 'dD', 'd-excess', 'Salinity', 'Temperature_degC'})
DISPLAY_KEYS = frozenset({'target', 'corridor_km', 'show_corridor', 'include_unknown_month',
    'include_uploaded_interpolation', 'max_rows', 'resolution', 'smoothing', 'max_depth',
    'color_range', 'colormap', 'reverse_colormap', 'show_color_labels', 'show_line_labels',
    'contour_interval', 'figure_height', 'legend_position', 'isotope_style', 'map_style',
    'colorbar_thickness', 'colorbar_length', 'colorbar_font_size', 'colorbar_tick_count'})


def code_fingerprints():
    """Identify the directly related code / 関連コードの照合情報を記録する。"""
    paths = (Path(__file__), Path(__file__).parent / 'pages' / '53_Vertical_Section_Visualizer.py',
             Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def make_snapshot(source, bundled, uploaded, filters, geometry, bathymetry, display, state, app_version):
    """Capture settings and data identities without storing observations.

    元データを含めず、設定とデータの照合情報を記録する。
    """
    upload = None
    if uploaded is not None and not uploaded.empty:
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                       'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                       'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                       'outline_color': 'outline_color'}
        try:
            mapping = {role: state[f'vertical_section_uploaded_column_{column}']
                       for role, column in (('Longitude_degE', 'Longitude_degE'),
                                            ('Latitude_degN', 'Latitude_degN'), ('Depth_m', 'Depth_m'),
                                            ('target', display['target']))}
            marker = {name: state[f'vertical_section_uploaded_{suffix}'] for name, suffix in marker_keys.items()}
        except KeyError as exc:
            raise ValueError('Uploaded-data settings are incomplete.') from exc
        upload = {'fingerprint': fingerprint(uploaded), 'mapping': mapping, 'marker': marker}
    snapshot = {'format': FORMAT, 'version': VERSION, 'source': source,
                'fingerprint': fingerprint(bundled), 'upload': upload,
                'filters': {key: list(value) if isinstance(value, tuple) else deepcopy(value)
                            for key, value in filters.items()},
                'section': deepcopy(geometry), 'bathymetry': deepcopy(bathymetry),
                'display': deepcopy(display), 'app_version': app_version, 'code_sha256': code_fingerprints()}
    return validate(snapshot)


def _name(value):
    return isinstance(value, str) and 0 < len(value) <= 1000


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _choice(value, options):
    return isinstance(value, str) and value in options


def _number(value, low, high, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and low <= value <= high and (not integer or type(value) is int)
    except OverflowError:
        return False


def _range(value, name, low, high, *, equal=False):
    if (not isinstance(value, list) or len(value) != 2
            or any(not _number(v, low, high) for v in value)
            or (value[0] > value[1] if equal else value[0] >= value[1])):
        raise ValueError(f'Invalid {name} range.')


def _filters(filters):
    # Check shared filter values, not whether current data match them.
    # 共通フィルターの値を検証し、現在のデータとの照合は行わない。
    if not isinstance(filters, dict) or not FILTER_REQUIRED <= filters.keys() or set(filters) - FILTER_KEYS:
        raise ValueError('Saved filters are incomplete or unsupported.')
    envgeo_utils.validate_missing_filter_settings(filters)
    for key in ('show', 'apply_reference_filters', 'uploaded_dataset_mode', 'include_uploaded_dataset', 'apply_upload_geography'):
        if key in filters and type(filters[key]) is not bool:
            raise ValueError(f'Invalid filter {key}.')
    # This page always applies geographic filtering to uploaded rows and uses
    # the shared Dataset selector instead of separate overlay switches.
    # このページはアップロード行にも地理フィルターを適用し、Dataset欄で選択する。
    fixed = {'show': True, 'apply_reference_filters': False,
             'uploaded_dataset_mode': True, 'apply_upload_geography': True}
    if any(key in filters and filters[key] is not value for key, value in fixed.items()):
        raise ValueError('Unsupported Vertical Section upload filter setting.')
    for key in ('selected_dataset', 'selected_references', 'selected_cruise'):
        values = filters[key]
        if not isinstance(values, list) or any(isinstance(v, bool) or not isinstance(v, (str, int, float))
                or (isinstance(v, float) and not math.isfinite(v)) for v in values):
            raise ValueError(f'Invalid filter {key}.')
    if not isinstance(filters['selected_months'], list) or any(type(v) is not int or not 1 <= v <= 12 for v in filters['selected_months']):
        raise ValueError('Invalid filter selected_months.')
    if ('include_uploaded_dataset' in filters and filters['include_uploaded_dataset'] !=
            (envgeo_utils.UPLOADED_DATA_LABEL in filters['selected_dataset'])):
        raise ValueError('Uploaded dataset filter settings are inconsistent.')
    for key in FILTER_REQUIRED - {'selected_dataset', 'selected_references', 'selected_cruise', 'selected_months'}:
        _range(filters[key], key, -1e9, 1e9, equal=True)
    if 'area_filter_preset' in filters and not _choice(filters['area_filter_preset'], (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS)):
        raise ValueError('Invalid filter area preset.')
    if 'overlap_display_mode' in filters and not _choice(filters['overlap_display_mode'], (envgeo_utils.OVERLAP_DISPLAY_ALL, envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE, envgeo_utils.OVERLAP_DISPLAY_STRONG)):
        raise ValueError('Invalid overlap display mode.')


def _upload(upload):
    if upload is None:
        return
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
    if (type(marker['match_reference']) is not bool
            or not _choice(marker['color_mode'], ('Use current colorbar when possible', 'Fixed marker color'))
            or not _choice(marker['shape'], envgeo_user_data.MARKER_OPTIONS)
            or any(not isinstance(marker[k], str) or re.fullmatch(r'#[0-9a-fA-F]{6}', marker[k]) is None for k in ('color', 'outline_color'))
            or not _number(marker['size'], 10, 600, integer=True)
            or not _number(marker['outline_width'], 0, 5) or not _number(marker['opacity'], 0.1, 1)):
        raise ValueError('Invalid uploaded marker setting.')


def _section(section):
    if not isinstance(section, dict) or not _choice(section.get('mode'), ('A-B section', 'Axis-based')):
        raise ValueError('Invalid section mode.')
    if section['mode'] == 'Axis-based':
        if set(section) != {'mode', 'axis'} or not _choice(section['axis'], ('Longitude_degE', 'Latitude_degN', 'Distance_km')):
            raise ValueError('Invalid section axis.')
        return
    if set(section) != {'mode', 'input', 'vertices'} or not _choice(section['input'], ('Manual', 'Draw on map')):
        raise ValueError('Invalid A-B section settings.')
    vertices = section['vertices']
    if not isinstance(vertices, list) or not 2 <= len(vertices) <= 10000 or (section['input'] == 'Manual' and len(vertices) != 2):
        raise ValueError('An applied section line with valid vertices is required.')
    for vertex in vertices:
        if not isinstance(vertex, list) or len(vertex) != 2 or not _number(vertex[0], -90, 90) or not _number(vertex[1], -180, 180):
            raise ValueError('Invalid section vertex.')
    # The dateline endpoints -180 and 180 are the same longitude.
    # 日付変更線の-180度と180度は同一経度として判定する。
    for left, right in zip(vertices, vertices[1:]):
        if left[0] == right[0] and (left[1] - right[1]) % 360 == 0:
            raise ValueError('Consecutive section vertices must differ.')


def _bathymetry(bathy, section):
    if not isinstance(bathy, dict) or type(bathy.get('show')) is not bool:
        raise ValueError('Invalid bathymetry settings.')
    if not bathy['show']:
        if set(bathy) != {'show'}:
            raise ValueError('Hidden bathymetry settings are unsupported.')
        return
    if set(bathy) != {'show', 'source', 'bottom_fill_limit', 'fingerprint', 'file_type', 'dataset_id'}:
        raise ValueError('Bathymetry settings are incomplete or unsupported.')
    if not _choice(bathy['source'], ('Observed deepest samples', 'Built-in GEBCO', 'Upload bathymetry CSV/Excel')) or not _number(bathy['bottom_fill_limit'], 0, 1000):
        raise ValueError('Invalid bathymetry source or fill limit.')
    needs_file = section['mode'] == 'A-B section' and bathy['source'] == 'Upload bathymetry CSV/Excel'
    if (needs_file and not _hash(bathy['fingerprint'])) or (not needs_file and bathy['fingerprint'] is not None):
        raise ValueError('Invalid bathymetry fingerprint.')
    if (needs_file and not _choice(bathy['file_type'], ('csv', 'txt', 'xls', 'xlsx'))) or (not needs_file and bathy['file_type'] is not None):
        raise ValueError('Invalid bathymetry file type.')
    uses_gebco = section['mode'] == 'A-B section' and bathy['source'] == 'Built-in GEBCO'
    if (uses_gebco and not _name(bathy['dataset_id'])) or (not uses_gebco and bathy['dataset_id'] is not None):
        raise ValueError('Invalid built-in bathymetry identifier.')


def validate(settings):
    """Check the versioned format and values without mutation or data matching.

    保存形式と値を検証し、設定の変更・適用やデータ照合は行わない。
    """
    required = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'section', 'bathymetry', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(settings, dict) or not required <= settings.keys() or set(settings) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if settings['format'] != FORMAT or type(settings['version']) is not int or settings['version'] != VERSION:
        raise ValueError('This is not a supported Vertical Section settings file.')
    if not _choice(settings['source'], (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL)) or not _hash(settings['fingerprint']):
        raise ValueError('Invalid bundled-data information.')
    validate_uploaded_filename(settings)
    app_version_status(settings.get('app_version'), '')
    code = settings.get('code_sha256')
    if code is not None and (not isinstance(code, dict) or any(not _name(k) or not _hash(v) for k, v in code.items())):
        raise ValueError('Invalid code fingerprints.')
    if 'settings_prepared_at_utc' in settings and not _name(settings['settings_prepared_at_utc']):
        raise ValueError('Invalid preparation time.')
    _filters(settings['filters'])
    _upload(settings['upload'])
    _section(settings['section'])
    _bathymetry(settings['bathymetry'], settings['section'])
    display = settings['display']
    if not isinstance(display, dict) or set(display) != DISPLAY_KEYS:
        raise ValueError('Saved figure settings are incomplete or unsupported.')
    if not _choice(display['target'], PARAMETERS):
        raise ValueError('Invalid target parameter.')
    for key in ('show_corridor', 'include_unknown_month', 'include_uploaded_interpolation', 'reverse_colormap', 'show_color_labels', 'show_line_labels'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    if display['include_uploaded_interpolation'] and settings['upload'] is None:
        raise ValueError('Uploaded interpolation requires uploaded-data settings.')
    for key, low, high, integer in (('corridor_km', 1, 300, False), ('max_rows', 100, 10000, True),
            ('smoothing', 0, 5, False), ('max_depth', 10, 1e7, False), ('contour_interval', 0, 1e9, False),
            ('figure_height', 500, 1200, True), ('colorbar_thickness', 10, 40, True),
            ('colorbar_length', 40, 100, True), ('colorbar_font_size', 8, 20, True)):
        if not _number(display[key], low, high, integer=integer):
            raise ValueError(f'Invalid {key}.')
    if type(display['resolution']) is not int or display['resolution'] not in (30, 50, 70, 90, 110, 130, 150, 180):
        raise ValueError('Invalid resolution.')
    if type(display['colorbar_tick_count']) is not int or display['colorbar_tick_count'] not in (3, 4, 5, 6, 7, 8):
        raise ValueError('Invalid colorbar tick count.')
    _range(display['color_range'], 'color', -1e9, 1e9)
    if (not _choice(display['colormap'], envgeo_utils.get_plotly_colormap_options(display['target']))
            or not _choice(display['isotope_style'], envgeo_utils.ISOTOPE_LABEL_STYLES)
            or not _choice(display['map_style'], envgeo_utils.MAP_MODE_OPTIONS)
            or not _choice(display['legend_position'], ('Above', 'Below', 'Upper left', 'Upper right', 'Lower left', 'Lower right', 'None'))):
        raise ValueError('Invalid figure display option.')
    return settings


def bathymetry_fingerprint(file_bytes):
    """Identify the exact uploaded file bytes / 海底ファイルの内容を照合する。"""
    if not isinstance(file_bytes, bytes):
        raise ValueError('Bathymetry file contents must be bytes.')
    return sha256(file_bytes).hexdigest()


def _bathymetry_table_usable(file_bytes, file_type):
    """Check the columns and usable rows expected by the section page.

    断面ページで必要な列と有効行を、元ファイルを変更せず確認する。
    """
    try:
        data = BytesIO(file_bytes)
        frame = pd.read_csv(data) if file_type in ('csv', 'txt') else pd.read_excel(data)
        columns = {str(col).strip().lower(): col for col in frame.columns}
        choices = (('longitude_dege', 'longitude', 'lon', 'x'),
                   ('latitude_degn', 'latitude', 'lat', 'y'),
                   ('depth_m', 'water_depth', 'bathymetry_m', 'bathymetry', 'elevation_m', 'z'))
        selected = [next((columns[name] for name in names if name in columns), None) for names in choices]
        if any(col is None for col in selected):
            return False
        return not frame[selected].apply(pd.to_numeric, errors='coerce').dropna().empty
    except Exception:
        # Readers can raise engine-specific exceptions for malformed files.
        # 不正なファイルでは読込エンジン固有の例外も案内に変える。
        return False


def _gebco_available(path):
    """Check that the grid is readable and has the variables used by the page.

    ページが使う格子の読込と変数を確認する。測線上の有効値は別途確認する。
    """
    try:
        from scipy.io import netcdf_file
        with netcdf_file(str(path), 'r', mmap=False) as grid:
            lon = grid.variables['lon']
            lat = grid.variables['lat']
            height = grid.variables.get('Height', grid.variables.get('elevation'))
            if height is None or len(lon.shape) != 1 or len(lat.shape) != 1:
                return False
            if min(lon.shape[0], lat.shape[0]) < 2 or height.shape != (lat.shape[0], lon.shape[0]):
                return False
            float(lon[0]), float(lat[0]), float(height[0, 0])
        return True
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError):
        return False


def check_inputs(settings, bundled, uploaded, *, source, bathymetry_file=None, gebco_path=None):
    """Return a mismatch reason or None without changing settings or inputs.

    不一致の理由かNoneを返し、設定・入力データ・画面状態を変更しない。
    Frames are prepared before page-specific mapping and filtering. The caller
    supplies the actual built-in grid path and, if needed, the original upload.
    表はページ固有の列対応・フィルター前のもの。内蔵格子と元ファイルは呼出側が渡す。
    """
    validate(settings)
    suffix = ' Settings were not applied.'
    if source != settings['source']:
        return 'The current bundled data source differs from the saved source. Select the saved source.' + suffix
    if bundled is None or not isinstance(bundled, pd.DataFrame):
        return 'The saved bundled data are unavailable.' + suffix
    if 'Dataset' not in bundled.columns:
        return 'The saved bundled data do not contain the required Dataset column.' + suffix
    if fingerprint(bundled) != settings['fingerprint']:
        return 'The saved bundled data differ from the current data for the saved data source.' + suffix
    datasets = bundled['Dataset'].fillna('no_name').replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'}).tolist()
    missing = [str(value) for value in settings['filters']['selected_dataset']
               if value != envgeo_utils.UPLOADED_DATA_LABEL and value not in datasets]
    if missing:
        return 'Saved datasets are unavailable in the current bundled data: ' + ', '.join(missing) + '.' + suffix

    saved_upload = settings['upload']
    if uploaded is not None and not isinstance(uploaded, pd.DataFrame):
        return 'The current uploaded data could not be read.' + suffix
    has_upload = uploaded is not None and not uploaded.empty
    if saved_upload is None and has_upload:
        return 'These settings were saved without uploaded data. Clear shared uploaded data and select this JSON again.' + suffix
    if saved_upload is not None and not has_upload:
        return 'Load the original uploaded data and select this JSON again.' + suffix
    if saved_upload is not None:
        assigned = [value for value in saved_upload['mapping'].values() if value != envgeo_user_data.COLUMN_NOT_ASSIGNED]
        missing = list(dict.fromkeys(value for value in assigned if value not in uploaded.columns))
        if missing:
            return 'Saved uploaded-data columns are missing: ' + ', '.join(missing) + '. Load the original data and select this JSON again.' + suffix
        if fingerprint(uploaded) != saved_upload['fingerprint']:
            return 'Uploaded data differ from the saved data. Values, columns, column order, or row order may have changed. Load the original data and select this JSON again.' + suffix

    bathy = settings['bathymetry']
    if bathy['show'] and settings['section']['mode'] == 'A-B section':
        if bathy['source'] == 'Built-in GEBCO':
            if gebco_path is None:
                return 'The saved built-in bathymetry grid is unavailable.' + suffix
            try:
                path = Path(gebco_path)
                if path.name != bathy['dataset_id']:
                    return 'The built-in bathymetry grid differs from the saved grid.' + suffix
                if not path.is_file() or not _gebco_available(path):
                    return 'The saved built-in bathymetry grid is unavailable or unreadable.' + suffix
            except (TypeError, ValueError, OSError):
                return 'The saved built-in bathymetry grid is unavailable or unreadable.' + suffix
        elif bathy['source'] == 'Upload bathymetry CSV/Excel':
            if bathymetry_file is None:
                return ('Load the original bathymetry file in Figure controls: enable Show seafloor and select '
                        'Bathymetry source → Upload bathymetry CSV/Excel. Then select this JSON again.' + suffix)
            try:
                name = bathymetry_file.name
                raw = bathymetry_file.getvalue()
                extension = Path(name).suffix.lower().lstrip('.')
                if not isinstance(raw, bytes):
                    raise ValueError('Invalid file content.')
            except (AttributeError, TypeError, ValueError, OSError):
                return 'The uploaded bathymetry file could not be read.' + suffix
            if extension != bathy['file_type'] or bathymetry_fingerprint(raw) != bathy['fingerprint']:
                return 'The uploaded bathymetry file differs from the saved file. Load the original file and select this JSON again.' + suffix
            if not _bathymetry_table_usable(raw, extension):
                return 'The saved bathymetry file is unreadable or lacks usable longitude, latitude, and depth rows.' + suffix
    return None


def preview_saved_filter_rows(settings, bundled, uploaded, *, source, bathymetry_file=None, gebco_path=None):
    """Preview saved column assignments and shared filtering without applying them.

    保存した列対応と共通フィルターを試算し、画面や入力データは変更しない。
    Section geometry and dynamic widget limits are checked separately later.
    測線や入力部品の動的な範囲は後の段階で別途確認する。
    """
    reason = check_inputs(settings, bundled, uploaded, source=source,
                          bathymetry_file=bathymetry_file, gebco_path=gebco_path)
    if reason:
        return reason, None, None
    mapped = None
    if settings['upload'] is not None:
        target = settings['display']['target']
        roles = ('Longitude_degE', 'Latitude_degN', 'Depth_m', target)
        saved_mapping = settings['upload']['mapping']
        assignments = {role: saved_mapping['target' if role == target else role] for role in roles}
        if envgeo_user_data.COLUMN_NOT_ASSIGNED in assignments.values():
            # The column panel drops every required role if any is unassigned.
            # 必須列が未割当の場合、列対応欄と同様に必須列を全て除く。
            mapped = envgeo_user_data._without_required_roles(uploaded.copy(), roles)
        else:
            mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
    # Reuse the shared preview already compared with other page sidebars.
    # 他ページの共通サイドバーと照合済みの試算を再利用する。
    from envgeo_custom_plot_settings import preview_filter_rows
    reason, reference, user = preview_filter_rows(settings['filters'], bundled, mapped)
    if reason is None and reference.empty and user.empty:
        # The final temperature filter can also remove the last row.
        # 最後の水温フィルターで0件になる場合も、適用前に拒否する。
        return 'The saved filters select no data. Settings were not applied.', reference, user
    return reason, reference, user
