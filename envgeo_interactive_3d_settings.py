"""Validate interactive 3D/4D settings without applying them.

インタラクティブ3D/4D設定を、画面に適用せず検証する。
"""

import copy
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import envgeo_interactive_2d_settings as common
import envgeo_user_data
import envgeo_utils
from envgeo_ts_settings import fingerprint
from envgeo_settings_compat import app_version_status

# Stable identifiers and view-specific axes / 保存形式と図ごとの軸
FORMAT = 'envgeo-interactive-3d-settings'
VERSION = 1
STANDARD_AXES = {
    'fig1': ('Salinity', 'd18O', 'Depth_m'),
    'fig2': ('Salinity', 'Temperature_degC', 'Depth_m'),
    **{f'fig{i}': ('Longitude_degE', 'Latitude_degN', 'Depth_m') for i in range(3, 7)},
}
CUSTOM_MODES = {'salinity_d18o', 'ts', 'map_depth', 'full'}
UPLOAD_ROLES = {'Longitude_degE', 'Latitude_degN', 'Depth_m'}
MARKERS = {'Diamond', 'Circle', 'Square', 'X'}
DISPLAY_KEYS = {'view', 'axes', 'color_parameter', 'colormap', 'reverse_colormap',
                'show_reference_missing_color', 'show_uploaded_missing_color',
                'marker_size', 'isotope_style', 'map_style', 'color_range_3d', 'color_range_map'}


# Snapshot metadata and input fingerprints / 保存時の照合情報と入力データ
def code_fingerprints():
    """Identify relevant source files / 関連するコードの照合値を取得する。"""
    root = Path(__file__).parent
    paths = (Path(__file__), root / 'pages' / '04_[Interactive]_3D_4D_Visualizer.py',
             Path(common.__file__), Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    try:
        return {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    except OSError:
        return None


def make_snapshot(source, bundled, uploaded, filters, display, state, app_version):
    """Capture settings and fingerprints without original data.

    元データを含めず、設定と入力の照合値を記録する。
    """
    upload = None
    if uploaded is not None and not uploaded.empty:
        keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                'outline_color': 'outline_color'}
        try:
            mapping = {role: state[f'interactive_3d_uploaded_column_{role}'] for role in UPLOAD_ROLES}
            marker = {key: state[f'interactive_3d_uploaded_{suffix}'] for key, suffix in keys.items()}
        except KeyError as exc:
            raise ValueError('Uploaded-data settings are incomplete.') from exc
        upload = {'fingerprint': fingerprint(uploaded), 'mapping': mapping, 'marker': marker}
    snapshot = {'format': FORMAT, 'version': VERSION, 'source': source,
                'fingerprint': fingerprint(bundled), 'upload': upload,
                'filters': {key: list(value) if isinstance(value, tuple) else copy.deepcopy(value)
                            for key, value in filters.items()},
                'display': copy.deepcopy(display), 'app_version': app_version}
    return validate(snapshot)


# Validation helpers / 検証用の補助処理
def _range(value, label, low=-1e100, high=1e100, integer=False):
    if (not isinstance(value, list) or len(value) != 2
            or any(not common._number(v, low, high, integer=integer) for v in value)
            or value[0] >= value[1]):
        raise ValueError(f'Invalid {label} range.')


def validate(settings):
    """Check the versioned structure and values; never modify or apply input.

    バージョン付き形式と値を検証し、入力の変更や画面への適用は行わない。
    Data and selected-column matching are separate subsequent steps.
    データと選択列の照合は後続の別処理で行う。
    """
    required = {'format', 'version', 'source', 'fingerprint', 'upload', 'filters', 'display'}
    optional = {'app_version', 'code_sha256', 'settings_prepared_at_utc', 'uploaded_filename'}
    if not isinstance(settings, dict) or not required <= settings.keys() or set(settings) - required - optional:
        raise ValueError('Settings contain missing or unsupported fields.')
    if settings['format'] != FORMAT or type(settings['version']) is not int or settings['version'] != VERSION:
        raise ValueError('This is not a supported interactive 3D/4D settings file.')

    # Reuse the existing source, fingerprint, metadata and filter checks.
    # 既存のデータソース・照合値・メタデータ・フィルター検証を再利用する。
    # The temporary 2D display must satisfy the current 2D schema; it is not saved in 3D JSON.
    # 一時的な2D表示設定は現行の2D形式に合わせ、3DのJSONには保存しない。
    base = {key: copy.deepcopy(value) for key, value in settings.items() if key != 'display'}
    base.update(format=common.FORMAT, version=common.VERSION, upload=None,
                display={'view': 'salinity_d18o', 'color_parameter': 'Depth_m',
                         'colormap': 'EnvGeo variable default', 'reverse_colormap': False, 'color_range': None,
                         'show_reference_missing_color': True, 'show_uploaded_missing_color': True,
                         'marker_size': 6, 'tick_font_size': 12, 'label_font_size': 14,
                         'isotope_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0],
                         'height': 600, 'map_style': envgeo_utils.MAP_MODE_OPTIONS[0], 'regression': False})
    common.validate(base)

    upload = settings['upload']
    if upload is not None:
        if not isinstance(upload, dict) or set(upload) != {'fingerprint', 'mapping', 'marker'} or not common._hash(upload['fingerprint']):
            raise ValueError('Invalid uploaded-data information.')
        mapping = upload['mapping']
        if not isinstance(mapping, dict) or set(mapping) != UPLOAD_ROLES or any(not common._name(v) for v in mapping.values()):
            raise ValueError('Invalid uploaded-data column assignments.')
        assigned = [v for v in mapping.values() if v != envgeo_user_data.COLUMN_NOT_ASSIGNED]
        if len(set(assigned)) != len(assigned):
            raise ValueError('Duplicate uploaded-data column assignments.')
        marker = upload['marker']
        if not isinstance(marker, dict) or set(marker) != common.MARKER_KEYS:
            raise ValueError('Uploaded marker settings are incomplete or unsupported.')
        if (type(marker['match_reference']) is not bool
                or not common._choice(marker['color_mode'], ('Use current colorbar when possible', 'Fixed marker color'))
                or not common._choice(marker['shape'], MARKERS)
                or any(not isinstance(marker[k], str) or re.fullmatch(r'#[0-9a-fA-F]{6}', marker[k]) is None for k in ('color', 'outline_color'))
                or not common._number(marker['size'], 1, 600, integer=True)
                or not common._number(marker['outline_width'], 0, 5)
                or not common._number(marker['opacity'], 0.1, 1)):
            raise ValueError('Invalid uploaded marker setting.')

    display = settings['display']
    if not isinstance(display, dict) or not common._choice(display.get('view'), (*STANDARD_AXES, 'custom')):
        raise ValueError('Invalid plot view.')
    view = display['view']
    custom = view == 'custom'
    mode = display.get('custom_mode') if custom else None
    if custom and not common._choice(mode, CUSTOM_MODES):
        raise ValueError('Invalid custom view type.')
    geographic = view in {'fig3', 'fig4', 'fig5', 'fig6'} or mode == 'map_depth'
    axes = display.get('axes')
    if not isinstance(axes, dict) or set(axes) != {'x', 'y', 'z'} or any(not common._name(v) for v in axes.values()):
        raise ValueError('Invalid axis columns.')
    actual_axes = tuple(axes[k] for k in ('x', 'y', 'z'))
    if view in STANDARD_AXES and actual_axes != STANDARD_AXES[view]:
        raise ValueError('Invalid axes for standard view.')
    if mode == 'salinity_d18o' and actual_axes[:2] != ('Salinity', 'd18O'):
        raise ValueError('Invalid axes for salinity–d18O view.')
    if mode == 'ts' and actual_axes[:2] != ('Salinity', 'Temperature_degC'):
        raise ValueError('Invalid axes for T–S view.')
    if mode == 'map_depth' and actual_axes != ('Longitude_degE', 'Latitude_degN', 'Depth_m'):
        raise ValueError('Invalid axes for map-depth view.')
    if mode == 'full' and len(set(actual_axes)) != 3:
        raise ValueError('Custom X, Y and Z axes must be different.')
    fields = DISPLAY_KEYS | ({'custom_mode'} if custom else set())
    fields |= {'depth_range'} if axes['z'] == 'Depth_m' else set()
    fields |= {'region_preset', 'map_center', 'longitude_range', 'latitude_range'} if geographic else set()
    if set(display) != fields:
        raise ValueError('Saved figure settings are incomplete or unsupported.')
    color = display['color_parameter']
    if not common._name(color) or not common._choice(display['colormap'], envgeo_utils.get_plotly_colormap_options('d18O')):
        raise ValueError('Invalid color parameter or colormap.')
    for key in ('reverse_colormap', 'show_reference_missing_color', 'show_uploaded_missing_color'):
        if type(display[key]) is not bool:
            raise ValueError(f'Invalid {key}.')
    if (not common._number(display['marker_size'], 1, 10, integer=True)
            or not common._choice(display['isotope_style'], envgeo_utils.ISOTOPE_LABEL_STYLES)
            or not common._choice(display['map_style'], envgeo_utils.MAP_MODE_OPTIONS)):
        raise ValueError('Invalid figure display option.')
    _range(display['color_range_3d'], '3D color')
    _range(display['color_range_map'], 'map color')
    if 'depth_range' in fields:
        _range(display['depth_range'], 'depth', 0, 1e9, integer=True)
    if geographic:
        if (not common._choice(display['region_preset'], ('Dataset default', *envgeo_utils.MAP_REGION_PRESETS))
                or not common._choice(display['map_center'], ('Atlantic (0°)', 'Pacific (180°)'))):
            raise ValueError('Invalid geographic display option.')
        lon = (-180, 180) if display['map_center'] == 'Atlantic (0°)' else (0, 360)
        _range(display['longitude_range'], 'longitude', *lon, integer=True)
        _range(display['latitude_range'], 'latitude', -90, 90, integer=True)
    return settings


# Input matching before restoration / 復元前の入力データ照合
def check_inputs(settings, bundled, uploaded):
    """Check unfiltered inputs without changing settings or data.

    絞り込み前の同梱・アップロードデータを、入力を変更せず照合する。
    A mismatch returns guidance; matching inputs return None.
    不一致時は案内、一致時はNoneを返す。
    """
    validate(settings)
    saved = settings['upload']
    has_upload = uploaded is not None and not uploaded.empty
    if saved is None and has_upload:
        return ('These settings were saved without uploaded data. Clear shared uploaded data '
                'and select this JSON again. Settings were not applied.')
    if saved is not None and not has_upload:
        return 'Load the original uploaded data and select this JSON again. Settings were not applied.'
    if saved is not None:
        missing = list(dict.fromkeys(value for value in saved['mapping'].values()
                       if value != envgeo_user_data.COLUMN_NOT_ASSIGNED and value not in uploaded.columns))
        if missing:
            return ('Saved uploaded-data columns are missing: ' + ', '.join(missing)
                    + '. Load the original data and select this JSON again. Settings were not applied.')
        if fingerprint(uploaded) != saved['fingerprint']:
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
    """Check available axes and colors on the filtered, mapped data.

    絞り込み後の表と列対応済みアップロードで、軸・色の利用可否を確認する。
    The caller must first check inputs and reproduce the sidebar filters.
    呼び出し側は先に入力を照合し、サイドバーの絞り込みを再現する。
    """
    validate(settings)
    if filtered is None or filtered.empty:
        return 'The saved filters leave no data available. Settings were not applied.'
    preferred = ('Longitude_degE', 'Latitude_degN', 'Depth_m', 'Salinity',
                 'Temperature_degC', 'd18O', 'dD', 'd-excess', 'Year', 'Month')
    numeric = {column for column in preferred if column in filtered.columns
               and pd.api.types.is_numeric_dtype(filtered[column])}
    if mapped_uploaded is not None and not mapped_uploaded.empty:
        excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN}
        for column in mapped_uploaded.columns:
            if column in numeric or column not in filtered.columns or column in excluded or str(column).startswith('_'):
                continue
            values = mapped_uploaded[column]
            if pd.api.types.is_bool_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
                continue
            converted = pd.to_numeric(values, errors='coerce')
            if np.isfinite(converted.to_numpy(dtype=float, na_value=np.nan)).any():
                numeric.add(column)
    display = settings['display']
    axes = display['axes']
    if display['view'] == 'custom':
        if len(numeric) < 4:
            return 'The saved filters leave fewer than four numeric parameters available. Settings were not applied.'
        for role in ('x', 'y', 'z'):
            if axes[role] not in numeric:
                return f"Saved {role.upper()} axis column {axes[role]} is unavailable after filtering. Settings were not applied."
    else:
        missing = [name for name in axes.values() if name not in filtered.columns]
        if missing:
            return 'Required plot columns are missing: ' + ', '.join(missing) + '. Settings were not applied.'
    # Standard views also retain their default color as an option if unavailable.
    # 標準図では既定の色列が候補に残るため、その場合も列の存在を確認する。
    standard_defaults = {'fig1': 'Temperature_degC', 'fig2': 'd18O', 'fig3': 'd18O',
                         'fig4': 'Temperature_degC', 'fig5': 'Salinity', 'fig6': 'd-excess'}
    color = display['color_parameter']
    if color not in numeric and not (color == standard_defaults.get(display['view']) and color in filtered.columns):
        return f'Saved color column {color} is unavailable after filtering. Settings were not applied.'
    return None


def preview_saved_filter_rows(settings, bundled, uploaded):
    """Preview saved mapping and filters without changing widgets or inputs.

    保存した列対応とフィルターを、入力や画面の状態を変更せず試算する。
    Bundled fingerprints are checked before the page's d-excess calculation.
    同梱データの照合はページのd-excess計算前に行う。
    """
    reason = check_inputs(settings, bundled, uploaded)
    if reason:
        return reason, None, None
    mapped = None
    if settings['upload'] is not None:
        assignments = {role: source for role, source in settings['upload']['mapping'].items()
                       if source != envgeo_user_data.COLUMN_NOT_ASSIGNED}
        mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded.copy(), assignments)
    # The page derives d-excess before the shared sidebar filters reference data.
    # ページと同じく同梱データのd-excessを計算してから共通フィルターを試算する。
    reference_input = envgeo_utils.add_d_excess(bundled)
    from envgeo_custom_plot_settings import preview_filter_rows
    effective_ranges = {}
    reason, reference, user = preview_filter_rows(settings['filters'], reference_input, mapped, effective_ranges)
    if reason:
        return reason, reference, user
    filtered = pd.concat([reference, user], ignore_index=True, sort=False)
    reason = check_selected_columns(settings, filtered, mapped)
    if (not reason and 'depth_range' in settings['display']
            and settings['display']['depth_range'][1] > effective_ranges['depth_range'][1] + 100):
        reason = 'The saved figure depth range is outside the available range. Settings were not applied.'
    return reason, reference, user


# Restore settings only after all input checks / 全データの照合後に復元
VIEW_LABELS = [
    'Salinity-δ18O-depth-temperature (Fig.1)', 'Salinity-temperature-depth-δ18O (Fig.2)',
    'Map-depth-δ18O (Fig.3)', 'Map-depth-temperature (Fig.4)',
    'Map-depth-salinity (Fig.5)', 'Map-depth-d-excess (Fig.6)', 'Custom 4D view beta',
]
MODE_LABELS = {'salinity_d18o': 'Salinity-δ18O with custom Z and color',
               'ts': 'Temperature-salinity with custom Z and color',
               'map_depth': 'Map-depth with custom color', 'full': 'Full custom X-Y-Z-color'}


def apply_pending():
    """Apply validated settings before creating widgets / 部品の生成前に検証済み設定を適用。"""
    saved = st.session_state.pop('interactive_3d_pending_settings', None)
    if saved is None:
        return
    d = saved['display']
    state = st.session_state
    state['interactive_3d_data_source'] = saved['source']
    state['interactive_3d_restored_source'] = saved['source']
    state['interactive_3d_restored_filters'] = saved['filters']
    state['interactive_3d_restore_generation'] = state.get('interactive_3d_restore_generation', 0) + 1
    state['interactive_3d_plot_selection'] = VIEW_LABELS[6 if d['view'] == 'custom' else int(d['view'][-1]) - 1]
    state['interactive_3d_colormap'] = d['colormap']
    state['interactive_3d_reverse_colormap'] = d['reverse_colormap']
    state['3d_missing_ref'] = d['show_reference_missing_color']
    state['3d_missing_upload'] = d['show_uploaded_missing_color']
    state['interactive_3d_isotope_label_style'] = d['isotope_style']
    state['map_style_04_auto'] = d['map_style']
    if d['view'] == 'custom':
        mode = d['custom_mode']
        state['interactive_3d_custom_mode'] = MODE_LABELS[mode]
        prefix = {'salinity_d18o': 'custom_4d_sal_d18o', 'ts': 'custom_4d_ts',
                  'map_depth': 'custom_4d_map', 'full': 'custom_4d_full'}[mode]
        state[prefix + '_color'] = d['color_parameter']
        if mode in ('salinity_d18o', 'ts', 'full'):
            state[prefix + '_z'] = d['axes']['z']
        if mode == 'full':
            state[prefix + '_x'], state[prefix + '_y'] = d['axes']['x'], d['axes']['y']
    else:
        state[f"interactive_3d_standard_color_{int(d['view'][-1]) - 1}"] = d['color_parameter']
    if saved['upload'] is not None:
        # Apply mappings and marker appearance before their widgets are created.
        # 列対応と点の見た目を部品の生成前に適用する。
        for role, source in saved['upload']['mapping'].items():
            state[f'interactive_3d_uploaded_column_{role}'] = source
        marker_keys = {'match_reference': 'match_reference', 'color_mode': 'color_mode',
                       'color': 'marker_color', 'shape': 'marker_shape', 'size': 'marker_size',
                       'outline_width': 'outline_width', 'opacity': 'marker_opacity',
                       'outline_color': 'outline_color'}
        for field, suffix in marker_keys.items():
            state[f'interactive_3d_uploaded_{suffix}'] = saved['upload']['marker'][field]
    # Dynamic map and color-range widget keys depend on the selected inputs.
    # 地図・色範囲の部品キーは選択条件で変化するため描画時に設定する。
    state['interactive_3d_pending_display'] = copy.deepcopy(d)


def clear_restored_settings():
    """Clear the restored filters and JSON / 復元フィルターとJSONの選択を解除する。"""
    for key in list(st.session_state):
        if key.startswith('interactive_3d_restore::'):
            st.session_state.pop(key, None)
    for key in ('interactive_3d_restored_filters', 'interactive_3d_restored_source',
                'interactive_3d_restore_generation', 'interactive_3d_seen_json',
                'interactive_3d_blocked_json', 'interactive_3d_applied_json',
                'interactive_3d_pending_settings', 'interactive_3d_pending_display'):
        st.session_state.pop(key, None)
    st.session_state['interactive_3d_settings_upload_generation'] = st.session_state.get('interactive_3d_settings_upload_generation', 0) + 1


def render_settings_inspection(uploaded, app_version):
    """Validate the entire snapshot before scheduling restoration.

    全項目を照合後、設定を一括復元する。
    """
    file_key = f"interactive_3d_settings_inspection::{st.session_state.get('interactive_3d_settings_upload_generation', 0)}"
    with st.expander('Restore 3D/4D settings (JSON)', expanded=st.session_state.get(file_key) is not None):
        st.caption('Load the original uploaded data first, if used. Compatible settings are applied automatically once.')
        selected = st.file_uploader('Saved interactive 3D/4D settings', type=['json'], key=file_key)
        if selected is None:
            for key in ('interactive_3d_seen_json', 'interactive_3d_blocked_json', 'interactive_3d_applied_json'):
                st.session_state.pop(key, None)
        else:
            token = None
            try:
                raw = selected.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('interactive_3d_seen_json') != token:
                    st.session_state['interactive_3d_seen_json'] = token
                    st.session_state.pop('interactive_3d_blocked_json', None)
                def reject_constant(value):
                    raise ValueError('Non-finite values are not allowed.')
                saved = validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
                status = app_version_status(saved.get('app_version'), app_version)
                current_code = code_fingerprints()
                if status == 'different' or (saved.get('code_sha256') is not None and current_code is not None and saved['code_sha256'] != current_code):
                    st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                if status == 'missing' or saved.get('code_sha256') is None or current_code is None:
                    st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
                bundled = envgeo_utils.load_isotope_data(saved['source'])
                reason, _, _ = preview_saved_filter_rows(saved, bundled, uploaded)
                if reason:
                    st.session_state['interactive_3d_blocked_json'] = token
                    st.warning(reason)
                    if st.session_state.get('interactive_3d_restored_filters') is not None:
                        st.info('The selected JSON was not applied. Previous filters and figure settings remain.')
                elif st.session_state.get('interactive_3d_blocked_json') == token:
                    st.info('Remove the selected JSON and select it again to restore its settings.')
                elif st.session_state.get('interactive_3d_applied_json') != token:
                    st.session_state['interactive_3d_applied_json'] = token
                    st.session_state['interactive_3d_pending_settings'] = copy.deepcopy(saved)
                    st.rerun()
                else:
                    st.success('The saved input data match. Settings were applied once.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
                if token is not None:
                    st.session_state['interactive_3d_blocked_json'] = token
                st.error(f'Cannot read settings: {exc} Settings were not applied.')
        if st.session_state.get('interactive_3d_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='interactive_3d_clear_settings', on_click=clear_restored_settings)
