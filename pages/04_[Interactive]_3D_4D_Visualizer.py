#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive 3D/4D visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの対話型3D/4D可視化ページです。

Created: 2023-05-21
Author: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30
"""

import math
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.colors import get_colorscale
import streamlit as st

import envgeo_utils
import envgeo_user_data
import envgeo_interactive_3d_settings as settings_3d
import envgeo_settings_compat
from envgeo_ts_settings import select_default, widget_default

# =============================================================================
# Page configuration / ページ設定
# =============================================================================
version = envgeo_utils.APP_VERSION


# =============================================================================
# Plot validity and color controls / 描画対象の判定と色の設定
# =============================================================================
def finite_plot_values(frame, columns):
    """Rows with finite numeric values in every required plot column. / 描画に必要なすべての列が有限数である行を判定する。"""
    valid = pd.Series(True, index=frame.index)
    for column in dict.fromkeys(columns):
        values = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)
        valid &= np.isfinite(values)
    return valid


def valid_location_coordinates(frame):
    """Identify coordinates usable by map and map-depth plots. / 地図と水深付き地図に使える座標を判定する。"""
    lat = pd.to_numeric(frame.get("Latitude_degN", pd.Series(np.nan, index=frame.index)), errors="coerce")
    lon = pd.to_numeric(frame.get("Longitude_degE", pd.Series(np.nan, index=frame.index)), errors="coerce")
    return lat.between(-90, 90) & lon.between(-180, 180)


def available_custom_numeric_columns(frame, uploaded, preferred):
    """Include finite numeric upload columns without changing the source data. / 元データを変更せず、有効なアップロード数値列を候補に含める。"""
    columns = [c for c in preferred if c in frame and pd.api.types.is_numeric_dtype(frame[c])]
    if uploaded is None or uploaded.empty:
        return columns
    excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN}
    for column in uploaded.columns:
        if column in columns or column not in frame or column in excluded or str(column).startswith('_'):
            continue
        values = uploaded[column]
        if pd.api.types.is_bool_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
            continue
        numeric = pd.to_numeric(values, errors='coerce')
        if np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
            columns.append(column)
    return columns


def color_range_inputs(label, lower, upper, key):
    """Use data-scale numeric inputs for 3D and map color ranges. / 3D図と地図の色範囲にデータの尺度に合う数値入力を使う。"""
    if lower == upper:
        padding = abs(lower) * 0.01 if lower else 0.01
        lower, upper = lower - padding, upper + padding
    step, fmt = envgeo_utils.upload_color_input_format((lower, upper))
    # A new data range gets fresh defaults while edits persist for that range.
    range_key = f'{key}::{lower:.17g}::{upper:.17g}'
    restore = st.session_state.get('interactive_3d_pending_display')
    if restore is not None:
        values = restore['color_range_3d' if key.startswith('p04_3d_color_') else 'color_range_map']
        st.session_state[f'{range_key}::min'] = float(values[0])
        st.session_state[f'{range_key}::max'] = float(values[1])
    st.markdown(f'**{label}**')
    left, right = st.columns(2)
    with left:
        minimum = st.number_input('Minimum', **widget_default(f'{range_key}::min', float(lower)), step=step, format=fmt,
                                  key=f'{range_key}::min')
    with right:
        maximum = st.number_input('Maximum', **widget_default(f'{range_key}::max', float(upper)), step=step, format=fmt,
                                  key=f'{range_key}::max')
    if minimum >= maximum:
        st.warning('The minimum must be less than the maximum; the initial range is used until corrected.')
        return lower, upper
    return minimum, maximum


def default_3d_color_range(data_min, data_max, preferred):
    """Keep usual defaults, but use the data when a preset obscures a narrow range. / 通常は既定範囲を使い、狭いデータが隠れる場合は実際の範囲を使う。"""
    if not np.isfinite(data_min) or not np.isfinite(data_max):
        return preferred if preferred is not None else (0.0, 1.0)
    if preferred is None:
        return data_min, data_max
    preset_min, preset_max = preferred
    span = data_max - data_min
    if span <= 0 or span < (preset_max - preset_min) * 0.1 or data_max < preset_min or data_min > preset_max:
        return data_min, data_max
    return preferred


# =============================================================================
# Geographic region and map camera / 地域の経度範囲と地図の視点
# =============================================================================
def region_longitude_range(bounds, center):
    """Return the continuous preset interval in this 360-degree frame, or None. / 現在の360度座標系で連続する領域の経度範囲を返す。"""
    start, end = bounds[:2]
    span = end - start
    lower, upper = center - 180, center + 180
    if span >= 360:
        return (lower, upper)
    normalized_start = ((start - lower) % 360) + lower
    normalized_end = normalized_start + span
    if span < 0 or normalized_end > upper + 1e-9:
        return None
    return (int(math.floor(normalized_start)), int(math.ceil(normalized_end)))


def suggested_region_center(bounds, current):
    """Keep the current center if it contains the region; otherwise try the other. / 現在の中心で領域を収められなければ別の中心を試す。"""
    current_degrees = 180 if current == "Pacific (180°)" else 0
    if region_longitude_range(bounds, current_degrees) is not None:
        return current
    other = "Atlantic (0°)" if current_degrees == 180 else "Pacific (180°)"
    return other if region_longitude_range(bounds, 0 if current_degrees == 180 else 180) is not None else current


def map_depth_camera_for_aspect(camera, aspect):
    """Move the initial camera closer for wide map views without changing their proportions. / 図の縦横比を保ち、横長の地図に合わせて初期視点を近づける。"""
    ratio = max(float(aspect['x']) / float(aspect['y']), float(aspect['y']) / float(aspect['x']))
    scale = max(0.72, 1.0 - 0.28 * min(max(ratio - 1.0, 0.0), 1.0))
    return dict(eye={axis: float(getattr(camera.eye, axis)) * scale for axis in ('x', 'y', 'z')},
                center=dict(x=0, y=0, z=-0.1))


def main():
    settings_3d.apply_pending()
    # Render this before filters, including cases where they stop the page early.
    envgeo_utils.hide_direct_table_csv_downloads()
    restore_slot = st.sidebar.empty()
    # -------------------------------------------------------------------------
    # Page introduction / ページの概要
    # -------------------------------------------------------------------------
    envgeo_utils.page_heading('Interactive 3D/4D Visualizer', version)
    st.caption(
        "Use this Plotly page for interactive data exploration. "
        "For publication- or presentation-ready static figures, use the corresponding individual pages."
    )

    st.button('Reload')

    def label_for_column(column):
        """Return a concise label for a data column.

        データ列に対応する簡潔な表示名を返します。
        """
        labels = {
            "Longitude_degE": "Longitude",
            "Latitude_degN": "Latitude",
            "Depth_m": "Water Depth",
            "Temperature_degC": "Temperature(C)",
            "Salinity": "Salinity",
            "d18O": "d18O",
            "dD": "dD",
            "d-excess": "d-excess",
            "Year": "Year",
            "Month": "Month",
        }
        if column in ("d18O", "dD", "d-excess"):
            return envgeo_utils.isotope_figure_label(column, isotope_style, plotly=True)
        return labels.get(column, column)

    def safe_option_index(options_list, preferred):
        """Return an option index, falling back to the first item.

        指定候補がなければ先頭項目のindexを返します。
        """
        return options_list.index(preferred) if preferred in options_list else 0

    # -------------------------------------------------------------------------
    # Data-source selection / データソース選択
    # -------------------------------------------------------------------------
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL
    

    ref_data = st.radio("Data source (see Home > About)", (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL), key='interactive_3d_data_source', horizontal=True)
    if st.session_state.get('interactive_3d_restored_source') not in (None, ref_data):
        if st.session_state.get('interactive_3d_seen_json') is not None:
            st.session_state['interactive_3d_blocked_json'] = st.session_state['interactive_3d_seen_json']
        for key in ('interactive_3d_restored_source', 'interactive_3d_restored_filters', 'interactive_3d_restore_generation'):
            st.session_state.pop(key, None)
        st.info('The data source changed, so restored filters were cleared.')

    # Citation display / 引用表示
    if ref_data == data_source_ENVGEO:
        st.write(envgeo_utils.refs_ENVGEO)
        
    elif ref_data == data_source_AROUND_JAPAN:
        st.write(envgeo_utils.refs_AROUND_JAPAN)

    elif ref_data == data_source_GLOBAL:
        st.write(envgeo_utils.refs_GLOBAL)
        
    else:
        st.warning("Invalid data source selection.")

    # Reference-data loading / 参照データの読込
    df1 = envgeo_utils.load_isotope_data(ref_data)
   
    if df1.empty:
        st.warning("No data available for the selected conditions.")
        return

    bundled_original = df1.copy()

    # Derived isotope parameter / 派生同位体パラメータ
    df1 = envgeo_utils.add_d_excess(df1)

    # -------------------------------------------------------------------------
    # Shared sidebar filtering / 共通sidebarによる絞り込み
    # -------------------------------------------------------------------------

    embedded = st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY) == '04_[Interactive]_3D_4D_Visualizer.py'
    upload_controls = envgeo_user_data.sidebar_uploaded_data('interactive_3d', embedded=embedded)
    uploaded_df = (envgeo_utils.get_uploaded_data() if embedded else
                   envgeo_user_data.render_upload_panel(
                       'interactive_3d', 'Uploaded data can be explored in the interactive 3D and 4D views.',
                       clear_with_callback=True, container=upload_controls,
                   ))
    uploaded_original = uploaded_df.copy()
    if not embedded:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="interactive_3d_load_settings"):
            settings_3d.render_settings_inspection(uploaded_original, version)
    uploaded_df = envgeo_user_data.render_column_controls(uploaded_df, {}, 'interactive_3d', optional_roles={
        'Longitude column (optional)': 'Longitude_degE', 'Latitude column (optional)': 'Latitude_degN',
        'Depth column (optional)': 'Depth_m',
    }, container=upload_controls)
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df, 'interactive_3d', marker_size_default=10,
        marker_size_min=1, marker_size_step=1,
        marker_options=['Diamond', 'Circle', 'Square', 'X'],
        enable_reference_match=True, outline_width_default=0.01,
        outline_width_step=0.01,
        container=upload_controls,
    )
    (df1,
     sld_year_min, sld_year_max,
     selected_months,
     sld_lon_min, sld_lon_max,
     sld_lat_min, sld_lat_max,
     sld_depth_min, sld_depth_max,
     sld_sal_min, sld_sal_max,
     sld_d18O_min, sld_d18O_max,
     sld_temp_min, sld_temp_max,
     selected_cruise,
     submitted) = envgeo_utils.sidebar_filter_and_display(
         envgeo_utils.combine_reference_and_uploaded_for_filtering(df1, uploaded_df),
         ref_data, data_source_ENVGEO, data_source_AROUND_JAPAN,
         uploaded_df=uploaded_df, uploaded_filter_key='interactive_3d',
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True, prepared_downloads=True,
         restored_filters=st.session_state.get('interactive_3d_restored_filters'),
         restore_prefix=(f"interactive_3d_restore::{st.session_state['interactive_3d_restore_generation']}" if 'interactive_3d_restore_generation' in st.session_state else None))

    # -------------------------------------------------------------------------
    # Coordinate helpers / 座標補助処理
    # -------------------------------------------------------------------------
    df1['lat'] = df1['Latitude_degN']
    df1['lon'] = df1['Longitude_degE']
    # Re-map longitudes into the visible 360-degree window of the selected map center.
    # 選択した地図中心で見えている 360 度の範囲に経度を並べ替える。
    def normalize_lon_to_center(lon, center):
        return ((np.asarray(lon) - (center - 180)) % 360) + (center - 180)

    # Convert shared map-region presets to the longitude frame used by Fig.3-Fig.6.
    # 共通の海域プリセットを、Fig.3-Fig.6で使う経度系に合わせる。
    def region_bounds_for_4d(bounds, lon_min, lon_max, lat_min, lat_max, center):
        preset_lon_min, preset_lon_max, preset_lat_min, preset_lat_max = bounds
        converted_lon = region_longitude_range(bounds, center)
        if converted_lon is None:
            converted_lon = (lon_min, lon_max)

        converted_lat = (
            max(lat_min, int(np.floor(preset_lat_min))),
            min(lat_max, int(np.ceil(preset_lat_max))),
        )

        return converted_lon, converted_lat

    # Insert line breaks at large longitude jumps so coastlines do not draw false horizontal connectors.
    # 海岸線の大きな経度ジャンプで線を切り、不要な横線が描かれないようにする。
    def wrap_coastline_with_breaks(lon, lat, center, jump_threshold=180):
        lon_wrapped = normalize_lon_to_center(lon, center)
        lat_arr = np.asarray(lat, dtype=float)
        lon_segments = [lon_wrapped[0]]
        lat_segments = [lat_arr[0]]
        for i in range(1, len(lon_wrapped)):
            prev_lon, curr_lon = lon_wrapped[i - 1], lon_wrapped[i]
            prev_lat, curr_lat = lat_arr[i - 1], lat_arr[i]
            if (
                np.isnan(prev_lon) or np.isnan(curr_lon)
                or np.isnan(prev_lat) or np.isnan(curr_lat)
                or abs(curr_lon - prev_lon) > jump_threshold
            ):
                lon_segments.append(np.nan)
                lat_segments.append(np.nan)
            lon_segments.append(curr_lon)
            lat_segments.append(curr_lat)
        return lon_segments, lat_segments

    # Keep the longitude-latitude aspect close to the selected geographic window.
    # 選択した緯度経度の範囲に合わせて、地図の縦横比が崩れないようにする。
    def get_geo_aspectratio(x_range, y_range, z_ratio=1.0):
        lon_span = max(float(x_range[1] - x_range[0]), 0.1)
        lat_span = max(float(y_range[1] - y_range[0]), 0.1)
        mean_lat = (float(y_range[0]) + float(y_range[1])) / 2.0
        x_ratio = max((lon_span * np.cos(np.deg2rad(mean_lat))) / lat_span, 0.2)
        # Plotly uses the absolute aspect values for scene size as well as
        # their proportions. Normalize uniformly so wide windows stay in view.
        scale = max(x_ratio, 1.0, z_ratio)
        return dict(x=x_ratio / scale, y=1.0 / scale, z=z_ratio / scale)

    # =============================================================================
    # Figure selection and custom 4D view / 図の選択とカスタム4D表示
    # =============================================================================
    options = [
        "Salinity-δ18O-depth-temperature (Fig.1)",
        "Salinity-temperature-depth-δ18O (Fig.2)",
        "Map-depth-δ18O (Fig.3)",
        "Map-depth-temperature (Fig.4)",
        "Map-depth-salinity (Fig.5)",
        "Map-depth-d-excess (Fig.6)",
        "Custom 4D view beta",
    ]
    custom_option = options[-1]
    custom_salinity_d18o_mode = "Salinity-δ18O with custom Z and color"
    custom_ts_mode = "Temperature-salinity with custom Z and color"
    custom_map_depth_mode = "Map-depth with custom color"
    custom_full_mode = "Full custom X-Y-Z-color"
    standard_colors = ['Temperature_degC', 'd18O', 'd18O', 'Temperature_degC', 'Salinity', 'd-excess']
    standard_axes = [
        ['Salinity', 'd18O', 'Depth_m'],
        ['Salinity', 'Temperature_degC', 'Depth_m'],
        *[['Longitude_degE', 'Latitude_degN', 'Depth_m'] for _ in range(4)],
    ]

    st.markdown(
        """
        <style>
        .st-key-interactive_3d_plot_type [data-testid="stWidgetLabel"] p {
            font-weight: 700;
            font-size: 1.1rem;
        }
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) {
            background-color: #e5f1ff; color: #16477d; border: 2px solid #2463a8;
        }
        button[data-testid="stPopoverButton"] .stMarkdownColoredBackground {
            background-color: transparent !important;
        }
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) strong {
            color: #16477d; font-size: 1.2rem;
        }
        div[role="radiogroup"][aria-label="Plot type"] {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem 1.6rem;
        }
        div[role="radiogroup"][aria-label="Plot type"] > label {
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # View selector / 表示選択
    with st.container(key="interactive_3d_plot_type"):
        display_option = st.radio(
            "Plot type",
            options,
            key='interactive_3d_plot_selection',
            help="Choose one of the standard 4D views or the custom 4D view.",
        )

    figure_heading = st.empty()
    with st.popover(":blue-background[**Figure controls (click to open)**]", **envgeo_utils.stretch_width_kwargs(st.popover)):
        with st.container(height=300, border=False, key="interactive_3d_figure_controls"):
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            # Resolve selected figure and data / 選択した図とデータを決定する。
            custom_mode = None
            custom_x = custom_y = custom_z = custom_color = None

            if display_option == custom_option:
                st.markdown("**Axes**")
                if not uploaded_df.empty:
                    st.caption("Uploaded numeric columns are available for axes and color. "
                               "Rows without the selected values are excluded from the plot.")
                preferred_numeric_columns = [
                    "Longitude_degE",
                    "Latitude_degN",
                    "Depth_m",
                    "Salinity",
                    "Temperature_degC",
                    "d18O",
                    "dD",
                    "d-excess",
                    "Year",
                    "Month",
                ]
                numeric_options = available_custom_numeric_columns(df1, uploaded_df, preferred_numeric_columns)
                if len(numeric_options) < 4:
                    st.warning("Custom 4D view requires at least four numeric columns.")
                    return

                custom_modes = [
                    custom_salinity_d18o_mode,
                    custom_ts_mode,
                    custom_map_depth_mode,
                    custom_full_mode,
                ]
                custom_mode = st.radio(
                    "Custom view type",
                    custom_modes,
                    **select_default('interactive_3d_custom_mode', 3, custom_modes),
                    key='interactive_3d_custom_mode',
                    horizontal=True,
                    help="Choose the base layout for the custom 4D plot.",
                )

                custom_is_map_template = custom_mode == custom_map_depth_mode

                if custom_mode == custom_salinity_d18o_mode:
                    custom_x = "Salinity"
                    custom_y = "d18O"
                    custom_z = st.selectbox(
                        "Z axis", numeric_options,
                        **select_default('custom_4d_sal_d18o_z', safe_option_index(numeric_options, "Depth_m"), numeric_options),
                        key="custom_4d_sal_d18o_z",
                    )
                    custom_color_key, custom_color_default = "custom_4d_sal_d18o_color", "Temperature_degC"
                elif custom_mode == custom_ts_mode:
                    custom_x = "Salinity"
                    custom_y = "Temperature_degC"
                    custom_z = st.selectbox(
                        "Z axis", numeric_options,
                        **select_default('custom_4d_ts_z', safe_option_index(numeric_options, "Depth_m"), numeric_options),
                        key="custom_4d_ts_z",
                    )
                    custom_color_key, custom_color_default = "custom_4d_ts_color", "d18O"
                elif custom_mode == custom_map_depth_mode:
                    custom_x = "Longitude_degE"
                    custom_y = "Latitude_degN"
                    custom_z = "Depth_m"
                    custom_color_key, custom_color_default = "custom_4d_map_color", "d18O"
                else:
                    custom_cols_top = st.columns(2)
                    with custom_cols_top[0]:
                        custom_x = st.selectbox(
                            "X axis",
                            numeric_options,
                            **select_default('custom_4d_full_x', safe_option_index(numeric_options, "d18O"), numeric_options),
                            key="custom_4d_full_x",
                        )
                    with custom_cols_top[1]:
                        custom_y = st.selectbox(
                            "Y axis",
                            numeric_options,
                            **select_default('custom_4d_full_y', safe_option_index(numeric_options, "dD"), numeric_options),
                            key="custom_4d_full_y",
                        )
                    custom_z = st.selectbox(
                        "Z axis", numeric_options,
                        **select_default('custom_4d_full_z', safe_option_index(numeric_options, "Depth_m"), numeric_options),
                        key="custom_4d_full_z",
                    )
                    custom_color_key, custom_color_default = "custom_4d_full_color", "Temperature_degC"

                if custom_mode == custom_full_mode and len({custom_x, custom_y, custom_z}) < 3:
                    st.warning("Full custom 4D view requires different X, Y, and Z axes.")
                    return

            st.markdown("**Colors**")
            colormap_options = envgeo_utils.get_plotly_colormap_options("d18O")
            if display_option == custom_option:
                custom_color = st.selectbox(
                    "Color parameter", numeric_options,
                    **select_default(custom_color_key, safe_option_index(numeric_options, custom_color_default), numeric_options),
                    key=custom_color_key,
                    help=getattr(envgeo_utils, "COLOR_PARAMETER_HELP_TEXT", "Choose the variable used to color the plotted points or map markers."),
                )
            else:
                standard_index = options.index(display_option)
                preferred = ['Longitude_degE', 'Latitude_degN', 'Depth_m', 'Salinity',
                             'Temperature_degC', 'd18O', 'dD', 'd-excess', 'Year', 'Month']
                standard_numeric = available_custom_numeric_columns(df1, uploaded_df, preferred)
                default_color = standard_colors[standard_index]
                if default_color not in standard_numeric:
                    standard_numeric.insert(0, default_color)
                selected_standard_color = st.selectbox(
                    'Color parameter', standard_numeric,
                    **select_default(f'interactive_3d_standard_color_{standard_index}', standard_numeric.index(default_color), standard_numeric),
                    key=f'interactive_3d_standard_color_{standard_index}',
                    help='Choose a numeric variable for both the 3D figure and the location map. Uploaded markers follow the sidebar color setting.',
                )
                standard_colors[standard_index] = selected_standard_color
            missing_cols = st.columns(2)
            with missing_cols[0]:
                uploaded_style['show_reference_missing_color'] = st.checkbox('Show reference points without color values', **widget_default('3d_missing_ref', True), key='3d_missing_ref')
            with missing_cols[1]:
                uploaded_style['show_uploaded_missing_color'] = st.checkbox('Show uploaded points without color values', **widget_default('3d_missing_upload', True), key='3d_missing_upload', help='Fixed-color uploaded points are shown regardless of this option.')
            color_columns = st.columns(2, vertical_alignment="bottom")
            with color_columns[0]:
                selected_colormap_label = st.selectbox(
                    "Colormap", list(colormap_options.keys()),
                    key='interactive_3d_colormap',
                    **select_default('interactive_3d_colormap', list(colormap_options.keys()).index(
                        envgeo_utils.recommended_plotly_colormap_label("d18O")), list(colormap_options.keys())),
                    help="Applied to the 4D plot and the sampling-location map.",
                )
            with color_columns[1]:
                reverse_colormap = st.checkbox(
                    "Reverse colormap", **widget_default('interactive_3d_reverse_colormap', False), key="interactive_3d_reverse_colormap",
                    help="Reverse the color order in both the 3D figure and the sampling location map. Fixed uploaded-marker colors in the 3D figure are unchanged.",
                )
            map_colorscale = colormap_options[selected_colormap_label]
            if reverse_colormap:
                scale = get_colorscale(map_colorscale) if isinstance(map_colorscale, str) else map_colorscale
                if scale and isinstance(scale[0], str):
                    map_colorscale = list(reversed(scale))
                else:
                    map_colorscale = [[1.0 - position, color] for position, color in reversed(scale)]
            colorbar_slot = st.empty()
            show_map_settings = display_option in options[2:6] or (
                display_option == custom_option and custom_mode == custom_map_depth_mode
            )
            if show_map_settings:
                st.markdown("**Map-depth view**")
            region_options = ["Dataset default"] + list(envgeo_utils.MAP_REGION_PRESETS)
            restore_display = st.session_state.get('interactive_3d_pending_display')
            if restore_display is not None and 'region_preset' in restore_display:
                st.session_state.p04_saved_region = restore_display['region_preset']
                st.session_state.p04_saved_center = restore_display['map_center']
            saved_region = st.session_state.get("p04_saved_region", "Dataset default")
            if saved_region not in region_options:
                saved_region = "Dataset default"
            def choose_region_center():
                region = st.session_state.p04_map_region
                center = st.session_state.get("p04_saved_center", "Atlantic (0°)")
                if region != "Dataset default":
                    center = suggested_region_center(envgeo_utils.MAP_REGION_PRESETS[region]["bounds"], center)
                st.session_state.p04_saved_region = region
                st.session_state.p04_saved_center = center

            def save_map_center():
                st.session_state.p04_saved_center = st.session_state.p04_map_center

            # Match the map-center selector used in the 2D mapping page.
            # 2D マップページと同じ地図中心の切り替え UI を使う。
            if show_map_settings:
                # Widget keys may be cleaned up while a non-map view is shown.
                # Restore from independent saved values before creating the widgets.
                st.session_state.p04_map_region = saved_region
                st.session_state.p04_map_center = st.session_state.get("p04_saved_center", "Atlantic (0°)")
                region_col, fit_col = st.columns(2, vertical_alignment="bottom")
                with region_col:
                    region_preset_4d = st.selectbox(
                        "Map-depth region preset", region_options, key="p04_map_region",
                        on_change=choose_region_center,
                        help="Choosing a region selects a map center that keeps it continuous when needed. You can then change the center manually. This adjusts the 3D view, not the data filters.",
                    )
                center_option_3d = st.radio(
                    "Map center for map-depth views",
                    ("Atlantic (0°)", "Pacific (180°)"), horizontal=True,
                    key="p04_map_center", on_change=save_map_center,
                    help="The region preset selects a suitable center when necessary. You can change it manually afterward.",
                )
            else:
                region_preset_4d = saved_region
                center_option_3d = st.session_state.get("p04_saved_center", "Atlantic (0°)")
            lon_center_3d = 0 if "Atlantic" in center_option_3d else 180

            # Allow Fig3-Fig6 map views to use explicit lon/lat windows from the sidebar.
            # Fig3-Fig6 の地図表示範囲を、サイドバーから緯度経度で直接調整できるようにする。
            if ref_data == data_source_ENVGEO:
                map_lon_default = (120, 145)
                map_lat_default = (20, 45)
                lon_slider_min, lon_slider_max = (0, 360) if lon_center_3d == 180 else (-180, 180)
            elif ref_data == data_source_AROUND_JAPAN:
                map_lon_default = (120, 160)
                map_lat_default = (20, 60)
                lon_slider_min, lon_slider_max = (0, 360) if lon_center_3d == 180 else (-180, 180)
            else:
                map_lon_default = (0, 360) if lon_center_3d == 180 else (-180, 180)
                map_lat_default = (-90, 90)
                lon_slider_min, lon_slider_max = (0, 360) if lon_center_3d == 180 else (-180, 180)
            lat_slider_min, lat_slider_max = -90, 90

            if region_preset_4d != "Dataset default":
                if show_map_settings and region_longitude_range(
                    envgeo_utils.MAP_REGION_PRESETS[region_preset_4d]["bounds"], lon_center_3d
                ) is None:
                    st.warning("The selected region crosses the edge of this map center. Choose the other center to display the region continuously.")
                map_lon_default, map_lat_default = region_bounds_for_4d(
                    envgeo_utils.MAP_REGION_PRESETS[region_preset_4d]["bounds"],
                    lon_slider_min,
                    lon_slider_max,
                    lat_slider_min,
                    lat_slider_max,
                    lon_center_3d,
                )

            figure_scale_state_key = (
                f"figure_scale::{ref_data}::{lon_center_3d}::{region_preset_4d}"
            )
            saved_ranges = st.session_state.setdefault("p04_saved_map_ranges", {})
            if restore_display is not None:
                st.session_state[f'{figure_scale_state_key}::marker_size'] = restore_display['marker_size']
                if 'longitude_range' in restore_display:
                    restored_lon = tuple(restore_display['longitude_range'])
                    restored_lat = tuple(restore_display['latitude_range'])
                    saved_ranges[figure_scale_state_key] = (restored_lon, restored_lat)
                    for suffix, value in zip(('lon_min', 'lon_max', 'lat_min', 'lat_max'), (*restored_lon, *restored_lat)):
                        st.session_state[f'{figure_scale_state_key}::{suffix}'] = int(value)
            previous_lon, previous_lat = saved_ranges.get(
                figure_scale_state_key, (map_lon_default, map_lat_default)
            )
            if show_map_settings:
                def fit_uploaded_locations():
                    current_lon = (
                        st.session_state.get(f"{figure_scale_state_key}::lon_min", previous_lon[0]),
                        st.session_state.get(f"{figure_scale_state_key}::lon_max", previous_lon[1]),
                    )
                    current_lat = (
                        st.session_state.get(f"{figure_scale_state_key}::lat_min", previous_lat[0]),
                        st.session_state.get(f"{figure_scale_state_key}::lat_max", previous_lat[1]),
                    )
                    if current_lon[0] >= current_lon[1] or current_lat[0] >= current_lat[1]:
                        current_lon, current_lat = previous_lon, previous_lat
                    _, filtered_uploads = envgeo_utils.split_uploaded_rows(df1, envgeo_utils.UPLOADED_DATA_LABEL)
                    fitted = envgeo_utils.fit_region_and_uploaded_locations(
                        current_lon, current_lat, lon_center_3d, filtered_uploads
                    )
                    if fitted is None:
                        st.session_state.p04_fit_message = "No filtered uploaded locations have valid coordinates."
                        return
                    center, fitted_lon, fitted_lat = fitted
                    center_label = "Atlantic (0°)" if center == 0 else "Pacific (180°)"
                    st.session_state.p04_saved_center = center_label
                    st.session_state.p04_map_center = center_label
                    key = f"figure_scale::{ref_data}::{center}::{region_preset_4d}"
                    st.session_state.p04_saved_map_ranges[key] = (fitted_lon, fitted_lat)
                    for suffix, value in zip(("lon_min", "lon_max", "lat_min", "lat_max"), (*fitted_lon, *fitted_lat)):
                        st.session_state[f"{key}::{suffix}"] = int(value)
                    st.session_state.p04_fit_message = "3D map extent fitted to the current region and valid uploaded locations."

                with fit_col:
                    st.button(
                        "Fit region and uploaded locations", on_click=fit_uploaded_locations,
                        help="Expand the 3D map view to include filtered uploaded locations with valid coordinates. Data filters and CSV rows are unchanged.",
                    )
                if st.session_state.get("p04_fit_message"):
                    st.caption(st.session_state.pop("p04_fit_message"))
                lon_cols = st.columns(2)
                with lon_cols[0]:
                    lon_min = st.number_input("Longitude minimum", min_value=lon_slider_min, max_value=lon_slider_max,
                                              **widget_default(f"{figure_scale_state_key}::lon_min", int(previous_lon[0])), step=1, key=f"{figure_scale_state_key}::lon_min",
                                              help="Shown in the 3D map-depth view; the sidebar filters data separately.")
                with lon_cols[1]:
                    lon_max = st.number_input("Longitude maximum", min_value=lon_slider_min, max_value=lon_slider_max,
                                              **widget_default(f"{figure_scale_state_key}::lon_max", int(previous_lon[1])), step=1, key=f"{figure_scale_state_key}::lon_max")
                lat_cols = st.columns(2)
                with lat_cols[0]:
                    lat_min = st.number_input("Latitude minimum", min_value=lat_slider_min, max_value=lat_slider_max,
                                              **widget_default(f"{figure_scale_state_key}::lat_min", int(previous_lat[0])), step=1, key=f"{figure_scale_state_key}::lat_min",
                                              help="Shown in the 3D map-depth view; the sidebar filters data separately.")
                with lat_cols[1]:
                    lat_max = st.number_input("Latitude maximum", min_value=lat_slider_min, max_value=lat_slider_max,
                                              **widget_default(f"{figure_scale_state_key}::lat_max", int(previous_lat[1])), step=1, key=f"{figure_scale_state_key}::lat_max")
                if lon_min < lon_max and lat_min < lat_max:
                    map_lon_raw, map_lat_raw = (lon_min, lon_max), (lat_min, lat_max)
                    saved_ranges[figure_scale_state_key] = (map_lon_raw, map_lat_raw)
                else:
                    st.warning("Each map minimum must be smaller than its maximum. The previous valid range is shown.")
                    map_lon_raw, map_lat_raw = previous_lon, previous_lat
            else:
                map_lon_raw, map_lat_raw = previous_lon, previous_lat

            depth_slider_max = int(sld_depth_max + 100)
            depth_key = f"{figure_scale_state_key}::depth::{depth_slider_max}"
            saved_depths = st.session_state.setdefault("p04_saved_depth_ranges", {})
            if restore_display is not None and 'depth_range' in restore_display:
                saved_depths[depth_key] = tuple(restore_display['depth_range'])
                st.session_state[f'{depth_key}::min'], st.session_state[f'{depth_key}::max'] = restore_display['depth_range']
            depth_default = saved_depths.get(depth_key, (0, int(sld_depth_max)))
            if display_option != custom_option or custom_z == "Depth_m":
                st.markdown("**Depth range**")
                depth_cols = st.columns(2)
                with depth_cols[0]:
                    depth_min = st.number_input("Depth minimum (m)", min_value=0, max_value=depth_slider_max,
                                                **widget_default(f"{depth_key}::min", int(depth_default[0])), step=10, key=f"{depth_key}::min",
                                                help="Display range of the 3D view; the sidebar filters data separately.")
                with depth_cols[1]:
                    depth_max = st.number_input("Depth maximum (m)", min_value=0, max_value=depth_slider_max,
                                                **widget_default(f"{depth_key}::max", int(depth_default[1])), step=10, key=f"{depth_key}::max")
                if depth_min < depth_max:
                    fig_depth_min, fig_depth_max = depth_min, depth_max
                    saved_depths[depth_key] = (fig_depth_min, fig_depth_max)
                else:
                    st.warning("Depth minimum must be smaller than maximum. The previous valid range is shown.")
                    fig_depth_min, fig_depth_max = depth_default
            else:
                fig_depth_min, fig_depth_max = depth_default

            st.markdown("**Markers**")
            marker_size = st.number_input(
                "Marker size",
                min_value=1,
                max_value=10,
                **widget_default(f'{figure_scale_state_key}::marker_size', 3),
                key=f"{figure_scale_state_key}::marker_size",
                help="Adjust reference points in the 3D view. Uploaded points use the sidebar marker settings unless Match reference data appearance is selected.",
            )

            map_x_range = [map_lon_raw[0], map_lon_raw[1]]
            map_y_range = [map_lat_raw[0], map_lat_raw[1]]
            map_aspectratio = get_geo_aspectratio(
                map_x_range,
                map_y_range,
                z_ratio=0.5 if ref_data == data_source_GLOBAL else 1.0
            )
            st.markdown("**Labels**")
            isotope_style = st.selectbox("Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES, key="interactive_3d_isotope_label_style")
    # Preserve the 3D marker size before the map calculates its own marker size.
    # 地点地図用に点サイズを計算し直す前に、3D図のサイズを保持する。
    figure_marker_size = marker_size
    if display_option == custom_option:
        figure_heading.subheader(display_option)
    else:
        selected_index = options.index(display_option)
        default_colors = ['Temperature_degC', 'd18O', 'd18O', 'Temperature_degC', 'Salinity', 'd-excess']
        if standard_colors[selected_index] == default_colors[selected_index]:
            figure_heading.subheader(display_option)
        else:
            axis_titles = ['Salinity–δ18O–depth', 'Salinity–temperature–depth',
                           'Map–depth', 'Map–depth', 'Map–depth', 'Map–depth']
            figure_heading.subheader(f"{axis_titles[selected_index]} — color: {label_for_column(standard_colors[selected_index])} (Fig.{selected_index + 1})")
    # -------------------------------------------------------------------------
    # Cache control / キャッシュ制御
    # -------------------------------------------------------------------------

    with st.expander('Plot details', expanded=False):
        st.caption("Counts include points outside the 3D view. Filter data in the sidebar; adjust the view in Figure controls. CSV Plotted refers to the 3D figure and includes points outside the visible range.")
        st.caption("Rows need finite axis values. Points without color values are shown in gray when enabled. Fixed-color uploaded points do not need a color value unless it is an axis.")

    if st.sidebar.button("🔄 Clear cache"):
        envgeo_utils.clear_app_cache()
        st.rerun()

    def show_current_filtered_tables():
        st.subheader("Filtered Datasets (CSV Download)")
        st.caption("All filtered rows are included; Plotted can include points outside the 3D view.")
        if display_option == custom_option:
            required = list(dict.fromkeys([custom_x, custom_y, custom_z, custom_color]))
            upload_required = list(dict.fromkeys([custom_x, custom_y, custom_z]))
            reference_required = upload_required.copy()
        else:
            idx = options.index(display_option)
            required = list(dict.fromkeys(standard_axes[idx] + [standard_colors[idx]]))
            upload_required = list(dict.fromkeys(standard_axes[idx]))
            reference_required = upload_required.copy()
        if not uploaded_style.get('show_reference_missing_color', False):
            reference_required = required.copy()
        if not (envgeo_user_data.interactive_fixed_upload_color(uploaded_style) or uploaded_style.get('show_uploaded_missing_color', False)):
            upload_required = required.copy()
        is_map_depth = (display_option in options[2:6] or
                        (display_option == custom_option and custom_is_map_template))
        if is_map_depth:
            required = list(dict.fromkeys(required + ['Longitude_degE', 'Latitude_degN']))
            upload_required = list(dict.fromkeys(upload_required + ['Longitude_degE', 'Latitude_degN']))
            reference_required = list(dict.fromkeys(reference_required + ['Longitude_degE', 'Latitude_degN']))
        ref_rows, upload_rows = envgeo_utils.split_uploaded_rows(df1, envgeo_utils.UPLOADED_DATA_LABEL)
        coordinate_condition = valid_location_coordinates if is_map_depth else None
        envgeo_utils.display_separate_filtered_tables(
            ref_rows, upload_rows, reference_required, 'interactive_3d', uploaded_required_columns=upload_required,
            reference_condition=coordinate_condition, uploaded_condition=coordinate_condition,
            condition_reason='Invalid map coordinates', require_finite=True,
            plot_description='the selected 3D figure',
            dataframe_keys=True, prepared_downloads=True,
        )

    def show_empty_plot():
        st.markdown(f":blue[Filtered plot: 0 / {len(df1):,} plotted "
                   f"({len(df1):,} excluded; see filtered datasets for reasons).]")
        if 'Dataset' in df1.columns:
            upload_total = int(df1['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
            if upload_total:
                st.caption(f"Uploaded data: 0 / {upload_total:,} plotted in the 3D figure.")
        st.info("No rows have the valid values required for the selected 3D figure.")
        st.subheader("Sampling Location Map")
        st.markdown(":blue[Map locations: 0 / 0 3D-plot rows have valid coordinates.]")
        st.info("No 3D-plot rows are available for the sampling location map.")
        show_current_filtered_tables()

    # =============================================================================
    # Standard 4D figure definitions / 標準4D図の定義
    # =============================================================================

    # -------------------------------------------------------------------------
    # Fig.1: Salinity–δ18O–depth–temperature / 塩分–δ18O–深度–水温
    # -------------------------------------------------------------------------
    # Keep rows that contain all variables required by this figure.
    # この図に必要な全変数を持つ行だけを描画対象にする。
    original_len_df1 = len(df1)
    df_fig1 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[0], standard_colors[0], uploaded_style)].copy()
    removed_num_fig1 = original_len_df1 - len(df_fig1)
    plotted_num_fig1 = original_len_df1 - removed_num_fig1

    df_fig1[standard_colors[0]] = pd.to_numeric(df_fig1[standard_colors[0]], errors='coerce')

    fig1=px.scatter_3d(df_fig1, x='Salinity', y='d18O', z='Depth_m',
                    color=standard_colors[0],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    hover_data={
                        "lat": True,  
                        "lon": True,  
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                    }
                )
                

    # Marker style / マーカー表示
    fig1.update_traces(
        mode='markers',
        marker = dict(size = 3),
    )
    

    
    # Figure layout / 図のレイアウト
    fig1.update_layout(
        scene=dict(
            # Axis labels / 軸ラベル
            xaxis_title='Salinity',
            yaxis_title=label_for_column('d18O'),
            zaxis_title='Water Depth',
            
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min], 
                autorange=False
            ),
            
            # Aspect ratio / 縦横比
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1),
            
            # Initial camera angle / 初期カメラ角度
            camera=dict(
                eye=dict(x=-0.6, y=-1.1, z=1.9),
                center=dict(x=0, y=0, z=-0.1)
            )
        ),
        margin=dict(r=20, l=10, b=10, t=10)
    )
    
    
    fig1.update_traces(marker=dict(size=marker_size))
    

    

    # -------------------------------------------------------------------------
    # Fig.2: Salinity–temperature–depth–δ18O / 塩分–水温–深度–δ18O
    # -------------------------------------------------------------------------
    # Keep rows that contain all variables required by this figure.
    # この図に必要な全変数を持つ行だけを描画対象にする。
    original_len_df1 = len(df1)
    df_fig2 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[1], standard_colors[1], uploaded_style)].copy()
    removed_num_fig2 = original_len_df1 - len(df_fig2)
    plotted_num_fig2 = original_len_df1 - removed_num_fig2

    df_fig2[standard_colors[1]] = pd.to_numeric(df_fig2[standard_colors[1]], errors='coerce')

    fig2=px.scatter_3d(df_fig2, x='Salinity', y='Temperature_degC', z='Depth_m',
                    color=standard_colors[1],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    hover_data={
                        "lat": True,  
                        "lon": True,  
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                    }
                )
                

    # Marker style / マーカー表示
    fig2.update_traces(
        mode='markers',
        marker = dict(size = 3),
    )
    

    # Figure layout / 図のレイアウト
    fig2.update_layout(
        scene=dict(
            # Axis labels / 軸ラベル
            xaxis_title='Salinity',
            yaxis_title='Temperature (C)',
            zaxis_title='Water Depth',
            
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min],
                autorange=False
            ),
            
            # Aspect ratio and camera / 縦横比とカメラ
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(
                eye=dict(x=-0.6, y=-1.1, z=1.9),
                center=dict(x=0, y=0, z=-0.1)
            )
        ),
        margin=dict(r=20, l=10, b=10, t=10)
    )

    fig2.update_traces(marker=dict(size=marker_size))
    

    # -------------------------------------------------------------------------
    # Fig.3: Map–depth–δ18O / 地図–深度–δ18O
    # -------------------------------------------------------------------------
    

    original_len_df1 = len(df1)
    df_fig3 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[2], standard_colors[2], uploaded_style) & valid_location_coordinates(df1)].copy()
    # Use center-adjusted longitude only for plotting; keep original Longitude_degE for hover/readout.
    # 描画用だけ中心に合わせた経度を使い、表示値は元の Longitude_degE を保つ。
    df_fig3['lon_plot'] = normalize_lon_to_center(df_fig3['lon'], lon_center_3d)

    removed_num_fig3 = original_len_df1 - len(df_fig3)
    plotted_num_fig3 = original_len_df1 - removed_num_fig3

    coastline_x, coastline_y = envgeo_utils.load_coastline_data(ref_data)
    # Coastline segments also need center-adjusted longitude with explicit breaks at wrap boundaries.
    # 海岸線も中心に合わせた経度へ変換し、折り返し境界では明示的に線を切る。
    coastline_x_plot, coastline_y_plot = wrap_coastline_with_breaks(coastline_x, coastline_y, lon_center_3d)
    
    df_fig3[standard_colors[2]] = pd.to_numeric(df_fig3[standard_colors[2]], errors='coerce')

    fig3=px.scatter_3d(df_fig3, x='lon_plot', y='lat', z='Depth_m',
                    color=standard_colors[2],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    hover_data={
                        "lat": True,  
                        "Longitude_degE": True,  
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                    }
                )
   

    
    # Marker style / マーカー表示
    fig3.update_traces(
        mode='markers',
        marker = dict(size = 3),
        name='d18O'
        )
    
    fig3.update_traces(marker=dict(size=marker_size))
    
    # Figure layout / 図のレイアウト
    fig3.update_layout(
        scene=dict(
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min],
                autorange=False
            ),
            )
        )
    
  
    
    # Apply shared map-depth layout / 共通の地図・深度レイアウトを適用する。
    x_range = map_x_range
    y_range = map_y_range
    
    fig3 = envgeo_utils.apply_common_layout(
        fig3, 
        ref_data, 
        fig_depth_max, 
        fig_depth_min, 
        x_range=x_range, 
        y_range=y_range
    )
    fig3.update_layout(scene=dict(aspectmode='manual', aspectratio=map_aspectratio))
    
    
    # Coastline guides / 海岸線の補助表示
    fig3.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_min] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='blue', width=0.8),
        hoverinfo='none'
        ))
    # Place the gray coastline on the figure bottom instead of the dataset deepest sample.
    # 灰色の海岸線はデータ最深点ではなく、図の底面に合わせて描画する。
    fig3.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_max] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='gray', width=0.5),
        hoverinfo='none'
        ))
    
    
    
    # -------------------------------------------------------------------------
    # Fig.4: Map–depth–temperature / 地図–深度–水温
    # -------------------------------------------------------------------------
        
    original_len_df1 = len(df1)
    df_fig4 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[3], standard_colors[3], uploaded_style) & valid_location_coordinates(df1)].copy()
    # Use center-adjusted longitude only for plotting; keep original Longitude_degE for hover/readout.
    # 描画用だけ中心に合わせた経度を使い、表示値は元の Longitude_degE を保つ。
    df_fig4['lon_plot'] = normalize_lon_to_center(df_fig4['lon'], lon_center_3d)
    
    removed_num_fig4 = original_len_df1 - len(df_fig4)
    plotted_num_fig4 = original_len_df1 - removed_num_fig4

    coastline_x, coastline_y = envgeo_utils.load_coastline_data(ref_data)
    # Coastline segments also need center-adjusted longitude with explicit breaks at wrap boundaries.
    # 海岸線も中心に合わせた経度へ変換し、折り返し境界では明示的に線を切る。
    coastline_x_plot, coastline_y_plot = wrap_coastline_with_breaks(coastline_x, coastline_y, lon_center_3d)

    df_fig4[standard_colors[3]] = pd.to_numeric(df_fig4[standard_colors[3]], errors='coerce')

    fig4=px.scatter_3d(df_fig4, x='lon_plot', y='lat', z='Depth_m',
                    color=standard_colors[3],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    hover_data={
                        "lat": True,  
                        "Longitude_degE": True,  
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                    }
                )
    
    
    
    # Marker style / マーカー表示
    fig4.update_traces(
        mode='markers',
        marker = dict(size = 3),
        name='Temperature'
        )
        
    fig4.update_traces(marker=dict(size=marker_size))
    
    
        
    # Figure layout / 図のレイアウト
    fig4.update_layout(
        scene=dict(
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min],
                autorange=False
            ),
            )
        )

    

    # Apply shared map-depth layout / 共通の地図・深度レイアウトを適用する。
    x_range = map_x_range
    y_range = map_y_range
    
    fig4 = envgeo_utils.apply_common_layout(
        fig4, 
        ref_data, 
        fig_depth_max, 
        fig_depth_min, 
        x_range=x_range, 
        y_range=y_range
    )
    fig4.update_layout(scene=dict(aspectmode='manual', aspectratio=map_aspectratio))
    
    
    
    # Coastline guides / 海岸線の補助表示
    fig4.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_min] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='blue', width=0.8),
        hoverinfo='none'
        ))
    
    # Place the gray coastline on the figure bottom instead of the dataset deepest sample.
    # 灰色の海岸線はデータ最深点ではなく、図の底面に合わせて描画する。
    fig4.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_max] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='gray', width=0.5),
        hoverinfo='none'
        ))
    
    
    
    # -------------------------------------------------------------------------
    # Fig.5: Map–depth–salinity / 地図–深度–塩分
    # -------------------------------------------------------------------------

        
    original_len_df1 = len(df1)
    df_fig5 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[4], standard_colors[4], uploaded_style) & valid_location_coordinates(df1)].copy()
    # Use center-adjusted longitude only for plotting; keep original Longitude_degE for hover/readout.
    # 描画用だけ中心に合わせた経度を使い、表示値は元の Longitude_degE を保つ。
    df_fig5['lon_plot'] = normalize_lon_to_center(df_fig5['lon'], lon_center_3d)

    removed_num_fig5 = original_len_df1 - len(df_fig5)
    plotted_num_fig5 = original_len_df1 - removed_num_fig5

     
    
    coastline_x, coastline_y = envgeo_utils.load_coastline_data(ref_data)
    # Coastline segments also need center-adjusted longitude with explicit breaks at wrap boundaries.
    # 海岸線も中心に合わせた経度へ変換し、折り返し境界では明示的に線を切る。
    coastline_x_plot, coastline_y_plot = wrap_coastline_with_breaks(coastline_x, coastline_y, lon_center_3d)
    
    df_fig5[standard_colors[4]] = pd.to_numeric(df_fig5[standard_colors[4]], errors='coerce')

    fig5=px.scatter_3d(df_fig5, x='lon_plot', y='lat', z='Depth_m',
                    color=standard_colors[4],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    
                    hover_data={
                        "lat": True,  # 名前を表示
                        "Longitude_degE": True,  # 値を表示
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                    }
                )
    

    
    # Marker style / マーカー表示
    fig5.update_traces(
        mode='markers',
        marker = dict(size = 3),
        name='Salinity'
        )
        
    fig5.update_traces(marker=dict(size=marker_size))

        
    # Figure layout / 図のレイアウト
    fig5.update_layout(
        scene=dict(
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min],
                autorange=False
            ),
            )
        )

    
    
    # Apply shared map-depth layout / 共通の地図・深度レイアウトを適用する。
    x_range = map_x_range
    y_range = map_y_range
    
    fig5 = envgeo_utils.apply_common_layout(
        fig5, 
        ref_data, 
        fig_depth_max, 
        fig_depth_min, 
        x_range=x_range, 
        y_range=y_range
    )
    fig5.update_layout(scene=dict(aspectmode='manual', aspectratio=map_aspectratio))
    
    
    
    # Coastline guides / 海岸線の補助表示
    fig5.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_min] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='blue', width=0.8),
        hoverinfo='none'
        ))
    
    # Place the gray coastline on the figure bottom instead of the dataset deepest sample.
    # 灰色の海岸線はデータ最深点ではなく、図の底面に合わせて描画する。
    fig5.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_max] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='gray', width=0.5),
        hoverinfo='none'
        ))
    
    
    
    
    # -------------------------------------------------------------------------
    # Fig.6: Map–depth–d-excess / 地図–深度–d-excess
    # -------------------------------------------------------------------------
    

    original_len_df1 = len(df1)
    
    df_fig6 = df1.loc[envgeo_user_data.interactive_color_validity(df1, standard_axes[5], standard_colors[5], uploaded_style) & valid_location_coordinates(df1)].copy()
    # Use center-adjusted longitude only for plotting; keep original Longitude_degE for hover/readout.
    # 描画用だけ中心に合わせた経度を使い、表示値は元の Longitude_degE を保つ。
    df_fig6['lon_plot'] = normalize_lon_to_center(df_fig6['lon'], lon_center_3d)

    removed_num_fig6 = original_len_df1 - len(df_fig6)
    plotted_num_fig6 = original_len_df1 - removed_num_fig6

        
    
    coastline_x, coastline_y = envgeo_utils.load_coastline_data(ref_data)
    # Coastline segments also need center-adjusted longitude with explicit breaks at wrap boundaries.
    # 海岸線も中心に合わせた経度へ変換し、折り返し境界では明示的に線を切る。
    coastline_x_plot, coastline_y_plot = wrap_coastline_with_breaks(coastline_x, coastline_y, lon_center_3d)

    df_fig6[standard_colors[5]] = pd.to_numeric(df_fig6[standard_colors[5]], errors='coerce')

    fig6=px.scatter_3d(df_fig6, x='lon_plot', y='lat', z='Depth_m',
                    color=standard_colors[5],
                    width=700,
                    height=600,
                    color_continuous_scale=map_colorscale,
                    hover_data={
                        "lat": True,  
                        "Longitude_degE": True,  
                        "d18O": True, 
                        "dD": True, 
                        "Salinity": True, 
                        "Temperature_degC": True, 
                        "Year": True, 
                        "Month": True, 
                        "Day": True, 
                        "Cruise": True, 
                        "Station": True,
                        "Depth_m": True,
                        "reference": True, "Dataset": True,
                        "d-excess": True, 
                    }
                )
    
   
    
    # Marker style / マーカー表示
    fig6.update_traces(
        mode='markers',
        marker = dict(size = 3),
        name='d-excess'
        )
        
    fig6.update_traces(marker=dict(size=marker_size))
    
    
        
    # Figure layout / 図のレイアウト
    fig6.update_layout(
        scene=dict(
            # Reverse depth so deeper samples are lower in the view.
            # 深い試料が図の下側になるよう深度軸を反転する。
            zaxis=dict(
                range=[fig_depth_max, fig_depth_min],
                autorange=False
            ),
            )
        )
    
    
    
    # Apply shared map-depth layout / 共通の地図・深度レイアウトを適用する。
    x_range = map_x_range
    y_range = map_y_range
    
    fig6 = envgeo_utils.apply_common_layout(
        fig6, 
        ref_data, 
        fig_depth_max, 
        fig_depth_min, 
        x_range=x_range, 
        y_range=y_range
    )
    fig6.update_layout(scene=dict(aspectmode='manual', aspectratio=map_aspectratio))
    
    
    # Coastline guides / 海岸線の補助表示
    fig6.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_min] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='blue', width=0.8),
        hoverinfo='none'
        ))
    # Place the gray coastline on the figure bottom instead of the dataset deepest sample.
    # 灰色の海岸線はデータ最深点ではなく、図の底面に合わせて描画する。
    fig6.add_traces(go.Scatter3d(x=coastline_x_plot, y=coastline_y_plot, z=[fig_depth_max] * len(coastline_x_plot), mode='lines',     marker = dict(size = 3),
        name='coastline', line=dict(color='gray', width=0.5),
        hoverinfo='none'
        ))
    
    

    
    if display_option == custom_option:
        custom_required_columns = list(dict.fromkeys([custom_x, custom_y, custom_z, custom_color]))
        custom_valid = envgeo_user_data.interactive_color_validity(df1, [custom_x, custom_y, custom_z], custom_color, uploaded_style)
        if custom_is_map_template:
            custom_valid &= valid_location_coordinates(df1)
        df_custom = df1.loc[custom_valid].copy()
        removed_num_custom = len(df1) - len(df_custom)
        plotted_num_custom = len(df_custom)
        if df_custom.empty:
            show_empty_plot()
            return

        # Plotly and range calculations need numeric values; exports retain the
        # original uploaded columns in df1, including numeric-looking strings.
        for column in custom_required_columns:
            df_custom[column] = pd.to_numeric(df_custom[column], errors='coerce')

        plot_x = custom_x
        plot_y = custom_y
        if custom_is_map_template:
            # Use the same map-centered longitude frame as Fig.3-Fig.6.
            # Fig.3-Fig.6 と同じ地図中心の経度系と海岸線を使う。
            df_custom["lon_plot"] = normalize_lon_to_center(df_custom["lon"], lon_center_3d)
            plot_x = "lon_plot"
            plot_y = "lat"

        target_fig = px.scatter_3d(
            df_custom,
            x=plot_x,
            y=plot_y,
            z=custom_z,
            color=custom_color,
            width=700,
            height=600,
            color_continuous_scale=map_colorscale,
            hover_data={
                column: True for column in [
                    "Longitude_degE",
                    "Latitude_degN",
                    "Depth_m",
                    "d18O",
                    "dD",
                    "d-excess",
                    "Salinity",
                    "Temperature_degC",
                    "Year",
                    "Month",
                    "Day",
                    "Cruise",
                    "Station",
                    "reference",
                ] if column in df_custom.columns
            },
        )
        target_fig.update_traces(mode="markers", marker=dict(size=marker_size))
        z_axis_settings = {}
        if custom_z == "Depth_m":
            z_axis_settings = dict(range=[fig_depth_max, fig_depth_min], autorange=False)
        if custom_is_map_template:
            target_fig.update_layout(scene=dict(zaxis=z_axis_settings))
            target_fig = envgeo_utils.apply_common_layout(
                target_fig,
                ref_data,
                fig_depth_max,
                fig_depth_min,
                x_range=map_x_range,
                y_range=map_y_range,
            )
            target_fig.update_layout(scene=dict(aspectmode="manual", aspectratio=map_aspectratio))

            custom_coastline_x, custom_coastline_y = envgeo_utils.load_coastline_data(ref_data)
            custom_coastline_x_plot, custom_coastline_y_plot = wrap_coastline_with_breaks(
                custom_coastline_x,
                custom_coastline_y,
                lon_center_3d,
            )
            target_fig.add_traces(
                go.Scatter3d(
                    x=custom_coastline_x_plot,
                    y=custom_coastline_y_plot,
                    z=[fig_depth_min] * len(custom_coastline_x_plot),
                    mode="lines",
                    name="coastline",
                    line=dict(color="blue", width=0.8),
                    hoverinfo="none",
                )
            )
            target_fig.add_traces(
                go.Scatter3d(
                    x=custom_coastline_x_plot,
                    y=custom_coastline_y_plot,
                    z=[fig_depth_max] * len(custom_coastline_x_plot),
                    mode="lines",
                    name="coastline",
                    line=dict(color="gray", width=0.5),
                    hoverinfo="none",
                )
            )
        else:
            target_fig.update_layout(
                scene=dict(
                    xaxis_title=label_for_column(custom_x),
                    yaxis_title=label_for_column(custom_y),
                    zaxis_title=label_for_column(custom_z),
                    zaxis=z_axis_settings,
                    aspectmode="manual",
                    aspectratio=dict(x=1, y=1, z=1),
                    camera=dict(
                        eye=dict(x=-0.6, y=-1.1, z=1.9),
                        center=dict(x=0, y=0, z=-0.1),
                    ),
                ),
                margin=dict(r=20, l=10, b=10, t=10),
            )
        plot_key = "p_custom_4d"
        df_map = df_custom
    elif display_option == options[0]:
        target_fig = fig1
        plot_key = "p1"
        df_map = df_fig1
    elif display_option == options[1]:
        target_fig = fig2
        plot_key = "p2"
        df_map = df_fig2
    elif display_option == options[2]:
        target_fig = fig3
        plot_key = "p3"
        df_map = df_fig3
    elif display_option == options[3]:
        target_fig = fig4
        plot_key = "p4"
        df_map = df_fig4
    elif display_option == options[4]:
        target_fig = fig5
        plot_key = "p5"
        df_map = df_fig5
    else:
        target_fig = fig6
        plot_key = "p6"
        df_map = df_fig6
    plotted_count = len(df_map)
    excluded_count = len(df1) - plotted_count
    plot_count_text = (f"Filtered plot: {plotted_count:,} / {len(df1):,} plotted "
                       f"({excluded_count:,} excluded; see CSV for reasons).")
    if 'Dataset' in df1.columns:
        upload_total = int(df1['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
        upload_plotted = int(df_map['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
        if upload_total:
            plot_count_text += f" Uploaded data: {upload_plotted:,} / {upload_total:,} plotted in the 3D figure."
    st.markdown(f":blue[{plot_count_text}]")
    if df_map.empty:
        st.info("No rows have the valid values required for the selected 3D figure.")
        st.subheader("Sampling Location Map")
        st.markdown(":blue[Map locations: 0 / 0 3D-plot rows have valid coordinates.]")
        st.info("No 3D-plot rows are available for the sampling location map.")
        show_current_filtered_tables()
        return

    # =============================================================================
    # Colorbar controls and figure output / カラーバー操作と図の出力
    # =============================================================================
    # Standard figures use these short color-variable labels.
    # 標準図には以下の短い色変数ラベルを用いる。
    c_int = standard_colors
    c_lbl = [label_for_column(column) for column in c_int]

    # Dataset-specific default color ranges / データセット別の初期色範囲
    if ref_data == data_source_ENVGEO:
        default_ranges = {
            "Temperature_degC": (5.0, 28.0),
            "d18O": (-1.5, 1.0),
            "Salinity": (33.5, 35.0),
            "d-excess": (-2.0, 2.0)
        }
    else:
        default_ranges = {
            "Temperature_degC": (-2.0, 30.0),
            "d18O": (-5.0, 2.0),
            "Salinity": (30.0, 37.0),
            "d-excess": (-5.0, 20.0)
        }

    # Resolve the active color variable / 現在の色変数を決定する。
    if display_option == custom_option:
        t_col = custom_color
        t_lbl = label_for_column(custom_color)
    else:
        idx = options.index(display_option) if display_option in options else 0
        t_col = c_int[idx]
        t_lbl = c_lbl[idx]

    # Active colorbar range / 現在のカラーバー範囲
    v_min_actual = float(df_map[t_col].min())
    v_max_actual = float(df_map[t_col].max())

    # Fall back to data limits when no default range is defined.
    # 初期範囲が未定義ならデータの最小・最大値を用いる。
    d_range = default_3d_color_range(v_min_actual, v_max_actual, default_ranges.get(t_col))

    with colorbar_slot.container():
        r_3d = color_range_inputs(
            f"Colorbar range: {t_lbl}", *d_range,
            f"p04_3d_color_{envgeo_utils.safe_filename_text(t_col)}_{envgeo_utils.safe_filename_text(display_option)}",
        )

    # Apply colorbar settings to standard figures / 標準図へカラーバー設定を適用する。
    for f_idx, f_name in enumerate(['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6']):
        if f_name in locals() and locals()[f_name] is not None:
            f = locals()[f_name]
            
            # Color variable for this standard figure / この標準図の色変数
            current_fig_col = c_int[f_idx]
            current_fig_lbl = c_lbl[f_idx]

            # Update colorbar layout / カラーバー配置を更新する。
            f.update_layout(
                coloraxis_colorbar=dict(
                    title=current_fig_lbl,
                    orientation="h",
                    yanchor="top",
                    y=-0.15,
                    x=0.5,
                    xanchor="center",
                    thickness=15
                ),
                margin=dict(b=100)
            )

            # Apply the active range to figures using the same color variable.
            # 同じ色変数を用いる図へ現在の範囲を適用する。
            if current_fig_col == t_col:
                f.update_coloraxes(cmin=r_3d[0], cmax=r_3d[1])
            else:
                # Keep defaults for other color variables / 他の色変数は初期範囲を使う。
                c_min, c_max = default_ranges.get(current_fig_col, (None, None))
                if c_min is not None:
                    f.update_coloraxes(cmin=c_min, cmax=c_max)

    if display_option == custom_option:
        target_fig.update_layout(
            coloraxis_colorbar=dict(
                title=t_lbl,
                orientation="h",
                yanchor="top",
                y=-0.15,
                x=0.5,
                xanchor="center",
                thickness=15,
            ),
            margin=dict(b=100),
        )
        target_fig.update_coloraxes(cmin=r_3d[0], cmax=r_3d[1])

    envgeo_utils.apply_plotly_isotope_labels(target_fig, isotope_style)
    if display_option in options[2:6] or (display_option == custom_option and custom_is_map_template):
        target_fig.update_layout(scene_camera=map_depth_camera_for_aspect(target_fig.layout.scene.camera, map_aspectratio))
    uploaded_curve, uploaded_positions = envgeo_user_data.add_interactive_uploaded_overlay(target_fig, df_map, uploaded_style)
    if uploaded_curve is None:
        color_curves = {0: list(range(len(df_map)))}
    else:
        upload_set = set(uploaded_positions)
        color_curves = {0: [i for i in range(len(df_map)) if i not in upload_set], uploaded_curve: uploaded_positions}
    envgeo_user_data.split_missing_color_traces(target_fig, df_map, t_col, color_curves, uploaded_style)
    # Keep legend entries above the 3D scene so they do not use its right side.
    target_fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom"))
    # Render selected 3D/4D figure / 選択した3D/4D図を描画する。
    st.caption(
        "3D camera controls: drag to rotate. Use the Plotly toolbar at the upper "
        "right to switch rotation, pan, zoom, or reset the camera. Modifier keys "
        "(Shift, Control, or Command) can change drag behavior; details vary by "
        "browser and operating system."
    )
    st.caption(f"Color parameter: {t_lbl}")
    st.plotly_chart(
        target_fig,
        key=plot_key,
        config=envgeo_utils.plotly_image_config("p04_3d4d", target_fig, {'scrollZoom': True})
    )
    st.caption(envgeo_utils.SAFARI_PNG_NOTICE)
    envgeo_utils.render_prepared_export(
        "Download 3D figure HTML",
        envgeo_utils.figure_to_self_contained_html(target_fig),
        envgeo_utils.build_figure_filename("p04_3d4d", extension="html"),
        "text/html",
        key=f"{plot_key}_html_dl",
    )

    
    

    # =============================================================================
    # Linked sampling-location map / 連動する採水地点地図
    # =============================================================================
    st.divider()
    st.subheader("Sampling Location Map")
    map_plot_df = df_map.loc[valid_location_coordinates(df_map)].copy()
    st.markdown(f":blue[Map locations: {len(map_plot_df):,} / {len(df_map):,} "
               "3D-plot rows have valid coordinates.]")
    if 'Dataset' in df_map.columns:
        map_upload_total = int(df_map['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
        map_upload_count = int(map_plot_df['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
        if map_upload_total:
            st.caption(f"Uploaded locations: {map_upload_count:,} / {map_upload_total:,} "
                       "3D-plot rows shown on the map.")
    # Keep map controls compact so the map remains visible after Streamlit reruns.
    # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
    with st.popover(
        "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        map_mode = st.radio(
            "Map style",
            envgeo_utils.MAP_MODE_OPTIONS,
            **select_default('map_style_04_auto', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
            horizontal=True,
            key="map_style_04_auto",
            help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style for the sampling-location map."),
        )
        map_color_slot = st.empty()
    with st.expander('Map details', expanded=False):
        st.caption("The map shows 3D-eligible points with valid coordinates, including points outside the 3D view. The map and 3D color ranges are set separately.")
    effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)

    # If no location map is available, use the active figure's color range.
    # 地点地図がない場合は3D図の有効な色範囲を既定値として保存する。
    r_map = r_3d
    if map_plot_df.empty:
        st.info("No 3D-plot rows have valid coordinates for the sampling location map.")
    else:
        # Map extent and zoom / 地図範囲とズーム
        lat_min, lat_max = map_plot_df["Latitude_degN"].min(), map_plot_df["Latitude_degN"].max()
        lon_min, lon_max = map_plot_df["Longitude_degE"].min(), map_plot_df["Longitude_degE"].max()

        # Fallback location / データがない場合の既定位置
        default_lat, default_lon, default_zoom = 36.0, 138.0, 4.0

        if pd.isna(lat_min) or pd.isna(lon_min):
            center_lat, center_lon, auto_zoom = default_lat, default_lon, default_zoom
        else:
            center_lat = (lat_min + lat_max) / 2
            center_lon = (lon_min + lon_max) / 2
        
            lat_diff = max(lat_max - lat_min, 0.1)
            lon_diff = max(lon_max - lon_min, 0.1)
        
            # Calculate zoom from data extent / データ範囲からズームを計算する。
            map_width_px, map_height_px = 1200, 700
            zoom_lon = math.log2((map_width_px * 360) / (lon_diff * 256))
            zoom_lat = math.log2((map_height_px * 180) / (lat_diff * 256))
        
            # Leave margin around the selected extent / 選択範囲の周囲に余白を残す。
            auto_zoom = min(zoom_lon, zoom_lat) - 2.0
            auto_zoom = max(1, min(15, auto_zoom))

            # Use a broad fallback view for globally distributed points.
            # 全球規模に分布する点では広域の既定表示を用いる。
            if lon_diff > 100:
                  center_lat, center_lon, auto_zoom = default_lat, default_lon, 1.5
    
    
    

    
        # Map color settings / 地図の色設定

        m_cols = ["Temperature_degC", "d18O", "d18O", "Temperature_degC", "Salinity", "d-excess"]
        m_lbls = [label_for_column(column) for column in m_cols]
    
        # Resolve the active map color variable / 地図の色変数を決定する。
        if display_option == custom_option:
            m_target = custom_color
            m_label = label_for_column(custom_color)
        else:
            m_idx = options.index(display_option) if display_option in options else 0
            m_target = standard_colors[m_idx]
            m_label = label_for_column(m_target)

        # Map colorbar range / 地図カラーバー範囲
        mv1, mv2 = default_3d_color_range(float(df_map[m_target].min()), float(df_map[m_target].max()), None)
        with map_color_slot.container():
            r_map = color_range_inputs(
                f"Map colorbar range: {m_label}", mv1, mv2,
                f"p04_map_color_{envgeo_utils.safe_filename_text(m_target)}_{envgeo_utils.safe_filename_text(display_option)}",
            )
    
        # Build the sampling-location map / 採水地点地図を作成する。
        # Reuse the sidebar colormap choice for the final 2D location map as well.
        # 最後の 2D 地図でも、サイドバーで選んだカラーマップを共通利用する。
        c_scale_map = map_colorscale
        reference_map_df, uploaded_map_df = envgeo_utils.split_uploaded_rows(
            map_plot_df, envgeo_utils.UPLOADED_DATA_LABEL
        )
        fig_map = px.scatter_mapbox(
            reference_map_df, lat="Latitude_degN", lon="Longitude_degE",
            color=m_target,
            color_continuous_scale=c_scale_map,
            hover_data={
                "lat": True,
                "lon": True,
                "d18O": True,
                "dD": True,
                "Salinity": True,
                "Temperature_degC": True,
                "Year": True,
                "Month": True,
                "Day": True,
                "Cruise": True,
                "Station": True,
                "Depth_m": True,
                "reference": True, "Dataset": True,
                "d-excess": True,
            },
            opacity=0.6, height=500
        )
        if reference_map_df.empty:
            # Plotly Express may create an empty trace; do not expose it as a legend entry.
            fig_map.data = ()
        for trace in fig_map.data:
            trace.name = "Reference data"
            trace.showlegend = True

        # Separate uploads so a fixed marker color is not overwritten by the
        # shared color axis. The point population remains the same as df_map.
        upload_uses_scale = (uploaded_style.get("match_reference", False) or
                             uploaded_style["color_mode"] == "Use current colorbar when possible")
        upload_map_curve = None
        if not uploaded_map_df.empty:
            match_reference = uploaded_style.get("match_reference", False)
            marker_size = 8.0 if match_reference else max(6.0, math.sqrt(float(uploaded_style["size"])))
            marker_opacity = 0.6 if match_reference else float(uploaded_style["alpha"])
            if not match_reference and float(uploaded_style["outline_width"]) > 0:
                fig_map.add_trace(go.Scattermapbox(
                    lon=uploaded_map_df["Longitude_degE"], lat=uploaded_map_df["Latitude_degN"],
                    mode="markers", name="Uploaded data outline", legendgroup="uploaded_data", showlegend=False, hoverinfo="skip",
                    marker=dict(size=marker_size + 2 * float(uploaded_style["outline_width"]),
                                color=uploaded_style["outline_color"], opacity=marker_opacity),
                ))
            marker = dict(size=marker_size, opacity=marker_opacity)
            if upload_uses_scale:
                marker.update(color=pd.to_numeric(uploaded_map_df[m_target], errors="coerce"), coloraxis="coloraxis")
            else:
                marker.update(color=uploaded_style["color"])
            fig_map.add_trace(go.Scattermapbox(
                lon=uploaded_map_df["Longitude_degE"], lat=uploaded_map_df["Latitude_degN"],
                mode="markers", name="Uploaded data", legendgroup="uploaded_data", showlegend=True, marker=marker,
                text=envgeo_user_data.uploaded_map_hover_text(uploaded_map_df),
                hovertemplate="%{text}<extra></extra>",
            ))
            upload_map_curve = len(fig_map.data) - 1
        map_uploaded = map_plot_df['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).fillna(False).to_numpy() if 'Dataset' in map_plot_df else np.zeros(len(map_plot_df), dtype=bool)
        map_curves = {}
        if not reference_map_df.empty:
            map_curves[0] = np.flatnonzero(~map_uploaded).tolist()
        if upload_map_curve is not None:
            map_curves[upload_map_curve] = np.flatnonzero(map_uploaded).tolist()
        envgeo_user_data.split_missing_color_traces(fig_map, map_plot_df, m_target, map_curves, uploaded_style)



        # Apply the selected background style / 選択した背景スタイルを適用する。
        fig_map = envgeo_utils.apply_map_style(fig_map, effective_map_mode)




        # Map layout / 地図レイアウト
        fig_map.update_layout(
            coloraxis_colorbar=dict(title=m_label),
            mapbox=dict(center=dict(lat=center_lat, lon=center_lon), zoom=auto_zoom,
                        domain=dict(x=[0.0, 1.0], y=[0.0, 1.0])),
            margin=dict(l=0, r=0, t=0, b=0, autoexpand=False),
            autosize=True,
            showlegend=True,
            legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom",
                        bgcolor="rgba(255,255,255,0.85)",
                        bordercolor="rgba(150,150,150,0.5)", borderwidth=1,
                        groupclick="togglegroup"),
        )
    
        # Apply the selected colorbar range / 選択したカラーバー範囲を適用する。
        fig_map.update_coloraxes(
            cmin=r_map[0], cmax=r_map[1], colorscale=c_scale_map,
            showscale=bool(not reference_map_df.empty or (not uploaded_map_df.empty and upload_uses_scale)),
        )
        fig_map = envgeo_user_data.standardize_sampling_map_legend(fig_map)
        fig_map = envgeo_utils.standardize_map_colorbars(fig_map)

        # Use a unique widget key and enable wheel zoom.
        # 一意のwidget keyを用い、マウスホイールズームを有効にする。

        envgeo_utils.apply_plotly_isotope_labels(fig_map, isotope_style)
        st.plotly_chart(
            fig_map,
            key="dynamic_map_final",
            config=envgeo_utils.plotly_image_config("p04_map", fig_map, {'scrollZoom': True, 'displayModeBar': True})
        )
        envgeo_utils.download_map_html_with_help(
            "Download location map HTML",
            envgeo_utils.figure_to_self_contained_html(fig_map),
            envgeo_utils.build_figure_filename("p04_map", extension="html"),
            key="p04_map_html_dl", prepared=True,
        )

    # -------------------------------------------------------------------------
    # Current-view data table / 現在の表示対象データ表
    # -------------------------------------------------------------------------

    show_current_filtered_tables()

    # Save the active 3D/4D view / 表示中の3D/4D図の設定を保存する
    if not embedded:
        st.subheader('Save interactive 3D/4D settings')
        st.write('Save the current data selection, filters and active figure settings as JSON. The original data are **not included**.')
        st.caption('Restore settings from the sidebar. If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring. The filename uses the settings preparation time in UTC.')
        view = 'custom' if display_option == custom_option else f'fig{options.index(display_option) + 1}'
        modes = {custom_salinity_d18o_mode: 'salinity_d18o', custom_ts_mode: 'ts',
                 custom_map_depth_mode: 'map_depth', custom_full_mode: 'full'}
        axis_values = ((custom_x, custom_y, custom_z) if view == 'custom'
                       else settings_3d.STANDARD_AXES[view])
        display = {'view': view, 'axes': dict(zip(('x', 'y', 'z'), axis_values)),
                   'color_parameter': t_col, 'colormap': selected_colormap_label,
                   'reverse_colormap': reverse_colormap,
                   'show_reference_missing_color': uploaded_style['show_reference_missing_color'],
                   'show_uploaded_missing_color': uploaded_style['show_uploaded_missing_color'],
                   'marker_size': figure_marker_size, 'isotope_style': isotope_style, 'map_style': map_mode,
                   'color_range_3d': list(r_3d), 'color_range_map': list(r_map)}
        if view == 'custom':
            display['custom_mode'] = modes[custom_mode]
        if axis_values[2] == 'Depth_m':
            display['depth_range'] = [fig_depth_min, fig_depth_max]
        if show_map_settings:
            display.update(region_preset=region_preset_4d, map_center=center_option_3d,
                           longitude_range=list(map_lon_raw), latitude_range=list(map_lat_raw))
        try:
            snapshot = settings_3d.make_snapshot(ref_data, bundled_original, uploaded_original,
                st.session_state.get(envgeo_utils._uploaded_filter_state_key('interactive_3d'), {}),
                display, st.session_state, version)
            prepared = datetime.now(timezone.utc)
            snapshot['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
            snapshot['code_sha256'] = settings_3d.code_fingerprints()
            envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
            data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2,
                              default=lambda value: value.item()).encode('utf-8')
            settings_3d.validate(json.loads(data))
        except (ValueError, TypeError, OverflowError) as exc:
            st.warning(f'Settings cannot be saved yet: {exc}')
        else:
            filename = f"interactive_3d_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
            envgeo_settings_compat.render_settings_download('Download interactive 3D/4D settings (JSON)',
                                                            data, filename, key='interactive_3d_settings_json')
    st.session_state.pop('interactive_3d_pending_display', None)


if __name__ == '__main__':
    main()
    
