#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive 2D/2.5D visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの対話型2D/2.5D可視化ページです。

Created: 2023-05-21
Author: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30
"""

import hashlib
import json
import math
from datetime import datetime, timezone
from html import escape

import gsw  # Gibbs SeaWater / TEOS-10 for approximate σ0 reference contours only. / 近似σ0参照等値線だけに用いる。
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import envgeo_utils
import envgeo_user_data
import envgeo_interactive_2d_settings as settings_2d
import envgeo_settings_compat
from envgeo_ts_settings import select_default, widget_default

# =============================================================================
# Page configuration and plot parameters / ページ設定と描画パラメータ
# =============================================================================
version = envgeo_utils.APP_VERSION

COLOR_FILTERED_OPTIONS = {
    "d18O": "d18O",
    "dD": "dD",
    "d-excess": "d-excess",
    "Temperature": "Temperature_degC",
    "Salinity": "Salinity",
    "Water Depth": "Depth_m",
    "Latitude": "Latitude_degN",
    "Longitude": "Longitude_degE",
}

PLOT_PARAMETER_LABELS = {
    "d18O": "δ18O (‰)",
    "dD": "δD (‰)",
    "d-excess": "d-excess (‰)",
    "Temperature_degC": "Temperature (C)",
    "Salinity": "Salinity",
    "Depth_m": "Depth (m)",
    "Latitude_degN": "Latitude (degN)",
    "Longitude_degE": "Longitude (degE)",
    "Year": "Year",
    "Month": "Month",
}

CUSTOM_PLOT_PARAMETER_ORDER = [
    "d18O",
    "dD",
    "d-excess",
    "Salinity",
    "Temperature_degC",
    "Depth_m",
    "Latitude_degN",
    "Longitude_degE",
    "Year",
    "Month",
]

# =============================================================================
# Plot controls and regression helpers / 図の設定と回帰の補助関数
# =============================================================================
def available_color_filtered_options(df):
    """Return color options available in the current dataframe.

    現在のデータに存在する列だけを、色分け候補として表示します。
    """
    return {
        label: column
        for label, column in COLOR_FILTERED_OPTIONS.items()
        if column in df.columns
    }

def render_color_controls(df, key_prefix, uploaded_df=None):
    """Render color-column and colormap controls side by side.

    色分けする列とカラーマップを横並びで選択します。
    """
    col_map = available_color_filtered_options(df)
    if uploaded_df is not None and not uploaded_df.empty:
        for column in available_numeric_plot_columns(df, uploaded_df):
            if (column in uploaded_df.columns and column not in col_map.values()
                    and not str(column).startswith('_')):
                col_map[str(column)] = column
    control_col, colormap_col = st.columns([1, 1])
    with control_col:
        selected_label = st.selectbox(
            "Color parameter",
            list(col_map.keys()),
            **select_default(f'{key_prefix}_color_filtered', 0, list(col_map)),
            key=f"{key_prefix}_color_filtered",
            help=getattr(
                envgeo_utils,
                "COLOR_PARAMETER_HELP_TEXT",
                "Choose the variable used to color the plotted points or map markers.",
            ),
        )
    target_column = col_map[selected_label]
    if target_column not in COLOR_FILTERED_OPTIONS.values():
        st.caption("Points without color values are shown in gray when enabled. Axes still require valid values.")
    colormap_options = envgeo_utils.get_plotly_colormap_options(target_column)
    colormap_labels = list(colormap_options.keys())
    default_index = (
        colormap_labels.index("EnvGeo variable default")
        if "EnvGeo variable default" in colormap_labels
        else 0
    )
    with colormap_col:
        selected_colormap_label = st.selectbox(
            "Colormap",
            colormap_labels,
            **select_default(f'{key_prefix}_colormap', default_index, colormap_labels),
            key=f"{key_prefix}_colormap",
            help=(
                "Choose the color palette used for the filtered plot and matching map. "
                "cmocean palettes are designed for oceanographic data."
            ),
        )
        reverse_colormap = st.checkbox("Reverse colormap", **widget_default(f'{key_prefix}_reverse_colormap', False), key=f"{key_prefix}_reverse_colormap")
    colorscale = envgeo_utils.get_plotly_colormap(target_column, selected_colormap_label, reverse=reverse_colormap)
    return selected_label, target_column, colorscale

def available_numeric_plot_columns(df, uploaded_df=None):
    """Return numeric columns suitable for custom Plotly scatter plots.

    カスタムPlotly散布図に使える数値列を返します。
    """
    options = []
    for column in CUSTOM_PLOT_PARAMETER_ORDER:
        if column in df.columns and pd.to_numeric(df[column], errors="coerce").notna().any():
            options.append(column)
    if uploaded_df is not None and not uploaded_df.empty:
        for column in uploaded_df.columns:
            if column in options or column not in df.columns:
                continue
            if column in (envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN):
                continue
            values = uploaded_df[column]
            if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_bool_dtype(values):
                continue
            numeric = pd.to_numeric(values, errors="coerce")
            if np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
                options.append(column)
    return options

def plot_label(column):
    """Return a compact display label for a plot column.

    描画列に対応する簡潔な表示名を返します。
    """
    if column in ("d18O", "dD", "d-excess"):
        return envgeo_utils.isotope_figure_label(column, st.session_state.get("interactive_2d_isotope_label_style", "(‰)"), plotly=True)
    return PLOT_PARAMETER_LABELS.get(column, column)

def add_regression_line(fig, df, x_col, y_col, line_name="Regression line"):
    """Add a simple least-squares regression line to a Plotly scatter figure.

    試験的な近似直線を追加します。点数不足や同じX値のみの場合は何もしません。
    """
    regression_df = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(regression_df) < 2 or regression_df[x_col].nunique() < 2:
        return None

    slope, intercept = np.polyfit(regression_df[x_col], regression_df[y_col], 1)
    x_min = float(regression_df[x_col].min())
    x_max = float(regression_df[x_col].max())
    x_vals = np.array([x_min, x_max])
    y_vals = slope * x_vals + intercept
    r_value = regression_df[x_col].corr(regression_df[y_col])
    stats_text = f"y = {slope:.3g}x + {intercept:.3g} | R = {r_value:.2f}"
    fig.add_scatter(
        x=x_vals,
        y=y_vals,
        mode="lines",
        line=dict(color="black", width=2),
        name=f"{line_name}: {stats_text}",
        hoverinfo="name",
    )
    return stats_text

def render_regression_stats(stats_text):
    """Render compact regression statistics below the plot.

    図の下に簡潔な回帰統計量を表示します。
    """
    if not stats_text:
        st.caption("Regression unavailable")
        return

    st.markdown(
        f"""
        <div style="
            margin-top: 0.18rem;
            margin-bottom: 0.6rem;
            padding: 0.38rem 0.55rem;
            border: 1px solid #d1d5db;
            border-radius: 6px;
            background: #f9fafb;
            color: #374151;
            font-size: 0.82rem;
            line-height: 1.35;
            white-space: nowrap;
        ">
            <strong>Regression</strong>&nbsp;&nbsp;{stats_text}
        </div>
        """,
        unsafe_allow_html=True,
    )

# =============================================================================
# Point selection and filtered tables / 点の選択と絞り込み結果の表
# =============================================================================
def selected_point_indices(selected_points, max_len, scatter_curve_number=0,
                           uploaded_curve_number=None, uploaded_positions=(), curve_positions=None):
    """Return selected indices from the main scatter trace only.

    近似直線などの追加traceが混ざっても、元の散布点だけを地図連動に使います。
    ``scatter_curve_number`` is the Plotly curve number of the scatter trace;
    use 1 when a background trace such as a σ0 contour is prepended.

    ``scatter_curve_number`` は散布図traceのPlotly curve番号です。σ0等値線
    のような背景traceを散布図の前に追加する場合は1を渡します。
    """
    indices = []
    # A split reference trace uses positions excluding uploaded rows.
    # 同梱点を分けたtraceの番号を、元のデータ行に戻す。
    reference_positions = None
    if uploaded_curve_number is not None:
        uploaded_set = set(uploaded_positions)
        reference_positions = [index for index in range(max_len) if index not in uploaded_set]
    for point in selected_points or []:
        curve = point.get("curveNumber", 0)
        point_index = point.get("pointIndex")
        if point_index is None:
            continue
        if curve_positions is not None:
            positions = curve_positions.get(curve, [])
            if 0 <= point_index < len(positions):
                indices.append(positions[point_index])
            continue
        if curve == uploaded_curve_number and uploaded_curve_number is not None:
            if 0 <= point_index < len(uploaded_positions):
                indices.append(uploaded_positions[point_index])
            continue
        if curve != scatter_curve_number:
            continue
        if reference_positions is not None:
            if 0 <= point_index < len(reference_positions):
                indices.append(reference_positions[point_index])
        elif 0 <= point_index < max_len:
            indices.append(point_index)
    return list(dict.fromkeys(indices))

def start_in_zoom_mode(fig):
    """Start in zoom mode; the toolbar activates Box/Lasso selection events.

    初期操作をズームとし、ツールバーでBox/Lassoの選択を有効にする。
    """
    fig.update_layout(dragmode="zoom")
    return fig


def show_selection_tip(has_uploaded_data=False, locations=False):
    """Show a compact guide above Plotly selection figures.

    Box/Lasso 選択の説明を、図の直上に見やすく表示します。
    """
    refresh_tip = (
        "If reference points disappear after selection, click the zoom-in or zoom-out button once to refresh the display."
        if has_uploaded_data else ""
    )
    box_tip = "If the selection does not update, select Box Select or Lasso Select again."
    selection_tip = (
        "to select sampling locations and export their data as CSV."
        if locations else "to highlight matching sampling locations on the map."
    )
    st.markdown(
        '<div style="margin: 0.25rem 0 0.8rem 0; padding: 0.55rem 0.75rem; '
        'border-left: 4px solid #3b82f6; background: #eef6ff; color: #1f2937; '
        'font-size: 0.92rem; line-height: 1.45;">'
        '<strong>Tip:</strong> Select <strong>Box Select</strong> or <strong>Lasso Select</strong> in the toolbar '
        f'{selection_tip} {refresh_tip} {box_tip}</div>',
        unsafe_allow_html=True,
    )


def show_filtered_csv_heading(locations=False):
    st.subheader("Filtered Datasets (CSV Download)")
    target = "the sampling locations map" if locations else "the scatter plot, not the map"
    st.caption(f"These tables contain all filtered rows. Plotted refers to {target}; see Plot exclusion reason for details.")


def plot_validity(frame, required_columns, locations=False):
    """Apply the same finite-value rules to plotting and CSV exports. / 図とCSVに同じ有限値の判定を使う。"""
    numeric = frame.reindex(columns=list(dict.fromkeys(required_columns))).apply(pd.to_numeric, errors="coerce")
    valid = pd.Series(np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all(axis=1), index=frame.index)
    if locations:
        valid &= numeric["Latitude_degN"].between(-90, 90)
        valid &= numeric["Longitude_degE"].between(-180, 180)
    return valid


def show_plot_count(frame, valid, locations=False):
    label = "Filtered locations" if locations else "Filtered plot"
    count, total = int(valid.sum()), len(frame)
    st.markdown(f":blue[{label}: {count:,} / {total:,} plotted ({total - count:,} excluded; see filtered datasets for reasons).]")


def show_filtered_plot_tables(frame, required, plot_name, locations=False,
                              uploaded_required=None, reference_required=None,
                              widget_key_prefix=None):
    reference, uploaded = envgeo_utils.split_uploaded_rows(frame, envgeo_utils.UPLOADED_DATA_LABEL)
    show_filtered_csv_heading(locations)
    def valid_coordinate_range(data):
        latitude = pd.to_numeric(data["Latitude_degN"], errors="coerce")
        longitude = pd.to_numeric(data["Longitude_degE"], errors="coerce")
        return ((~np.isfinite(latitude) | latitude.between(-90, 90)) &
                (~np.isfinite(longitude) | longitude.between(-180, 180)))
    condition = valid_coordinate_range if locations else None
    envgeo_utils.display_separate_filtered_tables(
        reference, uploaded, reference_required if reference_required is not None else required, plot_name, require_finite=True,
        uploaded_required_columns=uploaded_required,
        reference_condition=condition, uploaded_condition=condition,
        condition_reason="Latitude outside valid range (-90 to 90 degrees) or longitude outside valid range (-180 to 180 degrees)",
        plot_description="the sampling locations map above" if locations else "the scatter plot above, not the map",
        dataframe_keys=True, widget_key_prefix=widget_key_prefix, prepared_downloads=True,
    )


def show_selection_csv_heading(is_selected, locations=False):
    title = "Selected Data (CSV Download)" if is_selected or locations else "Plot-eligible Data (CSV Download)"
    st.subheader(title)
    if is_selected:
        st.caption("These rows are selected with Box or Lasso in the plot above.")
    elif locations:
        st.caption("Select locations with Box or Lasso to download their rows.")
    else:
        st.caption("No points are selected. The table currently contains all rows eligible for the plot; use Box or Lasso to narrow it.")


def show_selection_count(count):
    if count:
        st.write(f"**Selected points: {count:,}**")
    else:
        st.write("**Selected points: 0** (no active selection)")


# =============================================================================
# Linked map and plot styling / 連動地図と図のスタイル
# =============================================================================
def show_linked_map_heading(is_selected, map_count, total_count):
    st.subheader("Sampling Location Map")
    if is_selected:
        st.caption("The map shows selected points with valid coordinates.")
    else:
        st.caption("No points are selected. The map shows plot-eligible points with valid coordinates.")
    st.markdown(f":blue[Map locations: {map_count:,} / {total_count:,}.]")
    if map_count == 0:
        st.info("No points have valid coordinates for the map.")


def linked_map_data(frame, is_selected):
    coordinates = ["Longitude_degE", "Latitude_degN"]
    valid = plot_validity(frame, coordinates, locations=True)
    points = frame.loc[valid].copy()
    for column in coordinates:
        points[column] = pd.to_numeric(points[column], errors="coerce")
    if points.empty:
        return points, 0.0, 0.0, 1.0
    lat, lon = points["Latitude_degN"], points["Longitude_degE"]
    lat_diff, lon_diff = max(lat.max() - lat.min(), 0.1), max(lon.max() - lon.min(), 0.1)
    zoom = min(math.log2((850 * 360) / (lon_diff * 256)),
               math.log2((600 * 180) / (lat_diff * 256))) - (0.8 if is_selected else 1.5)
    return points, float(lat.mean()), float(lon.mean()), max(1, min(15, zoom))


def apply_fixed_upload_map_style(fig, points, style):
    """Separate fixed-color uploads from the linked map's continuous trace. / 固定色のアップロード点を連続色の地図系列から分ける。"""
    if (style.get('match_reference', False) or style.get('color_mode') != 'Fixed marker color'
            or points.empty or 'Dataset' not in points or not fig.data):
        return fig
    uploaded = points['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).to_numpy()
    if not uploaded.any():
        return fig
    trace = fig.data[0]
    for name in ('lon', 'lat', 'customdata', 'text', 'hovertext', 'ids'):
        values = getattr(trace, name, None)
        if values is not None and not isinstance(values, str) and len(values) == len(points):
            subset = np.asarray(values)[~uploaded]
            if name == 'customdata':
                subset = np.where(pd.isna(subset), None, subset)
                trace.customdata = None
            setattr(trace, name, subset.tolist())
    values = trace.marker.color
    if values is not None and not isinstance(values, str) and hasattr(values, '__len__') and len(values) == len(points):
        trace.marker.color = np.asarray(values)[~uploaded].tolist()
    if not (~uploaded).any():
        fig.update_coloraxes(showscale=False)
    upload = points.iloc[np.flatnonzero(uploaded)]
    size = max(6.0, math.sqrt(float(style['size'])))
    width = float(style['outline_width'])
    if width > 0:
        fig.add_trace(go.Scattermapbox(
            lon=upload['Longitude_degE'], lat=upload['Latitude_degN'], mode='markers',
            name='Uploaded data outline', legendgroup='uploaded_data', showlegend=False,
            hoverinfo='skip', marker=dict(size=size + 2 * width, color=style['outline_color'], opacity=style['alpha']),
        ))
    fig.add_trace(go.Scattermapbox(
        lon=upload['Longitude_degE'], lat=upload['Latitude_degN'], mode='markers',
        name='Uploaded data', legendgroup='uploaded_data', showlegend=True,
        text=envgeo_user_data.uploaded_map_hover_text(upload), hovertemplate='%{text}<extra></extra>',
        marker=dict(size=size, color=style['color'], opacity=style['alpha']),
    ))
    fig.update_layout(showlegend=True, legend=dict(x=0.01, y=0.01, xanchor='left', yanchor='bottom',
                      bgcolor='rgba(255,255,255,0.85)', groupclick='togglegroup'))
    return fig


def color_trace_positions(frame, base_curve, uploaded_curve, uploaded_positions):
    if uploaded_curve is None:
        return {base_curve: list(range(len(frame)))}
    upload_set = set(uploaded_positions)
    return {base_curve: [i for i in range(len(frame)) if i not in upload_set],
            uploaded_curve: list(uploaded_positions)}


def apply_missing_map_style(fig, points, color_col, style):
    if points.empty or not fig.data:
        return fig
    uploaded = points['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).fillna(False).to_numpy() if 'Dataset' in points else np.zeros(len(points), dtype=bool)
    if envgeo_user_data.interactive_fixed_upload_color(style):
        curves = {0: np.flatnonzero(~uploaded).tolist()}
    else:
        curves = {0: list(range(len(points)))}
    curves = envgeo_user_data.split_missing_color_traces(fig, points, color_col, curves, style)
    envgeo_user_data.split_interactive_map_sources(fig, points, curves)
    return envgeo_user_data.standardize_sampling_map_legend(fig)


def render_custom_selected_table(df, uploaded_df, key_prefix, is_selected=True,
                                 widget_key_prefix=None):
    """Keep original uploaded columns in the selected-data table and CSV. / 選択結果とCSVにアップロード元の列を保持する。"""
    priority = [
        'Dataset', 'reference', 'Cruise', 'Station', 'Date', 'Year', 'Month',
        'Longitude_degE', 'Latitude_degN', 'Depth_m', 'Temperature_degC',
        'Salinity', 'd18O', 'dD', 'd-excess',
        envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
    ]
    columns = [column for column in priority if column in df.columns]
    columns.extend(
        column for column in uploaded_df.columns
        if column in df.columns and column not in columns
    )
    selected = df.loc[:, columns].copy()
    widget_key_prefix = widget_key_prefix or key_prefix
    table_title = 'Box/Lasso-selected dataset (CSV)' if is_selected else 'Plot-eligible dataset (CSV)'
    with st.expander(table_title, expanded=False):
        display = selected.astype(str).replace(['<NA>', 'nan', 'NaT', 'None'], '')
        with st.container(key=f'{widget_key_prefix}_selected_table'):
            st.dataframe(display, **envgeo_utils.stretch_width_kwargs(st.dataframe))
        envgeo_utils.render_prepared_export(
            'Download selected data (CSV)' if is_selected else 'Download plot-eligible data (CSV)',
            selected.to_csv(index=False).encode('utf-8-sig'),
            file_name=envgeo_utils.build_figure_filename(f'p03_{key_prefix}_selected', extension='csv'),
            mime='text/csv', key=f'{widget_key_prefix}_selected_csv',
        )
        envgeo_utils.render_quality_flag_criteria_note()


def keep_unselected_points_visible(fig, reference_curve, uploaded_curve):
    """Keep observations visible when Box or Lasso selection is active. / 範囲選択中も選択外の観測点を表示する。"""
    for curve in (reference_curve, uploaded_curve):
        if curve is not None:
            fig.data[curve].update(
                selected=dict(marker=dict(opacity=1.0)),
                unselected=dict(marker=dict(opacity=0.3)),
            )


def apply_interactive_figure_controls(fig, height, marker_size, tick_font_size, label_font_size, scatter_curve=0):
    """Style the main plot only, leaving map overlays and other traces alone. / 地図や他の系列を変えず主図だけに表示設定を適用する。"""
    # Keep untitled plots blank when title ink is set. / 文字色を設定しても、題名のない図は空欄にする。
    fig.update_layout(height=height, title_text=fig.layout.title.text or "")
    if marker_size != 6:
        fig.data[scatter_curve].update(marker_size=marker_size)
    if tick_font_size != 12:
        fig.update_xaxes(tickfont_size=tick_font_size)
        fig.update_yaxes(tickfont_size=tick_font_size)
    if label_font_size != 14:
        fig.update_xaxes(title_font_size=label_font_size)
        fig.update_yaxes(title_font_size=label_font_size)
        fig.update_layout(coloraxis_colorbar_title_font_size=label_font_size)
    if tick_font_size != 12 or label_font_size != 14:
        # Plotly expands margins for larger ticks and keeps titles away from them.
        fig.update_xaxes(automargin=True, title_standoff=25)
        fig.update_yaxes(automargin=True, title_standoff=25)
        fig.update_layout(margin=dict(
            l=max(fig.layout.margin.l or 0, int(2.5 * tick_font_size + label_font_size + 30)),
            b=max(fig.layout.margin.b or 0, int(1.5 * tick_font_size + 1.5 * label_font_size + 30)),
            autoexpand=True,
        ))
    return fig


# =============================================================================
# Coordinate selection / 座標による地点選択
# =============================================================================
def render_coordinate_selection(df, color_col, colorscale, uploaded_style, isotope_style, ref_data, figure_controls, has_uploaded_data=False, color_range=None):
    """Plot selectable stations with the same bundled coastline used by 3D/4D. / 3D/4Dと同じ同梱海岸線を使い選択可能な地点を表示する。"""
    required = list(dict.fromkeys(["Longitude_degE", "Latitude_degN"] + ([color_col] if color_col else [])))
    axes = ['Longitude_degE', 'Latitude_degN']
    upload_required = axes if envgeo_user_data.interactive_fixed_upload_color(uploaded_style) or uploaded_style.get('show_uploaded_missing_color', False) else required
    ref_required = axes if uploaded_style.get('show_reference_missing_color', False) else required
    valid = envgeo_user_data.interactive_color_validity(df, axes, color_col, uploaded_style)
    valid &= pd.to_numeric(df['Latitude_degN'], errors='coerce').between(-90, 90)
    show_plot_count(df, valid, locations=True)
    points = df.loc[valid].copy().reset_index(drop=True)
    if points.empty:
        st.warning("No rows have valid coordinates and the selected color value.")
        show_filtered_plot_tables(df, required, "interactive_2d_locations", locations=True, uploaded_required=upload_required, reference_required=ref_required)
        return
    for col in required:
        points[col] = pd.to_numeric(points[col], errors="coerce")
    # Place the longitude seam in the largest gap, so dateline neighbours remain close.
    lon = np.mod(points["Longitude_degE"].to_numpy(dtype=float), 360)
    ordered = np.sort(lon)
    gaps = np.diff(np.r_[ordered, ordered[0] + 360])
    start = ordered[(int(np.argmax(gaps)) + 1) % len(ordered)]
    wrapped = (lon - start) % 360 + start
    center = float((wrapped.min() + wrapped.max()) / 2)
    center = (center + 180) % 360 - 180
    wrap = lambda a: (np.asarray(a, dtype=float) - center + 180) % 360 + center - 180
    points["_map_longitude"] = wrap(points["Longitude_degE"])
    kwargs = {"x": "_map_longitude", "y": "Latitude_degN", "labels": {"_map_longitude": "Longitude (wrapped)"}, "hover_data": [c for c in ("Station", "Longitude_degE", "Latitude_degN", "Depth_m", "Salinity", "d18O", "Dataset") if c in points.columns]}
    if color_col:
        kwargs.update(color=color_col, color_continuous_scale=colorscale, range_color=color_range)
    else:
        kwargs.update(color_discrete_sequence=["#2563eb"])
    fig = px.scatter(points, **kwargs)
    apply_interactive_figure_controls(fig, **figure_controls)
    uploaded_curve, uploaded_positions = envgeo_user_data.add_interactive_uploaded_overlay(fig, points, uploaded_style)
    curve_positions = envgeo_user_data.split_missing_color_traces(fig, points, color_col, color_trace_positions(points, 0, uploaded_curve, uploaded_positions), uploaded_style)
    fig = envgeo_user_data.standardize_reference_missing_map_markers(fig)
    keep_unselected_points_visible(fig, 0, uploaded_curve)
    coast_lon, coast_lat = envgeo_utils.load_coastline_data(ref_data)
    if coast_lon:
        cx, cy = wrap(coast_lon), np.asarray(coast_lat, dtype=float)
        # Insert gaps at the map seam; preserve source gaps between coastlines.
        ox, oy = [], []
        previous = None
        for x, y in zip(cx, cy):
            if not np.isfinite(x) or not np.isfinite(y):
                ox.append(None); oy.append(None); previous = None
                continue
            if previous is not None and abs(x - previous) > 180:
                ox.append(None); oy.append(None)
            ox.append(float(x)); oy.append(float(y)); previous = x
        fig.add_trace(go.Scattergl(x=ox, y=oy, mode="lines", line={"color": "#777", "width": 0.7}, name="Coastline", hoverinfo="skip", showlegend=False))
    xs, ys = points["_map_longitude"], points["Latitude_degN"]
    dx, dy = max(float(xs.max()-xs.min()), 1.0), max(float(ys.max()-ys.min()), 1.0)
    pad_x, pad_y = dx * 0.12, dy * 0.12
    cosine = max(abs(math.cos(math.radians(float(ys.mean())))), 0.1)
    x_range = [float(xs.min())-pad_x, float(xs.max())+pad_x]
    y_range = [max(-90,float(ys.min())-pad_y), min(90,float(ys.max())+pad_y)]
    if dx > 120:
        # Start wide geographic views closer in; users can zoom out or pan.
        x_mid, y_mid = sum(x_range) / 2, sum(y_range) / 2
        x_range = [x_mid + (v - x_mid) * 0.8 for v in x_range]
        y_range = [y_mid + (v - y_mid) * 0.8 for v in y_range]
    fig.update_layout(margin=dict(l=65, r=30, t=60, b=130), legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"), xaxis=dict(title="Longitude (degrees)", range=x_range, constrain="range"), yaxis=dict(title="Latitude (degrees)", range=y_range, scaleanchor="x", scaleratio=1/cosine, constrain="range"), dragmode="select")
    fig.update_xaxes(showline=True, mirror=True, linecolor="grey", linewidth=1)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=True, mirror=True, linecolor="grey", linewidth=1)
    apply_interactive_figure_controls(fig, **figure_controls)
    # A 700 px figure with these margins gives a 605 × 605 px plotting frame.
    fig.update_layout(width=700, height=795)
    if color_col:
        fig.update_layout(coloraxis_colorbar=dict(
            title=dict(text=plot_label(color_col), side="top"), orientation="h",
            x=0.5, xanchor="center", y=-0.12, yanchor="top", len=0.7, thickness=15,
        ))
    envgeo_utils.apply_plotly_isotope_labels(fig, isotope_style)
    st.caption("Longitude is wrapped around the selected locations; map proportions are approximate and vary with latitude.")
    show_selection_tip(has_uploaded_data, locations=True)
    with envgeo_utils.bounded_container(850):
        selection = st.plotly_chart(
            start_in_zoom_mode(fig), key="coordinate_map_event", on_select="rerun",
            selection_mode=("box", "lasso"), config=envgeo_utils.plotly_image_config("p03_locations", fig, {"scrollZoom": False, "displayModeBar": True}),
            **({'width': 'content'} if 'width' in envgeo_utils.stretch_width_kwargs(st.plotly_chart)
               else {'use_container_width': False}),
        )
    st.caption(envgeo_utils.SAFARI_PNG_NOTICE)
    events = [
        {"curveNumber": point.get("curve_number", point.get("curveNumber", 0)),
         "pointIndex": point.get("point_index", point.get("pointIndex"))}
        for point in selection.selection.points
    ]
    indices = selected_point_indices(events, len(points), curve_positions=curve_positions)
    if indices:
        selected = points.iloc[indices].drop(columns=["_map_longitude"])
    show_selection_count(len(indices))
    envgeo_utils.download_map_html_with_help("Download map as HTML", envgeo_utils.figure_to_self_contained_html(fig), envgeo_utils.build_figure_filename("p03_locations", extension="html"), key="coordinate_map_html", help_text=envgeo_utils.COASTLINE_HTML_HELP, prepared=True)
    show_filtered_plot_tables(df, required, "interactive_2d_locations", locations=True, uploaded_required=upload_required, reference_required=ref_required)
    show_selection_csv_heading(bool(indices), locations=True)
    if indices:
        display = selected.astype(str).replace(["<NA>", "nan", "NaT", "None"], "")
        with st.container(key="coordinate_map_selected_table"):
            st.dataframe(display, **envgeo_utils.stretch_width_kwargs(st.dataframe))
        envgeo_utils.render_prepared_export("Download selected locations (CSV)", selected.to_csv(index=False).encode("utf-8-sig"), envgeo_utils.build_figure_filename("p03_selected_locations", extension="csv"), "text/csv", key="coordinate_map_csv")


def custom_export_key(x_axis, y_axis):
    """Give each axis pair a stable, CSS-safe identity for its export widgets."""
    axes = json.dumps([x_axis, y_axis], ensure_ascii=False).encode('utf-8')
    token = hashlib.sha256(axes).hexdigest()[:24]
    return f'fig_custom_xy_guard_{token}'


def css_attribute_value(value):
    # Hex CSS escapes keep arbitrary uploaded column names out of the style syntax.
    return '"' + ''.join(f'\\{ord(char):x} ' for char in str(value)) + '"'


def render_plot_export_visibility_guard(custom_x=None, custom_y=None):
    """Hide stale view-specific tables and export buttons as selections change.

    The selector indices must match the Plot type radio options below. Streamlit
    updates the page progressively, so server-side reruns alone cannot prevent
    clicks on an old download while a new view is being rendered. The default
    is hidden even if the browser does not support :has(). For custom plots,
    match both axis widgets before revealing the corresponding export widgets.
    """
    def filtered(prefix):
        return [
            f'[class*="st-key-{prefix}_filtered_"][class*="_{kind}"]'
            for kind in ("csv", "table")
        ]

    def selected(prefix):
        return [f'.st-key-{prefix}_selected_{kind}' for kind in ("csv", "table")]

    def html(*keys):
        return [f'.st-key-{key}' for key in keys]

    selectors_by_view = (
        selected("fig_d18o_custom_color") + filtered("interactive_2d_salinity_d18o")
        + html("p03_d18O_html_dl", "p03_d18O_map_html_dl"),
        selected("fig_dD_d18O") + filtered("interactive_2d_fig_dD_d18O")
        + html("fig_dD_d18O_xy_html_dl", "fig_dD_d18O_map_html_dl"),
        selected("fig_ts_custom_color") + filtered("interactive_2d_ts")
        + html("p03_TS_html_dl", "p03_TS_map_html_dl"),
        [
            f'[class*="st-key-fig_custom_xy_"][class*="_selected_{kind}"]'
            for kind in ("csv", "table")
        ] + [
            f'[class*="st-key-interactive_2d_fig_custom_xy_"]'
            f'[class*="_filtered_"][class*="_{kind}"]'
            for kind in ("csv", "table")
        ] + ['[class*="st-key-fig_custom_xy_"][class*="_html_dl"]'],
        [".st-key-coordinate_map_csv", ".st-key-coordinate_map_selected_table",
         ".st-key-coordinate_map_html"]
        + filtered("interactive_2d_locations"),
    )
    all_selectors = [selector for group in selectors_by_view for selector in group]
    # The dialog already holds a snapshot and blocks changes to the page.
    # Partial key matches must not hide its final Download button.
    page_selectors = [selector + ':not([role="dialog"] *)' for selector in all_selectors]
    rules = [", ".join(page_selectors) + " { display: none !important; }"]
    for index, selectors in enumerate(selectors_by_view):
        selected_radio = (
            'body:has(.st-key-interactive_2d_plot_type_selection '
            f'input[value="{index}"]:checked)'
        )
        if index == 3:
            if custom_x is None or custom_y is None:
                continue
            prefix = custom_export_key(custom_x, custom_y)
            selectors = (selected(prefix) + filtered(f'interactive_2d_{prefix}')
                         + html(f'{prefix}_xy_html_dl', f'{prefix}_map_html_dl'))
            for axis, value in (("x", custom_x), ("y", custom_y)):
                selected_radio += (
                    f':has(.st-key-3d_custom_xy_{axis} [value={css_attribute_value(value)}])'
                )
        selected_radio += ' '
        rules.append(
            ", ".join(selected_radio + selector for selector in selectors)
            + " { display: block !important; }"
        )
    st.markdown("<style>" + "\n".join(rules) + "</style>", unsafe_allow_html=True)


def main():
    settings_2d.apply_pending()
    envgeo_utils.hide_direct_table_csv_downloads()
    restore_slot = st.sidebar.empty()
    # -------------------------------------------------------------------------
    # Page introduction / ページの概要
    # -------------------------------------------------------------------------
    envgeo_utils.page_heading('Interactive 2Dplus Visualizer', version)
    # Keep the isotope notation independent of the plotted values.
    # 同位体表記のみを変更し、描画データの数値は変えない。
    st.caption(
        "Use this Plotly page for interactive data exploration. "
        "For publication- or presentation-ready static figures, use the corresponding individual pages."
    )
    

    # Reload control / 再読込操作
    st.button('Reload')
    
 

    # Shared data-source labels / 共通データソース表示名
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL
    

    # Reference-data selection / 参照データ選択
    sources = (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL)
    ref_data = st.radio("Data source (see Home > About)", sources,
                        **select_default('interactive_2d_data_source', 0, sources),
                        key='interactive_2d_data_source', horizontal=True)
    if st.session_state.get('interactive_2d_restored_source') not in (None, ref_data):
        if st.session_state.get('interactive_2d_seen_json') is not None:
            st.session_state['interactive_2d_blocked_json'] = st.session_state['interactive_2d_seen_json']
        for key in ('interactive_2d_restored_filters', 'interactive_2d_restored_source', 'interactive_2d_restore_generation'):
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

    # -------------------------------------------------------------------------
    # Reference-data loading / 参照データの読込
    # -------------------------------------------------------------------------
    df1 = envgeo_utils.load_isotope_data(ref_data)
   
    if df1.empty:
        st.warning("No data available for the selected conditions.")
        return
    bundled_original = df1.copy()

    

    # -------------------------------------------------------------------------
    # Shared sidebar filtering / 共通sidebarによる絞り込み
    # -------------------------------------------------------------------------
    
    # Apply the shared controls and receive the filtered data and selections.
    # 共通コントロールを適用し、絞り込み後のデータと選択値を受け取る。
    embedded = st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY) == '03_[Interactive]_2Dplus_Visualizer.py'
    upload_controls = envgeo_user_data.sidebar_uploaded_data('interactive_2d', embedded=embedded)
    uploaded_df = (envgeo_utils.get_uploaded_data() if embedded else
                   envgeo_user_data.render_upload_panel(
                       'interactive_2d', 'Uploaded data can be explored in the interactive 2D views.',
                       clear_with_callback=True, container=upload_controls,
                   ))
    uploaded_original = uploaded_df.copy()
    if not embedded:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="interactive_2d_load_settings"):
            settings_2d.render_settings_inspection(uploaded_original, version)
    uploaded_df = envgeo_user_data.render_column_controls(uploaded_df, {}, 'interactive_2d', optional_roles={
        'Longitude column (optional)': 'Longitude_degE',
        'Latitude column (optional)': 'Latitude_degN',
        'Depth column (optional)': 'Depth_m',
        'Salinity column (optional)': 'Salinity',
        'Temperature column (optional)': 'Temperature_degC',
        'δ¹⁸O column (optional)': 'd18O',
        'δD column (optional)': 'dD',
    }, container=upload_controls)
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df, 'interactive_2d', marker_size_default=50,
        marker_size_min=1, marker_size_step=1,
        enable_reference_match=True, outline_width_default=1.0,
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
         uploaded_df=uploaded_df, uploaded_filter_key='interactive_2d',
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True, prepared_downloads=True,
         restored_filters=st.session_state.get('interactive_2d_restored_filters'),
         restore_prefix=(f"interactive_2d_restore::{st.session_state['interactive_2d_restore_generation']}" if 'interactive_2d_restore_generation' in st.session_state else None))

    # Explain when the shared filters exclude the uploaded data.
    # 共通フィルターでアップロードデータが0件になった場合の案内。
    if not uploaded_df.empty:
        _, filtered_upload = envgeo_utils.split_uploaded_rows(df1)
        if filtered_upload.empty:
            st.info(
                "No uploaded data match the current selection and filters. "
                "Check the dataset selection and filter conditions to display uploaded data."
            )

    # -------------------------------------------------------------------------
    # Plotly coordinate aliases / Plotly用の位置列alias
    # -------------------------------------------------------------------------
        
    df1['lat'] = df1['Latitude_degN']
    df1['lon'] = df1['Longitude_degE']

    # =============================================================================
    # Plot-layout selection / 描画レイアウトの選択
    # =============================================================================

    fig_type_d18Osal = "d18O-Salinity relationship"
    fig_type_dD_d18O = "dD-δ18O relationship"
    fig_type_TS = "Temperature–Salinity (T–S) diagram"
    fig_type_custom_xy = "Custom 2D/2.5D plot"
    fig_type_geo = "Extract sampling data from map"

    st.markdown(
        """<style>
        .st-key-interactive_2d_plot_type [data-testid="stWidgetLabel"] p {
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
        .st-key-interactive_2d_figure_controls [data-testid="stMarkdownContainer"] strong {
            font-weight: 700;
        }
        </style>""", unsafe_allow_html=True,
    )
    with st.container(key="interactive_2d_plot_type"):
        plot_figure = st.radio(
            "Plot type",
            (fig_type_d18Osal, fig_type_dD_d18O, fig_type_TS, fig_type_custom_xy, fig_type_geo),
            **select_default('interactive_2d_plot_type_selection', 0, (fig_type_d18Osal, fig_type_dD_d18O, fig_type_TS, fig_type_custom_xy, fig_type_geo)),
            key='interactive_2d_plot_type_selection',
            horizontal=True,
            help="Choose the interactive Plotly view to display.",
        )

    st.divider()
    st.subheader({
        fig_type_d18Osal: "Salinity-δ18O Relationship",
        fig_type_dD_d18O: "δD-δ18O Relationship",
        fig_type_TS: "Temperature-Salinity Diagram",
        fig_type_custom_xy: "Custom 2D/2.5D Plot",
        fig_type_geo: "Extract sampling data from map",
    }[plot_figure])
    if plot_figure == fig_type_geo:
        st.caption(
            "Use Box Select or Lasso Select to choose locations. Download the selected rows as CSV "
            "and upload them on another page to plot or compare them.",
            help=(
                "The CSV contains only the selected rows. If rows selected from the bundled data are "
                "uploaded while the same bundled data are also displayed, the same observations may "
                "appear twice. Adjust the dataset selection or filters to avoid duplicates."
            ),
        )
    

    # Keep figure settings close to the interactive plot.
    if plot_figure == fig_type_custom_xy:
        numeric_options = available_numeric_plot_columns(df1, uploaded_df)
        if len(numeric_options) < 2:
            st.warning("At least two numeric parameters are required for a custom 2D plot.")
            return
    # Keep axis widgets in the page DOM when the figure-controls popover closes;
    # the export guard needs their live browser values to hide stale downloads.
    custom_x = custom_y = None
    if plot_figure == fig_type_custom_xy:
        st.markdown("**Axes**")
        custom_cols = st.columns(2)
        with custom_cols[0]:
            default_x = numeric_options.index("d18O") if "d18O" in numeric_options else 0
            custom_x = st.selectbox(
                "X axis", numeric_options,
                **select_default('3d_custom_xy_x', default_x, numeric_options),
                key="3d_custom_xy_x",
            )
        with custom_cols[1]:
            y_default = "dD" if "dD" in numeric_options else numeric_options[min(1, len(numeric_options)-1)]
            custom_y = st.selectbox(
                "Y axis", numeric_options,
                **select_default('3d_custom_xy_y', numeric_options.index(y_default), numeric_options),
                key="3d_custom_xy_y",
            )

    render_plot_export_visibility_guard(custom_x, custom_y)

    with st.popover(":blue-background[**Figure controls (click to open)**]", **envgeo_utils.stretch_width_kwargs(st.popover)):
        with st.container(height=260, border=False, key="interactive_2d_figure_controls"):
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            st.markdown("**Colors**")
            if plot_figure in (fig_type_custom_xy, fig_type_geo):
                key_prefix = f"fig_custom_xy_{custom_x}_{custom_y}" if plot_figure == fig_type_custom_xy else "fig_locations"
                available_colors = available_color_filtered_options(df1)
                if plot_figure == fig_type_geo:
                    for label, column in (("Year", "Year"), ("Month", "Month")):
                        if column in df1.columns and pd.to_numeric(df1[column], errors="coerce").notna().any():
                            available_colors[label] = column
                # Custom scatter and location views both accept finite numeric
                # upload columns, including numeric-looking strings.
                for column in available_numeric_plot_columns(df1, uploaded_df):
                    if (column in uploaded_df.columns and column not in available_colors.values()
                            and not str(column).startswith("_")):
                        available_colors[str(column)] = column
                color_options = ["Single color"] + list(available_colors)
                default_color = "Water Depth" if "Water Depth" in available_colors else next(iter(available_colors), "Single color")
                a, b = st.columns(2)
                with a:
                    color_choice = st.selectbox(
                        "Color parameter", color_options, **select_default(f'{key_prefix}_color_mode', color_options.index(default_color), color_options),
                        key=f"{key_prefix}_color_mode",
                        help="Choose the variable used to color the plotted points, or Single color for a uniform color.",
                    )
                color_col = available_colors.get(color_choice)
                selected_label = color_choice
                if (plot_figure == fig_type_custom_xy and color_col in uploaded_df.columns
                        and color_col not in COLOR_FILTERED_OPTIONS.values()):
                    st.caption("Points without color values are shown in gray when enabled. Axes still require valid values.")
                colorscale = None
                with b:
                    if color_col is None:
                        st.caption("Colormap is used when a color parameter is selected.")
                    else:
                        options = envgeo_utils.get_plotly_colormap_options(color_col)
                        labels = list(options)
                        default = labels.index("EnvGeo variable default") if "EnvGeo variable default" in labels else 0
                        palette = st.selectbox(
                            "Colormap", labels, **select_default(f'{key_prefix}_colormap', default, labels), key=f"{key_prefix}_colormap",
                            help="Choose the color palette used for the plotted points. cmocean palettes are designed for oceanographic data.",
                        )
                        reverse_colormap = st.checkbox("Reverse colormap", **widget_default(f'{key_prefix}_reverse_colormap', False), key=f"{key_prefix}_reverse_colormap")
                        colorscale = envgeo_utils.get_plotly_colormap(color_col, palette, reverse=reverse_colormap)
            else:
                prefixes = {fig_type_TS: "fig_TS_zoom", fig_type_d18Osal: "fig_d18O_zoom", fig_type_dD_d18O: "fig_dD_d18O"}
                selected_label, color_col, colorscale = render_color_controls(df1, prefixes[plot_figure], uploaded_df)
                if plot_figure == fig_type_TS:
                    sel_col, target_item, c_scale_final = selected_label, color_col, colorscale
                elif plot_figure == fig_type_d18Osal:
                    sel_col_d18o, target_item, c_scale_final = selected_label, color_col, colorscale
            # Share the color range between the current figure and its map.
            # 色範囲は表示中の図と連動地図で共有する。
            color_range = None
            invalid_color_range = False
            if color_col is not None:
                values = pd.to_numeric(df1[color_col], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
                if not values.empty:
                    low, high = envgeo_utils.readable_color_range(values)
                    st.markdown('Colorbar range')
                    min_key = f'interactive_2d_color_min::{plot_figure}::{color_col}'
                    max_key = f'interactive_2d_color_max::{plot_figure}::{color_col}'
                    color_step, color_format = envgeo_utils.upload_color_input_format((low, high))
                    color_left, color_right = st.columns(2)
                    with color_left:
                        color_min = st.number_input('Color minimum', **widget_default(min_key, low), key=min_key, step=color_step, format=color_format)
                    with color_right:
                        color_max = st.number_input('Color maximum', **widget_default(max_key, high), key=max_key, step=color_step, format=color_format)
                    invalid_color_range = not (math.isfinite(color_min) and math.isfinite(color_max) and -1e100 <= color_min < color_max <= 1e100)
                    if invalid_color_range:
                        st.warning('Color minimum must be less than color maximum. The automatic range is used until corrected; settings cannot be saved yet.')
                    else:
                        color_range = [float(color_min), float(color_max)]
                else:
                    st.caption('No valid values are available for the colorbar.')
            uploaded_style['show_reference_missing_color'] = False
            uploaded_style['show_uploaded_missing_color'] = False
            if color_col is not None:
                missing_cols = st.columns(2)
                with missing_cols[0]:
                    uploaded_style['show_reference_missing_color'] = st.checkbox('Show reference points without color values', **widget_default(f'2d_missing_ref::{plot_figure}', True), key=f'2d_missing_ref::{plot_figure}')
                with missing_cols[1]:
                    uploaded_style['show_uploaded_missing_color'] = st.checkbox('Show uploaded points without color values', **widget_default(f'2d_missing_upload::{plot_figure}', True), key=f'2d_missing_upload::{plot_figure}', help='Fixed-color uploaded points are shown regardless of this option.')
            st.markdown("**Markers**")
            figure_marker_size = st.number_input(
                "Scatter marker size (px)", min_value=1, max_value=50, **widget_default(f'interactive_2d_marker_size::{plot_figure}', 6), step=1,
                key=f"interactive_2d_marker_size::{plot_figure}",
                help="Adjust reference points. Uploaded points use the sidebar marker size unless they match the reference appearance.",
            )
            st.markdown("**Figure size and fonts**")
            size_cols = st.columns(2)
            with size_cols[0]:
                if plot_figure == fig_type_geo:
                    figure_height = 600
                    figure_tick_font = st.number_input(
                        "Tick font size (px)", min_value=6, max_value=40, **widget_default(f'interactive_2d_tick_font::{plot_figure}', 12), step=1,
                        key=f"interactive_2d_tick_font::{plot_figure}",
                        help="Adjust the main plot axis tick labels.",
                    )
                else:
                    figure_height = st.number_input(
                        "Figure height (px)", min_value=300, max_value=1600, **widget_default(f'interactive_2d_height::{plot_figure}', 600), step=50,
                        key=f"interactive_2d_height::{plot_figure}",
                        help="Adjust the main plot height. Its width follows the available screen width.",
                    )
            with size_cols[1]:
                if plot_figure == fig_type_geo:
                    figure_label_font = st.number_input(
                        "Label font size (px)", min_value=6, max_value=40, **widget_default(f'interactive_2d_label_font::{plot_figure}', 14), step=1,
                        key=f"interactive_2d_label_font::{plot_figure}",
                        help="Adjust the main plot axis and colorbar labels.",
                    )
                else:
                    figure_tick_font = st.number_input(
                        "Tick font size (px)", min_value=6, max_value=40, **widget_default(f'interactive_2d_tick_font::{plot_figure}', 12), step=1,
                        key=f"interactive_2d_tick_font::{plot_figure}",
                        help="Adjust the main plot axis tick labels.",
                    )
            if plot_figure != fig_type_geo:
                figure_label_font = st.number_input(
                    "Label font size (px)", min_value=6, max_value=40, **widget_default(f'interactive_2d_label_font::{plot_figure}', 14), step=1,
                    key=f"interactive_2d_label_font::{plot_figure}",
                    help="Adjust the main plot axis and colorbar labels.",
                )
            if plot_figure == fig_type_TS:
                st.markdown("**Density contours**")
                show_ts_density_contours = st.checkbox("Show density contours", **widget_default('p03_ts_show_density_contours', True), help="Show approximate σ0 reference contours.", key="p03_ts_show_density_contours")
                ts_contour_interval = st.session_state.get("p03_ts_interval_saved", 1.0)
                if show_ts_density_contours:
                    intervals = [0.2, 0.5, 1.0]
                    def save_ts_interval():
                        st.session_state.p03_ts_interval_saved = st.session_state.p03_ts_contour_interval
                    ts_contour_interval = st.selectbox(
                        "Density contour interval (approx. σ0)", options=intervals,
                        **select_default('p03_ts_contour_interval', intervals.index(ts_contour_interval), intervals), format_func=lambda v: f"{v} kg m⁻³",
                        help="Spacing between approximate σ0 reference contour lines; these are visual guides, not pointwise sample density.",
                        key="p03_ts_contour_interval", on_change=save_ts_interval,
                    )
            elif plot_figure != fig_type_geo:
                st.markdown("**Regression**")
                reg_key = "fig_d18O_zoom_regression_line" if plot_figure == fig_type_d18Osal else (f"fig_custom_xy_{custom_x}_{custom_y}_regression_line" if plot_figure == fig_type_custom_xy else "fig_dD_d18O_regression_line")
                show_regression = st.checkbox("Regression line", **widget_default(reg_key, False), key=reg_key, help=getattr(envgeo_utils, "REGRESSION_HELP_TEXT", "Add a simple least-squares regression line for quick visual reference."))
                show_regression_d18o = show_regression
            st.markdown("**Labels**")
            isotope_style = st.selectbox("Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES, **select_default('interactive_2d_isotope_label_style', 0, envgeo_utils.ISOTOPE_LABEL_STYLES), key="interactive_2d_isotope_label_style")

    figure_controls = dict(height=figure_height, marker_size=figure_marker_size,
                           tick_font_size=figure_tick_font, label_font_size=figure_label_font)

    # Settings export / 設定の保存
    def render_settings_export():
        """Save the active view without embedding input data / 表示中の図の設定を保存する。"""
        if embedded:
            return
        st.subheader('Save interactive 2D+ settings')
        st.write('Save the current data selection, filters and active figure settings as JSON. The original data are **not included**.')
        st.caption('Restore settings from the sidebar. If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring. The filename uses the settings preparation time in UTC.')
        views = {fig_type_d18Osal: 'salinity_d18o', fig_type_dD_d18O: 'dd_d18o',
                 fig_type_TS: 'ts', fig_type_custom_xy: 'custom', fig_type_geo: 'locations'}
        view = views[plot_figure]
        prefix = ({fig_type_TS: 'fig_TS_zoom', fig_type_d18Osal: 'fig_d18O_zoom',
                   fig_type_dD_d18O: 'fig_dD_d18O', fig_type_geo: 'fig_locations'}.get(plot_figure)
                  or f'fig_custom_xy_{custom_x}_{custom_y}')
        display = {'view': view, 'color_parameter': color_col or 'Single color',
                   'color_range': color_range,
                   'colormap': st.session_state.get(f'{prefix}_colormap') if color_col else None,
                   'reverse_colormap': st.session_state.get(f'{prefix}_reverse_colormap', False),
                   'show_reference_missing_color': uploaded_style['show_reference_missing_color'],
                   'show_uploaded_missing_color': uploaded_style['show_uploaded_missing_color'],
                   'marker_size': figure_marker_size, 'tick_font_size': figure_tick_font,
                   'label_font_size': figure_label_font, 'isotope_style': isotope_style}
        if view != 'locations':
            map_key = {'salinity_d18o': 'ms_d18o', 'ts': 'ms_ts', 'dd_d18o': 'fig_dD_d18O_map_style'}.get(view, f'{prefix}_map_style')
            display.update(height=figure_height, map_style=st.session_state.get(map_key, envgeo_utils.MAP_MODE_DEFAULT))
        if view in {'salinity_d18o', 'dd_d18o', 'custom'}:
            display['regression'] = show_regression
        if view == 'custom':
            display.update(x_column=custom_x, y_column=custom_y)
        if view == 'ts':
            display.update(show_density_contours=show_ts_density_contours, density_interval=ts_contour_interval)
        try:
            if invalid_color_range:
                raise ValueError('Enter a valid color range before saving.')
            snapshot = settings_2d.make_snapshot(ref_data, bundled_original, uploaded_original,
                st.session_state.get(envgeo_utils._uploaded_filter_state_key('interactive_2d'), {}),
                display, st.session_state, version)
            prepared = datetime.now(timezone.utc)
            snapshot['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
            snapshot['code_sha256'] = settings_2d.code_fingerprints()
            envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
            data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2, default=lambda value: value.item()).encode('utf-8')
            settings_2d.validate(json.loads(data))
        except (ValueError, TypeError, OverflowError) as exc:
            st.warning(f'Settings cannot be saved yet: {exc}')
        else:
            filename = f"interactive_2d_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
            envgeo_settings_compat.render_settings_download('Download interactive 2D+ settings (JSON)', data, filename,
                                                            key='interactive_2d_settings_json')

    # -------------------------------------------------------------------------
    # Cache control / キャッシュ制御
    # -------------------------------------------------------------------------
    if st.sidebar.button("🔄 Clear cache"):
        envgeo_utils.clear_app_cache()
        st.rerun()
    
    
    
    
        
    

    # -------------------------------------------------------------------------
    # Shared figure styling / 共通図スタイル
    # -------------------------------------------------------------------------
    def unify_plot_layout(fig, x_label, y_label, color_title):
        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            
            # Keep the desktop height while allowing the width to follow its container.
            # PCの高さは維持し、横幅は表示領域に合わせる。
            height=600,
            autosize=True,
            
            xaxis=dict(
                title=x_label,
                showline=True, linewidth=1, linecolor='grey', mirror=True,
                showgrid=True, gridcolor='rgba(220, 220, 220, 0.4)', gridwidth=0.5,
                ticks="inside", ticklen=5
            ),
            yaxis=dict(
                title=y_label,
                showline=True, linewidth=1, linecolor='grey', mirror=True,
                showgrid=True, gridcolor='rgba(220, 220, 220, 0.4)', gridwidth=0.5,
                ticks="inside", ticklen=5
            ),
            
            # Keep the colorbar just outside the plotting area.
            # カラーバーを描画領域のすぐ外側に固定する。
            coloraxis_colorbar=dict(
                title=color_title,
                thickness=15,
                len=0.8,
                x=1.02,           # グラフ枠のすぐ右外側に固定（1.0が枠の右端）
                xanchor='left',   # 左端を基準に配置
                y=0.5,
                yanchor='middle'
            ),
            
            # Keep room for labels and the colorbar on narrow screens.
            # 狭い画面でもラベルとカラーバーの余白を確保する。
            margin=dict(l=60, r=90, t=50, b=70),
            
            font=dict(size=12)
        )
        
        fig.update_traces(marker=dict(size=6, opacity=0.8))
        
        return fig
    

    # -------------------------------------------------------------------------
    # Linked scatter-and-map helper / 連動散布図・地図の補助関数
    # -------------------------------------------------------------------------
    def render_linked_xy_plot(
        x_col,
        y_col,
        key_prefix,
        allow_regression=True,
        plot_title=None,
    ):
        """Render a selectable 2D Plotly scatter plot and linked sampling map.

        選択可能な2D Plotly散布図と連動する採水地点地図を描画します。
        """
        if x_col == y_col:
            st.warning("Please choose different X and Y parameters.")
            return

        regression_stats_text = ""
        export_key = (custom_export_key(custom_x, custom_y)
                      if plot_figure == fig_type_custom_xy else key_prefix)

        # ---------------------------------------------------------------------
        # Plot-data preparation / 描画データの準備
        # ---------------------------------------------------------------------
        required_columns = [x_col, y_col]
        if color_col is not None:
            required_columns.append(color_col)
        upload_required = [x_col, y_col] if envgeo_user_data.interactive_fixed_upload_color(uploaded_style) or uploaded_style.get('show_uploaded_missing_color', False) else required_columns
        ref_required = [x_col, y_col] if uploaded_style.get('show_reference_missing_color', False) else required_columns
        valid = envgeo_user_data.interactive_color_validity(df1, [x_col, y_col], color_col, uploaded_style)
        show_plot_count(df1, valid)
        df_plot = df1.loc[valid].reset_index(drop=True)
        if df_plot.empty:
            st.warning("No valid rows remain for the selected plot settings.")
            show_filtered_plot_tables(
                df1, required_columns, f'interactive_2d_{key_prefix}',
                uploaded_required=upload_required, reference_required=ref_required,
                widget_key_prefix=f'interactive_2d_{export_key}',
            )
            return

        # ---------------------------------------------------------------------
        # Scatter plot / 散布図
        # ---------------------------------------------------------------------
        plot_data = df_plot.copy()
        for column in dict.fromkeys(required_columns):
            plot_data[column] = pd.to_numeric(plot_data[column], errors="coerce")
        scatter_kwargs = {
            "data_frame": plot_data,
            "x": x_col,
            "y": y_col,
            "hover_data": {
                column: True
                for column in [
                    "d18O",
                    "dD",
                    "d-excess",
                    "Salinity",
                    "Temperature_degC",
                    "Depth_m",
                    "Latitude_degN",
                    "Longitude_degE",
                    "Year",
                    "Month",
                    "Day",
                    "Cruise",
                    "Station",
                    "reference",
                    "Dataset",
                ]
                if column in df_plot.columns
            },
        }
        if color_col is not None:
            scatter_kwargs.update(color=color_col, color_continuous_scale=colorscale, range_color=color_range)
        else:
            scatter_kwargs.update(color_discrete_sequence=["#2563eb"])
        fig_xy = px.scatter(**scatter_kwargs)

        if show_regression:
            regression_stats_text = add_regression_line(fig_xy, df_plot, x_col, y_col)

        fig_xy = unify_plot_layout(
            fig_xy,
            plot_label(x_col),
            plot_label(y_col),
            plot_label(color_col) if color_col is not None else selected_label,
        )
        fig_xy.update_layout(
            hovermode="closest",
            hoverdistance=5,
            margin=dict(l=60, r=90, t=50, b=70, autoexpand=False),
            coloraxis_colorbar=dict(x=1.02, xanchor="left", len=0.8),
            xaxis=dict(
                zeroline=False,
                zerolinewidth=1,
                zerolinecolor="grey",
                showline=True,
                linewidth=1,
                linecolor="grey",
                mirror=True,
            ),
            yaxis=dict(
                zeroline=False,
                zerolinewidth=1,
                zerolinecolor="grey",
                showline=True,
                linewidth=1,
                linecolor="grey",
                mirror=True,
            ),
        )

        if plot_title is not None:
            # Keep the heading above the plot in exports too. / 保存図でも見出しと描画枠の間に余白を取る。
            fig_xy.update_layout(title=dict(
                text=plot_title, x=0.005, xref="container", xanchor="left",
                y=1, yref="container", yanchor="top", pad=dict(t=12),
                font=dict(size=14),
            ))
            if color_col is not None:
                # Reserve room for the colorbar title in PNGs. / 保存PNGでカラーバーの項目名が収まるよう右余白を取る。
                fig_xy.update_layout(margin_r=112, margin_autoexpand=True)
        apply_interactive_figure_controls(fig_xy, **figure_controls)
        envgeo_utils.apply_plotly_isotope_labels(fig_xy, isotope_style)
        uploaded_curve, uploaded_positions = envgeo_user_data.add_interactive_uploaded_overlay(fig_xy, df_plot, uploaded_style)
        curve_positions = envgeo_user_data.split_missing_color_traces(fig_xy, df_plot, color_col, color_trace_positions(df_plot, 0, uploaded_curve, uploaded_positions), uploaded_style)
        keep_unselected_points_visible(fig_xy, 0, uploaded_curve)
        show_selection_tip(not uploaded_df.empty)
        with envgeo_utils.bounded_container(850):
            selection = st.plotly_chart(
                start_in_zoom_mode(envgeo_utils.apply_light_figure_ink(fig_xy)),
                key=f"{key_prefix}_native_selection",
                on_select="rerun",
                selection_mode=("box", "lasso"),
                config=envgeo_utils.plotly_image_config("p03_xy", fig_xy, {"scrollZoom": False, "displayModeBar": True}),
                **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
            )
        st.caption(envgeo_utils.SAFARI_PNG_NOTICE)
        if show_regression:
            render_regression_stats(regression_stats_text)
        selected_points = [
            {"curveNumber": point.get("curve_number", point.get("curveNumber", 0)),
             "pointIndex": point.get("point_index", point.get("pointIndex"))}
            for point in selection.selection.points
        ]
        envgeo_utils.render_prepared_export(
            "Download plot as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_xy),
            envgeo_utils.build_figure_filename(f"p03_{key_prefix}_xy", extension="html"),
            "text/html",
            key=f"{export_key}_xy_html_dl",
        )

        # ---------------------------------------------------------------------
        # Linked map / 連動地図
        # ---------------------------------------------------------------------
        selected_indices_key = f"{key_prefix}_selected_indices"
        selected_indices = selected_point_indices(selected_points, len(df_plot), curve_positions=curve_positions)
        if selected_indices:
            st.session_state[selected_indices_key] = selected_indices
        else:
            st.session_state[selected_indices_key] = []

        is_selected = len(st.session_state[selected_indices_key]) > 0
        show_selection_count(len(selected_indices))
        df_map = df_plot.iloc[st.session_state[selected_indices_key]] if is_selected else df_plot

        map_points, center_lat, center_lon, auto_zoom = linked_map_data(df_map, is_selected)
        if color_col is not None:
            # Retain original CSV values while ensuring numeric-looking upload
            # columns use the same continuous scale on the linked map.
            map_points[color_col] = pd.to_numeric(map_points[color_col], errors="coerce")

        map_kwargs = {
            "data_frame": map_points,
            "lat": "Latitude_degN",
            "lon": "Longitude_degE",
            "mapbox_style": "open-street-map",
            "hover_data": [
                column for column in [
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
                    "Depth_m",
                    "reference",
                ] if column in df_map.columns
            ],
        }
        if color_col is not None:
            map_kwargs.update(color=color_col, color_continuous_scale=colorscale, range_color=color_range)
        else:
            map_kwargs.update(color_discrete_sequence=["#2563eb"])
        fig_map = px.scatter_mapbox(**map_kwargs)
        fig_map = apply_fixed_upload_map_style(fig_map, map_points, uploaded_style)
        fig_map = apply_missing_map_style(fig_map, map_points, color_col, uploaded_style)
        fig_map = unify_plot_layout(fig_map, "Lon", "Lat", selected_label)
        fig_map.update_layout(
            mapbox=dict(center=dict(lat=center_lat, lon=center_lon), zoom=auto_zoom),
            margin=dict(l=0, r=0, t=0, b=0),
            autosize=True,
            height=500,
            coloraxis_colorbar=dict(
                title=plot_label(color_col) if color_col is not None else selected_label,
                x=0.98,
                xanchor="right",
                y=0.5,
                yanchor="middle",
                len=0.8,
                thickness=15,
            ),
        )

        show_linked_map_heading(is_selected, len(map_points), len(df_map))
        with st.popover(
            "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
        ):
            map_mode = st.radio(
                "Map style",
                envgeo_utils.MAP_MODE_OPTIONS,
                **select_default(f'{key_prefix}_map_style', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
                horizontal=True,
                key=f"{key_prefix}_map_style",
                help=getattr(
                    envgeo_utils,
                    "MAP_STYLE_HELP_TEXT",
                    "Choose the background map style for the sampling-location map.",
                ),
            )
        effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)
        fig_map = envgeo_utils.apply_map_style(fig_map, effective_map_mode)
        fig_map = envgeo_utils.standardize_map_colorbars(fig_map)
        envgeo_utils.apply_plotly_isotope_labels(fig_map, isotope_style)

        st.plotly_chart(
            fig_map,
            key=f"{key_prefix}_map",
            config=envgeo_utils.plotly_image_config("p03_map", fig_map, {"scrollZoom": True, "displayModeBar": True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )
        envgeo_utils.download_map_html_with_help(
            "Download map as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_map),
            envgeo_utils.build_figure_filename("p03_map", extension="html"),
            key=f"{export_key}_map_html_dl", prepared=True,
        )

        show_filtered_plot_tables(
            df1, required_columns, f'interactive_2d_{key_prefix}',
            uploaded_required=upload_required, reference_required=ref_required,
            widget_key_prefix=f'interactive_2d_{export_key}',
        )
        show_selection_csv_heading(is_selected)
        render_custom_selected_table(df_map, uploaded_df, key_prefix, is_selected, widget_key_prefix=export_key)
    
    
    # =============================================================================
    # Temperature–Salinity layout / 水温–塩分レイアウト（T–S図）
    # =============================================================================
    
    if plot_figure == fig_type_geo:
        render_coordinate_selection(df1, color_col, colorscale, uploaded_style, isotope_style, ref_data, figure_controls, not uploaded_df.empty, color_range)

    elif plot_figure == fig_type_TS:

    

        # ---------------------------------------------------------------------
        # Selection state / 選択状態
        # ---------------------------------------------------------------------
        if 'ts_selected_indices' not in st.session_state:
            st.session_state.ts_selected_indices = []
        
        # ---------------------------------------------------------------------
        # T–S scatter plot / T–S散布図
        # ---------------------------------------------------------------------
        # Keep rows that contain the selected color variable and both T–S axes.
        # 選択した色変数とT–S両軸を持つ行だけを描画対象にする。
        required_ts = [target_item, "Salinity", "Temperature_degC"]
        upload_required_ts = ['Salinity', 'Temperature_degC'] if envgeo_user_data.interactive_fixed_upload_color(uploaded_style) or uploaded_style.get('show_uploaded_missing_color', False) else required_ts
        ref_required_ts = ['Salinity', 'Temperature_degC'] if uploaded_style.get('show_reference_missing_color', False) else required_ts
        valid_ts = envgeo_user_data.interactive_color_validity(df1, ['Salinity', 'Temperature_degC'], target_item, uploaded_style)
        show_plot_count(df1, valid_ts)
        df_plot_ts = df1.loc[valid_ts].copy().reset_index(drop=True)
        df_plot_ts_original = df_plot_ts.copy()
        if df_plot_ts.empty:
            st.warning("No valid rows remain for the selected plot settings.")
            show_filtered_plot_tables(df1, required_ts, 'interactive_2d_ts', uploaded_required=upload_required_ts, reference_required=ref_required_ts)
            render_settings_export()
            return
        for column in dict.fromkeys(required_ts):
            df_plot_ts[column] = pd.to_numeric(df_plot_ts[column], errors="coerce")
    
        fig_fixed_TS = px.scatter(
            df_plot_ts,
            x="Salinity", y="Temperature_degC", 
            color=target_item, color_continuous_scale=c_scale_final, range_color=color_range,
            hover_data={
                "Salinity": True,
                "Temperature_degC": True,
                "lat": True,
                "lon": True,
                "d18O": True,
                "dD": True,
                "Year": True,
                "Month": True,
                "Day": True,
                "Cruise": True,
                "Station": True,
                "Depth_m": True,
                "reference": True,
                "Dataset": True
            }
        )
        
        
        
        # Apply shared figure styling / 共通図スタイルを適用する。
        fig_fixed_TS = unify_plot_layout(fig_fixed_TS, "Salinity", "Temperature (C)", sel_col)
        
    
        
        # Fix the interactive viewing area / 操作時の表示領域を固定する。
        fig_fixed_TS.update_layout(
            hovermode='closest',
            hoverdistance=5,
            height=600, 
            margin=dict(l=60, r=90, t=50, b=70, autoexpand=False),
            coloraxis_colorbar=dict(
                title=plot_label(target_item),
                x=1.02, 
                xanchor='left',
                len=0.8,
                thickness=15,
            ),
            xaxis=dict(
                zeroline=False, zerolinewidth=1, zerolinecolor='grey',
                range=[df_plot_ts["Salinity"].min()*0.95, df_plot_ts["Salinity"].max()*1.05]
            ),
            yaxis=dict(
                zeroline=False, zerolinewidth=1, zerolinecolor='grey',
                range=[df_plot_ts["Temperature_degC"].min()-1, df_plot_ts["Temperature_degC"].max()+1]
            )
        )

        # ---------------------------------------------------------------------
        # Approximate σ0 reference contours / 近似σ0参照等値線
        # ---------------------------------------------------------------------
        # Clip the displayed grid to the GSW input domain; negative salinity
        # must never be passed to gsw.sigma0.
        # 表示範囲をGSWの入力範囲に制限し、負の塩分をgsw.sigma0へ渡さない。
        _T_GSW_MIN_03, _T_GSW_MAX_03 = -5.0, 45.0
        _S_GSW_MIN_03, _S_GSW_MAX_03 = 0.0, 50.0

        # Displayed axis limits / 表示軸の範囲
        _sal_ax_lo  = float(df_plot_ts["Salinity"].min()) * 0.95
        _sal_ax_hi  = float(df_plot_ts["Salinity"].max()) * 1.05
        _temp_ax_lo = float(df_plot_ts["Temperature_degC"].min()) - 1.0
        _temp_ax_hi = float(df_plot_ts["Temperature_degC"].max()) + 1.0

        # Clip to the GSW input domain / GSW入力範囲に制限する。
        _sal_lo  = max(_sal_ax_lo,  _S_GSW_MIN_03)
        _sal_hi  = min(_sal_ax_hi,  _S_GSW_MAX_03)
        _temp_lo = max(_temp_ax_lo, _T_GSW_MIN_03)
        _temp_hi = min(_temp_ax_hi, _T_GSW_MAX_03)

        _ts_scatter_curve = 0  # fallback: no contour prepended
        if show_ts_density_contours and _sal_lo < _sal_hi and _temp_lo < _temp_hi:
            _sal_grid  = np.linspace(_sal_lo,  _sal_hi,  100)
            _temp_grid = np.linspace(_temp_lo, _temp_hi, 100)
            _Sg, _Tg = np.meshgrid(_sal_grid, _temp_grid)
            # This reference uses Practical Salinity ≈ Absolute Salinity and
            # in-situ temperature ≈ Conservative Temperature; it is approximate only.
            # ここでは実用塩分≒絶対塩分、現場水温≒保存温度として扱う近似参照である。
            _sigma0_approx = gsw.sigma0(_Sg, _Tg)
            _s0_min = float(np.nanmin(_sigma0_approx))
            _s0_max = float(np.nanmax(_sigma0_approx))
            if np.isfinite(_s0_min) and np.isfinite(_s0_max) and _s0_max > _s0_min:
                _contour_start = float(
                    np.ceil(_s0_min / ts_contour_interval) * ts_contour_interval
                )
                _contour_end = float(
                    np.floor(_s0_max / ts_contour_interval) * ts_contour_interval
                )
                if _contour_start <= _contour_end:
                    _contour_trace = go.Contour(
                        x=_sal_grid,
                        y=_temp_grid,
                        z=_sigma0_approx,
                        contours=dict(
                            coloring="lines",
                            start=_contour_start,
                            end=_contour_end,
                            size=ts_contour_interval,
                            showlabels=True,
                            labelfont=dict(size=9, color="rgba(100, 100, 100, 0.70)"),
                        ),
                        # Plotly derives line colors from colorscale in line-only mode.
                        # Plotlyの線のみモードでは、線色はcolorscaleから決まる。
                        colorscale=[
                            [0.0, "rgba(165, 165, 165, 0.22)"],
                            [1.0, "rgba(165, 165, 165, 0.22)"],
                        ],
                        autocolorscale=False,
                        line=dict(width=1),
                        showscale=False,
                        hoverinfo="none",
                        showlegend=False,
                        name="",
                    )
                    # Add the contour, then reorder the complete trace set so it
                    # remains behind points. The scatter becomes curve number 1.
                    # 等値線を追加後、点の背面に来るよう全traceを並べ替える。散布図はcurve 1となる。
                    fig_fixed_TS.add_trace(_contour_trace)
                    fig_fixed_TS.data = (fig_fixed_TS.data[-1],) + fig_fixed_TS.data[:-1]
                    _ts_scatter_curve = 1
        # ---------------------------------------------------------------------
        # Interactive selection and linked map / 選択操作と連動地図
        # ---------------------------------------------------------------------
        apply_interactive_figure_controls(fig_fixed_TS, **figure_controls, scatter_curve=_ts_scatter_curve)
        uploaded_curve, uploaded_positions = envgeo_user_data.add_interactive_uploaded_overlay(fig_fixed_TS, df_plot_ts, uploaded_style, _ts_scatter_curve)
        curve_positions = envgeo_user_data.split_missing_color_traces(fig_fixed_TS, df_plot_ts, target_item, color_trace_positions(df_plot_ts, _ts_scatter_curve, uploaded_curve, uploaded_positions), uploaded_style)
        keep_unselected_points_visible(fig_fixed_TS, _ts_scatter_curve, uploaded_curve)
        show_selection_tip(not uploaded_df.empty)
        with envgeo_utils.bounded_container(850):
            selection = st.plotly_chart(
                start_in_zoom_mode(envgeo_utils.apply_light_figure_ink(fig_fixed_TS)),
                key="ts_native_selection",
                on_select="rerun",
                selection_mode=("box", "lasso"),
                config=envgeo_utils.plotly_image_config("p03_ts", fig_fixed_TS, {"scrollZoom": False, "displayModeBar": True}),
                **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
            )
        st.caption(envgeo_utils.SAFARI_PNG_NOTICE)
        selected_points = [
            {"curveNumber": point.get("curve_number", point.get("curveNumber", 0)),
             "pointIndex": point.get("point_index", point.get("pointIndex"))}
            for point in selection.selection.points
        ]
        st.caption(
            "Density contour lines are approximate σ0 reference contours "
            "(Practical Salinity ≈ Absolute Salinity; "
            "in-situ temperature ≈ Conservative Temperature). "
            "Not pointwise sample density. Visual reference only."
        )
        envgeo_utils.render_prepared_export(
            "Download plot as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_fixed_TS),
            envgeo_utils.build_figure_filename("p03_TS", extension="html"),
            "text/html",
            key="p03_TS_html_dl",
        )

        # Use the current scatter curve so Box/Lasso selection addresses the
        # scatter trace whether or not a contour was prepended.
        # 等値線の有無にかかわらず、Box/Lasso選択が散布図traceを参照するようにする。
        selected_indices = selected_point_indices(
            selected_points, len(df_plot_ts), scatter_curve_number=_ts_scatter_curve,
            uploaded_curve_number=uploaded_curve, uploaded_positions=uploaded_positions, curve_positions=curve_positions
        )
        if selected_indices:
            st.session_state.ts_selected_indices = selected_indices
        else:
            st.session_state.ts_selected_indices = []

        # Map data and view extent / 地図データと表示範囲
        is_selected = len(st.session_state.ts_selected_indices) > 0
        show_selection_count(len(selected_indices))
    
        if is_selected:
            df_ts_map_display = df_plot_ts.iloc[st.session_state.ts_selected_indices]
        else:
            df_ts_map_display = df_plot_ts
        map_points, center_lat, center_lon, auto_zoom = linked_map_data(df_ts_map_display, is_selected)
    
        # Render the linked map / 連動地図を描画する。
        fig_ts_map = px.scatter_mapbox(
            map_points,
            lat="Latitude_degN", lon="Longitude_degE", 
            color=target_item, color_continuous_scale=c_scale_final, range_color=color_range,
            mapbox_style="open-street-map",
            hover_data=["d18O",'dD',"Salinity",'Temperature_degC','Year','Month','Day','Cruise','Station','Depth_m','reference'],
        )
        fig_ts_map = apply_fixed_upload_map_style(fig_ts_map, map_points, uploaded_style)
        fig_ts_map = apply_missing_map_style(fig_ts_map, map_points, target_item, uploaded_style)
        
        
    
        fig_ts_map = unify_plot_layout(fig_ts_map, "Lon", "Lat", sel_col)
        
        fig_ts_map.update_layout(
            mapbox=dict(
                center=dict(lat=center_lat, lon=center_lon),
                zoom=auto_zoom
                
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            autosize=True,
            height=500,
            coloraxis_colorbar=dict(
                title=plot_label(target_item),
                x=0.98,
                xanchor="right",
                y=0.5,
                yanchor="middle",
                len=0.8,
                thickness=15,
            ),
        )
        

        
        # Keep map controls compact so the map remains visible after Streamlit reruns.
        # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
        show_linked_map_heading(is_selected, len(map_points), len(df_ts_map_display))
        with st.popover(
            "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
        ):
            map_mode_ts = st.radio(
                "Map style",
                envgeo_utils.MAP_MODE_OPTIONS,
                **select_default('ms_ts', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
                horizontal=True,
                key="ms_ts",
                help=getattr(
                    envgeo_utils,
                    "MAP_STYLE_HELP_TEXT",
                    "Choose the background map style for the sampling-location map.",
                ),
            )
        effective_map_mode_ts = envgeo_utils.display_effective_map_style(map_mode_ts)
    
        
        # Apply the selected background style / 選択した背景スタイルを適用する。
        fig_ts_map = envgeo_utils.apply_map_style(fig_ts_map, effective_map_mode_ts)
        fig_ts_map = envgeo_utils.standardize_map_colorbars(fig_ts_map)
        envgeo_utils.apply_plotly_isotope_labels(fig_ts_map, isotope_style)
        

        
        # Use a unique widget key and enable wheel zoom.
        # 一意のwidget keyを用い、マウスホイールズームを有効にする。
        st.plotly_chart(
            fig_ts_map,
            key="3d_visualizer_map_TS",
            config=envgeo_utils.plotly_image_config("p03_ts_map", fig_ts_map, {'scrollZoom': True, 'displayModeBar': True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )
        envgeo_utils.download_map_html_with_help(
            "Download map as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_ts_map),
            envgeo_utils.build_figure_filename("p03_TS_map", extension="html"),
            key="p03_TS_map_html_dl", prepared=True,
        )

        # Export tables / 表を出力する。
        show_filtered_plot_tables(df1, required_ts, 'interactive_2d_ts', uploaded_required=upload_required_ts, reference_required=ref_required_ts)
        show_selection_csv_heading(is_selected)
        original_ts = df_plot_ts_original.iloc[st.session_state.ts_selected_indices] if is_selected else df_plot_ts_original
        render_custom_selected_table(original_ts, uploaded_df, 'fig_ts_custom_color', is_selected)
        
    

    # =============================================================================
    # δD–δ18O layout / δD–δ18Oレイアウト
    # =============================================================================
    elif plot_figure == fig_type_dD_d18O:
        render_linked_xy_plot(
            "d18O",
            "dD",
            "fig_dD_d18O",
            allow_regression=True,
        )

    # =============================================================================
    # Custom 2D/2.5D layout / カスタム2D/2.5Dレイアウト
    # =============================================================================
    elif plot_figure == fig_type_custom_xy:
        color_label = plot_label(color_col) if color_col is not None else selected_label
        render_linked_xy_plot(
            custom_x,
            custom_y,
            f"fig_custom_xy_{custom_x}_{custom_y}",
            allow_regression=True,
            plot_title=(
                f"X: {escape(plot_label(custom_x))} · Y: {escape(plot_label(custom_y))}"
                f" · Color: {escape(color_label)}"
            ),
        )

    
    # =============================================================================
    # Salinity–δ18O layout / 塩分–δ18Oレイアウト
    # =============================================================================
    elif  plot_figure == fig_type_d18Osal:
    
    
        # ---------------------------------------------------------------------
        # Selection state / 選択状態
        # ---------------------------------------------------------------------
        if 'd18o_selected_indices' not in st.session_state:
            st.session_state.d18o_selected_indices = []
    
        regression_stats_text_d18o = ""

        # ---------------------------------------------------------------------
        # Salinity–δ18O scatter plot / 塩分–δ18O散布図
        # ---------------------------------------------------------------------
        # Keep rows that contain the selected color variable and both axes.
        # 選択した色変数と両軸を持つ行だけを描画対象にする。
        required_d18o = [target_item, "Salinity", "d18O"]
        upload_required_d18o = ['Salinity', 'd18O'] if envgeo_user_data.interactive_fixed_upload_color(uploaded_style) or uploaded_style.get('show_uploaded_missing_color', False) else required_d18o
        ref_required_d18o = ['Salinity', 'd18O'] if uploaded_style.get('show_reference_missing_color', False) else required_d18o
        valid_d18o = envgeo_user_data.interactive_color_validity(df1, ['Salinity', 'd18O'], target_item, uploaded_style)
        show_plot_count(df1, valid_d18o)
        df_plot_d18o = df1.loc[valid_d18o].copy().reset_index(drop=True)
        df_plot_d18o_original = df_plot_d18o.copy()
        if df_plot_d18o.empty:
            st.warning("No valid rows remain for the selected plot settings.")
            show_filtered_plot_tables(df1, required_d18o, 'interactive_2d_salinity_d18o', uploaded_required=upload_required_d18o, reference_required=ref_required_d18o)
            render_settings_export()
            return
        for column in dict.fromkeys(required_d18o):
            df_plot_d18o[column] = pd.to_numeric(df_plot_d18o[column], errors="coerce")
    
    
        fig_d18O = px.scatter(
            df_plot_d18o,
            x="Salinity", y="d18O", 
            color=target_item, color_continuous_scale=c_scale_final, range_color=color_range,
            hover_data={
                "Salinity": True,
                "d18O": True,
                "lat": True,
                "lon": True,
                "dD": True,
                "Temperature_degC": True,
                "Year": True,
                "Month": True,
                "Day": True,
                "Cruise": True,
                "Station": True,
                "Depth_m": True,
                "reference": True,
                "Dataset": True
            }
        )
        if show_regression_d18o:
            regression_stats_text_d18o = add_regression_line(
                fig_d18O,
                df_plot_d18o,
                "Salinity",
                "d18O",
            )
        
        fig_d18O = unify_plot_layout(fig_d18O, "Salinity", plot_label("d18O"), plot_label(target_item))
        
    
        # Fix the interactive viewing area / 操作時の表示領域を固定する。
        fig_d18O.update_layout(
            hovermode='closest',
            hoverdistance=5,
            margin=dict(l=60, r=90, t=50, b=70, autoexpand=False),
            coloraxis_colorbar=dict(x=1.02, xanchor='left', len=0.8),
            xaxis=dict(
                zeroline=False, zerolinewidth=1, zerolinecolor='grey',
                showline=True, linewidth=1, linecolor='grey', mirror=True,
                range=[df_plot_d18o["Salinity"].min()*0.95, df_plot_d18o["Salinity"].max()*1.05]
            ),
            yaxis=dict(
                zeroline=False, zerolinewidth=1, zerolinecolor='grey',
                showline=True, linewidth=1, linecolor='grey', mirror=True,
                range=[df_plot_d18o["d18O"].min()-0.5, df_plot_d18o["d18O"].max()+0.5]
            )
        )
    
    
    
        apply_interactive_figure_controls(fig_d18O, **figure_controls)
        uploaded_curve, uploaded_positions = envgeo_user_data.add_interactive_uploaded_overlay(fig_d18O, df_plot_d18o, uploaded_style)
        curve_positions = envgeo_user_data.split_missing_color_traces(fig_d18O, df_plot_d18o, target_item, color_trace_positions(df_plot_d18o, 0, uploaded_curve, uploaded_positions), uploaded_style)
        keep_unselected_points_visible(fig_d18O, 0, uploaded_curve)
        show_selection_tip(not uploaded_df.empty)
        with envgeo_utils.bounded_container(850):
            selection_d18o = st.plotly_chart(
                start_in_zoom_mode(envgeo_utils.apply_light_figure_ink(fig_d18O)),
                key="d18o_native_selection",
                on_select="rerun",
                selection_mode=("box", "lasso"),
                config=envgeo_utils.plotly_image_config("p03_d18O", fig_d18O, {"scrollZoom": False, "displayModeBar": True}),
                **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
            )
        st.caption(envgeo_utils.SAFARI_PNG_NOTICE)
        if show_regression_d18o:
            render_regression_stats(regression_stats_text_d18o)
        selected_points_d18o = [
            {"curveNumber": point.get("curve_number", point.get("curveNumber", 0)),
             "pointIndex": point.get("point_index", point.get("pointIndex"))}
            for point in selection_d18o.selection.points
        ]
        envgeo_utils.render_prepared_export(
            "Download plot as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_d18O),
            envgeo_utils.build_figure_filename("p03_d18O", extension="html"),
            "text/html",
            key="p03_d18O_html_dl",
        )
    
            
        # Store the current Box/Lasso selection / 現在のBox/Lasso選択を保存する。
        selected_indices_d18o = selected_point_indices(selected_points_d18o, len(df_plot_d18o), curve_positions=curve_positions)
        if selected_indices_d18o:
            st.session_state.d18o_selected_indices = selected_indices_d18o
        else:
            st.session_state.d18o_selected_indices = []
            
    
        # Map data and view extent / 地図データと表示範囲
        is_selected = len(st.session_state.d18o_selected_indices) > 0
        show_selection_count(len(selected_indices_d18o))
        df_map_d18o = df_plot_d18o.iloc[st.session_state.d18o_selected_indices] if is_selected else df_plot_d18o
    
        map_points, center_lat, center_lon, auto_zoom = linked_map_data(df_map_d18o, is_selected)
    
        # Render the linked map / 連動地図を描画する。
        fig_map_d18o = px.scatter_mapbox(
            map_points, lat="Latitude_degN", lon="Longitude_degE",
            color=target_item, color_continuous_scale=c_scale_final, range_color=color_range,
            mapbox_style="open-street-map",
            hover_data=["d18O",'dD',"Salinity",'Temperature_degC','Year','Month','Day','Cruise','Station','Depth_m','reference'],
        )
        fig_map_d18o = apply_fixed_upload_map_style(fig_map_d18o, map_points, uploaded_style)
        fig_map_d18o = apply_missing_map_style(fig_map_d18o, map_points, target_item, uploaded_style)
        fig_map_d18o = unify_plot_layout(fig_map_d18o, "Lon", "Lat", sel_col_d18o)
        fig_map_d18o.update_layout(
            mapbox=dict(center=dict(lat=center_lat, lon=center_lon), zoom=auto_zoom),
            margin=dict(l=0, r=0, t=0, b=0),
            autosize=True,
            height=500,
            coloraxis_colorbar=dict(
                title=plot_label(target_item),
                x=0.98,
                xanchor="right",
                y=0.5,
                yanchor="middle",
                len=0.8,
                thickness=15,
            ),
        )
        
        
        
        # Keep map controls compact so the map remains visible after Streamlit reruns.
        # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
        show_linked_map_heading(is_selected, len(map_points), len(df_map_d18o))
        with st.popover(
            "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
        ):
            map_mode_d18o = st.radio(
                "Map style",
                envgeo_utils.MAP_MODE_OPTIONS,
                **select_default('ms_d18o', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
                horizontal=True,
                key="ms_d18o",
                help=getattr(
                    envgeo_utils,
                    "MAP_STYLE_HELP_TEXT",
                    "Choose the background map style for the sampling-location map.",
                ),
            )
        effective_map_mode_d18o = envgeo_utils.display_effective_map_style(map_mode_d18o)
    
        
        # Apply the selected background style / 選択した背景スタイルを適用する。
        fig_map_d18o = envgeo_utils.apply_map_style(fig_map_d18o, effective_map_mode_d18o)
        fig_map_d18o = envgeo_utils.standardize_map_colorbars(fig_map_d18o)
        envgeo_utils.apply_plotly_isotope_labels(fig_map_d18o, isotope_style)
        
        
        
        # Use a unique widget key and enable wheel zoom.
        # 一意のwidget keyを用い、マウスホイールズームを有効にする。
        st.plotly_chart(
            fig_map_d18o,
            key="3d_visualizer_map_d18O",
            config=envgeo_utils.plotly_image_config("p03_d18O_map", fig_map_d18o, {'scrollZoom': True, 'displayModeBar': True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )
        envgeo_utils.download_map_html_with_help(
            "Download map as HTML",
            envgeo_utils.figure_to_self_contained_html(fig_map_d18o),
            envgeo_utils.build_figure_filename("p03_d18O_map", extension="html"),
            key="p03_d18O_map_html_dl", prepared=True,
        )

        # Export tables / 表を出力する。
        show_filtered_plot_tables(df1, required_d18o, 'interactive_2d_salinity_d18o', uploaded_required=upload_required_d18o, reference_required=ref_required_d18o)
        show_selection_csv_heading(is_selected)
        original_d18o = df_plot_d18o_original.iloc[st.session_state.d18o_selected_indices] if is_selected else df_plot_d18o_original
        render_custom_selected_table(original_d18o, uploaded_df, 'fig_d18o_custom_color', is_selected)

    render_settings_export()
    

    
        
if __name__ == '__main__':
    main()
    
