#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Custom Parameter Plot for EnvGeo-Seawater.

任意の数値パラメーターをX軸、Y軸、色、サイズとして選び、
海水同位体・水文データの関係を試験的に確認するページです。

Maintainer: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30
"""

import io
import json
import math
import textwrap
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

import envgeo_user_data
import envgeo_utils
import envgeo_custom_plot_settings
import envgeo_settings_compat
from envgeo_ts_settings import widget_default, select_default


# =============================================================================
# Page configuration / ページ設定
# =============================================================================
version = envgeo_utils.APP_VERSION
fig_title = "envgeo-seawater-database"

# =============================================================================
# Plot parameter definitions / 描画パラメーターの定義
# =============================================================================
PARAMETER_LABELS = {
    "d18O": "δ¹⁸O (‰)",
    "dD": "δD (‰)",
    "d-excess": "d-excess (‰)",
    "Salinity": "Salinity",
    "Temperature_degC": "Temperature (degC)",
    "Depth_m": "Depth (m)",
    "Latitude_degN": "Latitude (degN)",
    "Longitude_degE": "Longitude (degE)",
    "Year": "Year",
    "Month": "Month",
}


DEFAULT_PARAMETERS = [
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
# Parameter selection and plot ranges / 項目の選択と描画範囲
# =============================================================================
def numeric_parameter_options(*dataframes):
    """
    Return numeric columns suitable for plotting.

    描画に使いやすい数値列だけを候補として返します。
    """
    excluded = {
        envgeo_utils.QUALITY_FLAG_COLUMN,
        envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
        envgeo_utils.OVERLAP_SOURCE_COLUMN,
        envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN,
    }
    available = {}
    for df in dataframes:
        if df is None or df.empty:
            continue
        for column in df.columns:
            # Internal provenance keys are required for reversible overlap
            # screening, but they are not scientific plotting parameters.
            # 重複候補の可逆的な表示除外に必要な内部来歴キーは、科学的な
            # 描画パラメーターとしては提示しない。
            if column in excluded:
                continue
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().any():
                available.setdefault(column, True)

    known = [column for column in DEFAULT_PARAMETERS if column in available]
    experimental = sorted(column for column in available if column not in known)
    return known + experimental


def persistent_parameter_selectbox(label, options, default, state_key, help_text):
    """Render a parameter selector that survives compatible data filtering.

    Keep a user's previous choice while it remains available after the common
    Dataset filter changes.  Fall back only when that parameter is no longer a
    valid numeric option. / 共通Datasetフィルターの変更後も選択可能な限り
    ユーザー指定を保持し、候補外になった場合だけ既定値へ戻す。
    """
    # Streamlit may discard a widget's own state when an upstream form changes
    # its option list. Keep a second, page-owned value so a compatible choice
    # can be restored on the next run. / 上流フォームで候補リストが変わる際に
    # Streamlit自身のwidget状態が破棄されることがあるため、ページ側でも保持する。
    saved_key = f"{state_key}::saved"
    saved_value = st.session_state.get(saved_key, st.session_state.get(state_key))
    selected_value = saved_value if saved_value in options else default
    st.session_state[state_key] = selected_value

    def save_selection():
        """Store the user choice before Streamlit reruns the page."""
        st.session_state[saved_key] = st.session_state[state_key]

    selected_value = st.selectbox(
        label,
        options,
        key=state_key,
        help=help_text,
        on_change=save_selection,
    )
    st.session_state[saved_key] = selected_value
    return selected_value


def combined_numeric_values(column, *dataframes):
    """Return valid numeric values for one column across available datasets.

    利用可能な各データセットから、指定列の有効な数値だけを返します。
    """
    values = []
    for df in dataframes:
        if df is not None and not df.empty and column in df.columns:
            numeric = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not numeric.empty:
                values.append(numeric)
    if not values:
        return pd.Series(dtype="float64")
    return pd.concat(values, ignore_index=True)


def prepare_plot_rows(df, required_columns):
    """Return numeric plot rows only when all selected columns are available.

    選択したすべての列が有効な数値である行だけを描画用に返します。
    """
    # Users may intentionally select the same parameter for two roles while
    # exploring options. Deduplicate before Pandas column selection so that a
    # repeated axis name never creates duplicate dataframe columns.
    # 同じ項目を複数の役割に選ぶ場合もあるため、Pandasの列選択前に重複を除く。
    required_columns = list(dict.fromkeys(required_columns))
    if df is None or df.empty or not set(required_columns).issubset(df.columns):
        return pd.DataFrame(columns=required_columns)
    result = df.copy()
    for column in required_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return result.dropna(subset=required_columns).copy()


def combine_plot_columns(frames, columns):
    """Combine required numeric columns from nonempty plot groups in order. / 空でない描画グループから必要な数値列を順に結合する。"""
    columns = list(dict.fromkeys(columns))
    selected = [frame.loc[:, columns] for frame in frames if not frame.empty]
    if not selected:
        return pd.DataFrame({column: pd.Series(dtype="float64") for column in columns})
    return pd.concat(selected, ignore_index=True)


def scaled_marker_sizes(df, size_by, base_size, size_contrast):
    """Calculate marker areas for fixed or parameter-scaled plotting.

    固定サイズまたは選択パラメーターに比例したマーカー面積を計算します。
    """
    if size_by == "Fixed size":
        return base_size
    values = pd.to_numeric(df[size_by], errors="coerce")
    value_min = float(values.min())
    value_max = float(values.max())
    if value_min == value_max:
        return np.full(len(df), base_size)
    scaled = (values - value_min) / (value_max - value_min)
    # The smallest point keeps the base area; contrast increases larger points.
    # 最小値も基準面積を保ち、増幅率で大きい点を強調する。
    return base_size * (1.0 + scaled * (size_contrast - 1.0))


def default_axis_range(series):
    """
    Return a padded numeric axis range.

    データ範囲に少し余白を足した軸範囲を返します。
    """
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return 0.0, 1.0

    vmin = float(values.min())
    vmax = float(values.max())
    if vmin == vmax:
        margin = abs(vmin) * 0.05 if vmin else 0.01
    else:
        margin = (vmax - vmin) * 0.08
    # Round outward so input values and visible axis endpoints remain readable.
    # 軸端は外側に丸め、入力欄と図の表示を読みやすくする。
    span = (vmax - vmin) + 2 * margin
    decimals = max(0, min(10, 2 - int(np.floor(np.log10(span)))))
    scale = 10.0 ** decimals
    return np.floor((vmin - margin) * scale) / scale, np.ceil((vmax + margin) * scale) / scale


def default_color_range(series):
    """Use readable limits enclosing observed values; expand constants slightly.

    色の範囲は実測の最小・最大を含む読みやすい値にする。
    """
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return 0.0, 1.0
    vmin, vmax = float(values.min()), float(values.max())
    if vmin == vmax:
        margin = abs(vmin) * 0.05 if vmin else 0.01
        vmin, vmax = vmin - margin, vmax + margin
    # Round outward, using extra digits only for genuinely small ranges.
    # 実測範囲を含むよう外側に丸め、小さい値では必要な桁数を残す。
    span = vmax - vmin
    digits = max(2, min(12, 1 - math.floor(math.log10(span))))
    quantum = Decimal(1).scaleb(-digits)
    low = Decimal(str(vmin)).quantize(quantum, rounding=ROUND_FLOOR)
    high = Decimal(str(vmax)).quantize(quantum, rounding=ROUND_CEILING)
    return float(low), float(high)


def numeric_input_pair(label, default_min, default_max, key_prefix, step=0.1):
    """
    Render paired min/max numeric inputs.

    2値スライダーではなく、最小値と最大値を個別に入力します。
    """
    # Refresh the defaults when filtered data change; retain manual edits otherwise.
    # データ範囲が変わった時だけ初期値を更新し、それ以外は手動設定を保持する。
    key_prefix = f"{key_prefix}::{default_min:.12g}::{default_max:.12g}"
    ranges = st.session_state.get('custom_plot_pending_ranges', {})
    name = {'X axis range': 'x_range', 'Y axis range': 'y_range', 'Color range': 'color_range'}[label]
    if name in ranges:
        low, high = ranges.pop(name)
        st.session_state[f'{key_prefix}_min'] = float(low)
        st.session_state[f'{key_prefix}_max'] = float(high)
    step, input_format = envgeo_utils.upload_color_input_format((default_min, default_max))
    col_min, col_max = st.columns(2)
    with col_min:
        selected_min = st.number_input(
            f"{label} min",
            **widget_default(f'{key_prefix}_min', float(default_min)),
            step=step,
            format=input_format,
            key=f"{key_prefix}_min",
        )
    with col_max:
        selected_max = st.number_input(
            f"{label} max",
            **widget_default(f'{key_prefix}_max', float(default_max)),
            step=step,
            format=input_format,
            key=f"{key_prefix}_max",
        )

    if selected_min >= selected_max:
        st.warning(f"{label} min must be smaller than max. Default range is used.")
        return float(default_min), float(default_max)
    return float(selected_min), float(selected_max)


@envgeo_utils.synchronized_matplotlib_page
def main():
    # =============================================================================
    # Page header and data source / ページ見出しとデータソース
    # =============================================================================
    envgeo_custom_plot_settings.apply_pending()
    envgeo_utils.page_heading('Custom Parameter Plot', version)
    restore_slot = st.sidebar.empty()
    st.caption("Flexible 2D plots such as dD x d18O coloured by depth.")
    st.button("Reload")

    data_source_envgeo = envgeo_utils.data_source_ENVGEO
    data_source_around_japan = envgeo_utils.data_source_AROUND_JAPAN
    data_source_global = envgeo_utils.data_source_GLOBAL

    ref_data = st.radio(
        "Data source (see Home > About):",
        (data_source_envgeo, data_source_around_japan, data_source_global),
        **select_default('custom_plot_source', 0, (data_source_envgeo, data_source_around_japan, data_source_global)),
        key='custom_plot_source',
        horizontal=True,
    )
    if st.session_state.get('custom_plot_restored_source') not in (None, ref_data):
        if st.session_state.get('custom_plot_seen_json') is not None:
            st.session_state['custom_plot_blocked_json'] = st.session_state['custom_plot_seen_json']
        for key in ('custom_plot_restored_filters', 'custom_plot_restored_source', 'custom_plot_restore_generation'):
            st.session_state.pop(key, None)
        st.info('The data source changed, so restored filters were cleared. Remove the selected JSON and select it again to restore its settings.')

    # -----------------------------------------------------------------------------
    # Attribution / 出典表示
    # -----------------------------------------------------------------------------
    if ref_data == data_source_envgeo:
        st.write(envgeo_utils.refs_ENVGEO)
    elif ref_data == data_source_around_japan:
        st.write(envgeo_utils.refs_AROUND_JAPAN)
    elif ref_data == data_source_global:
        st.write(envgeo_utils.refs_GLOBAL)
    else:
        st.warning("Invalid data source selection.")

    # =============================================================================
    # Data loading and uploaded overlay / データ読込とアップロード重ね表示
    # =============================================================================
    df_original = envgeo_utils.load_isotope_data(ref_data)
    if df_original.empty:
        st.warning("No data available for the selected conditions.")
        return

    embedded_in_integrated = (
        st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY)
        == "35_Custom_Parameter_Plot.py"
    )
    upload_controls = envgeo_user_data.sidebar_uploaded_data("custom_plot", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "custom_plot",
            "Choose any two numeric columns for the X and Y axes.",
            clear_with_callback=True,
            container=upload_controls,
        )
    uploaded_raw = uploaded_df.copy()
    if not embedded_in_integrated:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="custom_plot_load_settings"):
            envgeo_custom_plot_settings.render_settings_inspection(uploaded_raw, version)
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {},
        "custom_plot",
        numeric_columns_hint=True,
        optional_roles={
            "Longitude column (optional)": "Longitude_degE",
            "Latitude column (optional)": "Latitude_degN",
            "Depth column (optional)": "Depth_m",
            "Temperature column (optional)": "Temperature_degC",
            "Salinity column (optional)": "Salinity",
            "d18O column (optional)": "d18O",
            "dD column (optional)": "dD",
        },
        container=upload_controls,
    )
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "custom_plot",
        enable_reference_match=True,
        container=upload_controls,
    )

    # =============================================================================
    # Shared sidebar filtering / 共通サイドバーによるデータ絞り込み
    # =============================================================================
    (
        df_filtered,
        sld_year_min, sld_year_max,
        selected_months,
        sld_lon_min, sld_lon_max,
        sld_lat_min, sld_lat_max,
        sld_depth_min, sld_depth_max,
        sld_sal_min, sld_sal_max,
        sld_d18O_min, sld_d18O_max,
        sld_temp_min, sld_temp_max,
        selected_cruise,
        submitted,
    ) = envgeo_utils.sidebar_filter_and_display(
        envgeo_utils.combine_reference_and_uploaded_for_filtering(
            df_original, uploaded_df
        ),
        ref_data,
        data_source_envgeo,
        data_source_around_japan,
        uploaded_df=uploaded_df,
        uploaded_filter_key="custom_plot",
        uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
        allow_upload_geographic_bypass=True,
        details_expander_label="📊 Details and statistics of filtered data (CSV download)",
        area_preset_key="custom_sampling_area_preset",
        restored_filters=st.session_state.get('custom_plot_restored_filters'),
        restore_prefix=(f"custom_plot_restore::{st.session_state['custom_plot_restore_generation']}" if 'custom_plot_restore_generation' in st.session_state else None),
    )
    # Plot styling keeps uploaded rows separate so they can be redrawn in front.
    # 統計計算には、サイドバーで絞り込んだ参照・アップロード統合テーブルを用いる。
    filtered_integrated_df = df_filtered.copy()
    df_filtered, uploaded_df = envgeo_utils.split_uploaded_rows(
        filtered_integrated_df, envgeo_utils.UPLOADED_DATA_LABEL
    )

    # =============================================================================
    # Parameter and figure controls / パラメーターと図の設定
    # =============================================================================
    options = numeric_parameter_options(df_filtered, uploaded_df)
    if len(options) < 2:
        st.warning("At least two numeric parameters are required for this plot.")
        return

    # Place counts and quality information before the plot controls.
    # 描画件数と品質情報を図の設定より前に表示する。
    plot_notice = st.container()
    quality_slot = st.container()
    st.subheader("Figure for Publications and Presentations")
    st.markdown("""<style>
    button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) {
        background-color: #e5f1ff; color: #16477d; border: 2px solid #2463a8;
    }
    button[data-testid="stPopoverButton"] .stMarkdownColoredBackground {
        background-color: transparent !important;
    }
    button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) strong {
        color: #16477d; font-size: 1.2rem;
    }
    .st-key-custom_plot_figure_controls [data-testid="stMarkdownContainer"] strong {
        font-weight: 700;
    }
    </style>""", unsafe_allow_html=True)
    with st.popover(":blue-background[**Figure controls (click to open)**]",
                    **envgeo_utils.stretch_width_kwargs(st.popover)):
        with st.container(height=240, border=False, key="custom_plot_figure_controls"):
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            st.markdown("**Display**")
            display_col1, display_col2 = st.columns([1, 1])
            with display_col1:
                show_background = st.checkbox(
                    "Show unfiltered reference data", **widget_default('custom_cfg_show_background', False), key='custom_cfg_show_background',
                    help=getattr(envgeo_utils, "BACKGROUND_DATA_HELP_TEXT", "Show the unfiltered dataset behind the currently filtered data for context."),
                )
                show_figure_title = st.checkbox("Show figure title", **widget_default('custom_cfg_show_title', True), key='custom_cfg_show_title',
                                                help="Show or hide the figure title and filter conditions.")
            with display_col2:
                show_legend = st.checkbox(
                    "Show legend", **widget_default('custom_cfg_show_legend', True), key='custom_cfg_show_legend',
                    help="Show or hide the legend for plotted data groups.",
                )

                add_regression_line = st.checkbox(
                    "Regression line", **widget_default('custom_cfg_show_regression', False), key='custom_cfg_show_regression',
                    help=getattr(envgeo_utils, "REGRESSION_HELP_TEXT", "Add a simple least-squares regression line for quick visual reference."),
                )

            # The equation can be shown independently from the regression line.
            # 近似式・統計量は回帰直線とは別に切り替える。
            show_regression_statistics = st.checkbox(
                "Show regression equation and statistics", **widget_default('custom_cfg_show_regression_statistics', False), key='custom_cfg_show_regression_statistics',
                help="Show the regression equation, RMSE, R² and N below the figure.",
            )
            regression_color, background_regression_color = '#000000', '#b44432'
            regression_style, background_regression_style = '-', '--'
            if add_regression_line or show_regression_statistics:
                color_col, style_col = st.columns(2)
                line_styles = {'Solid': '-', 'Dashed': '--', 'Dotted': ':', 'Dash-dot': '-.'}
                with color_col:
                    regression_color = st.color_picker(
                        'Regression color', **widget_default('custom_regression_color', '#000000'), key='custom_regression_color',
                        help='Color of the plotted-data regression line and equation.',
                    )
                    if show_background:
                        background_regression_color = st.color_picker(
                            'Unfiltered reference regression color', **widget_default('custom_background_regression_color', '#b44432'),
                            key='custom_background_regression_color',
                        )
                with style_col:
                    regression_style = line_styles[st.selectbox(
                        'Regression line style', list(line_styles), **select_default('custom_regression_line_style', 0, list(line_styles)), key='custom_regression_line_style',
                    )]
                    if show_background:
                        background_regression_style = line_styles[st.selectbox(
                            'Unfiltered reference regression line style', list(line_styles), **select_default('custom_background_regression_line_style', 1, list(line_styles)),
                            key='custom_background_regression_line_style',
                        )]

            st.markdown("**Plot parameters**")
            x_col, y_col = st.columns(2)
            with x_col:
                x_axis = persistent_parameter_selectbox(
                    "X axis", options, "d18O" if "d18O" in options else options[0],
                    "custom_plot_x_axis", "Choose the numeric parameter for the horizontal axis.",
                )
            y_default = "dD" if "dD" in options else options[min(1, len(options) - 1)]
            with y_col:
                y_axis = persistent_parameter_selectbox(
                    "Y axis", options, y_default, "custom_plot_y_axis",
                    "Choose the numeric parameter for the vertical axis.",
                )

            st.markdown("**Colors**")
            color_options = ["Single color"] + options
            color_col, colormap_col = st.columns(2)
            with color_col:
                color_by = persistent_parameter_selectbox(
                    "Color parameter", color_options,
                    "Depth_m" if "Depth_m" in color_options else "Single color",
                    "custom_plot_color_by", "Use a fixed blue color, or color points by another numeric parameter.",
                )

            color_range = None
            colormap_label = None
            # Only apply this option when uploaded points use the colorbar.
            # アップロード点をカラーバーで色分けする場合に欠損点を切り替える。
            upload_uses_color = (not uploaded_df.empty and color_by != "Single color" and
                (uploaded_style.get("match_reference", False) or
                 uploaded_style.get("color_mode") == "Use current colorbar when possible"))
            show_upload_missing_color = True
            if upload_uses_color:
                show_upload_missing_color = st.checkbox(
                    f"Show uploaded points without {color_by} values", **widget_default(f'custom_plot_show_upload_missing::{color_by}', True),
                    key=f"custom_plot_show_upload_missing::{color_by}",
                    help="When disabled, uploaded points missing this color value are excluded from the plot and regression.",
                )
                st.caption("Hidden points are excluded from the regression (N).")
            if color_by != "Single color":
                colormap_options = envgeo_utils.get_plotly_colormap_options(color_by)
                colormap_label = colormap_col.selectbox(
                    "Colormap",
                    list(colormap_options.keys()),
                    **select_default(f'custom_plot_colormap::{color_by}', list(colormap_options.keys()).index(
                        envgeo_utils.recommended_plotly_colormap_label(color_by)
                    ), list(colormap_options.keys())),
                    key=f"custom_plot_colormap::{color_by}",
                    help="Choose the colormap used for the Custom Parameter Plot colorbar.",
                )
                reverse_colormap = colormap_col.checkbox("Reverse colormap", **widget_default('custom_plot_reverse_colormap', False), key="custom_plot_reverse_colormap")
                custom_matplotlib_colormap = envgeo_utils.get_matplotlib_colormap(color_by, colormap_label)
                if reverse_colormap:
                    custom_matplotlib_colormap = custom_matplotlib_colormap.reversed()
                color_values_all = combined_numeric_values(
                    color_by,
                    df_filtered,
                    uploaded_df,
                )
                color_default_min, color_default_max = default_color_range(color_values_all)
                color_range = numeric_input_pair(
                    "Color range",
                    color_default_min,
                    color_default_max,
                    f"custom_plot_color_range::{ref_data}::{color_by}",
                )

            st.markdown("**Markers**")
            size_options = ["Fixed size"] + options
            size_by = persistent_parameter_selectbox(
                "Size by",
                size_options,
                "Fixed size",
                "custom_plot_size_by",
                "Use fixed marker size, or scale all plotted points together by another numeric parameter.",
            )

            # Pair marker size and outline / 点サイズと枠線幅を並べる。
            marker_col, outline_col = st.columns(2)
            with marker_col:
                marker_size = st.number_input(
                    "Base marker size", min_value=5, max_value=300, **widget_default('custom_cfg_marker_size', 80), key='custom_cfg_marker_size', step=5,
                    help="Base marker size for the selected data points.",
                )
            with outline_col:
                marker_outline = st.number_input(
                    "Scatter outline width", min_value=0.0, max_value=5.0,
                    **widget_default('custom_cfg_marker_outline', 0.5), key='custom_cfg_marker_outline', step=0.1, help="Adjust the marker outline width; 0 removes the outline.",
                )
            if size_by != "Fixed size":
                st.caption("Size by uses a shared scale; the smallest point uses the base marker size.")
                size_contrast = st.number_input(
                    "Size contrast",
                    min_value=1.5,
                    max_value=20.0,
                    **widget_default('custom_cfg_size_contrast', 4.0), key='custom_cfg_size_contrast',
                    step=0.5,
                    help=(
                        "Controls the maximum marker-area multiplier relative to the base size. "
                        "Larger values emphasize differences more strongly."
                    ),
                )
            else:
                size_contrast = 1.0
            # Match other figures / 他の図と同じスライダーで透明度を調整。
            marker_alpha = st.slider(
                "Transparency (Filtered Plot)",
                min_value=0.05,
                max_value=1.0,
                **widget_default('custom_cfg_marker_alpha', 0.85), key='custom_cfg_marker_alpha',
                step=0.05,
                help="Marker opacity for the selected data points.",
            )

            st.markdown("**Axis ranges**")
            # Calculate limits from drawable pairs, not unrelated missing-axis rows.
            # 描画できる点だけで範囲を決め、片方の軸が欠損した行は除く。
            range_columns = [x_axis, y_axis]
            if size_by != "Fixed size":
                range_columns.append(size_by)
            range_reference = prepare_plot_rows(df_filtered, range_columns)
            range_uploaded = prepare_plot_rows(uploaded_df, range_columns)
            if upload_uses_color and not show_upload_missing_color:
                color_values = pd.to_numeric(range_uploaded.get(color_by, pd.Series(np.nan, index=range_uploaded.index)), errors="coerce")
                range_uploaded = range_uploaded.loc[np.isfinite(color_values)]
            range_background = prepare_plot_rows(df_original, [x_axis, y_axis]) if show_background else None
            x_values_all = combined_numeric_values(x_axis, range_reference, range_uploaded, range_background)
            y_values_all = combined_numeric_values(y_axis, range_reference, range_uploaded, range_background)
            x_default_min, x_default_max = default_axis_range(x_values_all)
            y_default_min, y_default_max = default_axis_range(y_values_all)
            x_min, x_max = numeric_input_pair(
                "X axis range",
                x_default_min,
                x_default_max,
                f"custom_plot_x_range::{ref_data}::{x_axis}",
            )
            y_min, y_max = numeric_input_pair(
                "Y axis range",
                y_default_min,
                y_default_max,
                f"custom_plot_y_range::{ref_data}::{y_axis}",
            )

            st.markdown("**Figure formatting**")
            isotope_style = st.selectbox("Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES, **select_default('custom_plot_isotope_label_style', 0, envgeo_utils.ISOTOPE_LABEL_STYLES), key="custom_plot_isotope_label_style")

            size_col1, size_col2 = st.columns(2)
            with size_col1:
                fig_width = st.number_input(
                    "Fig width (x)", min_value=4, max_value=24, **widget_default('custom_cfg_figure_width', 12), key='custom_cfg_figure_width', step=1
                )
            with size_col2:
                fig_height = st.number_input(
                    "Fig height (y)", min_value=4, max_value=24, **widget_default('custom_cfg_figure_height', 9), key='custom_cfg_figure_height', step=1
                )

            font_col1, font_col2 = st.columns(2)
            with font_col1:
                tick_font_size = st.number_input(
                    "Tick font size", min_value=6, max_value=32, **widget_default('custom_cfg_tick_font_size', 15), key='custom_cfg_tick_font_size', step=1
                )
            with font_col2:
                label_font_size = st.number_input(
                    "Label font size", min_value=6, max_value=32, **widget_default('custom_cfg_label_font_size', 16), key='custom_cfg_label_font_size', step=1
                )

            # Set legend text independently of tick labels.
            # 凡例の文字サイズを目盛りとは別に調整する。
            legend_size_col, legend_position_col = st.columns(2)
            with legend_size_col:
                legend_font_size = st.number_input(
                    "Legend font size", min_value=6, max_value=32, **widget_default('custom_cfg_legend_font_size', 12), key='custom_cfg_legend_font_size', step=1,
                    help="Adjust the font size of the figure legend.",
                )
            with legend_position_col:
                legend_position = st.selectbox(
                    "Legend position", ["Upper left", "Upper right", "Lower left", "Lower right", "Outside below"],
                    **select_default('custom_cfg_legend_position', 0, ["Upper left", "Upper right", "Lower left", "Lower right", "Outside below"]), key='custom_cfg_legend_position',
                    help="Choose a corner or place the legend below the figure.",
                )

            tick_col1, tick_col2 = st.columns(2)
            with tick_col1:
                x_tick_count = st.number_input(
                    "X tick count", min_value=3, max_value=30, **widget_default('custom_cfg_x_tick_count', 9), key='custom_cfg_x_tick_count', step=1
                )
            with tick_col2:
                y_tick_count = st.number_input(
                    "Y tick count", min_value=3, max_value=30, **widget_default('custom_cfg_y_tick_count', 9), key='custom_cfg_y_tick_count', step=1
                )

    # Preserve the current plot ranges when restored filters are cleared.
    # 復元フィルターの解除で現在の図の範囲が変わらないよう保持する。
    st.session_state['custom_plot_current_ranges'] = {'x_range': [x_min, x_max], 'y_range': [y_min, y_max]}
    if color_range is not None:
        st.session_state['custom_plot_current_ranges']['color_range'] = list(color_range)

    # =============================================================================
    # Plot-row preparation and quality display / 描画行の準備と品質表示
    # =============================================================================
    required_columns = [x_axis, y_axis]
    if size_by != "Fixed size":
        required_columns.append(size_by)

    df_plot = prepare_plot_rows(df_filtered, required_columns)
    uploaded_required_columns = [x_axis, y_axis]
    if size_by != "Fixed size":
        uploaded_required_columns.append(size_by)
    uploaded_plot = prepare_plot_rows(uploaded_df, uploaded_required_columns)
    if upload_uses_color and not show_upload_missing_color:
        # Retain filtered rows for CSV, but hide missing-color points from the plot.
        # CSVには全行を残し、色の欠損点だけ図から除外する。
        color_values = pd.to_numeric(uploaded_plot.get(color_by, pd.Series(np.nan, index=uploaded_plot.index)), errors="coerce")
        uploaded_plot = uploaded_plot.loc[np.isfinite(color_values)].copy()
    excluded_count = len(df_filtered) - len(df_plot) if set(required_columns).issubset(df_filtered.columns) else len(df_filtered)
    uploaded_excluded_count = len(uploaded_df) - len(uploaded_plot)
    total_rows = len(df_filtered) + len(uploaded_df)
    plotted_rows = len(df_plot) + len(uploaded_plot)
    plot_notice.markdown(
        f":blue[Filtered plot: {plotted_rows:,} / {total_rows:,} plotted "
        f"({total_rows - plotted_rows:,} excluded; see filtered datasets for reasons).]"
    )

    if not uploaded_df.empty:
        plot_notice.markdown(
            f":blue[Uploaded overlay: {len(uploaded_plot):,} / {len(uploaded_df):,} "
            f"plotted ({uploaded_excluded_count:,} excluded due to missing or invalid "
            "selected parameter values or plot settings).]"
        )
        # Report selected axis/size availability separately for browser uploads.
        # This makes an intentional parameter mismatch distinguishable from an
        # overlay-rendering problem. / アップロード表の選択軸・サイズ列の有効件数を
        # 個別に示し、列値の不足と重ね描画の不具合を区別できるようにする。
        uploaded_availability = []
        for column in dict.fromkeys(uploaded_required_columns):
            valid_count = (
                int(pd.to_numeric(uploaded_df[column], errors="coerce").notna().sum())
                if column in uploaded_df.columns
                else 0
            )
            uploaded_availability.append(
                f"{PARAMETER_LABELS.get(column, column)}: "
                f"{valid_count:,}/{len(uploaded_df):,}"
            )
        if uploaded_excluded_count > 0:
            # Keep availability with the related plot counts.
            # 有効件数を描画件数の内訳と一緒に表示する。
            plot_notice.caption(
                ":gray[Selected values available in uploaded data — "
                + "; ".join(uploaded_availability)
                + ".]"
            )
        uploaded_quality_df = envgeo_utils.get_quality_rows(uploaded_df)
        with quality_slot.expander("Uploaded data quality check", expanded=False):
            envgeo_utils.render_quality_flag_criteria_note()
            st.write(
                f"Quality-flagged rows: {len(uploaded_quality_df):,} / "
                f"{len(uploaded_df):,}"
            )
            if uploaded_quality_df.empty:
                st.success("No uploaded rows triggered the current quality rules.")
            else:
                st.dataframe(
                    # Convert mixed identifier types only for display.
                    # 型の混在する識別子は表示用コピーだけ文字列化する。
                    envgeo_utils.arrow_display_dataframe(uploaded_quality_df),
                    **envgeo_utils.stretch_width_kwargs(st.dataframe),
                )

    def figure_label(column, *, plotly=False):
        """Label either the scatter plot or map, even if no scatter is drawn.

        散布図が描けない場合も、散布図または地図のラベルを返す。
        """
        if column in ("d18O", "dD", "d-excess"):
            reference = "VSMOW" if column in ("d18O", "dD") else None
            return envgeo_utils.isotope_figure_label(column, isotope_style, reference, plotly=plotly)
        return PARAMETER_LABELS.get(column, column)

    if df_plot.empty and uploaded_plot.empty:
        st.warning("No valid data are available for the selected plot settings.")
    else:
        # Skip only the scatter when no points are drawable; keep map and CSV.
        # 描画可能な点がない場合は散布図だけ省略し、地図とCSVは表示する。
        # =============================================================================
        # Custom parameter plot / 任意パラメーター図
        # =============================================================================
        df_background = prepare_plot_rows(df_original, [x_axis, y_axis])
        if show_background:
            if df_background.empty:
                plot_notice.caption(":gray[Background data are unavailable for the selected X and Y parameters.]")
            else:
                plot_notice.caption(
                    f":gray[Background: {len(df_background):,} unfiltered reference points. "
                    "Filtered points are drawn on top and may cover them.]"
                )

        x_label = figure_label(x_axis)
        y_label = figure_label(y_axis)
        fig = envgeo_utils.new_matplotlib_figure(figsize=(fig_width, fig_height), dpi=150)
        ax = fig.subplots()

        if show_background and not df_background.empty:
            ax.scatter(
                df_background[x_axis],
                df_background[y_axis],
                # Improve contrast while keeping selected points in front.
                # 背景を見やすくしつつ選択点は前面に表示する。
                s=max(marker_size * 0.6, 5),
                c="#777777",
                alpha=0.6,
                linewidths=0,
                label="Reference data (unfiltered)",
            )

        if size_by == "Fixed size":
            point_sizes = marker_size
            uploaded_variable_sizes = None
        else:
            # Use the same scale and base size for both plotted groups.
            # 両データの描画点に共通の尺度と基準サイズを使う。
            combined_sizes = np.asarray(scaled_marker_sizes(
                combine_plot_columns([df_plot, uploaded_plot], [size_by]),
                size_by, marker_size, size_contrast,
            ))
            point_sizes = combined_sizes[:len(df_plot)]
            uploaded_variable_sizes = combined_sizes[len(df_plot):]

        scatter = None
        if color_by == "Single color" and not df_plot.empty:
            ax.scatter(
                df_plot[x_axis],
                df_plot[y_axis],
                s=point_sizes,
                c="blue",
                alpha=marker_alpha,
                edgecolors="black",
                linewidths=marker_outline,
                label="Filtered data",
            )
        elif color_by != "Single color" and not df_plot.empty:
            color_values = pd.to_numeric(df_plot[color_by], errors="coerce").replace([np.inf, -np.inf], np.nan)
            color_valid = color_values.notna()
            if color_valid.any():
                valid_sizes = (
                    point_sizes[color_valid]
                    if not np.isscalar(point_sizes)
                    else point_sizes
                )
                scatter = ax.scatter(
                    df_plot.loc[color_valid, x_axis],
                    df_plot.loc[color_valid, y_axis],
                    s=valid_sizes,
                    c=color_values[color_valid],
                    cmap=custom_matplotlib_colormap,
                    vmin=color_range[0] if color_range is not None else None,
                    vmax=color_range[1] if color_range is not None else None,
                    alpha=marker_alpha,
                    edgecolors="black",
                    linewidths=marker_outline,
                    label="Filtered data",
                )
                cbar = fig.colorbar(
                    scatter,
                    ax=ax,
                    orientation="vertical",
                    pad=0.02,
                    fraction=0.04,
                )
                cbar.set_label(
                    figure_label(color_by),
                    fontsize=label_font_size,
                )
                cbar.ax.tick_params(labelsize=tick_font_size)

            missing_color = ~color_valid
            if missing_color.any():
                missing_sizes = (
                    point_sizes[missing_color]
                    if not np.isscalar(point_sizes)
                    else point_sizes
                )
                ax.scatter(
                    df_plot.loc[missing_color, x_axis],
                    df_plot.loc[missing_color, y_axis],
                    s=missing_sizes,
                    c="#8C8C8C",
                    alpha=marker_alpha,
                    edgecolors="black",
                    linewidths=marker_outline,
                    label=f"Filtered data (no {color_by})",
                )

        if not uploaded_plot.empty:
            # Match the reference scatter / 同梱点の散布図設定に合わせる。
            plot_upload_style = envgeo_user_data.reference_marker_style(uploaded_style, size=marker_size, marker="o", alpha=marker_alpha, color="blue", outline_color="black", outline_width=marker_outline)
            # The upload marker-size control applies only to fixed-size mode.
            # アップロードのマーカーサイズ設定は固定サイズ時に適用する。
            uploaded_sizes = (plot_upload_style["size"] if size_by == "Fixed size"
                              else uploaded_variable_sizes)
            use_shared_colorbar = (
                plot_upload_style["color_mode"] == "Use current colorbar when possible"
                and color_by != "Single color"
                and color_by in uploaded_plot.columns
            )
            if use_shared_colorbar:
                uploaded_color_values = pd.to_numeric(
                    uploaded_plot[color_by],
                    errors="coerce",
                ).replace([np.inf, -np.inf], np.nan)
                uploaded_color_valid = uploaded_color_values.notna()
                uploaded_scatter = None
                if uploaded_color_valid.any():
                    valid_sizes = (
                        uploaded_sizes[uploaded_color_valid]
                        if not np.isscalar(uploaded_sizes)
                        else uploaded_sizes
                    )
                    uploaded_scatter = ax.scatter(
                        uploaded_plot.loc[uploaded_color_valid, x_axis],
                        uploaded_plot.loc[uploaded_color_valid, y_axis],
                        s=valid_sizes,
                        c=uploaded_color_values[uploaded_color_valid],
                        cmap=custom_matplotlib_colormap,
                        vmin=color_range[0] if color_range is not None else None,
                        vmax=color_range[1] if color_range is not None else None,
                        marker=plot_upload_style["marker"],
                        alpha=plot_upload_style["alpha"],
                        edgecolors=plot_upload_style["outline_color"],
                        linewidths=plot_upload_style["outline_width"],
                        label="Uploaded data",
                        zorder=10,
                    )
                missing_color = ~uploaded_color_valid
                if missing_color.any():
                    missing_sizes = (
                        uploaded_sizes[missing_color]
                        if not np.isscalar(uploaded_sizes)
                        else uploaded_sizes
                    )
                    ax.scatter(
                        uploaded_plot.loc[missing_color, x_axis],
                        uploaded_plot.loc[missing_color, y_axis],
                        s=missing_sizes,
                        c="#8C8C8C" if plot_upload_style.get("match_reference") else plot_upload_style["color"],
                        marker=plot_upload_style["marker"],
                        alpha=plot_upload_style["alpha"],
                        edgecolors=plot_upload_style["outline_color"],
                        linewidths=plot_upload_style["outline_width"],
                        label=f"Uploaded data (no {color_by})",
                        zorder=10,
                    )
                if scatter is None and uploaded_scatter is not None:
                    cbar = fig.colorbar(
                        uploaded_scatter,
                        ax=ax,
                        orientation="vertical",
                        pad=0.02,
                        fraction=0.04,
                    )
                    cbar.set_label(
                        figure_label(color_by),
                        fontsize=label_font_size,
                    )
                    cbar.ax.tick_params(labelsize=tick_font_size)
            else:
                ax.scatter(
                    uploaded_plot[x_axis],
                    uploaded_plot[y_axis],
                    s=uploaded_sizes,
                    c=plot_upload_style["color"],
                    marker=plot_upload_style["marker"],
                    alpha=plot_upload_style["alpha"],
                    edgecolors=plot_upload_style["outline_color"],
                    linewidths=plot_upload_style["outline_width"],
                    label="Uploaded data",
                    zorder=10,
                )

        # -----------------------------------------------------------------------------
        # Regression line / 回帰直線
        # -----------------------------------------------------------------------------
        regression_note = None
        background_regression_note = None
        if (add_regression_line or show_regression_statistics) and show_background and not df_background.empty:
            # Fit the unfiltered reference pairs separately from selected data.
            # フィルター前の同梱データを選択後のデータとは別に回帰する。
            bx, by = df_background[x_axis], df_background[y_axis]
            if len(df_background) >= 2 and bx.nunique() > 1:
                background_coef = np.polyfit(bx, by, 1)
                if add_regression_line:
                    background_x = np.linspace(x_min, x_max, 100)
                    ax.plot(background_x, np.poly1d(background_coef)(background_x),
                            color=background_regression_color, linestyle=background_regression_style, linewidth=1.6, zorder=4,
                            label="Reference regression (unfiltered)")
                # Compute goodness of fit from the same points used in the regression.
                # 回帰に使った点からRMSEと決定係数を計算する。
                background_prediction = np.polyval(background_coef, bx)
                background_rmse = np.sqrt(mean_squared_error(by, background_prediction))
                background_r2 = r2_score(by, background_prediction)
                if show_regression_statistics:
                    background_regression_note = (
                        f"Reference (unfiltered): y = {background_coef[0]:.3g}x {background_coef[1]:+.3g}; "
                        f"RMSE = {background_rmse:.3f}; R² = {background_r2:.2f}; N = {len(df_background)}"
                    )
            else:
                st.caption(":gray[Background regression needs at least two valid points with different X values.]")
        if add_regression_line or show_regression_statistics:
            # Fit the same filtered and uploaded rows shown in the scatter.
            # 散布図に描画した同梱・アップロード行を回帰に使う。
            regression_source = combine_plot_columns([df_plot, uploaded_plot], [x_axis, y_axis])
            x_values = pd.to_numeric(regression_source[x_axis], errors="coerce")
            y_values = pd.to_numeric(regression_source[y_axis], errors="coerce")
            regression_df = pd.DataFrame({"x": x_values, "y": y_values}).dropna()

            if len(regression_df) >= 2 and regression_df["x"].nunique() > 1:
                coef = np.polyfit(regression_df["x"], regression_df["y"], 1)
                if add_regression_line:
                    x_line = np.linspace(x_min, x_max, 100)
                    y_line = np.poly1d(coef)(x_line)
                    ax.plot(
                        x_line, y_line, color=regression_color, linewidth=1.6,
                        linestyle=regression_style, zorder=3, label="Regression line",
                    )

                predicted = np.polyval(coef, regression_df["x"])
                rmse = np.sqrt(mean_squared_error(regression_df["y"], predicted))
                r2 = r2_score(regression_df["y"], predicted)
                if show_regression_statistics:
                    regression_note = (
                        f"Fit (plotted points): y = {coef[0]:.3g}x {coef[1]:+.3g}; "
                        f"RMSE = {rmse:.3f}; R² = {r2:.2f}; N = {len(regression_df)}"
                    )
            else:
                st.caption(":gray[Regression line was skipped because fewer than two valid x-y points are available.]")

        ax.set_xlabel(x_label, fontsize=label_font_size)
        ax.set_ylabel(y_label, fontsize=label_font_size)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(np.linspace(x_min, x_max, int(x_tick_count)))
        ax.set_yticks(np.linspace(y_min, y_max, int(y_tick_count)))
        # Keep tick labels precise enough for small ranges and selected limits.
        # 小さい範囲や指定した軸端でも目盛りが重複しない精度にする。
        for axis, limits, count in ((ax.xaxis, (x_min, x_max), x_tick_count),
                                    (ax.yaxis, (y_min, y_max), y_tick_count)):
            tick_values = np.linspace(*limits, int(count))
            precision = 2
            while precision < 10 and len({f"{value:.{precision}f}" for value in tick_values}) < len(tick_values):
                precision += 1
            axis.set_major_formatter(FormatStrFormatter(f"%.{precision}f"))
        ax.tick_params(labelsize=tick_font_size, length=6)
        ax.grid(True, color="0.88", linewidth=0.6)
        legend = None
        if show_legend:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                # Reserve space for the legend above the regression notes.
                # 凡例を近似式・統計量の上に置くための領域を確保する。
                if legend_position == "Outside below":
                    legend = ax.legend(fontsize=legend_font_size, loc="upper center", ncol=2,
                                       bbox_to_anchor=(0.5, -0.02), bbox_transform=fig.transFigure)
                    legend.set_in_layout(False)
                else:
                    legend = ax.legend(fontsize=legend_font_size, loc=legend_position.lower())

        month_display = "All" if len(selected_months) == 12 else ", ".join(map(str, sorted(selected_months)))
        subtitle = (
            f"Lon:{sld_lon_min}-{sld_lon_max}, Lat:{sld_lat_min}-{sld_lat_max}, "
            f"Y:{envgeo_utils.format_year_filter_range(sld_year_min, sld_year_max)}, M:{month_display}, "
            f"S:{sld_sal_min}-{sld_sal_max}, D:{sld_depth_min}-{sld_depth_max}m"
        )
        title = f"{fig_title}\n{x_label} x {y_label}"
        if color_by != "Single color":
            title += f" colored by {figure_label(color_by)}"
        if size_by != "Fixed size":
            title += f", sized by {figure_label(size_by)}"
        title += f"\n{subtitle}"
        # Preserve mathtext subscripts in isotope reference labels.
        # 同位体基準の下付き指定をタイトルでも維持する。
        if show_figure_title:
            fig.suptitle(title, fontsize=label_font_size + 4)
            fig._suptitle.set_in_layout(False)
        # Reserve space below the axes for the fitted equation in screen and PNG.
        # 画面とPNGの両方で近似式を図の下に表示する余白を確保する。
        width, height = fig.get_size_inches()
        note_font = min(12, max(8, tick_font_size - 3))
        note_width = max(15, int(width * 72 / (note_font * 0.65)) - 4)
        note_lines = []
        for text, color in ((background_regression_note, background_regression_color), (regression_note, regression_color)):
            if text:
                note_lines.extend((line, color) for line in textwrap.wrap(
                    text, width=note_width, break_long_words=False, break_on_hyphens=False))
        line_height = (note_font + 4) / 72
        note_height = len(note_lines) * line_height + 0.18 if note_lines else 0
        legend_height = 0.0
        # Text must use the final font before any layout or legend measurement.
        # 凡例や軸の寸法を測る前に日本語フォントを適用する。
        japanese_font_available = envgeo_utils.apply_japanese_font_fallback(fig)
        if legend is not None and legend_position == "Outside below":
            # Measure rather than guess; accommodate long legends and font sizes.
            # 凡例を実測し、項目数や文字サイズに合わせて余白を確保する。
            renderer = envgeo_utils.ensure_figure_renderer(fig)
            legend_height = legend.get_window_extent(renderer).height / fig.dpi + 0.20
        extra_height = note_height + legend_height
        new_height = height + extra_height
        if extra_height:
            fig.set_size_inches(width, new_height, forward=True)
        fig.tight_layout(rect=(0, extra_height / new_height, 1, 1))
        new_height += envgeo_utils.add_title_space_preserving_axes(fig)
        if fig._suptitle is not None:
            fig._suptitle.set_in_layout(True)
        if legend_height:
            legend.set_bbox_to_anchor((0.5, (extra_height - 0.04) / new_height), transform=fig.transFigure)
            legend.set_in_layout(True)
        for index, (note, color) in enumerate(note_lines):
            fig.text(0.04, (note_height - 0.08 - index * line_height) / new_height,
                     note, ha="left", va="top", fontsize=note_font, color=color)
        # Regression notes are added after measurement and need the same font.
        # 計測後に追加した近似式にも同じフォントを適用する。
        if note_lines:
            japanese_font_available = envgeo_utils.apply_japanese_font_fallback(fig) and japanese_font_available
        if not japanese_font_available:
            st.warning("A Japanese font is needed to display Japanese labels in the figure.")

        # =============================================================================
        # Image and table export / 図と表の出力
        # =============================================================================
        fn = envgeo_utils.build_figure_filename(f"Fig_custom_{x_axis}_x_{y_axis}", subtitle)
        img = io.BytesIO()
        fig.savefig(img, format="png", dpi=300, bbox_inches="tight")
        img.seek(0)

        if not uploaded_df.empty:
            st.caption(":red[Uploaded data columns and marker styles can be adjusted in the sidebar.]")
        st.pyplot(fig)

        st.download_button(
            "Download image",
            img,
            fn,
            "image/png",
        )

    # =============================================================================
    # Sampling-location map / 採取地点の地図
    # =============================================================================
    # Use the currently filtered rows, independently of the X/Y/size requirements
    # of the custom scatter plot. This keeps uploaded locations visible when their
    # coordinates are valid but a selected plotting value is missing.
    # 散布図のX/Y/サイズ条件とは独立して、共通フィルター後の行を使う。これにより、
    # 座標は有効でも選択した描画値が欠損するアップロード行を地点地図から落とさない。
    st.subheader("Sampling Location Map")
    st.caption(
        "The map shows filtered rows with valid coordinates, including rows not "
        "shown in the scatter plot. Rows without valid coordinates are omitted."
    )

    with st.popover(
        "Map controls (click to open)", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        map_mode = st.radio(
            "Map style",
            envgeo_utils.MAP_MODE_OPTIONS,
            **select_default('custom_plot_map_style_auto', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
            horizontal=True,
            key="custom_plot_map_style_auto",
            help=getattr(
                envgeo_utils,
                "MAP_STYLE_HELP_TEXT",
                "Choose the background map style for the sampling-location map.",
            ),
        )
    effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)

    # -------------------------------------------------------------------------
    # Coordinate preparation / 座標の準備
    # -------------------------------------------------------------------------
    def valid_map_rows(dataframe):
        """Return rows with usable geographic coordinates for the location map.

        位置図に使用できる緯度・経度を持つ行だけを返します。
        """
        required = {"Longitude_degE", "Latitude_degN"}
        if dataframe.empty or not required.issubset(dataframe.columns):
            return pd.DataFrame(columns=dataframe.columns)
        result = dataframe.copy()
        result["Longitude_degE"] = pd.to_numeric(
            result["Longitude_degE"], errors="coerce"
        )
        result["Latitude_degN"] = pd.to_numeric(
            result["Latitude_degN"], errors="coerce"
        )
        return result.dropna(subset=["Longitude_degE", "Latitude_degN"]).loc[
            lambda data: np.isfinite(data["Longitude_degE"]) & np.isfinite(data["Latitude_degN"])
            & data["Latitude_degN"].between(-90, 90)
            & data["Longitude_degE"].between(-180, 180)
        ].copy()

    reference_map_df = valid_map_rows(df_filtered)
    uploaded_map_df = valid_map_rows(uploaded_df)
    # Count rows independently of scatter requirements / 散布図と独立に地点数を数える。
    map_total = len(reference_map_df) + len(uploaded_map_df)
    st.markdown(f":blue[Map locations: {map_total:,} / {total_rows:,} filtered rows "
               f"({len(reference_map_df):,} reference; {len(uploaded_map_df):,} uploaded).]")
    if reference_map_df.empty and uploaded_map_df.empty:
        st.info(
            "No valid longitude and latitude values are available for the "
            "currently filtered rows."
        )
    else:
        # ---------------------------------------------------------------------
        # Map color and automatic extent / 地図の色分けと表示範囲
        # ---------------------------------------------------------------------
        map_color_column = None
        map_colorscale = None
        map_color_range = None
        map_color_sources = [
            dataframe
            for dataframe in (reference_map_df, uploaded_map_df)
            if not dataframe.empty
        ]
        map_color_df = pd.concat(map_color_sources, ignore_index=True)
        if (
            color_by != "Single color"
            and color_by in map_color_df.columns
            and pd.to_numeric(map_color_df[color_by], errors="coerce").notna().any()
        ):
            map_color_column = color_by
            for dataframe in (reference_map_df, uploaded_map_df):
                if color_by in dataframe.columns:
                    dataframe[color_by] = pd.to_numeric(
                        dataframe[color_by], errors="coerce"
                    )
            map_colorscale = envgeo_utils.get_plotly_colormap(
                color_by, colormap_label, reverse=reverse_colormap
            )
            if color_range is not None and color_range[0] < color_range[1]:
                map_color_range = color_range

        map_extent_sources = []
        if not reference_map_df.empty:
            map_extent_sources.append(
                reference_map_df[["Longitude_degE", "Latitude_degN"]]
            )
        if not uploaded_map_df.empty:
            map_extent_sources.append(
                uploaded_map_df[["Longitude_degE", "Latitude_degN"]]
            )
        map_extent_df = pd.concat(map_extent_sources, ignore_index=True)
        filter_area = st.session_state.get(envgeo_utils._uploaded_filter_state_key('custom_plot'), {}).get('area_filter_preset')
        center_lat, center_lon, auto_zoom = envgeo_utils.sampling_map_view(map_extent_df, filter_area)
        auto_zoom = max(0.0, auto_zoom - 1.0)

        hover_columns = [
            "Latitude_degN",
            "Longitude_degE",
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
        ]
        map_base_df = reference_map_df
        missing_reference_color = reference_map_df.iloc[0:0]
        if map_color_column is not None:
            # Retain locations with missing color values as fixed-color points.
            # 色分け値が欠損する同梱地点も固定色で表示する。
            numeric_colors = pd.to_numeric(reference_map_df.get(map_color_column, pd.Series(np.nan, index=reference_map_df.index)), errors="coerce")
            valid_colors = np.isfinite(numeric_colors).fillna(False)
            map_base_df = reference_map_df.loc[valid_colors]
            missing_reference_color = reference_map_df.loc[~valid_colors]
        hover_data = {
            column: True
            for column in hover_columns
            if column in map_base_df.columns
        }

        # ---------------------------------------------------------------------
        # Plotly location map / Plotly採取地点地図
        # ---------------------------------------------------------------------
        if map_base_df.empty:
            # Keep uploaded-only rows out of the base layer. They are added
            # once below with the dedicated upload marker style.
            # アップロードのみの場合は、下で専用スタイルにより一度だけ追加する。
            fig_map = go.Figure()
        elif map_color_column is None:
            fig_map = px.scatter_mapbox(
                map_base_df,
                lat="Latitude_degN",
                lon="Longitude_degE",
                hover_data=hover_data,
                color_discrete_sequence=["#1f77b4"],
                opacity=0.6,
                height=500,
            )
        else:
            fig_map = px.scatter_mapbox(
                map_base_df,
                lat="Latitude_degN",
                lon="Longitude_degE",
                color=map_color_column,
                color_continuous_scale=map_colorscale,
                range_color=map_color_range,
                hover_data=hover_data,
                opacity=0.6,
                height=500,
            )

        # Keep reference and upload legend entries visible.
        # 同梱・アップロード地点の凡例を表示する。
        for trace in fig_map.data:
            trace.name = "Reference data"
            trace.showlegend = bool(len(map_base_df))
        if not missing_reference_color.empty:
            fig_map.add_trace(go.Scattermapbox(
                lat=missing_reference_color["Latitude_degN"],
                lon=missing_reference_color["Longitude_degE"], mode="markers",
                marker={"color": "#888888", "size": 7, "opacity": 0.7},
                name=f"Reference data (no {map_color_column})", showlegend=True,
            ))
        # Apply the selected background style. / 選択した背景スタイルを適用する。
        fig_map = envgeo_utils.apply_map_style(fig_map, effective_map_mode)

        # Uploaded overlay / アップロードデータの重ね表示
        fig_map, uploaded_map_count = envgeo_user_data.add_uploaded_map_overlay(
            fig_map,
            uploaded_map_df,
            uploaded_style,
            color_column=map_color_column,
            colorscale=map_colorscale,
            color_range=map_color_range,
            show_nodata=True,
            show_colorbar=(
                map_base_df.empty and map_color_column is not None
            ),
            colorbar_title=figure_label(map_color_column, plotly=True) if map_color_column is not None else None,
        )
        for trace in fig_map.data:
            if trace.name == "Uploaded data" and trace.marker.showscale:
                trace.marker.colorbar.update(x=0.98, xanchor="right", y=0.5, len=0.7,
                                             bgcolor="rgba(255,255,255,0.75)")
        if not uploaded_df.empty:
            if uploaded_map_count:
                st.markdown(
                    f":blue[Uploaded locations: {uploaded_map_count:,} / "
                    f"{len(uploaded_df):,} plotted on the sampling location map.]"
                )
            else:
                st.caption(
                    ":gray[Uploaded rows are not shown on the sampling location "
                    "map because valid longitude and latitude columns are unavailable.]"
                )

        map_layout = dict(
            mapbox=dict(
                center=dict(lat=center_lat, lon=center_lon),
                zoom=auto_zoom,
                domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
            ),
            margin=dict(l=0, r=0, t=0, b=0, autoexpand=False),
            autosize=True,
            showlegend=True,
            legend=dict(
                x=0.01,
                y=0.01,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(150,150,150,0.5)",
                borderwidth=1,
            ),
        )
        if map_color_column is not None and not map_base_df.empty:
            map_layout["coloraxis_colorbar"] = dict(
                title=figure_label(map_color_column, plotly=True),
                x=0.98,
                xanchor="right",
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor="rgba(150,150,150,0.5)",
                borderwidth=1,
            )
        fig_map.update_layout(**map_layout)
        fig_map = envgeo_user_data.standardize_sampling_map_legend(fig_map)
        fig_map = envgeo_utils.standardize_map_colorbars(fig_map)
        st.plotly_chart(
            fig_map,
            key=f"custom_plot_location_map::{ref_data}::{x_axis}::{y_axis}",
            config=envgeo_utils.plotly_image_config("p35_custom_map", fig_map, {"scrollZoom": True, "displayModeBar": True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )

    st.subheader("Filtered Datasets (CSV Download)")
    def upload_color_is_visible(frame):
        """Mark hidden missing-color rows / 非表示の色欠損行を示す。"""
        values = pd.to_numeric(frame.get(color_by, pd.Series(np.nan, index=frame.index)), errors="coerce")
        return pd.Series(np.isfinite(values), index=frame.index)

    envgeo_utils.display_separate_filtered_tables(
        df_filtered, uploaded_df, required_columns, 'custom_parameter_plot',
        uploaded_condition=upload_color_is_visible if upload_uses_color and not show_upload_missing_color else None,
        condition_reason=f"Missing or invalid {color_by}; hidden by plot settings",
        require_finite=True,
    )

    # Settings export / 設定の保存
    if not embedded_in_integrated:
        st.subheader('Save custom plot settings')
        st.write('Save the current data selection, filters, axes, colors, markers, regression and map settings as JSON. The original data are **not included**.')
        st.caption('If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring. The filename uses the settings preparation time in UTC.')
        styles = {'-': 'Solid', '--': 'Dashed', ':': 'Dotted', '-.': 'Dash-dot'}
        display = dict(x=x_axis, y=y_axis, color_by=color_by, size_by=size_by,
            x_range=[x_min, x_max], y_range=[y_min, y_max], show_background=show_background,
            show_title=show_figure_title, show_legend=show_legend, show_regression=add_regression_line,
            show_regression_statistics=show_regression_statistics, regression_color=regression_color,
            background_regression_color=background_regression_color, regression_style=styles[regression_style],
            background_regression_style=styles[background_regression_style], marker_size=marker_size,
            marker_outline=marker_outline, size_contrast=size_contrast, marker_alpha=marker_alpha,
            isotope_style=isotope_style, figure_width=fig_width, figure_height=fig_height,
            tick_font_size=tick_font_size, label_font_size=label_font_size, legend_font_size=legend_font_size,
            legend_position=legend_position, x_tick_count=x_tick_count, y_tick_count=y_tick_count,
            map_style=map_mode)
        if color_by != 'Single color':
            display.update(colormap=colormap_label, reverse_colormap=reverse_colormap,
                           color_range=list(color_range), show_upload_missing_color=show_upload_missing_color)
        try:
            snapshot = envgeo_custom_plot_settings.make_snapshot(
                ref_data, df_original, uploaded_raw,
                st.session_state.get(envgeo_utils._uploaded_filter_state_key('custom_plot'), {}),
                display, st.session_state, version)
            prepared = datetime.now(timezone.utc)
            snapshot['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
            snapshot['code_sha256'] = envgeo_custom_plot_settings.code_fingerprints()
            envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
            data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2,
                              default=lambda value: value.item()).encode('utf-8')
            envgeo_custom_plot_settings.validate(json.loads(data))
        except (ValueError, TypeError, OverflowError) as exc:
            st.warning(f'Settings cannot be saved yet: {exc}')
        else:
            filename = f"custom_plot_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
            envgeo_settings_compat.render_settings_download('Download custom plot settings (JSON)', data, filename,
                                                            key='custom_plot_settings_json')


if __name__ == "__main__":
    main()
