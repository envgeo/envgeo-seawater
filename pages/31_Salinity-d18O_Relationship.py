#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Salinity–δ18O relationship visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの塩分–δ18O関係可視化ページです。

Author: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30
"""

# =============================================================================
# Page configuration / ページ設定
# =============================================================================
fig_title = "envgeo-seawater-database"

import io
import json
import math
import textwrap
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib.ticker import ScalarFormatter
from sklearn.metrics import mean_squared_error, r2_score

import envgeo_user_data
import envgeo_utils
import envgeo_salinity_settings as sal_settings
import envgeo_settings_compat

version = envgeo_utils.APP_VERSION

UPLOAD_COLOR_COLUMN = "__sal_d18o_upload_color"
UPLOAD_COLOR_CHOICE = "sal_d18o_upload_color_source"


class SignedScalarFormatter(ScalarFormatter):
    """Choose tick precision while retaining positive signs / 小数桁を調整し正の符号を維持。"""

    def __call__(self, value, pos=None):
        label = super().__call__(value, pos)
        return f"+{label}" if label and value >= 0 else label


# Keep the page-level name for existing callers and tests.
# 既存の参照とテストのため、ページ側の名前を維持する。
sampling_map_view = envgeo_utils.sampling_map_view

# =============================================================================
# Regression and export helpers / 回帰と出力の補助関数
# =============================================================================
def fit_salinity_regression(x, y):
    """Fit only finite, distinct-x pairs; return a reason when fitting fails. / 有限で異なる横軸値の組だけを回帰し、失敗時は理由を返す。"""
    x = np.asarray(pd.to_numeric(x, errors="coerce"), dtype=float)
    y = np.asarray(pd.to_numeric(y, errors="coerce"), dtype=float)
    if len(x) < 2 or len(x) != len(y):
        return None, "at least two valid salinity and δ¹⁸O pairs are required"
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None, "the selected pairs contain missing or invalid values"
    if np.unique(x).size < 2:
        return None, "at least two different salinity values are required"
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            coefficients = np.polyfit(x, y, 1)
            predicted = np.polyval(coefficients, x)
        if not (np.isfinite(coefficients).all() and np.isfinite(predicted).all()):
            return None, "the calculation produced non-finite results"
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return None, "the numerical calculation did not converge"
    return coefficients, None


def salinity_regression_statistics(x, y, coefficients):
    """Return finite RMSE and R², or None when the statistics cannot be computed. / 計算可能なRMSEと決定係数を返し、不可能な場合はNoneとする。"""
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            predicted = np.polyval(coefficients, np.asarray(x, dtype=float))
            rmse = np.sqrt(mean_squared_error(y, predicted))
            r2 = r2_score(y, predicted)
        if not (np.isfinite(rmse) and np.isfinite(r2)):
            return None
        return rmse, r2
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None


def prepare_export_table(df, color_by, uploaded=False, shared_color=False, show_missing_color=True, upload_only_color=False):
    """Annotate filtered rows for the salinity–d18O scatter plot. / 塩分と酸素同位体の散布図に対応する行の状態を記録する。"""
    result = df.copy()
    reasons = pd.Series('', index=result.index, dtype=object)
    for column in ('Salinity', 'd18O'):
        values = pd.to_numeric(result[column], errors='coerce') if column in result else pd.Series(np.nan, index=result.index)
        missing = ~np.isfinite(values).fillna(False)
        reasons.loc[missing] = reasons.loc[missing].apply(
            lambda value: (value + '; ' if value else '') + f'Missing {column}'
        )
    if color_by != 'Single color' and ((not uploaded and not upload_only_color) or (uploaded and shared_color and not show_missing_color)):
        values = result[color_by] if color_by in result else pd.Series(float('nan'), index=result.index)
        missing = ~np.isfinite(pd.to_numeric(values, errors='coerce')).fillna(False)
        reasons.loc[missing] = reasons.loc[missing].apply(
            lambda value: (value + '; ' if value else '') + f'Missing {color_by} color value'
        )
    result['Plotted'] = reasons.eq('')
    result['Plot exclusion reason'] = reasons
    return result


@envgeo_utils.synchronized_matplotlib_page
def main():
    # =============================================================================
    # Page header / ページ見出し
    # =============================================================================
    sal_settings.apply_pending()
    envgeo_utils.page_heading('Salinity-δ18O Relationship', version)
    restore_slot = st.sidebar.empty()
    st.button('Reload')

    # =============================================================================
    # Data-source selection / データソースの選択
    # =============================================================================
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL
    source_options = (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL)
    ref_data = st.radio("Data source (see Home > About)", source_options, **sal_settings.select_default("sal_d18o_data_source", 0, source_options), horizontal=True, key="sal_d18o_data_source")
    sal_settings.reset_filters_on_source_change(ref_data)

    # -----------------------------------------------------------------------------
    # Attribution / 出典表示
    # -----------------------------------------------------------------------------
    if ref_data == data_source_ENVGEO:
        st.write(envgeo_utils.refs_ENVGEO)
        
    elif ref_data == data_source_AROUND_JAPAN:
        st.write(envgeo_utils.refs_AROUND_JAPAN)

    elif ref_data == data_source_GLOBAL:
        st.write(envgeo_utils.refs_GLOBAL)
        
    else:
        st.warning("Invalid data source selection.")

    # =============================================================================
    # Data loading and uploaded overlay / データ読込とアップロード重ね表示
    # =============================================================================
    df_original = envgeo_utils.load_isotope_data(ref_data)
    df1 = df_original

    if df_original.empty:
        st.warning("No data available for the selected conditions.")
        return

    embedded_in_integrated = (
        st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY)
        == "31_Salinity-d18O_Relationship.py"
    )
    upload_controls = envgeo_user_data.sidebar_uploaded_data("sal_d18o", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "sal_d18o",
            "The salinity-d18O overlay requires salinity and d18O columns.",
            clear_with_callback=True,
            container=upload_controls,
        )
    uploaded_raw = uploaded_df.copy()
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {
            "Salinity column": "Salinity",
            "d18O column": "d18O",
        },
        "sal_d18o",
        # A differently named uploaded depth column can be mapped explicitly.
        # 異なる名前のアップロード水深列を明示的に対応付ける。
        optional_roles={"Depth column (optional)": "Depth_m"},
        color_column_key=UPLOAD_COLOR_CHOICE,
        container=upload_controls,
    )
    if not embedded_in_integrated:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="sal_d18o_load_settings"):
            sal_settings.render_restore(uploaded_raw, version)
    upload_color_source = st.session_state.get(UPLOAD_COLOR_CHOICE, envgeo_user_data.COLUMN_NOT_ASSIGNED)
    if upload_color_source != envgeo_user_data.COLUMN_NOT_ASSIGNED and upload_color_source in uploaded_df.columns:
        uploaded_df = uploaded_df.copy()
        uploaded_df[UPLOAD_COLOR_COLUMN] = pd.to_numeric(uploaded_df[upload_color_source], errors="coerce")
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "sal_d18o",
        enable_reference_match=True,
        container=upload_controls,
    )
    # Keep the hint visible even when filters exclude uploaded rows.
    # フィルターでアップロード行が除外されても設定案内は表示する。
    has_uploaded_data = not uploaded_df.empty

    # =============================================================================
    # Shared sidebar filtering / 共通サイドバーによるデータ絞り込み
    # =============================================================================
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
         envgeo_utils.combine_reference_and_uploaded_for_filtering(
             df_original, uploaded_df
         ),
         ref_data, data_source_ENVGEO, data_source_AROUND_JAPAN,
         uploaded_df=uploaded_df, uploaded_filter_key="sal_d18o",
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True,
         details_expander_label="📊 Details and statistics of filtered data (CSV download)",
         restored_filters=st.session_state.get('sal_d18o_restored_filters'),
         restore_prefix=(f"sal_d18o_restore::{st.session_state['sal_d18o_restore_generation']}" if 'sal_d18o_restore_generation' in st.session_state else None),
     )
    # Keep the sidebar-filtered integrated table for calculations and download.
    # 前景にアップロード行を重ね描きするため、表示用の参照データと分割する。
    filtered_integrated_df = df1.copy()
    df1, uploaded_df = envgeo_utils.split_uploaded_rows(
        filtered_integrated_df, envgeo_utils.UPLOADED_DATA_LABEL
    )
    loaded_user_excel_count = int(
        df_original["Dataset"].eq(envgeo_utils.USER_EXCEL_DATA_LABEL).sum()
    )
    filtered_user_excel_count = int(
        filtered_integrated_df["Dataset"]
        .eq(envgeo_utils.USER_EXCEL_DATA_LABEL)
        .sum()
    )
    if loaded_user_excel_count and not filtered_user_excel_count:
        st.warning(
            f"{envgeo_utils.USER_EXCEL_DATA_LABEL}: {loaded_user_excel_count:,} rows "
            "were loaded, but 0 remain after the current Data filtering settings."
        )
    # Regression requires at least two data points. / 回帰には2点以上が必要です。
    data_found = len(filtered_integrated_df["d18O"])
    if data_found == 1:
        st.warning('Only one data point was found. Regression analysis could not be performed.')
        st.stop()

    # =============================================================================
    # Cache control / キャッシュ制御
    # =============================================================================
    if st.sidebar.button("🔄 Clear cache"):
        envgeo_utils.clear_app_cache()
        st.rerun()

    # =============================================================================
    # Figure preparation and drawing / 図の準備と描画
    # =============================================================================

    # Keep total and uploaded plot counts together before the quality check.
    # 描画件数の合計とアップロード内訳は品質確認より上にまとめる。
    background_count_slot = st.empty()
    filtered_count_slot = st.empty()
    uploaded_sal_d18o = pd.DataFrame()
    if not uploaded_df.empty:
        uploaded_count_slot = st.empty()
    if not uploaded_df.empty and {"Salinity", "d18O"}.issubset(uploaded_df.columns):
        upload_axes = uploaded_df[["Salinity", "d18O"]].apply(pd.to_numeric, errors="coerce")
        uploaded_sal_d18o = uploaded_df.loc[np.isfinite(upload_axes).fillna(False).all(axis=1)].reset_index(drop=True)

    if not uploaded_df.empty:
        uploaded_quality_df = envgeo_utils.get_quality_rows(uploaded_df)
        with st.expander("Uploaded data quality check", expanded=False):
            envgeo_utils.render_quality_flag_criteria_note()
            st.write(
                f"Quality-flagged rows: {len(uploaded_quality_df):,} / "
                f"{len(uploaded_df):,}"
            )
            if uploaded_quality_df.empty:
                st.success("No uploaded rows triggered the current quality rules.")
            else:
                st.dataframe(
                    envgeo_utils.arrow_display_dataframe(uploaded_quality_df),
                    **envgeo_utils.stretch_width_kwargs(st.dataframe),
                )

    # =============================================================================
    # Figure controls / 図の表示設定
    # =============================================================================
    # Place the figure heading after counts and before its controls.
    # 図の見出しを件数の後、設定欄の前に置く。
    st.subheader("Figure for Publications and Presentations")

    # Use the same full-width popover as the map controls.
    # 地図設定と同じ横幅いっぱいのポップオーバーを使う。
    # Highlight only the colored-label popover button on this page.
    # このページの色付きラベルの設定ボタンだけを強調する。
    st.markdown(
        """<style>
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) {
            background-color: #e5f1ff; color: #16477d;
            border: 2px solid #2463a8;
        }
        button[data-testid="stPopoverButton"] .stMarkdownColoredBackground {
            background-color: transparent !important;
        }
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) strong {
            color: #16477d;
            font-size: 1.2rem;
        }
        /* Match section heading weight to the Mapping controls.
           設定内の見出しの太さをMappingページに揃える。 */
        .st-key-sal_d18o_figure_controls [data-testid="stMarkdownContainer"] strong {
            font-weight: 700;
        }
        </style>""",
        unsafe_allow_html=True,
    )
    with st.popover(
        f':blue-background[**{getattr(envgeo_utils, "FIGURE_CONTROLS_LABEL", "Figure controls")} (click to open)**]',
        **envgeo_utils.stretch_width_kwargs(st.popover),
    ):
        # Limit panel height and keep its controls scrollable.
        # パネルの高さを抑え、設定項目をスクロール可能にする。
        with st.container(height=240, border=False, key="sal_d18o_figure_controls"):
            # Keep automatic updates and scrolling guidance together.
            # 自動反映とパネル内スクロールの案内をまとめる。
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            # Compact headings group related settings / 関連する設定を短い見出しでまとめる。
            st.markdown("**Display**")
            display_left, display_right = st.columns(2)
            with display_left:
                plot_all_data = st.checkbox(
                    "Show unfiltered reference data", **sal_settings.widget_default('sal_d18o_show_background', False),
                    key="sal_d18o_show_background",
                    help="Show the unfiltered loaded reference data as background. Browser uploads are not included.",
                )
            with display_right:
                show_figure_title = st.checkbox(
                    "Show figure title", **sal_settings.widget_default('sal_d18o_show_figure_title', True), key="sal_d18o_show_figure_title",
                    help="Show or hide the figure headings; axis labels remain visible.",
                )
            legend_positions = {
                'Automatic': 'best', 'Upper right': 'upper right', 'Upper left': 'upper left',
                'Lower left': 'lower left', 'Lower right': 'lower right',
                'Center right': 'center right', 'Center left': 'center left',
            }
            legend_col, _ = st.columns(2)
            with legend_col:
                legend_position = st.selectbox(
                    'Legend position', list(legend_positions), **sal_settings.select_default('sal_d18o_legend_position', 0, list(legend_positions)), key='sal_d18o_legend_position',
                    help='Position of the data-source legend when uploaded points are shown.',
                )

            st.markdown("**Regression**")
            regression_left, regression_right = st.columns(2)
            with regression_left:
                plot_reg_lines = st.checkbox(
                    "Regression line", **sal_settings.widget_default('sal_d18o_show_regression', True), key="sal_d18o_show_regression",
                    help=getattr(envgeo_utils, "REGRESSION_HELP_TEXT", "Add a simple least-squares regression line for quick visual reference."),
                )
            with regression_right:
                show_regression_statistics = st.checkbox(
                    "Show regression equation and statistics", **sal_settings.widget_default('sal_d18o_show_regression_statistics', True),
                    key="sal_d18o_show_regression_statistics",
                    help="Show the fitted equation and statistics below the figure.",
                )
            include_uploaded_regression = st.checkbox(
                "Include uploaded data in regression", **sal_settings.widget_default('sal_d18o_include_uploaded_regression', True),
                key="sal_d18o_include_uploaded_regression",
                help="When off, uploaded points remain visible but do not affect the filtered-data regression.",
            )
            regression_color = '#0000ff'
            reference_regression_color = '#ff0000'
            regression_line_style = '-'
            reference_regression_line_style = '-'
            if plot_reg_lines or show_regression_statistics:
                regression_color_col, regression_style_col = st.columns(2)
                with regression_color_col:
                    regression_color = st.color_picker(
                        'Regression color', **sal_settings.widget_default('sal_d18o_regression_color', '#0000ff'), key='sal_d18o_regression_color',
                        help='Color of the filtered-data regression line and its equation.',
                    )
                    if plot_all_data:
                        reference_regression_color = st.color_picker(
                            'Unfiltered reference regression color', **sal_settings.widget_default('sal_d18o_reference_regression_color', '#ff0000'),
                            key='sal_d18o_reference_regression_color',
                            help='Color of the unfiltered reference regression and its equation.',
                        )
                with regression_style_col:
                    regression_style_name = st.selectbox(
                        'Regression line style', ['Solid', 'Dashed', 'Dotted', 'Dash-dot'],
                        **sal_settings.select_default('sal_d18o_regression_line_style', 0, ['Solid', 'Dashed', 'Dotted', 'Dash-dot']),
                        key='sal_d18o_regression_line_style',
                    )
                    regression_line_style = {'Solid': '-', 'Dashed': '--', 'Dotted': ':', 'Dash-dot': '-.'}[regression_style_name]
                    if plot_all_data:
                        reference_regression_style_name = st.selectbox(
                            'Unfiltered reference regression line style',
                            ['Solid', 'Dashed', 'Dotted', 'Dash-dot'],
                            **sal_settings.select_default('sal_d18o_reference_regression_line_style', 0, ['Solid', 'Dashed', 'Dotted', 'Dash-dot']),
                            key='sal_d18o_reference_regression_line_style',
                        )
                        reference_regression_line_style = {'Solid': '-', 'Dashed': '--', 'Dotted': ':', 'Dash-dot': '-.'}[reference_regression_style_name]

            st.markdown("**Colors**")
            sal_d18o_color_candidates = [
                "Single color",
                "Depth_m",
                "Latitude_degN",
                "Longitude_degE",
                "Year",
                "Month",
                "d18O",
                "dD",
                "d-excess",
                "Salinity",
                "Temperature_degC",
            ]
            sal_d18o_color_options = [
                item for item in sal_d18o_color_candidates
                if item == "Single color" or item in filtered_integrated_df.columns
            ]
            upload_color_label = f"Uploaded: {upload_color_source}"
            if UPLOAD_COLOR_COLUMN in filtered_integrated_df.columns:
                sal_d18o_color_options.append(upload_color_label)
            color_choice = st.selectbox(
                "Color parameter",
                sal_d18o_color_options,
                **sal_settings.select_default('sal_d18o_color_parameter', 0, sal_d18o_color_options),
                key="sal_d18o_color_parameter",
                help=(
                    "Use a single blue marker color, or color the filtered "
                    "salinity-d18O data by a numeric parameter."
                ),
            )
            upload_only_color = color_choice == upload_color_label and upload_color_label in sal_d18o_color_options
            sal_d18o_color_by = UPLOAD_COLOR_COLUMN if upload_only_color else color_choice
            color_display_name = str(upload_color_source) if upload_only_color else sal_d18o_color_by
            if upload_only_color:
                st.caption("Only uploaded data are color-coded; reference data use a fixed color.")

            # Keep missing-color visibility next to its parameter selection.
            # 色分け項目と欠損点の表示設定を隣に配置する。
            show_nodata_uploaded = True
            if sal_d18o_color_by != "Single color":
                show_nodata_uploaded = st.checkbox(
                    f"Show uploaded points without {color_display_name} values",
                    **sal_settings.widget_default('sal_d18o_show_nodata_uploaded', True),
                    key="sal_d18o_show_nodata_uploaded",
                    help="Show or hide uploaded points without the selected color value in the figure. The location map has its own legend controls.",
                )
                st.caption(
                    "Hidden points are excluded from the regression (N)."
                )

            sal_d18o_color_range = None
            if sal_d18o_color_by != "Single color":
                # Share colormap choices with other pages and use one palette for both plots.
                # 他ページと共通のカラーマップを図と地図の両方に使う。
                colormap_options = list(envgeo_utils.get_plotly_colormap_options(color_display_name))
                colormap_col, reverse_col = st.columns(2)
                with colormap_col:
                    colormap_label = st.selectbox(
                        "Colormap", colormap_options,
                        **sal_settings.select_default(f'sal_d18o_colormap::{color_choice}', colormap_options.index(envgeo_utils.recommended_plotly_colormap_label(color_display_name)), colormap_options),
                        key=f"sal_d18o_colormap::{color_choice}",
                        help="Choose the color palette used by the figure and sampling map.",
                    )
                with reverse_col:
                    reverse_colormap = st.checkbox("Reverse colormap", **sal_settings.widget_default('sal_d18o_reverse_colormap', False), key="sal_d18o_reverse_colormap")
                sal_d18o_matplotlib_colormap = envgeo_utils.get_matplotlib_colormap(
                    color_display_name, colormap_label
                )
                if reverse_colormap:
                    sal_d18o_matplotlib_colormap = sal_d18o_matplotlib_colormap.reversed()
                sal_d18o_color_source = pd.to_numeric(
                    filtered_integrated_df[sal_d18o_color_by], errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).dropna()
                if not sal_d18o_color_source.empty:
                    sal_d18o_color_min = float(sal_d18o_color_source.min())
                    sal_d18o_color_max = float(sal_d18o_color_source.max())

                    # Use exact bounds with separate values for each parameter.
                    # 項目ごとに数値入力を分け、正確な色範囲を指定する。
                    is_integer_color = sal_d18o_color_by in ("Year", "Month")
                    default_min = math.floor(sal_d18o_color_min)
                    default_max = math.ceil(sal_d18o_color_max)
                    if default_min == default_max:
                        default_max += 1
                    color_cols = st.columns(2)
                    number_type = int if is_integer_color else float
                    # Match the input precision to each variable / 項目に合わせた桁数で表示する。
                    color_step = 1 if is_integer_color else (0.1 if sal_d18o_color_by == "Depth_m" else 0.01)
                    color_format = None if is_integer_color else ("%.1f" if sal_d18o_color_by == "Depth_m" else "%.2f")
                    with color_cols[0]:
                        color_min = st.number_input(
                            "Color minimum", **sal_settings.widget_default(f'sal_d18o_color_min::{sal_d18o_color_by}', number_type(default_min)), step=color_step,
                            format=color_format,
                            key=f"sal_d18o_color_min::{sal_d18o_color_by}",
                        )
                    with color_cols[1]:
                        color_max = st.number_input(
                            "Color maximum", **sal_settings.widget_default(f'sal_d18o_color_max::{sal_d18o_color_by}', number_type(default_max)), step=color_step,
                            format=color_format,
                            key=f"sal_d18o_color_max::{sal_d18o_color_by}",
                        )
                    if color_min >= color_max:
                        st.warning("Color minimum must be less than color maximum.")
                        st.stop()
                    sal_d18o_color_range = (color_min, color_max)
                else:
                    st.caption(f"No valid {color_display_name} values are available for the colorbar.")
            else:
                sal_d18o_matplotlib_colormap = None

            st.markdown("**Markers**")
            # Adjust scatter markers / 散布図の点と枠線の大きさを調整する。
            marker_col, outline_col = st.columns(2)
            with marker_col:
                scatter_marker_size = st.number_input(
                    "Scatter marker size", min_value=1, max_value=600, **sal_settings.widget_default('sal_d18o_scatter_marker_size', 100),
                    step=10, key="sal_d18o_scatter_marker_size",
                    help="Adjust reference and background marker sizes. Uploaded points follow when matching reference appearance.",
                )
            with outline_col:
                scatter_outline_width = st.number_input(
                    "Scatter outline width", min_value=0.0, max_value=5.0,
                    **sal_settings.widget_default('sal_d18o_scatter_outline_width', 0.5), step=0.1, key="sal_d18o_scatter_outline_width",
                    help="Adjust the marker outline width; 0 removes the outline.",
                )

            # Marker transparency / マーカーの透明度
            alpha_selected = st.slider(label='Transparency (Filtered Plot)',
                                        min_value=0.0,
                                        max_value=1.0,
                                        **sal_settings.widget_default('sal_d18o_transparency', 0.9),
                                        step=0.05,
                                        key="sal_d18o_transparency"
                                        )

            st.markdown("**Axis ranges**")
            # Enter exact axis limits / 軸の範囲を数値で正確に指定する。
            sal_defaults = (0.0, 42.0) if ref_data == data_source_GLOBAL else (20.0, 36.0)
            isotope_defaults = (-22.0, 8.0) if ref_data == data_source_GLOBAL else (-5.0, 1.0)
            # Scope axis settings to the selected source so its defaults apply.
            # データソースごとに軸設定を分け、切替時に既定範囲を適用する。
            sal_cols = st.columns(2)
            with sal_cols[0]:
                sal_min = st.number_input("Salinity minimum", min_value=0.0, max_value=42.0,
                                          **sal_settings.widget_default(f'sal_d18o_axis_sal_min::{ref_data}', sal_defaults[0]), step=0.1, key=f"sal_d18o_axis_sal_min::{ref_data}")
            with sal_cols[1]:
                sal_max = st.number_input("Salinity maximum", min_value=0.0, max_value=42.0,
                                          **sal_settings.widget_default(f'sal_d18o_axis_sal_max::{ref_data}', sal_defaults[1]), step=0.1, key=f"sal_d18o_axis_sal_max::{ref_data}")
            isotope_cols = st.columns(2)
            with isotope_cols[0]:
                d18O_min = st.number_input("δ¹⁸O minimum (‰)", min_value=-25.0, max_value=8.0,
                                           **sal_settings.widget_default(f'sal_d18o_axis_d18o_min::{ref_data}', isotope_defaults[0]), step=0.1, key=f"sal_d18o_axis_d18o_min::{ref_data}")
            with isotope_cols[1]:
                d18O_max = st.number_input("δ¹⁸O maximum (‰)", min_value=-25.0, max_value=8.0,
                                           **sal_settings.widget_default(f'sal_d18o_axis_d18o_max::{ref_data}', isotope_defaults[1]), step=0.1, key=f"sal_d18o_axis_d18o_max::{ref_data}")
            if sal_min >= sal_max or d18O_min >= d18O_max:
                st.warning("Each axis minimum must be less than its maximum.")
                st.stop()

            st.markdown("**Figure size, fonts and ticks**")
            # Label notation changes the display only, not the numeric data.
            # 表記のみを切り替え、データや目盛りの数値は変更しない。
            isotope_label_style = st.selectbox(
                "Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES,
                **sal_settings.select_default('sal_d18o_isotope_label_style', 0, envgeo_utils.ISOTOPE_LABEL_STYLES),
                key="sal_d18o_isotope_label_style",
                help="Changes isotope figure and map labels only; values remain the same.",
            )
            # Matplotlib appearance / Matplotlib図の表示設定
            fig_size_col1, fig_size_col2 = st.columns(2)
            with fig_size_col1:
                sld_fig_size_x = st.number_input(
                    "Fig width (x)",
                    min_value=4,
                    max_value=24,
                    **sal_settings.widget_default('sal_d18o_fig_width_x', 12),
                    step=1,
                    key="sal_d18o_fig_width_x",
                    help="Adjust the width of the Matplotlib salinity-d18O figure.",
                )
            with fig_size_col2:
                sld_fig_size_y = st.number_input(
                    "Fig height (y)",
                    min_value=4,
                    max_value=24,
                    **sal_settings.widget_default('sal_d18o_fig_height_y', 9),
                    step=1,
                    key="sal_d18o_fig_height_y",
                    help="Adjust the height of the Matplotlib salinity-d18O figure.",
                )

            font_col1, font_col2 = st.columns(2)
            with font_col1:
                sld_font_size_tick = st.number_input(
                    "Tick font size",
                    min_value=6,
                    max_value=32,
                    **sal_settings.widget_default('sal_d18o_tick_font_size', 15),
                    step=1,
                    key="sal_d18o_tick_font_size",
                    help="Adjust the tick-label font size.",
                )
            with font_col2:
                sld_font_size_label = st.number_input(
                    "Label font size",
                    min_value=6,
                    max_value=32,
                    **sal_settings.widget_default('sal_d18o_label_font_size', 16),
                    step=1,
                    key="sal_d18o_label_font_size",
                    help="Adjust the axis-label and colorbar-label font size.",
                )

            tick_col1, tick_col2 = st.columns(2)
            with tick_col1:
                tick_count_x = st.number_input(
                    "X tick count",
                    min_value=3,
                    max_value=30,
                    **sal_settings.widget_default('sal_d18o_x_tick_count', 9),
                    step=1,
                    key="sal_d18o_x_tick_count",
                    help="Adjust the number of major tick marks on the salinity axis.",
                )
            with tick_col2:
                tick_count_y = st.number_input(
                    "Y tick count",
                    min_value=3,
                    max_value=30,
                    **sal_settings.widget_default('sal_d18o_y_tick_count', 9),
                    step=1,
                    key="sal_d18o_y_tick_count",
                    help="Adjust the number of major tick marks on the d18O axis.",
                )

    # Place the upload hint below the controls / アップロード設定の案内を図の設定直下に置く。
    if has_uploaded_data:
        st.caption(":red[Uploaded data columns and marker styles can be adjusted in the sidebar.]")

    # -----------------------------------------------------------------------------
    # Matplotlib constants / Matplotlibの共通設定
    # -----------------------------------------------------------------------------
    # Apply the same visibility rules to exports, plot counts and regression.
    # CSV・描画件数・回帰に同じ表示条件を適用する。
    shared_color = (
        (uploaded_style.get("match_reference", False)
         or uploaded_style["color_mode"] == "Use current colorbar when possible")
        and sal_d18o_color_by != "Single color"
        and sal_d18o_color_range is not None
        and sal_d18o_color_by in uploaded_df.columns
    )
    reference_export = prepare_export_table(df1, sal_d18o_color_by, upload_only_color=upload_only_color)
    uploaded_export = prepare_export_table(
        uploaded_df, sal_d18o_color_by, True, shared_color, show_nodata_uploaded
    )
    if upload_only_color:
        uploaded_export['Plot exclusion reason'] = uploaded_export['Plot exclusion reason'].str.replace(
            UPLOAD_COLOR_COLUMN, color_display_name, regex=False
        )
    if not uploaded_df.empty:
        plotted_uploads = int(uploaded_export['Plotted'].sum())
        uploaded_count_slot.markdown(
            f":blue[Uploaded overlay: {plotted_uploads:,} / {len(uploaded_df):,} plotted "
            f"({len(uploaded_df) - plotted_uploads:,} excluded; see filtered uploaded data for reasons).]"
        )
    plt.rcParams["font.size"] = sld_font_size_tick
    fig_size = [sld_fig_size_x, sld_fig_size_y]
    fig_dpi = 150
    ax_length = 15
    
    # -----------------------------------------------------------------------------
    # Salinity–δ18O plot definition / 塩分–δ18O図の定義
    # -----------------------------------------------------------------------------
    X_data = "Salinity"
    Y_data = "d18O"
    

    X_label = "Salinity"
    Y_label = r"$\delta^{18}$O"
    

    iso_scale_X = ""
    # Format standard isotope colorbars for each rendering backend.
    # 標準同位体のカラーバーを描画方式ごとに基準付きで表示する。
    color_reference = "VSMOW" if not upload_only_color and color_display_name in ("d18O", "dD") else None
    color_figure_label = (
        envgeo_utils.isotope_figure_label(color_display_name, isotope_label_style, reference=color_reference)
        if not upload_only_color else color_display_name
    )
    color_map_label = (
        envgeo_utils.isotope_figure_label(color_display_name, isotope_label_style, plotly=True)
        if not upload_only_color else color_display_name
    )
    
    
    
    # Existing plot switches / 既存の描画切替
    X_Y = 1
    
    X_Y_C = "red"
    X_Y_M = "."
    X_Y_S = scatter_marker_size
    

    
    
    
    X_Y_add2 = 1

    
    
    
    
    fig_title_X_Y = X_label + " - " + Y_label
    sheet_names_add2 = "filtered data"
    alpha_all = 0.2
    X_Y_C_add = "blue"
    X_Y_C_add_each = 1

    # Axis limits / 軸範囲
    lim_min_X = sal_min
    lim_max_X = sal_max
    lim_min_Y = d18O_min
    lim_max_Y = d18O_max
    
    # -----------------------------------------------------------------------------
    # Background data / 背景データ
    # -----------------------------------------------------------------------------
    if X_Y == 1:
        fig = envgeo_utils.new_matplotlib_figure(figsize=fig_size, dpi=fig_dpi)
        # Leave space between the two-line heading and the plot title.
        # 2行の見出しと図のタイトルの間に余白を確保する。
        fig.subplots_adjust(top=0.96)
        ax = fig.add_subplot(111)
        # Collect regression text for the space beneath the plot.
        # 回帰の表示文は図の下の余白にまとめる。
        regression_notes = []
    

    
        ax.set_xlabel(X_label + iso_scale_X, fontsize=sld_font_size_label)
        ax.set_ylabel(envgeo_utils.isotope_figure_label("d18O", isotope_label_style, reference="VSMOW"), fontsize=sld_font_size_label)
        
        reference_regression_available = False
        if plot_all_data:
            # Invisible point supplies the background-series legend label.
            # 非表示点により、背景系列の凡例ラベルを用意する。
            ax.scatter(-1000, -1000, s=X_Y_S, c=X_Y_C, marker=X_Y_M, alpha=alpha_all, label='Reference data (unfiltered)')
            # Keep rows that can be positioned on both axes. / 両軸に表示できる行だけを用いる。
            background_axes = df_original[["Salinity", "d18O"]].apply(pd.to_numeric, errors="coerce")
            df_fig_ALL = df_original.loc[np.isfinite(background_axes).fillna(False).all(axis=1)].reset_index(drop=True)

            excluded_count = len(df_original) - len(df_fig_ALL)
            if excluded_count > 0:
                background_count_slot.caption(f":red[Background plot: {len(df_fig_ALL):,} / {len(df_original):,} plotted ({excluded_count:,} excluded due to missing d18O/salinity).]")
                    

    
            Ya = df_fig_ALL[Y_data]
            Xa = df_fig_ALL[X_data]
            

    
            # Count exactly the pairs used for background regression.
            # 背景の回帰に実際に使う塩分・同位体の組数を数える。
            d_select_main_sum = len(Xa)

    
            ax.scatter(Xa, Ya, s=X_Y_S, c=X_Y_C, marker=X_Y_M, lw=scatter_outline_width, ec="black", alpha=alpha_all)
        else:
            pass

        ax.set_xlim(lim_min_X, lim_max_X)
        ax.set_ylim(lim_min_Y, lim_max_Y)
        ax.set_xticks(np.linspace(lim_min_X, lim_max_X, tick_count_x))
        ax.set_yticks(np.linspace(lim_min_Y, lim_max_Y, tick_count_y))
        # Choose decimal precision from the tick locations, without an offset.
        # 目盛り位置に応じて小数桁を選び、オフセット表記は使わない。
        salinity_formatter = ScalarFormatter(useOffset=False)
        salinity_formatter.set_scientific(False)
        ax.xaxis.set_major_formatter(salinity_formatter)
        # Keep signs while adapting isotope precision to the tick interval.
        # 同位体の符号を保ちつつ、目盛り間隔に応じて小数桁を調整する。
        isotope_formatter = SignedScalarFormatter(useOffset=False, useMathText=False)
        isotope_formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(isotope_formatter)
        # Scale tick text on small canvases to avoid overlapping labels.
        # 小さな図では目盛り文字を縮め、文字同士の重なりを防ぐ。
        tick_font = min(sld_font_size_tick, max(8, min(fig_size) * 2.5))
        ax.tick_params(labelsize=tick_font)
        ax.tick_params(length=ax_length)

        if show_figure_title:
            ax.set_title(fig_title_X_Y, pad=8)

        
        
        
        
        if plot_all_data:
    
            # Background regression / 背景データの回帰
            if plot_reg_lines or show_regression_statistics:
                coef, fit_reason = fit_salinity_regression(Xa, Ya)
                if coef is None:
                    st.warning(f"Reference regression could not be calculated: {fit_reason}. The data remain plotted.")
                else:
                    if plot_reg_lines:
                        x_line = [float(np.min(Xa)), float(np.max(Xa))]
                        ax.plot(x_line, np.poly1d(coef)(x_line), label='Regression: reference (unfiltered)', c=reference_regression_color, linestyle=reference_regression_line_style)
                    reg_line = f'Reference (unfiltered): y = {coef[0]:.2f}x {coef[1]:+.2f}'
                    line_r = np.corrcoef(Xa, Ya)
                    reference_equation = f'{reg_line}  (R={line_r[0, 1]:.2f}, N={d_select_main_sum})'
                    reference_regression_available = True
        
  
        
            else:
                pass
        else:
            pass
        
        
        
        
  
        
        # -------------------------------------------------------------------------
        # Filtered data and regression / 絞り込みデータと回帰
        # -------------------------------------------------------------------------

        selected_regression_available = False
        if X_Y_add2 == 1:
        
            if X_Y_C_add_each == 1:
                X_Y_C_add = 'blue'
                # Fit precisely the rows drawn, including visible upload fallbacks.
                # 固定色で表示されるアップロード行を含め、描画した行だけで回帰する。
                df_fig_add = pd.concat([
                    reference_export.loc[reference_export['Plotted']],
                    uploaded_export.loc[uploaded_export['Plotted']],
                ], ignore_index=True)
                # Plot eligibility and regression selection are independent.
                # 図の対象は維持し、回帰対象だけアップロードを選択可能にする。
                fit_rows = df_fig_add if include_uploaded_regression else df_fig_add.loc[
                    df_fig_add["Dataset"].ne(envgeo_utils.UPLOADED_DATA_LABEL)
                ]
                regression_source_label = (
                    "Filtered data + uploads"
                    if fit_rows["Dataset"].eq(envgeo_utils.UPLOADED_DATA_LABEL).any()
                    else "Filtered data"
                )

                excluded_count_add = len(filtered_integrated_df) - len(df_fig_add)
                if excluded_count_add > 0:
                    filtered_count_slot.markdown(f":blue[Filtered plot: {len(df_fig_add):,} / {len(filtered_integrated_df):,} plotted ({excluded_count_add:,} excluded; see filtered datasets for reasons).]")

                if filtered_user_excel_count:
                    user_excel_plot_count = int(
                        df_fig_add["Dataset"]
                        .eq(envgeo_utils.USER_EXCEL_DATA_LABEL)
                        .sum()
                    )
                    if user_excel_plot_count < filtered_user_excel_count:
                        st.warning(
                            f"{envgeo_utils.USER_EXCEL_DATA_LABEL}: "
                            f"{user_excel_plot_count:,} / {filtered_user_excel_count:,} "
                            "filtered rows can be plotted. This figure requires both "
                            "Salinity and d18O values."
                        )
                        

                

                Y_add = df_fig_add[Y_data]
                X_add = df_fig_add[X_data]
                X_fit = fit_rows[X_data]
                Y_fit = fit_rows[Y_data]
                # Count exactly the pairs used for selected-data regression.
                d_select_add2_sum = len(X_fit)

                
                if sal_d18o_color_by != "Single color" and sal_d18o_color_range is not None:
                    color_values = pd.to_numeric(df_fig_add[sal_d18o_color_by], errors="coerce")
                    filtered_scatter = ax.scatter(
                        X_add,
                        Y_add,
                        s=X_Y_S,
                        c=color_values,
                        cmap=sal_d18o_matplotlib_colormap,
                        vmin=sal_d18o_color_range[0],
                        vmax=sal_d18o_color_range[1],
                        marker=X_Y_M,
                        alpha=alpha_selected,
                        lw=scatter_outline_width,
                        ec="black",
                        label=sheet_names_add2,
                    )
                    cbar = fig.colorbar(filtered_scatter, ax=ax, pad=0.02, fraction=0.045)
                    cbar.set_label(color_figure_label, fontsize=sld_font_size_label)
                    cbar.ax.tick_params(labelsize=sld_font_size_tick)
                    if upload_only_color:
                        # Keep reference points visible without assuming matching units.
                        # 同梱点は単色で残し、項目や単位の一致を仮定しない。
                        reference_rows = df_fig_add['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)
                        ax.scatter(X_add[reference_rows], Y_add[reference_rows], s=X_Y_S,
                                   c=X_Y_C_add, marker=X_Y_M, alpha=alpha_selected,
                                   lw=scatter_outline_width, ec="black", label="Reference data")
                else:
                    ax.scatter(X_add, Y_add, s=X_Y_S,c=X_Y_C_add,marker=X_Y_M, alpha=alpha_selected,lw=scatter_outline_width, ec="black", label= sheet_names_add2)

                
                if plot_reg_lines or show_regression_statistics:
                    # Selected-data regression / 選択データの回帰
                    coef_add, fit_reason = fit_salinity_regression(X_fit, Y_fit)
                    if coef_add is None:
                        st.warning(f"Selected-data regression could not be calculated: {fit_reason}. The data remain plotted.")
                    else:
                        if plot_reg_lines:
                            x_line = [float(np.min(X_fit)), float(np.max(X_fit))]
                            ax.plot(x_line, np.poly1d(coef_add)(x_line), label='Regression: ' + regression_source_label, c=regression_color, linestyle=regression_line_style)
                        reg_line_add = f'{regression_source_label}: y = {coef_add[0]:.2f}x {coef_add[1]:+.2f}'
                        line_r_add = np.corrcoef(X_fit, Y_fit)
                        selected_regression_available = True
                        selected_equation = f'{reg_line_add}  (R={line_r_add[0, 1]:.2f}, N={d_select_add2_sum})'
                
            else:
                pass
            
        else:
            pass
    
    
    
    

    
    
    

        
        # -------------------------------------------------------------------------
        # Regression statistics / 回帰統計量
        # -------------------------------------------------------------------------
        if show_regression_statistics:
        
            if reference_regression_available:
                regression_notes.append((reference_equation, reference_regression_color))
                reference_stats = salinity_regression_statistics(Xa, Ya, coef)
                if reference_stats is None:
                    st.warning("Reference regression statistics could not be calculated. The data remain plotted.")
                else:
                    rmse, r2 = reference_stats
                    regression_notes.append((f'RMSE={rmse:.3f}, R$^{{2}}$={r2:.2f}', reference_regression_color))
            else:
                pass
                
            
            
            if selected_regression_available:
                regression_notes.append((selected_equation, regression_color))
                if sal_d18o_color_by != "Single color":
                    # Explain color-based exclusions beside the fit. / 色分けによる除外を回帰式のそばに示す。
                    color_note_label = {
                        "d18O": "δ¹⁸O", "dD": "δD", "Temperature_degC": "water temperature",
                    }.get(color_display_name, color_display_name)
                    note = ("This fit excludes points omitted from the filtered scatter plot "
                            f"because they have no valid {color_note_label} value.")
                    if plot_all_data:
                        note += " They may still appear in the unfiltered reference data."
                    regression_notes.append((note, regression_color))
                selected_stats = salinity_regression_statistics(X_fit, Y_fit, coef_add)
                if selected_stats is None:
                    st.warning("Selected-data regression statistics could not be calculated. The data remain plotted.")
                else:
                    rmse, r2 = selected_stats
                    regression_notes.append((f'RMSE={rmse:.3f}, R$^{{2}}$={r2:.2f}', regression_color))
        
        else:
            pass
    
        # -------------------------------------------------------------------------
        # Uploaded overlay / アップロードデータの重ね表示
        # -------------------------------------------------------------------------
        if not uploaded_sal_d18o.empty:
            # Match the reference scatter / 同梱点の散布図設定に合わせる。
            plot_upload_style = envgeo_user_data.reference_marker_style(uploaded_style, size=X_Y_S, marker=X_Y_M, alpha=alpha_selected, color=X_Y_C_add, outline_color="black", outline_width=scatter_outline_width)
            use_shared_colorbar = (
                plot_upload_style["color_mode"] == "Use current colorbar when possible"
                and sal_d18o_color_by != "Single color"
                and sal_d18o_color_range is not None
                and sal_d18o_color_by in uploaded_sal_d18o.columns
            )
            uploaded_color_valid = pd.Series(
                False,
                index=uploaded_sal_d18o.index,
            )
            if use_shared_colorbar:
                uploaded_color_values = pd.to_numeric(
                    uploaded_sal_d18o[sal_d18o_color_by],
                    errors="coerce",
                )
                uploaded_color_valid = np.isfinite(uploaded_color_values).fillna(False)
                if uploaded_color_valid.any():
                    ax.scatter(
                        uploaded_sal_d18o.loc[uploaded_color_valid, "Salinity"],
                        uploaded_sal_d18o.loc[uploaded_color_valid, "d18O"],
                        s=plot_upload_style["size"],
                        c=uploaded_color_values[uploaded_color_valid],
                        cmap=sal_d18o_matplotlib_colormap,
                        vmin=sal_d18o_color_range[0],
                        vmax=sal_d18o_color_range[1],
                        marker=plot_upload_style["marker"],
                        alpha=plot_upload_style["alpha"],
                        linewidths=plot_upload_style["outline_width"],
                        edgecolors=plot_upload_style["outline_color"],
                        label="Uploaded data",
                        zorder=20,
                    )

            fixed_color_rows = ~uploaded_color_valid
            if fixed_color_rows.any() and (not use_shared_colorbar or show_nodata_uploaded):
                ax.scatter(
                    uploaded_sal_d18o.loc[fixed_color_rows, "Salinity"],
                    uploaded_sal_d18o.loc[fixed_color_rows, "d18O"],
                    s=plot_upload_style["size"],
                    c=plot_upload_style["color"],
                    marker=plot_upload_style["marker"],
                    alpha=plot_upload_style["alpha"],
                    linewidths=plot_upload_style["outline_width"],
                    edgecolors=plot_upload_style["outline_color"],
                    label=(
                        f"Uploaded data (no {color_display_name})"
                        if use_shared_colorbar
                        else "Uploaded data"
                    ),
                    zorder=20,
                )
    
    

    

        # Show the sources of the points in both the page and saved image.
        # Use the actual scatter artists so marker styles follow the controls.
        if not uploaded_export.empty and uploaded_export["Plotted"].any():
            handles, labels = ax.get_legend_handles_labels()
            legend_handles, legend_labels = [], []
            if not reference_export.empty and reference_export["Plotted"].any():
                for handle, label in zip(handles, labels):
                    if label == sheet_names_add2:
                        legend_handles.append(handle)
                        legend_labels.append("Reference data (filtered)")
                        break
            for handle, label in zip(handles, labels):
                if label == "Uploaded data" or label.startswith("Uploaded data (no "):
                    legend_handles.append(handle)
                    legend_labels.append(label)
            if legend_handles:
                ax.legend(legend_handles, legend_labels, loc=legend_positions[legend_position], fontsize=max(6, min(12, sld_font_size_tick)))

        # -------------------------------------------------------------------------
        # Figure title and file name / 図題とファイル名
        # -------------------------------------------------------------------------
        main_title = fig_title

        # Compact month-range text for the figure title. / 月範囲を図題用に短縮する。
        if len(selected_months) == 12:
            month_display = "All"
        elif len(selected_months) == 0:
            month_display = "None"
        else:
            sorted_m = sorted(list(set(selected_months)))
            ranges = []
            if sorted_m:
                start = sorted_m[0]
                for i in range(len(sorted_m)):
                    if i + 1 == len(sorted_m) or sorted_m[i+1] != sorted_m[i] + 1:
                        end = sorted_m[i]
                        ranges.append(f"{start}-{end}" if start != end else str(start))
                        if i + 1 < len(sorted_m):
                            start = sorted_m[i+1]
            month_display = ", ".join(ranges)
            
            
    
        sub_title = f"Lon:{sld_lon_min}-{sld_lon_max}, Lat:{sld_lat_min}-{sld_lat_max}, Y:{envgeo_utils.format_year_filter_range(sld_year_min, sld_year_max)}, M:{month_display}, S:{sld_sal_min}-{sld_sal_max}, D:{sld_depth_min}-{sld_depth_max}m"

        main_title2 = sub_title

        # Wrap long headings for narrow figures without changing their content.
        # 狭い図では見出しを折り返し、情報を省略しない。
        title_font = min(sld_font_size_label + 4, max(9, fig_size[0] * 2))
        title_width = max(16, int(fig_size[0] * 72 / (title_font * 0.65)))
        title_head2 = (main_title.replace('_', ' ') + "\n" +
                       textwrap.fill(main_title2, width=title_width,
                                     break_long_words=False, break_on_hyphens=False))
        if show_figure_title:
            fig.suptitle(title_head2, fontsize=title_font)
        

    else:
        pass
            
    
    
    
    
    
    
    
    # =============================================================================
    # Image download / 図のダウンロード
    # =============================================================================
    # Reserve physical space for wrapped notes and let Matplotlib fit axis labels.
    # 折り返した統計表示の余白を確保し、軸ラベルを画像内に収める。
    width, height = fig.get_size_inches()
    note_font = min(12, max(8, sld_font_size_tick - 3))
    note_width = max(15, int(width * 72 / (note_font * 0.65)) - 4)
    note_lines = []
    for note, color in regression_notes:
        note_lines.extend((line, color) for line in textwrap.wrap(
            note, width=note_width, break_long_words=False, break_on_hyphens=False
        ))
    line_height = (note_font + 4) / 72
    extra_height = len(note_lines) * line_height + 0.18 if note_lines else 0
    new_height = height + extra_height
    if extra_height:
        fig.set_size_inches(width, new_height, forward=True)
    # Keep the heading separate from the axes, including when it wraps.
    # 折り返し行数に合わせて見出しと軸領域を分ける。
    if fig._suptitle is not None:
        fig._suptitle.set_in_layout(False)
    plot_title = ax.get_title()
    ax.set_title('')
    fig.tight_layout(rect=(0, extra_height / new_height, 1,
                           max(0.35, 1 - 0.05 / new_height)), pad=0.8)
    ax.set_title(plot_title, pad=8)
    envgeo_utils.apply_japanese_font_fallback(fig)
    new_height += envgeo_utils.add_title_space_preserving_axes(fig)
    for index, (note, color) in enumerate(note_lines):
        fig.text(0.04, (extra_height - 0.08 - index * line_height) / new_height,
                 note, ha='left', va='top', fontsize=note_font, color=color)

    # Keep the PNG in memory; no local file is written. / PNGはメモリ上だけで生成する。
    if not envgeo_utils.apply_japanese_font_fallback(fig):
        st.warning("A Japanese font is needed to display Japanese labels in the figure.")
    fn = envgeo_utils.build_figure_filename("Fig_sal_d18O_SW", main_title2)
    img = io.BytesIO()
    fig.savefig(img, format='png')
    img.seek(0)
     
    st.pyplot(fig)

    btn = st.download_button(
       label="Download image",
       data=img,
       file_name=fn,
       mime="image/png")
   

    

    # =============================================================================
    # Sampling-location map / 採取地点の地図
    # =============================================================================
    st.subheader('Sampling Location Map')

    # Keep map controls compact so the map remains visible after Streamlit reruns.
    # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
    with st.popover(
        "Map controls (click to open)", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        map_mode = st.radio(
            "Map style",
            envgeo_utils.MAP_MODE_OPTIONS,
            **sal_settings.select_default('map_style_31_auto', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
            horizontal=True,
            key="map_style_31_auto",
            help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style for the sampling-location map."),
        )
    effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)
    st.caption("The map shows filtered locations with valid coordinates. Use its legend to show or hide points separately from the figure.")

    uploaded_map_df = pd.DataFrame(columns=["Longitude_degE", "Latitude_degN"])
    if not uploaded_df.empty and {
        "Longitude_degE",
        "Latitude_degN",
    }.issubset(uploaded_df.columns):
        uploaded_map_df = uploaded_df.copy()
        uploaded_map_df["Longitude_degE"] = pd.to_numeric(
            uploaded_map_df["Longitude_degE"], errors="coerce"
        )
        uploaded_map_df["Latitude_degN"] = pd.to_numeric(
            uploaded_map_df["Latitude_degN"], errors="coerce"
        )
        uploaded_map_df = uploaded_map_df.dropna(
            subset=["Longitude_degE", "Latitude_degN"]
        )
        uploaded_map_df = uploaded_map_df.loc[
            uploaded_map_df["Latitude_degN"].between(-90, 90)
            & uploaded_map_df["Longitude_degE"].between(-180, 180)
        ]

    # -----------------------------------------------------------------------------
    # Coordinate validation / 座標の検証
    # -----------------------------------------------------------------------------
    if {"Latitude_degN", "Longitude_degE"}.issubset(df1.columns):
        _lat_num = pd.to_numeric(df1["Latitude_degN"], errors="coerce")
        _lon_num = pd.to_numeric(df1["Longitude_degE"], errors="coerce")
        _valid_mask = (
            _lat_num.notna() & _lon_num.notna()
            & _lat_num.between(-90, 90) & _lon_num.between(-180, 180)
        )
        _valid_coords_df = df1.loc[_valid_mask.fillna(False)].copy()
        _valid_coords_df["Latitude_degN"] = _lat_num[_valid_mask].values
        _valid_coords_df["Longitude_degE"] = _lon_num[_valid_mask].values
    else:
        _valid_coords_df = df1.iloc[0:0].copy()
    _has_valid_map_coords = not _valid_coords_df.empty or not uploaded_map_df.empty

    # -----------------------------------------------------------------------------
    # Automatic map extent / 地図範囲の自動計算
    # -----------------------------------------------------------------------------
    map_extent_sources = []
    if not _valid_coords_df.empty:
        map_extent_sources.append(_valid_coords_df[["Longitude_degE", "Latitude_degN"]])
    if not uploaded_map_df.empty:
        map_extent_sources.append(
            uploaded_map_df[["Longitude_degE", "Latitude_degN"]]
        )

    # Use a compact dateline-aware extent / 日付変更線を考慮した表示範囲を使う。
    if map_extent_sources:
        filter_area = st.session_state.get(envgeo_utils._uploaded_filter_state_key('sal_d18o'), {}).get('area_filter_preset')
        center_lat, center_lon, auto_zoom = sampling_map_view(
            pd.concat(map_extent_sources, ignore_index=True), filter_area
        )
        # Match Mapping: leave room for Mapbox tiles and narrow viewports.
        auto_zoom = max(0.0, auto_zoom - 1.0)
    else:
        center_lat, center_lon, auto_zoom = 36.0, 138.0, 4.0

    # -----------------------------------------------------------------------------
    # Map drawing / 地図の描画
    # -----------------------------------------------------------------------------
    if not _has_valid_map_coords:
        st.info(
            "Map view is unavailable because the selected data contain no valid "
            "latitude/longitude coordinates."
        )
    else:
        # Use the same parameter, color scale, and bounds as the figure.
        # 図と同じ色分け項目・カラースケール・範囲を地図に使う。
        map_uses_color = sal_d18o_color_by != "Single color" and sal_d18o_color_range is not None
        map_parameter = sal_d18o_color_by if map_uses_color else None
        map_colorscale = None
        # Uploads are added separately below; keep them out of the reference trace.
        # アップロード地点は後で重ねるため、参照地点の描画から除外する。
        map_reference_df = _valid_coords_df.loc[
            _valid_coords_df['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)
        ].copy()
        missing_map_reference = map_reference_df.iloc[0:0].copy()
        if map_uses_color:
            map_colorscale = [
                [i / 255, mcolors.to_hex(sal_d18o_matplotlib_colormap(i / 255))]
                for i in range(256)
            ]
            map_reference_df[map_parameter] = pd.to_numeric(map_reference_df[map_parameter], errors="coerce")
            if not upload_only_color:
                valid_color = np.isfinite(map_reference_df[map_parameter]).fillna(False)
                missing_map_reference = map_reference_df.loc[~valid_color]
                map_reference_df = map_reference_df.loc[valid_color]
            else:
                map_reference_df = map_reference_df.iloc[0:0]
        fixed_map_reference = _valid_coords_df.loc[
            _valid_coords_df['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)
        ] if upload_only_color else _valid_coords_df.iloc[0:0]

        fig_map = px.scatter_mapbox(
            map_reference_df,
            lat="Latitude_degN",
            lon="Longitude_degE",
            color=map_parameter,
            color_continuous_scale=map_colorscale,
            labels={UPLOAD_COLOR_COLUMN: color_display_name} if upload_only_color else None,
            hover_data={
                "Latitude_degN": True,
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
                "reference": True,
            },
            opacity=0.6,
            height=500,
        )
        # Explicitly display reference and uploaded legend entries.
        # 同梱・アップロード地点の凡例を明示する。
        for trace in fig_map.data:
            trace.name = "Reference data"
            trace.showlegend = bool(len(map_reference_df))

        if map_uses_color:
            fig_map.update_coloraxes(
                cmin=sal_d18o_color_range[0],
                cmax=sal_d18o_color_range[1],
            )
            if upload_only_color and not fixed_map_reference.empty:
                fig_map.add_trace(go.Scattermapbox(
                    lat=fixed_map_reference['Latitude_degN'],
                    lon=fixed_map_reference['Longitude_degE'], mode='markers',
                    marker={'color': 'blue', 'opacity': 0.6}, name='Reference data',
                ))
            if not missing_map_reference.empty:
                fig_map.add_trace(go.Scattermapbox(
                    lat=missing_map_reference['Latitude_degN'],
                    lon=missing_map_reference['Longitude_degE'], mode='markers',
                    marker={'color': '#888888', 'opacity': 0.85, 'size': 7},
                    name='Reference data (no color value)',
                ))
        else:
            # Keep the reference points blue, as in the single-color figure.
            # 単色の図と同じ青色で参照点を描く。
            fig_map.update_traces(marker_color="blue")

        # In matching mode, preserve the reference marker size while supporting
        # missing-color fallback and the visibility switch.
        # 一致表示でも参照点の大きさを保ち、欠損点の表示切替に対応する。
        map_upload_style = uploaded_style
        if map_uses_color and uploaded_style.get("match_reference", False):
            map_upload_style = dict(
                uploaded_style, match_reference=False,
                color_mode="Use current colorbar when possible", size=36,
                alpha=0.6, outline_width=0.0, color="blue",
            )
        fig_map, uploaded_map_count = envgeo_user_data.add_uploaded_map_overlay(
            fig_map,
            uploaded_map_df,
            map_upload_style,
            color_column=map_parameter,
            colorscale=map_colorscale,
            color_range=sal_d18o_color_range if map_uses_color else None,
            show_nodata=True,
            show_colorbar=map_uses_color and map_reference_df.empty,
            colorbar_title=color_map_label,
        )
        # An upload-only colorbar belongs to its marker trace, not coloraxis.
        # 独自列のカラーバーはcoloraxisではなくアップロードtrace側にある。
        if map_uses_color and map_reference_df.empty:
            for trace in fig_map.data:
                if trace.name == "Uploaded data" and trace.marker.showscale:
                    trace.marker.colorbar.update(
                        x=0.96, xanchor="right", y=0.5, len=0.7,
                        bgcolor="rgba(255,255,255,0.75)",
                    )
        if upload_only_color:
            for trace in fig_map.data:
                if trace.name == f"Uploaded data (no {UPLOAD_COLOR_COLUMN})":
                    trace.name = f"Uploaded data (no {color_display_name})"
        if not uploaded_df.empty:
            if uploaded_map_count:
                st.markdown(
                    f":blue[Uploaded locations: {uploaded_map_count:,} / "
                    f"{len(uploaded_df):,} plotted on the map.]"
                )
            else:
                st.caption(
                    ":gray[No uploaded locations are shown with the current "
                    "coordinate values.]"
                )

        # Apply the selected background style. / 選択した背景スタイルを適用する。
        fig_map = envgeo_utils.apply_map_style(fig_map, effective_map_mode)

        # Keep the colorbar and legend inside the map, preserving map width.
        # カラーバーと凡例を地図内に置き、外側余白による圧縮を避ける。
        fig_map.update_layout(
            mapbox=dict(
                center=dict(lat=center_lat, lon=center_lon),
                zoom=auto_zoom,
                domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
            ),
            margin=dict(l=0, r=0, t=0, b=0, autoexpand=False),
            autosize=True,
            showlegend=True,
            coloraxis_colorbar=dict(
                title=color_map_label if map_uses_color else "",
                x=0.98,
                xanchor='right',
                bgcolor='rgba(255,255,255,0.75)',
                bordercolor='rgba(150,150,150,0.5)',
                borderwidth=1,
            ),
            legend=dict(
                x=0.01,
                y=0.01,
                xanchor='left',
                yanchor='bottom',
                bgcolor='rgba(255,255,255,0.85)',
                bordercolor='rgba(150,150,150,0.5)',
                borderwidth=1,
            ),
        )

        # The unique key prevents Streamlit element-ID collisions; wheel zoom is enabled.
        # 一意のkeyでStreamlit要素IDの重複を避け、ホイールズームを有効にする。
        fig_map = envgeo_user_data.standardize_sampling_map_legend(fig_map)
        fig_map = envgeo_utils.standardize_map_colorbars(fig_map)
        st.plotly_chart(
            fig_map,
            key="sal_d18O_plot",
            config=envgeo_utils.plotly_image_config("p31_salinity_map", fig_map, {'scrollZoom': True, 'displayModeBar': True}),
        )

    # =============================================================================
    # Filtered-data table / 絞り込みデータ表
    # =============================================================================
    st.subheader("Filtered Datasets (CSV Download)")
    envgeo_utils.render_csv_download_guidance()
    # Show every row that passed filtering, including rows without this figure's axes.
    # 図の軸に欠損がある行も含め、絞り込みを通過した全行を表示・ダウンロードする。
    for label, table, is_upload in (
        ("Filtered reference dataset (CSV)", reference_export, False),
        ("Filtered uploaded dataset (CSV)", uploaded_export, True),
    ):
        if is_upload and table.empty:
            continue
        # Keep the internal plotting column out of exported data.
        # 描画専用の内部列はCSVや表に出さない。
        table = table.drop(columns=[UPLOAD_COLOR_COLUMN], errors='ignore')
        with st.expander(label, expanded=False):
            st.caption("Plotted refers to the salinity–δ¹⁸O scatter plot; all filtered rows are included.")
            display_table = table.astype(str).replace(['<NA>', 'nan', 'NaT', 'None'], '')
            st.dataframe(display_table, **envgeo_utils.stretch_width_kwargs(st.dataframe))
            st.download_button("Download filtered uploaded data (CSV)" if is_upload else "Download filtered reference data (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                               file_name="salinity_d18o_uploaded.csv" if is_upload else "salinity_d18o_reference.csv",
                               mime="text/csv", key="sal_d18o_download_uploaded" if is_upload else "sal_d18o_download_reference")
    # Settings export / 設定の保存
    if not embedded_in_integrated:
        st.subheader('Save salinity–δ¹⁸O settings')
        st.write('Save the current data selection, filters, figure and regression settings as JSON. Restore them from the sidebar. The original data are **not included**.')
        st.caption('If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring the settings.')
        prepared = datetime.now(timezone.utc)
        saved = sal_settings.make_snapshot(ref_data, df_original, uploaded_raw,
            st.session_state.get(envgeo_utils._uploaded_filter_state_key('sal_d18o'), {}), st.session_state, version)
        saved['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
        saved['code_sha256'] = sal_settings.code_fingerprints()
        filename = f"salinity_d18o_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
        st.caption('The filename uses the settings preparation time in UTC.')
        try:
            envgeo_settings_compat.record_uploaded_filename(saved, envgeo_utils.get_uploaded_filename())
            settings_json = json.dumps(saved, ensure_ascii=False, allow_nan=False, indent=2, default=lambda value: value.item())
            sal_settings.validate(json.loads(settings_json))
        except (ValueError, TypeError) as exc:
            message = str(exc)
            if message in ('Required uploaded-data column assignments are missing or duplicated.', 'Uploaded-data settings are incomplete or unsupported.'):
                message = ('Assign different uploaded columns for salinity and δ¹⁸O, or clear shared uploaded data before saving.')
            st.warning(f'Settings cannot be saved yet: {message}')
        else:
            envgeo_settings_compat.render_settings_download('Download salinity–δ¹⁸O settings (JSON)', settings_json.encode('utf-8'), filename, key='sal_d18o_settings_json')


if __name__ == '__main__':
    main()
    

    
    
    
