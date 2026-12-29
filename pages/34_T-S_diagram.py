#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Temperature–salinity diagram visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの水温–塩分関係を表示するページです。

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
from datetime import datetime, timezone

import gsw
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib.ticker import FormatStrFormatter

import envgeo_user_data
import envgeo_utils
import envgeo_ts_settings as ts_settings
import envgeo_settings_compat

version = envgeo_utils.APP_VERSION

UPLOAD_COLOR_CHOICE = "ts_upload_color_source"

@envgeo_utils.synchronized_matplotlib_page
def main():
    # =============================================================================
    # Page header / ページ見出し
    # =============================================================================
    ts_settings.apply_pending()
    envgeo_utils.page_heading('Temperature-Salinity Diagram', version)
    restore_slot = st.sidebar.empty()


    st.button('Reload')

    # =============================================================================
    # Data-source selection / データソースの選択
    # =============================================================================
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL
    ref_data = st.radio("Data source (see Home > About):", (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL), horizontal=True, key="ts_data_source")
    ts_settings.reset_filters_on_source_change(ref_data)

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
        == "34_T-S_diagram.py"
    )
    upload_controls = envgeo_user_data.sidebar_uploaded_data("ts", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "ts",
            "The T-S overlay requires salinity and temperature columns.",
            clear_with_callback=True,
            container=upload_controls,
        )
    uploaded_raw = uploaded_df.copy()
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {
            "Temperature column": "Temperature_degC",
            "Salinity column": "Salinity",
        },
        "ts",
        color_column_key=UPLOAD_COLOR_CHOICE,
        container=upload_controls,
    )
    # -----------------------------------------------------------------------------
    # Settings restore / 設定の復元
    # -----------------------------------------------------------------------------
    if not embedded_in_integrated:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="ts_load_settings"):
            ts_settings.render_restore(uploaded_raw, version)
    # Retain the original column name for plot labels and exported data.
    # 元の列名を図のラベルとCSVにそのまま使用する。
    upload_color_source = st.session_state.get(
        UPLOAD_COLOR_CHOICE, envgeo_user_data.COLUMN_NOT_ASSIGNED
    )
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "ts",
        enable_reference_match=True,
        container=upload_controls,
    )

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
             df1, uploaded_df
         ),
         ref_data, data_source_ENVGEO, data_source_AROUND_JAPAN,
         uploaded_df=uploaded_df, uploaded_filter_key="ts_diagram",
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True,
         details_expander_label="📊 Details and statistics of filtered data (CSV download)",
         area_preset_key="ts_sampling_area_preset",
         restored_filters=st.session_state.get("ts_restored_filters"),
         restore_prefix=(f"ts_restore::{st.session_state['ts_restore_generation']}" if "ts_restore_generation" in st.session_state else None),
     )
    df1, uploaded_df = envgeo_utils.split_uploaded_rows(
        df1, envgeo_utils.UPLOADED_DATA_LABEL
    )

    # A meaningful T-S diagram requires at least two selected points.
    # 意味のあるT-S図には、選択された2点以上のデータが必要です。
    data_found = len(df1["d18O"])
    if data_found == 1:
        st.warning('Only one data point was found. A T–S diagram could not be meaningfully generated.')
        st.stop()

    # -----------------------------------------------------------------------------
    # Coordinate aliases / 座標列の別名
    # -----------------------------------------------------------------------------
    df1['lat'] = df1['Latitude_degN']
    df1['lon'] = df1['Longitude_degE']
    # =============================================================================
    # Cache control / キャッシュ制御
    # =============================================================================
    if st.sidebar.button("🔄 Clear cache"):
        envgeo_utils.clear_app_cache()
        st.rerun()

    # =============================================================================
    # Figure preparation and drawing / 図の準備と描画
    # =============================================================================
    # Reserve a place for plot counts before the figure controls.
    # 描画件数を設定欄より前に表示する領域を確保する。
    plot_notice = st.container()

    uploaded_ts = pd.DataFrame()
    if not uploaded_df.empty and {
        "Salinity",
        "Temperature_degC",
    }.issubset(uploaded_df.columns):
        # Use the same numeric validity as the CSV plot flags.
        # CSVの描画フラグと同じ数値判定を使う。
        uploaded_ts = uploaded_df.copy()
        for column in ("Salinity", "Temperature_degC"):
            uploaded_ts[column] = pd.to_numeric(uploaded_ts[column], errors="coerce")
        uploaded_ts = uploaded_ts.dropna(subset=["Salinity", "Temperature_degC"]).reset_index(drop=True)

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


    st.subheader("Figure for Publications and Presentations")
    # =============================================================================
    # Figure controls / 図の表示設定
    # =============================================================================


    # Match the highlighted figure-control button used by the other pages.
    # 他ページと同じ淡青色の図設定ボタンに揃える。
    st.markdown(
        """<style>
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) {
            background-color: #e5f1ff; color: #16477d; border: 2px solid #2463a8;
        }
        button[data-testid="stPopoverButton"] .stMarkdownColoredBackground {
            background-color: transparent !important;
        }
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) strong {
            color: #16477d; font-size: 1.2rem;
        }
        .st-key-ts_figure_controls [data-testid="stMarkdownContainer"] strong {
            font-weight: 700;
        }
        </style>""", unsafe_allow_html=True,
    )
    with st.popover(
        ":blue-background[**Figure controls (click to open)**]",
        **envgeo_utils.stretch_width_kwargs(st.popover),
    ):
        # Keep the popover compact / 設定欄の高さを抑えてスクロール可能にする。
        with st.container(height=240, border=False, key="ts_figure_controls"):
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            st.markdown("**Display**")
            # -----------------------------------------------------------------------------
            # Figure options / 図の表示オプション
            # -----------------------------------------------------------------------------
            plot_option_col1, plot_option_col2 = st.columns([1, 1])
            with plot_option_col1:
                plot_all_data = st.checkbox(
                    "Show background data",
                    **ts_settings.widget_default("ts_show_background", False),
                    key="ts_show_background",
                    help=getattr(envgeo_utils, "BACKGROUND_DATA_HELP_TEXT", "Show the unfiltered dataset behind the currently filtered data for context."),
                )
                show_figure_title = st.checkbox(
                    "Show figure title",
                    **ts_settings.widget_default("ts_show_figure_title", True),
                    key="ts_show_figure_title",
                    help="Show or hide the figure title and filter conditions.",
                )
            with plot_option_col2:
                show_legend = st.checkbox(
                    "Show legend",
                    **ts_settings.widget_default("ts_show_legend", True),
                    key="ts_show_legend",
                    help="Show or hide the legend for plotted data groups.",
                )


            st.markdown("**Density contours**")
            # Approximate σ0 contour interval / 近似σ0等値線の間隔
            contour_interval = st.selectbox(
                "Density contour interval (approx. σ0)",
                options=[0.2, 0.5, 1.0, 2.0, 0.0],
                **ts_settings.select_default("ts_diagram_contour_interval", 2, [0.2, 0.5, 1.0, 2.0, 0.0]),
                format_func=lambda v: "None" if v == 0.0 else f"{v} kg m⁻³",
                help=(
                    "Spacing between approximate σ0 reference contour lines. "
                    "These are visual reference guides, not pointwise sample density."
                ),
                key="ts_diagram_contour_interval",
            )


            st.markdown("**Colors**")
            ts_color_candidates = [
                "Single color",
                "Depth_m",
                "Latitude_degN",
                "Longitude_degE",
                "Year",
                "Month",
                "d18O",
                "dD",
                "d-excess",
            ]
            ts_color_options = [
                item for item in ts_color_candidates
                if item == "Single color" or item in df1.columns
            ]
            upload_color_label = f"Uploaded: {upload_color_source}"
            if (upload_color_source != envgeo_user_data.COLUMN_NOT_ASSIGNED
                    and upload_color_source in uploaded_df.columns):
                ts_color_options.append(upload_color_label)
            # Pair color parameter and palette above transparency.
            # 色分け項目とカラーマップを横に並べ、透明度を下に配置する。
            color_col, colormap_col = st.columns(2)
            color_choice = color_col.selectbox(
                "Color parameter",
                ts_color_options,
                **ts_settings.select_default("ts_color_parameter", 0, ts_color_options),
                key="ts_color_parameter",
                help=(
                    "Use a single marker color, or color the filtered T-S data by "
                    "a numeric column such as depth, latitude, longitude, year, "
                    "month, d18O, dD, or d-excess."
                ),
            )
            upload_only_color = (color_choice == upload_color_label
                                 and upload_color_label in ts_color_options)
            ts_color_by = upload_color_source if upload_only_color else color_choice

            if upload_only_color:
                st.caption("Only uploaded data are color-coded; reference data use a fixed color.")

            # Keep missing-color visibility beside the color settings.
            # 色分け値がない地点の設定を色分け項目の近くに置く。
            show_nodata_uploaded = True
            if not uploaded_df.empty and ts_color_by != "Single color":
                show_nodata_uploaded = st.checkbox(
                    f"Show uploaded points without {ts_color_by} values",
                    **ts_settings.widget_default("ts_diagram_show_nodata_uploaded", True),
                    key="ts_diagram_show_nodata_uploaded",
                    help="Show or hide uploaded data points that have no value for the T-S color parameter.",
                )

            ts_color_range = None
            if ts_color_by != "Single color":
                # Reuse the shared palette options and resolver / 共通カラーマップ候補と変換を使う。
                colormap_options = list(envgeo_utils.get_plotly_colormap_options(ts_color_by))
                colormap_label = colormap_col.selectbox(
                    "Colormap", colormap_options,
                    **ts_settings.select_default(f"ts_colormap::{color_choice}", colormap_options.index(envgeo_utils.recommended_plotly_colormap_label(ts_color_by)), colormap_options),
                    key=f"ts_colormap::{color_choice}",
                    help="Choose the color palette for the T-S figure.",
                )
                reverse_colormap = colormap_col.checkbox("Reverse colormap", **ts_settings.widget_default("ts_reverse_colormap", False), key="ts_reverse_colormap")
                ts_matplotlib_colormap = envgeo_utils.get_matplotlib_colormap(ts_color_by, colormap_label)
                if reverse_colormap:
                    ts_matplotlib_colormap = ts_matplotlib_colormap.reversed()
                ts_color_sources = ([] if upload_only_color else
                                    [pd.to_numeric(df1[ts_color_by], errors="coerce")])
                if (
                    (upload_only_color or uploaded_style["color_mode"] == "Use current colorbar when possible")
                    and ts_color_by in uploaded_df.columns
                ):
                    ts_color_sources.append(
                        pd.to_numeric(uploaded_df[ts_color_by], errors="coerce")
                    )
                ts_color_source = (pd.concat(ts_color_sources, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
                                   if ts_color_sources else pd.Series(dtype=float))
                if not ts_color_source.empty:
                    ts_color_min = float(ts_color_source.min())
                    ts_color_max = float(ts_color_source.max())

                    # Exact uploaded limits; retain rounded defaults for bundled variables.
                    # 独自列は実測範囲、同梱項目は従来の丸めた範囲を初期値にする。
                    if upload_only_color:
                        low, high = ts_color_min, ts_color_max
                    else:
                        low, high = float(math.floor(ts_color_min)), float(math.ceil(ts_color_max))
                    if low == high:
                        margin = (1.0 if not upload_only_color and ts_color_by in ["Year", "Month"]
                                  else abs(low) * 0.05 if low else 0.01)
                        low, high = low - margin, high + margin
                    st.markdown("Colorbar range")
                    min_col, max_col = st.columns(2)
                    range_key = f"{color_choice}::{low!r}::{high!r}"
                    if not upload_only_color and ts_color_by in ["Year", "Month"]:
                        with min_col:
                            color_min = st.number_input("Color minimum", **ts_settings.widget_default(f"ts_color_min::{range_key}", int(low)), step=1, key=f"ts_color_min::{range_key}")
                        with max_col:
                            color_max = st.number_input("Color maximum", **ts_settings.widget_default(f"ts_color_max::{range_key}", int(high)), step=1, key=f"ts_color_max::{range_key}")
                    else:
                        if upload_only_color:
                            color_step, color_format = envgeo_utils.upload_color_input_format((low, high))
                        elif ts_color_by == "Depth_m":
                            color_step, color_format = 0.1, "%.1f"
                        else:
                            color_step, color_format = 0.01, "%.2f"
                        with min_col:
                            color_min = st.number_input("Color minimum", **ts_settings.widget_default(f"ts_color_min::{range_key}", float(low)), step=color_step, format=color_format, key=f"ts_color_min::{range_key}")
                        with max_col:
                            color_max = st.number_input("Color maximum", **ts_settings.widget_default(f"ts_color_max::{range_key}", float(high)), step=color_step, format=color_format, key=f"ts_color_max::{range_key}")
                    if color_min >= color_max:
                        st.warning("Color minimum must be less than color maximum.")
                        st.stop()
                    ts_color_range = (color_min, color_max)
                else:
                    st.caption(f"No valid {ts_color_by} values are available for the colorbar.")
            else:
                ts_matplotlib_colormap = None

            st.markdown("**Markers**")
            # Adjust reference scatter markers / 同梱散布点の大きさと枠線を調整する。
            marker_col, outline_col = st.columns(2)
            with marker_col:
                scatter_marker_size = st.number_input(
                    "Scatter marker size", min_value=1, max_value=600, **ts_settings.widget_default("ts_scatter_marker_size", 100),
                    step=10, key="ts_scatter_marker_size",
                    help="Adjust reference and background marker sizes. Uploaded points follow when matching reference appearance.",
                )
            with outline_col:
                scatter_outline_width = st.number_input(
                    "Scatter outline width", min_value=0.0, max_value=5.0,
                    **ts_settings.widget_default("ts_scatter_outline_width", 0.5), step=0.1, key="ts_scatter_outline_width",
                    help="Adjust the marker outline width; 0 removes the outline.",
                )
            # Marker transparency / マーカーの透明度
            alpha_selected = st.slider(label='Transparency (Filtered Plot)',
                                       min_value=0.0, max_value=1.0,
                                       **ts_settings.widget_default("ts_transparency", 0.9), step=0.05, key="ts_transparency")

            st.markdown("**Axis ranges**")
            # Preserve each data source's default ranges with precise numeric limits.
            # データソースごとの初期範囲を維持し、軸の上下限を数値で指定する。
            regional = ref_data in (data_source_ENVGEO, data_source_AROUND_JAPAN)
            sal_default = (20.0, 36.0) if regional else (-1.0, 40.0)
            temp_default = (-1.0, 30.0) if regional else (-5.0, 40.0)
            axis_key = f"ts_axis::{ref_data}"
            axis_min_col, axis_max_col = st.columns(2)
            with axis_min_col:
                sal_min = st.number_input("Salinity minimum", **ts_settings.widget_default(f"{axis_key}::sal_min", sal_default[0]), step=0.1, format="%.1f", key=f"{axis_key}::sal_min")
            with axis_max_col:
                sal_max = st.number_input("Salinity maximum", **ts_settings.widget_default(f"{axis_key}::sal_max", sal_default[1]), step=0.1, format="%.1f", key=f"{axis_key}::sal_max")
            with axis_min_col:
                temp_min = st.number_input("Temperature minimum", **ts_settings.widget_default(f"{axis_key}::temp_min", temp_default[0]), step=0.1, format="%.1f", key=f"{axis_key}::temp_min")
            with axis_max_col:
                temp_max = st.number_input("Temperature maximum", **ts_settings.widget_default(f"{axis_key}::temp_max", temp_default[1]), step=0.1, format="%.1f", key=f"{axis_key}::temp_max")
            if sal_min >= sal_max or temp_min >= temp_max:
                st.warning("For each axis, the minimum must be less than the maximum.")
                st.stop()

            st.markdown("**Figure formatting**")
            isotope_style = st.selectbox("Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES, key="ts_isotope_label_style")
            # Matplotlib appearance / Matplotlib図の表示設定
            fig_size_col1, fig_size_col2 = st.columns(2)
            with fig_size_col1:
                sld_fig_size_x = st.number_input(
                    "Fig width (x)",
                    min_value=4,
                    max_value=24,
                    **ts_settings.widget_default("ts_diagram_fig_width_x", 12),
                    step=1,
                    key="ts_diagram_fig_width_x",
                    help="Adjust the width of the Matplotlib T-S diagram.",
                )
            with fig_size_col2:
                sld_fig_size_y = st.number_input(
                    "Fig height (y)",
                    min_value=4,
                    max_value=24,
                    **ts_settings.widget_default("ts_diagram_fig_height_y", 9),
                    step=1,
                    key="ts_diagram_fig_height_y",
                    help="Adjust the height of the Matplotlib T-S diagram.",
                )
            font_col1, font_col2 = st.columns(2)
            with font_col1:
                sld_font_size_tick = st.number_input(
                    "Tick font size",
                    min_value=6,
                    max_value=32,
                    **ts_settings.widget_default("ts_diagram_tick_font_size", 15),
                    step=1,
                    key="ts_diagram_tick_font_size",
                    help="Adjust the tick-label font size for the T-S diagram.",
                )
            with font_col2:
                sld_font_size_label = st.number_input(
                    "Label font size",
                    min_value=6,
                    max_value=32,
                    **ts_settings.widget_default("ts_diagram_label_font_size", 16),
                    step=1,
                    key="ts_diagram_label_font_size",
                    help="Adjust the axis-label and colorbar-label font size for the T-S diagram.",
                )

            tick_col1, tick_col2 = st.columns(2)
            with tick_col1:
                tick_count_x = st.number_input(
                    "X tick count",
                    min_value=3,
                    max_value=30,
                    **ts_settings.widget_default("ts_diagram_x_tick_count", 9),
                    step=1,
                    key="ts_diagram_x_tick_count",
                    help="Adjust the number of major tick marks on the salinity axis.",
                )
            with tick_col2:
                tick_count_y = st.number_input(
                    "Y tick count",
                    min_value=3,
                    max_value=30,
                    **ts_settings.widget_default("ts_diagram_y_tick_count", 9),
                    step=1,
                    key="ts_diagram_y_tick_count",
                    help="Adjust the number of major tick marks on the temperature axis.",
                )

    # Count reference and uploaded rows using the CSV's plot requirements.
    # CSVの描画条件に基づき、同梱・アップロードの合算を先に表示する。
    df_fig_add = df1.copy()
    for column in ("Salinity", "Temperature_degC"):
        df_fig_add[column] = pd.to_numeric(df_fig_add[column], errors="coerce")
    df_fig_add = df_fig_add.dropna(subset=["Salinity", "Temperature_degC"]).reset_index(drop=True)
    upload_uses_color = (upload_only_color or uploaded_style.get("match_reference", False)
                         or uploaded_style["color_mode"] == "Use current colorbar when possible")
    color_required = (ts_color_by != "Single color" and not show_nodata_uploaded
                      and upload_uses_color and ts_color_by in uploaded_ts.columns)
    upload_plotted = len(uploaded_ts)
    if color_required:
        upload_plotted = int(pd.to_numeric(uploaded_ts[ts_color_by], errors="coerce").notna().sum())
    total_rows = len(df1) + len(uploaded_df)
    plotted_rows = len(df_fig_add) + upload_plotted
    plot_notice.markdown(
        f":blue[Filtered plot: {plotted_rows:,} / {total_rows:,} plotted "
        f"({total_rows - plotted_rows:,} excluded; see filtered datasets for reasons).]"
    )
    if not uploaded_df.empty:
        plot_notice.markdown(
            f":blue[Uploaded overlay: {upload_plotted:,} / {len(uploaded_df):,} "
            f"plotted ({len(uploaded_df) - upload_plotted:,} excluded; see filtered datasets for reasons).]"
        )
        st.caption(":red[Uploaded data columns and marker styles can be adjusted in the sidebar.]")

    # -----------------------------------------------------------------------------
    # Matplotlib constants / Matplotlibの共通設定
    # -----------------------------------------------------------------------------
    plt.rcParams["font.size"] = sld_font_size_tick
    fig_size = [sld_fig_size_x, sld_fig_size_y]
    fig_dpi = 150
    ax_length = 15

    # -----------------------------------------------------------------------------
    # T-S diagram definition / T-S図の定義
    # -----------------------------------------------------------------------------
    X_data = "Salinity"
    Y_data = "Temperature_degC"

    X_label = "Salinity"
    Y_label = "Temperature"

    iso_scale_X = ""
    iso_scale_Y = "(C)"


    # Existing plot switch / 既存の描画切替
    X_Y = 1

    X_Y_C = "red"
    X_Y_M = "."
    X_Y_S = scatter_marker_size




    fig_title_X_Y = X_label + " - " + Y_label
    sheet_names_add2 = "filtered data"
    alpha_all = 0.2
    X_Y_C_add = "blue"

    # Axis limits / 軸範囲

    lim_min_X = sal_min
    lim_max_X = sal_max
    lim_min_Y = temp_min
    lim_max_Y = temp_max


    # -----------------------------------------------------------------------------
    # Background data / 背景データ
    # -----------------------------------------------------------------------------
    if X_Y == 1:

        fig = envgeo_utils.new_matplotlib_figure(figsize=fig_size, dpi=fig_dpi)
        ax = fig.add_subplot(111)

        ax.set_xlabel(X_label + iso_scale_X, fontsize=sld_font_size_label)
        ax.set_ylabel(Y_label + iso_scale_Y, fontsize=sld_font_size_label)

        if plot_all_data:
            # Invisible point supplies the background-series legend label.
            # 非表示点により、背景系列の凡例ラベルを用意する。
            ax.scatter(-1000, -1000, s=X_Y_S, c=X_Y_C, marker=X_Y_M, alpha=alpha_all, label='ALL')

        # Keep rows that can be positioned on both axes. / 両軸に表示できる行だけを用いる。
        df_fig_ALL = df_original.dropna(subset=["Salinity", "Temperature_degC"]).reset_index(drop=True)

        excluded_count = len(df_original) - len(df_fig_ALL)
        if excluded_count > 0 and plot_all_data:
            plot_notice.caption(f":red[Background plot: {len(df_fig_ALL):,} / {len(df_original):,} plotted ({excluded_count:,} excluded due to missing salinity/temperature).]")


        Ya = df_fig_ALL[Y_data]
        Xa = df_fig_ALL[X_data]

        ax.set_xlim(lim_min_X, lim_max_X)
        ax.set_ylim(lim_min_Y, lim_max_Y)
        ax.set_xticks(np.linspace(lim_min_X, lim_max_X, tick_count_x))
        ax.set_yticks(np.linspace(lim_min_Y, lim_max_Y, tick_count_y))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(labelsize=sld_font_size_tick)

        ax.tick_params(length=ax_length)

        if plot_all_data:
            ax.scatter(Xa, Ya, s=X_Y_S,c=X_Y_C,marker=X_Y_M,lw=scatter_outline_width, ec="black", alpha=alpha_all)
            if show_legend:
                handles, _ = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=sld_font_size_tick)

        if show_figure_title:
            ax.set_title(fig_title_X_Y, pad=10)

        # -------------------------------------------------------------------------
        # Filtered data / 絞り込みデータ
        # -------------------------------------------------------------------------
        X_Y_C_add = 'blue'

        Y_add = df_fig_add[Y_data]
        X_add = df_fig_add[X_data]


        colorbar_drawn = False
        if ts_color_by == "Single color" or upload_only_color:
            ax.scatter(
                X_add,
                Y_add,
                s=X_Y_S,
                c=X_Y_C_add,
                marker=X_Y_M,
                alpha=alpha_selected,
                lw=scatter_outline_width,
                ec="black",
                label=sheet_names_add2,
            )
            if show_legend:
                handles, _ = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=sld_font_size_tick)
        else:
            color_values = pd.to_numeric(df_fig_add[ts_color_by], errors="coerce")
            color_valid = color_values.notna()

            if color_valid.any():
                plot_notice.markdown(
                    f":blue[T-S color: {color_valid.sum():,} / {len(df_fig_add):,} "
                    f"filtered samples have {ts_color_by} values.]"
                )
                ax_color = ax.scatter(
                    X_add[color_valid],
                    Y_add[color_valid],
                    s=X_Y_S,
                    c=color_values[color_valid],
                    cmap=ts_matplotlib_colormap,
                    vmin=ts_color_range[0] if ts_color_range is not None else None,
                    vmax=ts_color_range[1] if ts_color_range is not None else None,
                    marker=X_Y_M,
                    alpha=alpha_selected,
                    lw=scatter_outline_width,
                    ec="black",
                    label=sheet_names_add2,
                )
                cbar_ts = fig.colorbar(
                    ax_color,
                    ax=ax,
                    orientation="vertical",
                    pad=0.02,
                    fraction=0.04,
                    extend="neither",
                )
                # Format the standard depth field without changing custom column names.
                # 標準の水深表記を整え、独自列名はそのまま表示する。
                color_label = "Depth (m)" if ts_color_by == "Depth_m" and not upload_only_color else envgeo_utils.isotope_figure_label(ts_color_by, isotope_style)
                cbar_ts.set_label(color_label, fontsize=sld_font_size_label)
                cbar_ts.ax.tick_params(labelsize=sld_font_size_tick)
                colorbar_drawn = True

            if (~color_valid).any():
                plot_notice.caption(
                    f":gray[T-S color: {(~color_valid).sum():,} filtered samples "
                    f"without {ts_color_by} values are shown in gray.]"
                )
                ax.scatter(
                    X_add[~color_valid],
                    Y_add[~color_valid],
                    s=X_Y_S,
                    c="lightgray",
                    marker=X_Y_M,
                    alpha=0.6,
                    lw=scatter_outline_width,
                    ec="black",
                    label=f"{sheet_names_add2} (no {ts_color_by})",
                )

            if show_legend:
                handles, _ = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=sld_font_size_tick)

        # -------------------------------------------------------------------------
        # Approximate σ0 reference contours / 近似σ0参照等値線
        # -------------------------------------------------------------------------
        # The grid is clipped to the valid GSW input domain.
        # グリッドはGSWの有効な入力範囲に制限する。
        _T_GSW_MIN, _T_GSW_MAX = -5.0, 45.0
        _S_GSW_MIN, _S_GSW_MAX = 0.0, 50.0
        _T_lo = max(float(lim_min_Y), _T_GSW_MIN)
        _T_hi = min(float(lim_max_Y), _T_GSW_MAX)
        _S_lo = max(float(lim_min_X), _S_GSW_MIN)
        _S_hi = min(float(lim_max_X), _S_GSW_MAX)
        # Zero disables density contours / 0は密度等値線を非表示にする。
        if contour_interval > 0 and _T_lo < _T_hi and _S_lo < _S_hi:
            tempL = np.linspace(_T_lo, _T_hi)
            salL  = np.linspace(_S_lo, _S_hi)
            Tg, Sg = np.meshgrid(tempL, salL)
            # Approximation: Practical Salinity ≈ Absolute Salinity and in-situ
            # temperature ≈ Conservative Temperature; contours are reference only.
            # 近似として実用塩分≒絶対塩分、現場水温≒保存温度を用いる参照等値線。
            sigma0_approx = gsw.sigma0(Sg, Tg)
            _s0_min = float(np.nanmin(sigma0_approx))
            _s0_max = float(np.nanmax(sigma0_approx))
            if np.isfinite(_s0_min) and np.isfinite(_s0_max) and _s0_max > _s0_min:
                _first = np.ceil(_s0_min / contour_interval) * contour_interval
                contour_levels = np.arange(
                    _first, _s0_max + contour_interval * 0.5, contour_interval
                )
                contour_levels = contour_levels[contour_levels <= _s0_max]
                if len(contour_levels) >= 1:
                    cs = ax.contour(
                        Sg, Tg, sigma0_approx,
                        colors='lightgrey', linestyles='dashed', zorder=0,
                        levels=contour_levels,
                    )
                    ax.clabel(
                        cs, fontsize=sld_font_size_tick,
                        inline=True, fmt='%.1f', colors='#999999', zorder=0,
                    )

        # -------------------------------------------------------------------------
        # Uploaded overlay / アップロードデータの重ね表示
        # -------------------------------------------------------------------------

        if not uploaded_ts.empty:
            # Match the reference scatter / 同梱点の散布図設定に合わせる。
            plot_upload_style = envgeo_user_data.reference_marker_style(uploaded_style, size=X_Y_S, marker=X_Y_M, alpha=alpha_selected, color=X_Y_C_add, outline_color="black", outline_width=scatter_outline_width)
            use_shared_colorbar = (
                (upload_only_color or plot_upload_style["color_mode"] == "Use current colorbar when possible")
                and ts_color_by != "Single color"
                and ts_color_by in uploaded_ts.columns
            )

            if use_shared_colorbar:
                uploaded_color_values = pd.to_numeric(
                    uploaded_ts[ts_color_by], errors="coerce"
                )
                uploaded_color_valid = uploaded_color_values.notna()

                if uploaded_color_valid.any():
                    uploaded_color_plot = ax.scatter(
                        uploaded_ts.loc[uploaded_color_valid, "Salinity"],
                        uploaded_ts.loc[uploaded_color_valid, "Temperature_degC"],
                        s=plot_upload_style["size"],
                        c=uploaded_color_values[uploaded_color_valid],
                        cmap=ts_matplotlib_colormap,
                        vmin=ts_color_range[0] if ts_color_range is not None else None,
                        vmax=ts_color_range[1] if ts_color_range is not None else None,
                        marker=plot_upload_style["marker"],
                        alpha=plot_upload_style["alpha"],
                        linewidths=plot_upload_style["outline_width"],
                        edgecolors=plot_upload_style["outline_color"],
                        label="Uploaded data",
                        zorder=10,
                    )
                    if not colorbar_drawn:
                        cbar_ts = fig.colorbar(
                            uploaded_color_plot,
                            ax=ax,
                            orientation="vertical",
                            pad=0.02,
                            fraction=0.04,
                            extend="neither",
                        )
                        color_label = "Depth (m)" if ts_color_by == "Depth_m" and not upload_only_color else envgeo_utils.isotope_figure_label(ts_color_by, isotope_style)
                        cbar_ts.set_label(color_label, fontsize=sld_font_size_label)
                        cbar_ts.ax.tick_params(labelsize=sld_font_size_tick)
                        colorbar_drawn = True

                if (~uploaded_color_valid).any() and (not use_shared_colorbar or show_nodata_uploaded):
                    ax.scatter(
                        uploaded_ts.loc[~uploaded_color_valid, "Salinity"],
                        uploaded_ts.loc[~uploaded_color_valid, "Temperature_degC"],
                        s=plot_upload_style["size"],
                        c="lightgray" if plot_upload_style.get("match_reference") else plot_upload_style["color"],
                        marker=plot_upload_style["marker"],
                        alpha=0.6 if plot_upload_style.get("match_reference") else plot_upload_style["alpha"],
                        linewidths=plot_upload_style["outline_width"],
                        edgecolors=plot_upload_style["outline_color"],
                        label=f"Uploaded data (no {ts_color_by})",
                        zorder=10,
                    )
                    plot_notice.caption(
                        f":gray[Uploaded overlay: {(~uploaded_color_valid).sum():,} "
                        f"samples without {ts_color_by} values use the fixed color.]"
                    )
            else:
                ax.scatter(
                    uploaded_ts["Salinity"],
                    uploaded_ts["Temperature_degC"],
                    s=plot_upload_style["size"],
                    c=plot_upload_style["color"],
                    marker=plot_upload_style["marker"],
                    alpha=plot_upload_style["alpha"],
                    linewidths=plot_upload_style["outline_width"],
                    edgecolors=plot_upload_style["outline_color"],
                    label="Uploaded data",
                    zorder=10,
                )

            if show_legend:
                handles, _ = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=sld_font_size_tick)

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
        title_head = f"{main_title}\n{main_title2}"
        title_head2 = title_head.replace('_', ' ')
        if show_figure_title:
            # Leave room between the title and plot / タイトルと図の間に余白を確保する。
            fig.suptitle(title_head2, fontsize=sld_font_size_label + 4, y=0.98)


    else:
        pass

    # =============================================================================
    # Image download / 図のダウンロード
    # =============================================================================
    # Keep the PNG in memory; no local file is written. / PNGはメモリ上だけで生成する。
    # Apply Japanese font fallback before display and export / 表示と保存前に日本語フォントを補完する。
    if not envgeo_utils.apply_japanese_font_fallback(fig):
        st.warning("A Japanese font is needed to display Japanese labels in the figure.")
    envgeo_utils.add_title_space_preserving_axes(fig)
    fn = envgeo_utils.build_figure_filename("Fig_T-S_SW", main_title2)
    img = io.BytesIO()
    fig.savefig(img, format='png')
    img.seek(0)

    st.pyplot(fig)
    if contour_interval > 0:
        st.caption(
            "Density contours: approximate σ0 reference grid "
            "(Practical Salinity ≈ Absolute Salinity; "
            "in-situ temperature ≈ Conservative Temperature). "
            "Not pointwise sample density."
        )

    btn = st.download_button(
       label="Download image",
       data=img,
       file_name=fn,
       mime="image/png")


    # =============================================================================
    # Sampling-location map / 採取地点の地図
    # =============================================================================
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
        _valid_coords_df = df1.loc[_valid_mask].copy()
        _valid_coords_df["Latitude_degN"] = _lat_num[_valid_mask].values
        _valid_coords_df["Longitude_degE"] = _lon_num[_valid_mask].values
    else:
        _valid_coords_df = df1.iloc[0:0].copy()
    _has_valid_map_coords = len(_valid_coords_df) > 0

    st.subheader('Sampling Location Map')


    # Keep map controls compact so the map remains visible after Streamlit reruns.
    # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
    with st.popover(
        "Map controls (click to open)", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
            map_mode = st.radio(
                "Map style",
                envgeo_utils.MAP_MODE_OPTIONS,
                **ts_settings.select_default("map_style_34_auto", envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
                horizontal=True,
                key="map_style_34_auto",
                help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style for the sampling-location map."),
            )
    effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)
    # Map locations and colors are independent of T–S plot settings.
    # 地図の地点と色分けはT–S図の設定とは独立している。
    st.caption("Map locations use valid coordinates and may differ from the T–S plot. "
               "Map colors follow the T–S figure; missing values use a fixed color.")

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

    # Uploaded rows may provide the only valid coordinates.
    # アップロード行だけが有効座標を持つ場合も地図を表示する。
    _has_valid_map_coords = _has_valid_map_coords or not uploaded_map_df.empty

    # -----------------------------------------------------------------------------
    # Automatic map extent / 地図範囲の自動計算
    # -----------------------------------------------------------------------------
    map_extent_sources = []
    if _has_valid_map_coords:
        map_extent_sources.append(_valid_coords_df[["Longitude_degE", "Latitude_degN"]])
    if not uploaded_map_df.empty:
        map_extent_sources.append(
            uploaded_map_df[["Longitude_degE", "Latitude_degN"]]
        )
    map_extent_df = (pd.concat(map_extent_sources, ignore_index=True) if map_extent_sources
                     else pd.DataFrame(columns=['Longitude_degE', 'Latitude_degN']))
    filter_area = st.session_state.get(envgeo_utils._uploaded_filter_state_key('ts_diagram'), {}).get('area_filter_preset')
    center_lat, center_lon, auto_zoom = envgeo_utils.sampling_map_view(map_extent_df, filter_area)
    if not map_extent_df.empty:
        auto_zoom = max(0.0, auto_zoom - 1.0)



    # -----------------------------------------------------------------------------
    # Plotly location map / Plotly採取地点地図
    # -----------------------------------------------------------------------------
    if not _has_valid_map_coords:
        st.info(
            "Map view is unavailable because the selected data contain no valid "
            "latitude/longitude coordinates."
        )
    else:
        # Apply the figure's color parameter, palette and bounds to the map.
        # 図で選択した項目・カラーマップ・範囲を地図にも適用する。
        map_uses_color = ts_color_by != "Single color" and ts_color_range is not None
        map_parameter = ts_color_by if map_uses_color else None
        map_colorscale = ([[i / 255, mcolors.to_hex(ts_matplotlib_colormap(i / 255))]
                           for i in range(256)] if map_uses_color else None)
        reference_color_df = _valid_coords_df.copy()
        fixed_reference_df = _valid_coords_df.iloc[0:0].copy()
        if upload_only_color:
            fixed_reference_df = reference_color_df
            reference_color_df = reference_color_df.iloc[0:0]
        elif map_uses_color:
            reference_color_df[map_parameter] = pd.to_numeric(reference_color_df[map_parameter], errors="coerce")
            valid_color = np.isfinite(reference_color_df[map_parameter]).fillna(False)
            fixed_reference_df = reference_color_df.loc[~valid_color]
            reference_color_df = reference_color_df.loc[valid_color]
        _hover_cols = [
            "Latitude_degN", "Longitude_degE", "d18O", "dD",
            "Salinity", "Temperature_degC", "Year", "Month", "Day",
            "Cruise", "Station", "Depth_m", "reference",
        ]
        fig_map = px.scatter_mapbox(
            reference_color_df,
            lat="Latitude_degN",
            lon="Longitude_degE",
            color=map_parameter if map_uses_color and not upload_only_color else None,
            color_continuous_scale=map_colorscale,
            hover_data={c: True for c in _hover_cols if c in reference_color_df.columns},
            opacity=0.6,
            height=500,
        )

        # Plotly Express hides legends for a single trace by default.
        # Plotly Expressの単一系列で凡例が隠れないよう明示する。
        for trace in fig_map.data:
            trace.name = "Reference data"
            trace.showlegend = bool(len(reference_color_df))

        if not map_uses_color:
            fig_map.update_traces(marker_color="blue")
        if not fixed_reference_df.empty:
            fig_map.add_trace(go.Scattermapbox(
                lat=fixed_reference_df["Latitude_degN"], lon=fixed_reference_df["Longitude_degE"],
                mode="markers", marker={"color": "blue" if upload_only_color else "#888888", "opacity": 0.6 if upload_only_color else 0.85, "size": 7},
                name="Reference data" if upload_only_color else f"Reference data (no {map_parameter})",
            ))
        map_color_label = ("Depth (m)" if map_parameter == "Depth_m" and not upload_only_color
                           else envgeo_utils.isotope_figure_label(map_parameter, isotope_style, plotly=True) if map_uses_color else "")
        if map_uses_color:
            fig_map.update_coloraxes(cmin=ts_color_range[0], cmax=ts_color_range[1])

        map_upload_style = uploaded_style
        if upload_only_color:
            map_upload_style = dict(uploaded_style, match_reference=False, color_mode="Use current colorbar when possible")

        fig_map, uploaded_map_count = envgeo_user_data.add_uploaded_map_overlay(
            fig_map,
            uploaded_map_df,
            map_upload_style,
            color_column=map_parameter,
            colorscale=map_colorscale,
            color_range=ts_color_range if map_uses_color else None,
            # Keep map locations visible even when T–S color values are missing.
            # T–Sの色分け欠損設定に関係なく、地図上の地点を表示する。
            show_nodata=True,
            match_missing_fixed=True,
            show_colorbar=map_uses_color and reference_color_df.empty,
            colorbar_title=map_color_label,
        )
        # Uploaded-only colors have their own colorbar, placed inside the map.
        # アップロード独自列のカラーバーも地図の内側に配置する。
        for trace in fig_map.data:
            if trace.name == "Uploaded data" and trace.marker.showscale:
                trace.marker.colorbar.update(
                    x=0.98, xanchor="right", y=0.5, len=0.7,
                    bgcolor="rgba(255,255,255,0.75)",
                )
        if not uploaded_df.empty:
            if uploaded_map_count:
                st.markdown(
                    f":blue[Uploaded locations: {uploaded_map_count:,} / "
                    f"{len(uploaded_df):,} plotted on the map.]"
                )
            else:
                st.caption(
                    ":gray[Uploaded locations are not shown because valid longitude "
                    "and latitude columns are unavailable.]"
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
                title=map_color_label,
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
            key="TS_plot",
            config=envgeo_utils.plotly_image_config("p34_ts_map", fig_map, {'scrollZoom': True, 'displayModeBar': True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )

    # =============================================================================
    # Filtered-data table / 絞り込みデータ表
    # =============================================================================
    missing_color_required = (
        [ts_color_by] if upload_uses_color
        and ts_color_by != 'Single color' and ts_color_by in uploaded_df.columns
        and not show_nodata_uploaded else []
    )
    st.subheader("Filtered Datasets (CSV Download)")
    envgeo_utils.display_separate_filtered_tables(
        df1, uploaded_df, ['Salinity', 'Temperature_degC'], 'ts_diagram',
        uploaded_extra_required=missing_color_required,
    )
    # -----------------------------------------------------------------------------
    # Settings export / 設定の保存
    # -----------------------------------------------------------------------------
    if not embedded_in_integrated:
        st.subheader("Save T–S settings")
        st.write("Save the current dataset selection, filters, display ranges, colors, and other plot settings as a JSON file. To restore them, use **Restore T–S settings (JSON)** in the sidebar. The original data are **not included** in the JSON.")
        st.caption('If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring the settings.')
        settings_prepared_at = datetime.now(timezone.utc)
        saved = ts_settings.make_settings(ref_data, df_original, st.session_state.get(envgeo_utils._uploaded_filter_state_key('ts_diagram'), {}), st.session_state, version, uploaded_raw)
        saved['settings_prepared_at_utc'] = settings_prepared_at.isoformat(timespec='microseconds')
        settings_filename = f"ts_settings_{settings_prepared_at.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
        st.caption('The filename uses the settings preparation time in UTC.')
        try:
            envgeo_settings_compat.record_uploaded_filename(saved, envgeo_utils.get_uploaded_filename())
            settings_json = json.dumps(saved, ensure_ascii=False, allow_nan=False, indent=2, default=lambda x: x.item())
            ts_settings.validate(json.loads(settings_json))
        except ValueError as exc:
            message = str(exc)
            if message == "The saved uploaded-data column assignments are incomplete or duplicated.":
                message = "Assign different columns for uploaded salinity and temperature before saving."
            st.warning(f"Settings cannot be saved yet: {message}")
        else:
            envgeo_settings_compat.render_settings_download("Download T–S settings (JSON)", settings_json.encode('utf-8'), settings_filename, key='ts_settings_json')


if __name__ == '__main__':
    main()

