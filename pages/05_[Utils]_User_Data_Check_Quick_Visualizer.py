#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
User Data Check & Quick Visualizer for EnvGeo-Seawater.

Upload-first 2D, 3D, and 4D exploratory plots for arbitrary user data.
CSV and Excel files remain in memory only for the current Streamlit session.
任意のユーザーアップロード表を、2D・3D・4Dで簡易可視化するページです。
CSV / Excel は現在の Streamlit セッション内だけで扱い、保存しません。

Author: Toyoho Ishimura, Kyoto University
Last updated: 2026-09-22
"""

import html
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import envgeo_user_data
import envgeo_utils
import envgeo_quick_visualizer_settings as quick_settings
import envgeo_settings_compat
from envgeo_ts_settings import fingerprint, select_default, widget_default

# =============================================================================
# Page constants and internal metadata / ページ定数と内部メタデータ
# =============================================================================
version = envgeo_utils.APP_VERSION
NO_COLOR = "No color"
PLOTLY_MARKERS = {"D": "diamond", "o": "circle", "s": "square", "^": "triangle-up", "*": "star", "X": "x"}
MAX_HOVER_COLUMNS = 30
MAX_HOVER_VALUE_LENGTH = 120

# Internal origin column — never shown to users in filters, preview, or download.
# 内部出所列 — フィルター・プレビュー・ダウンロードには表示しない。
_ORIGIN_COL = "_EnvGeoDataOrigin"
# Include the common reversible-overlap provenance keys as well. These fields
# identify internal source rows; they must not become scientific axes, preview
# columns, or downloaded user-facing fields.
# 共通の可逆的重複候補用来歴キーも含める。これらは内部の元行識別子であり、
# 科学的な軸、プレビュー列、利用者向けダウンロード列には出さない。
_INTERNAL_COLS = {
    _ORIGIN_COL,
    envgeo_utils.OVERLAP_SOURCE_COLUMN,
    envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN,
}


# =============================================================================
# Shared display and data helpers / 共通表示・データ補助処理
# =============================================================================
def render_tab_style():
    """Apply the compact card-style tab appearance.

    コンパクトなカード型タブの表示スタイルを適用します。
    """
    st.markdown(
        """
        <style>
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) {
            background-color: #e5f1ff; color: #16477d; border: 2px solid #2463a8;
            margin-top: 12px;
        }
        button[data-testid="stPopoverButton"] .stMarkdownColoredBackground {
            background-color: transparent !important;
        }
        button[data-testid="stPopoverButton"]:has(.stMarkdownColoredBackground) strong {
            color: #16477d; font-size: 1.2rem;
        }
        /* Remove style-only gaps immediately above the tabs. */
        div[data-testid="stTabs"] { margin-top: -32px; }
        div[data-baseweb="tab-list"] {
            gap: 0.25rem;
            flex-wrap: wrap;
        }
        div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(248, 249, 250, 0.95);
            color: #1f2937;
            border: 1px solid rgba(49, 51, 63, 0.22);
            border-radius: 6px 6px 0 0;
            padding: 0.35rem 0.65rem;
            min-height: 2.1rem;
            white-space: nowrap;
            font-weight: 600;
        }
        div[data-baseweb="tab-list"] button[role="tab"] p {
            margin: 0;
            color: inherit;
        }
        div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%);
            border-color: #4a90e2;
            color: #0b3e75;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(44, 49, 61, 0.96);
            color: rgba(245, 247, 250, 0.95);
            border-color: rgba(240, 244, 250, 0.26);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
            color: #e9f2ff;
            border-color: #76adff;
            box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
        }
        @media (prefers-color-scheme: dark) {
            div[data-baseweb="tab-list"] button[role="tab"] {
                background: rgba(44, 49, 61, 0.96);
                color: rgba(245, 247, 250, 0.95);
                border-color: rgba(240, 244, 250, 0.26);
            }
            div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
                background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
                color: #e9f2ff;
                border-color: #76adff;
                box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
            }
        }
        @media (max-width: 900px) {
            div[data-baseweb="tab-list"] button[role="tab"] {
                font-size: 0.86rem;
                padding: 0.30rem 0.52rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def numeric_columns(dataframe):
    """Return numeric-capable uploaded columns / 数値を一つ以上含む列を返す。"""
    excluded = {envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN} | _INTERNAL_COLS
    return [
        column for column in dataframe.columns if column not in excluded
        and pd.to_numeric(dataframe[column], errors="coerce").notna().any()
    ]


def plot_rows(dataframe, columns):
    """Coerce plotting columns / 描画対象列を数値化し有効な行だけ返す。"""
    columns = list(dict.fromkeys(columns))
    result = dataframe.loc[:, columns].copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.dropna(subset=columns)


def plot_columns(columns, color_column):
    """Include a selected color value in the fields required for drawing. / 色分けの値が必要な場合は描画必須列に加える。"""
    return list(dict.fromkeys([*columns, *([] if color_column == NO_COLOR else [color_column])]))


def plot_count_caption(dataframe, count, columns, *, geographic=False):
    """Describe mutually exclusive reasons for exclusion among candidate rows. / 候補行の重複しない除外理由と件数を説明する。"""
    valid = plot_rows(dataframe, columns)
    missing = len(dataframe) - len(valid)
    invalid_lat = 0
    if geographic:
        invalid_lat = int((~valid["Latitude_degN"].between(-90, 90)).sum())
    reasons = []
    if missing:
        missing_columns = [column for column in dict.fromkeys(columns)
                           if pd.to_numeric(dataframe[column], errors="coerce").isna().any()]
        reasons.append(f"{missing:,} missing or nonnumeric values ({', '.join(missing_columns)})")
    if invalid_lat:
        reasons.append(f"{invalid_lat:,} invalid latitude")
    suffix = f" Excluded: {'; '.join(reasons)}." if reasons else ""
    return f"Plotted: {count:,} / {len(dataframe):,} candidate rows.{suffix}"


def classify_plot_rows(dataframe, axes, color_column, style, geographic=False):
    """Return disjoint row groups and the reasons rows cannot be drawn. / 行を重複しない描画対象と除外理由に分類する。"""
    numeric = dataframe[list(dict.fromkeys(axes))].apply(pd.to_numeric, errors="coerce")
    valid_axes = numeric.notna().all(axis=1) & np.isfinite(numeric).all(axis=1)
    invalid_lat = pd.Series(False, index=dataframe.index)
    if geographic:
        invalid_lat = valid_axes & ~numeric["Latitude_degN"].between(-90, 90)
        valid_axes &= ~invalid_lat
    uploaded = dataframe[_ORIGIN_COL].eq("User-uploaded data") if _ORIGIN_COL in dataframe else pd.Series(False, index=dataframe.index)
    fixed_upload = uploaded & (style.get("color_mode") == "Fixed marker color")
    if color_column == NO_COLOR:
        valid_color = pd.Series(True, index=dataframe.index)
    else:
        values = pd.to_numeric(dataframe[color_column], errors="coerce")
        valid_color = values.notna() & np.isfinite(values)
    missing = ~valid_color & ~fixed_upload
    allow_missing = ((~uploaded & style.get("show_reference_missing_color", False)) |
                     (uploaded & style.get("show_uploaded_missing_color", False)))
    keep = valid_axes & (~missing | allow_missing)
    groups = {
        "Reference data": keep & ~uploaded & valid_color,
        "Uploaded data": keep & uploaded & valid_color & ~fixed_upload,
        "Reference (no color value)": keep & ~uploaded & missing,
        "Uploaded (no color value)": keep & uploaded & missing,
        "Uploaded data (fixed color)": keep & fixed_upload,
    }
    if color_column == NO_COLOR:
        groups["Uploaded data (fixed color)"] |= groups["Uploaded data"]
        groups["Uploaded data"] &= False
    return groups, keep, (~numeric.notna().all(axis=1) | ~np.isfinite(numeric).all(axis=1)), invalid_lat, valid_axes & missing & ~allow_missing


def quick_caption(dataframe, axes, color_column, style, geographic=False):
    groups, keep, invalid_axes, invalid_lat, hidden_color = classify_plot_rows(dataframe, axes, color_column, style, geographic)
    reasons = []
    if invalid_axes.any(): reasons.append(f"{int(invalid_axes.sum()):,} missing or invalid required axis/coordinate values")
    if invalid_lat.any(): reasons.append(f"{int(invalid_lat.sum()):,} invalid latitude")
    if hidden_color.any(): reasons.append(f"{int(hidden_color.sum()):,} hidden by missing-color display settings ({color_column})")
    missing_ref = int(groups["Reference (no color value)"].sum())
    missing_upload = int(groups["Uploaded (no color value)"].sum())
    shown_missing = f" Missing-color points shown: {missing_ref:,} reference; {missing_upload:,} uploaded." if missing_ref or missing_upload else ""
    return f"Plotted: {int(keep.sum()):,} / {len(dataframe):,} candidate rows." + shown_missing + (f" Excluded: {'; '.join(reasons)}." if reasons else "")


def add_quick_traces(figure, dataframe, axes, color_column, style, palette_label, kind, geographic=False):
    groups, keep, *_ = classify_plot_rows(dataframe, axes, color_column, style, geographic)
    color_values = pd.to_numeric(dataframe[color_column], errors="coerce") if color_column != NO_COLOR else None
    colored = (groups["Reference data"] | groups["Uploaded data"])
    color_range = color_values[colored] if color_values is not None else None
    first_color = True
    for name, mask in groups.items():
        if not mask.any(): continue
        subset = dataframe.loc[mask]
        is_colored = color_column != NO_COLOR and name in ("Reference data", "Uploaded data")
        marker = marker_settings(style, color_values[mask] if is_colored else None, color_column, palette_label)
        if name == "Reference (no color value)": marker["color"] = "#888888"
        if is_colored:
            bounds = style.get("color_range")
            marker.update(cmin=float(bounds[0] if bounds else color_range.min()),
                          cmax=float(bounds[1] if bounds else color_range.max()), showscale=first_color)
            if geographic:
                # Geographic views have no 2D x-axis title below the plot.
                marker["colorbar"]["y"] = -0.06
            first_color = False
        coords = {"x": pd.to_numeric(subset[axes[0]], errors="coerce"), "y": pd.to_numeric(subset[axes[1]], errors="coerce")}
        if kind == "3d": coords["z"] = pd.to_numeric(subset[axes[2]], errors="coerce")
        if geographic and kind == "3d": coords["x"] = _normalize_longitude(coords["x"], style.get("longitude_center", 0))
        text = rich_hover_text(subset)
        if kind == "map":
            marker.pop("line", None)
            marker["size"] = 8
            marker.pop("symbol", None)
            figure.add_trace(go.Scattermapbox(lon=coords["x"], lat=coords["y"], mode="markers", name=name, marker=marker, customdata=[[v] for v in text], hovertemplate="%{customdata[0]}<extra></extra>"))
        else:
            cls = go.Scatter3d if kind == "3d" else go.Scatter
            figure.add_trace(cls(**coords, mode="markers", name=name, marker=marker, text=text, hovertemplate="%{text}<extra></extra>"))
    return keep


def sample_rows(dataframe, maximum_rows):
    """Sample figure candidates reproducibly without changing CSV data. / CSVの元データを変えず、描画候補を再現可能な方法で抽出する。"""
    if len(dataframe) <= maximum_rows:
        return dataframe, False
    return dataframe.sample(n=maximum_rows, random_state=42), True


def marker_settings(style, color=None, color_column=None, palette_label=None):
    """Convert marker controls / 共通のマーカー設定をPlotly形式へ変換する。"""
    marker = {
        "size": max(4.0, min(32.0, math.sqrt(float(style["size"])))),
        "symbol": PLOTLY_MARKERS.get(style["marker"], "diamond"),
        "opacity": style["alpha"],
        "line": {"color": style["outline_color"], "width": style["outline_width"]},
    }
    if color is None:
        marker["color"] = style["color"]
    else:
        marker.update({
            "color": color,
            "colorscale": envgeo_utils.get_plotly_colormap(color_column, palette_label),
            "reversescale": bool(style.get("reverse_colormap", False)),
            "colorbar": {"title": {"text": color_column, "side": "top"}, "orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top", "len": 0.7, "thickness": 12},
        })
    return marker


def rich_hover_text(dataframe):
    """Build rich but bounded hover text / 多くの列を安全な長さでhoverへ表示する。

    The header line reflects each row's true data origin from the internal
    _ORIGIN_COL column (Reference data / User-uploaded data / User Excel data).
    If the column is absent the header falls back to "Filtered integrated data".

    先頭行には内部の出所列から各行の実際のデータ出所を示します。出所列が
    ない場合は「Filtered integrated data」として表示します。
    """
    excluded = {
        envgeo_utils.QUALITY_FLAG_COLUMN,
        envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
        "_Longitude_plot",
        _ORIGIN_COL,   # shown as header — not repeated as a field
    }
    # Keep the familiar oceanographic identifiers first / 海洋観測でよく使う項目を先に表示する。
    priority = [
        "Dataset", "reference", "Cruise", "Station", "Date", "Year", "Month", "Day",
        "Longitude_degE", "Latitude_degN", "Depth_m", "Temperature_degC", "Salinity",
        "d18O", "dD", "d-excess",
    ]
    available = [column for column in dataframe.columns if column not in excluded]
    ordered_columns = [column for column in priority if column in available]
    ordered_columns += [column for column in available if column not in ordered_columns]
    shown_columns = ordered_columns[:MAX_HOVER_COLUMNS]
    omitted_count = len(ordered_columns) - len(shown_columns)
    _has_origin = _ORIGIN_COL in dataframe.columns
    text = []
    for _, row in dataframe.iterrows():
        if _has_origin:
            raw = row[_ORIGIN_COL]
            header = str(raw) if not pd.isna(raw) else "Filtered integrated data"
        else:
            header = "Filtered integrated data"
        lines = [f"<b>{html.escape(header)}</b>"]
        for column in shown_columns:
            value = row[column]
            if pd.isna(value):
                continue
            if isinstance(value, (float, np.floating)):
                value_text = f"{value:.6g}"
            else:
                value_text = str(value)
            if len(value_text) > MAX_HOVER_VALUE_LENGTH:
                value_text = value_text[: MAX_HOVER_VALUE_LENGTH - 3] + "..."
            lines.append(f"{html.escape(str(column))}: {html.escape(value_text)}")
        if omitted_count:
            lines.append(f"({omitted_count} additional columns not shown)")
        text.append("<br>".join(lines))
    return text


# =============================================================================
# Cartesian plot construction / 直交座標プロットの作成
# =============================================================================
def add_regression(figure, dataframe, x_column, y_column):
    """Add a least-squares line / 描画可能な場合に最小二乗の近似直線を追加する。"""
    rows = plot_rows(dataframe, [x_column, y_column])
    if len(rows) < 2 or rows[x_column].nunique() < 2:
        st.caption(":gray[Regression line was skipped because fewer than two valid x-y points are available.]")
        return
    coefficient = np.polyfit(rows[x_column], rows[y_column], 1)
    x_line = np.linspace(rows[x_column].min(), rows[x_column].max(), 100)
    correlation = np.corrcoef(rows[x_column], rows[y_column])[0, 1]
    figure.add_trace(go.Scatter(
        x=x_line, y=np.poly1d(coefficient)(x_line), mode="lines",
        line={"color": "#222222", "width": 2}, name="Linear regression",
    ))
    figure.add_annotation(
        x=0.99, y=0.01, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
        text=f"y = {coefficient[0]:.3g}x + {coefficient[1]:.3g}; R = {correlation:.2f}; N = {len(rows):,}",
        showarrow=False, bgcolor="rgba(255,255,255,0.8)",
    )


def create_2d(dataframe, x_column, y_column, color_column, style, regression, palette_label=None):
    """Create a 2-D scatter plot / ユーザー指定軸で2次元散布図を作成する。"""
    figure = go.Figure()
    keep = add_quick_traces(figure, dataframe, [x_column, y_column], color_column, style, palette_label, "2d")
    if regression:
        add_regression(figure, dataframe.loc[keep], x_column, y_column)
    figure.update_layout(title="2D scatter plot", xaxis_title=x_column, yaxis_title=y_column, height=720, margin={"r": 30, "l": 30, "b": 130, "t": 45}, legend={"x": 0.02, "y": 0.98, "bgcolor": "rgba(255,255,255,0.75)", "font": {"color": envgeo_utils.LIGHT_FIGURE_INK}})
    return figure, int(keep.sum())


def create_3d(dataframe, x_column, y_column, z_column, color_column, style, reverse_z, palette_label=None):
    """Create 3-D/4-D scatter / 任意の3軸と任意の色変数で3D・4D図を作成する。"""
    figure = go.Figure()
    keep = add_quick_traces(figure, dataframe, [x_column, y_column, z_column], color_column, style, palette_label, "3d")
    figure.update_layout(
        title="3D / 4D scatter plot",
        legend={"x": 0.02, "y": 0.98, "bgcolor": "rgba(255,255,255,0.75)", "font": {"color": envgeo_utils.LIGHT_FIGURE_INK}},
        scene={"xaxis_title": x_column, "yaxis_title": y_column, "zaxis_title": z_column, "zaxis": {"autorange": "reversed"} if reverse_z else {}},
        height=780, margin={"r": 20, "l": 10, "b": 110, "t": 45},
    )
    return figure, int(keep.sum())


# =============================================================================
# Geographic 3D construction / 地理3D表示の作成
# =============================================================================
def _padded_range(values, minimum_span):
    """Return a stable geographic range / 短い観測線でも安定した地理範囲を返す。"""
    lower, upper = float(values.min()), float(values.max())
    centre = (lower + upper) / 2.0
    span = max(upper - lower, minimum_span)
    half_span = span * 0.56  # Add 12 % margin / データ周囲に12 %の余白を加える。
    return [centre - half_span, centre + half_span]


def _normalize_longitude(lon, center):
    """Place longitudes in a selected 360-degree frame / 選択中心の経度系へ変換する。"""
    return ((np.asarray(lon, dtype=float) - (center - 180.0)) % 360.0) + (center - 180.0)


def _coastline_with_breaks(lon, lat, center, jump_threshold=180.0):
    """Re-centre coastlines and break wrap jumps / 海岸線を中心化し折返し境界で切る。"""
    lon_wrapped = _normalize_longitude(lon, center)
    lat_array = np.asarray(lat, dtype=float)
    lon_out, lat_out = [], []
    for index, (current_lon, current_lat) in enumerate(zip(lon_wrapped, lat_array)):
        if index and (
            not np.isfinite(current_lon) or not np.isfinite(current_lat)
            or not np.isfinite(lon_wrapped[index - 1]) or not np.isfinite(lat_array[index - 1])
            or abs(current_lon - lon_wrapped[index - 1]) > jump_threshold
        ):
            lon_out.append(np.nan)
            lat_out.append(np.nan)
        lon_out.append(current_lon)
        lat_out.append(current_lat)
    return lon_out, lat_out


def _region_bounds_for_center(region_bounds, center):
    """Convert a shared preset to the selected frame / 共通海域を選択経度系へ変換する。"""
    if region_bounds is None:
        return None
    lon_min, lon_max, lat_min, lat_max = region_bounds
    if abs(lon_max - lon_min) >= 300:
        converted_lon = [center - 180.0, center + 180.0]
    else:
        converted_lon = _normalize_longitude([lon_min, lon_max], center).tolist()
        if converted_lon[0] > converted_lon[1]:
            # Keep the full frame at a wrap boundary / 折返し境界では軸を反転させず全経度系を使う。
            converted_lon = [center - 180.0, center + 180.0]
    return [converted_lon[0], converted_lon[1], float(lat_min), float(lat_max)]


def _geographic_scene(rows, region_bounds=None, longitude_center=0):
    """Build the page-04-style scene / 04ページ準拠の地理3Dシーンを作成する。"""
    # Keep short cruise tracks readable / 短い観測線が細長い立体にならないようにする。
    plot_longitude = _normalize_longitude(rows["Longitude_degE"], longitude_center)
    region_bounds = _region_bounds_for_center(region_bounds, longitude_center)
    if region_bounds is None:
        lon_range = _padded_range(plot_longitude, minimum_span=1.8)
        lat_range = _padded_range(rows["Latitude_degN"], minimum_span=1.4)
    else:
        lon_min, lon_max, lat_min, lat_max = region_bounds
        lon_range = [float(lon_min), float(lon_max)]
        lat_range = [float(lat_min), float(lat_max)]
    # Keep the coast at sea level and reserve a bottom projection plane.
    # 海岸線は海面に置き、最深部下には灰色投影用の余白を確保する。
    depth_top = min(0.0, float(rows["Depth_m"].min()))
    depth_bottom = max(float(rows["Depth_m"].max()), depth_top + 1.0)
    depth_padding = max((depth_bottom - depth_top) * 0.06, 1.0)
    depth_bottom += depth_padding

    lon_span = max(lon_range[1] - lon_range[0], 0.1)
    lat_span = max(lat_range[1] - lat_range[0], 0.1)
    mean_lat = (lat_range[0] + lat_range[1]) / 2.0
    # Use page-04 longitude correction with safe bounds for narrow uploads.
    # 04ページと同じ緯度補正を使い、狭いアップロード範囲でも見やすくする。
    x_ratio = float(np.clip((lon_span * np.cos(np.deg2rad(mean_lat))) / lat_span, 0.35, 3.0))
    global_view = lon_span >= 120.0 or lat_span >= 70.0
    # Compress depth visually for map readability / 地図として読みやすい深度比にする。
    aspectratio = {"x": x_ratio, "y": 1.0, "z": 0.5 if global_view else 0.58}
    camera = (
        {"eye": {"x": 1.2, "y": -0.8, "z": 2.2}, "center": {"x": 0, "y": 0, "z": -0.1}}
        if global_view
        else {"eye": {"x": -1.35, "y": -1.45, "z": 1.35}, "center": {"x": 0, "y": 0, "z": -0.08}}
    )
    scene = {
        "xaxis": {"title": "Longitude (degE)", "range": lon_range, "backgroundcolor": "#edf4f8", "gridcolor": "#cbd8df"},
        "yaxis": {"title": "Latitude (degN)", "range": lat_range, "backgroundcolor": "#edf4f8", "gridcolor": "#cbd8df"},
        "zaxis": {"title": "Depth (m)", "range": [depth_bottom, depth_top], "autorange": False, "backgroundcolor": "#f5f7f8", "gridcolor": "#d5dde2"},
        "aspectmode": "manual",
        "aspectratio": aspectratio,
        "camera": camera,
        "bgcolor": "#f8fbfd",
    }
    return scene, depth_top, depth_bottom


def create_geographic(
    dataframe, color_column, style, coastline, region_bounds=None,
    palette_label=None, longitude_center=0,
):
    """Create the page-04-style map-depth view / 04ページ準拠の地理3D図を作成する。"""
    columns = ["Longitude_degE", "Latitude_degN", "Depth_m"]
    _, keep, *_ = classify_plot_rows(dataframe, columns, color_column, style, geographic=True)
    rows = plot_rows(dataframe.loc[keep], columns)
    if rows.empty:
        return None, 0
    figure = go.Figure()
    rows = rows.copy()
    rows["_Longitude_plot"] = _normalize_longitude(rows["Longitude_degE"], longitude_center)
    scene, depth_top, depth_bottom = _geographic_scene(rows, region_bounds, longitude_center)
    lon_range = scene["xaxis"]["range"]
    lat_range = scene["yaxis"]["range"]
    if coastline:
        coastline_lon, coastline_lat = envgeo_utils.load_coastline_data(envgeo_utils.data_source_GLOBAL, resolution="50m")
        coast_lon = _normalize_longitude(coastline_lon, longitude_center)
        coast_lat = np.asarray(coastline_lat, dtype=float)
        in_window = (
            np.isfinite(coast_lon) & np.isfinite(coast_lat)
            & (coast_lon >= lon_range[0]) & (coast_lon <= lon_range[1])
            & (coast_lat >= lat_range[0]) & (coast_lat <= lat_range[1])
        )
        if in_window.any():
            # Draw surface and bottom coastlines without cluttering the legend.
            # 海面の青線と底面の灰色投影を描き、凡例は煩雑にしない。
            coast_lon, coast_lat = _coastline_with_breaks(coastline_lon, coastline_lat, longitude_center)
            figure.add_trace(go.Scatter3d(x=coast_lon, y=coast_lat, z=[depth_top] * len(coast_lon), mode="lines", name="Coastline (surface)", line={"color": "#2d6fa3", "width": 1.2}, hoverinfo="skip", showlegend=False))
            figure.add_trace(go.Scatter3d(x=coast_lon, y=coast_lat, z=[depth_bottom] * len(coast_lon), mode="lines", name="Coastline projection", line={"color": "#8c959b", "width": 0.7}, hoverinfo="skip", showlegend=False))
    map_style = dict(style, longitude_center=longitude_center)
    add_quick_traces(figure, dataframe, columns, color_column, map_style, palette_label, "3d", geographic=True)
    figure.update_layout(
        title="Geographic 3D view",
        legend={"x": 0.02, "y": 0.98, "bgcolor": "rgba(255,255,255,0.75)", "font": {"color": envgeo_utils.LIGHT_FIGURE_INK}},
        scene=scene,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        height=740, margin={"r": 20, "l": 10, "b": 110, "t": 45},
    )
    # White background is fixed; keep text dark in the dark theme too.
    # 白背景固定のため、ダークテーマでも文字色を濃色に固定する。
    envgeo_utils.apply_light_figure_ink(figure)
    return figure, len(rows)


# =============================================================================
# Map, overview, and export helpers / 地図・概要・出力補助処理
# =============================================================================
def _auto_map_view(dataframe):
    """Return a practical map view / データ範囲に合わせた地図中心とズームを返す。"""
    lat = pd.to_numeric(dataframe["Latitude_degN"], errors="coerce").dropna()
    lon = pd.to_numeric(dataframe["Longitude_degE"], errors="coerce").dropna()
    if lat.empty or lon.empty:
        return 36.0, 138.0, 3.5
    lat_span, lon_span = max(float(lat.max() - lat.min()), 0.1), max(float(lon.max() - lon.min()), 0.1)
    if lon_span > 100:
        return 0.0, 180.0, 1.4
    zoom = max(1.0, min(12.0, min(np.log2(360 / lon_span), np.log2(180 / lat_span)) + 0.4))
    return float(lat.mean()), float(lon.mean()), float(zoom)


def create_2d_map(dataframe, color_column, palette_label, region_label, map_mode, style=None):
    """Create a filtered 2-D map / 統合フィルタ後データの2次元地図を作成する。"""
    required = ["Longitude_degE", "Latitude_degN"]
    style = style or {"size": 64, "marker": "o", "alpha": 0.78, "outline_color": "#111111", "outline_width": 0.1, "color": "#888888"}
    groups, keep, *_ = classify_plot_rows(dataframe, required, color_column, style, geographic=True)
    if not keep.any():
        return None, 0
    display = dataframe.loc[keep].copy()
    figure = go.Figure()
    add_quick_traces(figure, dataframe, required, color_column, style, palette_label, "map", geographic=True)
    figure = envgeo_utils.apply_map_style(figure, map_mode)
    envgeo_utils.add_coastline_overlay(figure)
    _eff_05_fn, _ = envgeo_utils.resolve_map_mode(map_mode)
    if _eff_05_fn == "Coastline (offline)":
        envgeo_utils.add_graticule_overlay(figure)
    if region_label in envgeo_utils.MAP_REGION_PRESETS:
        center_lat, center_lon, zoom = envgeo_utils.map_region_view(region_label)
    else:
        center_lat, center_lon, zoom = _auto_map_view(display)
    layout_updates = {
        "height": 550,
        "mapbox": {"center": {"lat": center_lat, "lon": center_lon}, "zoom": zoom},
        "margin": {"l": 0, "r": 0, "t": 10, "b": 100},
        "legend": {"x": 0.02, "y": 0.98, "bgcolor": "rgba(255,255,255,0.75)", "font": {"color": envgeo_utils.LIGHT_FIGURE_INK}},
    }
    figure.update_layout(**layout_updates)
    return figure, len(display)


def render_overview_and_quality(dataframe, uploaded_count):
    """Show integrated counts and quality checks / 統合データ数・欠損・品質を表示する。"""
    quality_rows = envgeo_utils.get_quality_rows(dataframe)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Filtered rows", f"{len(dataframe):,}")
    metric_columns[1].metric("Uploaded rows", f"{uploaded_count:,}")
    metric_columns[2].metric("Quality-flagged rows", f"{len(quality_rows):,}")
    metric_columns[3].metric("Datasets", f"{dataframe['Dataset'].nunique() if 'Dataset' in dataframe else 0:,}")
    st.subheader("Data availability and missing values")
    availability = pd.DataFrame({
        "Available": dataframe.notna().sum(),
        "Missing": dataframe.isna().sum(),
    })
    availability["Missing (%)"] = (availability["Missing"] / max(len(dataframe), 1) * 100).round(1)
    st.dataframe(envgeo_utils.arrow_display_dataframe(availability), **envgeo_utils.stretch_width_kwargs(st.dataframe))
    envgeo_utils.render_quality_flag_criteria_note()
    if quality_rows.empty:
        st.success("No quality-flagged rows are present in the current filtered data.")
    else:
        st.warning(f"{len(quality_rows):,} filtered rows have quality flags.")
        st.dataframe(envgeo_utils.arrow_display_dataframe(quality_rows), **envgeo_utils.stretch_width_kwargs(st.dataframe))


def ensure_common_filter_columns(dataframe):
    """Add optional filter columns / 任意アップロード表にも共通フィルタ列を安全に補う。"""
    result = dataframe.copy()
    filter_columns = [
        "Dataset", "Transect", "Year", "Month", "Longitude_degE", "Latitude_degN",
        "Depth_m", "Salinity", "d18O", "Temperature_degC",
    ]
    for column in filter_columns:
        if column not in result.columns:
            result[column] = np.nan
    result["Dataset"] = result["Dataset"].fillna(envgeo_utils.UPLOADED_DATA_LABEL)
    result["Transect"] = result["Transect"].fillna("no_name")
    return result


def download_figure(figure, filename, key, help_text=None):
    """Provide a self-contained interactive Plotly HTML file.

    Plotly.js is embedded inline (include_plotlyjs=True) so the saved file
    works offline without a CDN connection.

    Plotly.jsをHTML内へ埋め込むため、保存したファイルはCDN接続なしで表示できます。
    """
    if help_text is not None:
        envgeo_utils.download_map_html_with_help(
            "Download map as HTML", envgeo_utils.figure_to_self_contained_html(figure),
            envgeo_utils.build_figure_filename(filename, extension="html"), key=key, help_text=help_text, prepared=True,
        )
        return
    envgeo_utils.render_prepared_export(
        "Download interactive HTML",
        envgeo_utils.figure_to_self_contained_html(figure),
        envgeo_utils.build_figure_filename(filename, extension="html"),
        "text/html",
        key=key,
    )


def _user_facing_df(df):
    """Drop internal metadata columns before preview or download.

    Removes _INTERNAL_COLS (e.g. _EnvGeoDataOrigin) so that users never see
    them in the preview table, download CSV, or numeric axis dropdowns.

    内部メタデータ列をプレビュー、CSV出力、数値軸候補から除外します。
    """
    return df.drop(columns=[c for c in _INTERNAL_COLS if c in df.columns])


def _mark_quick_choice(key):
    """Remember an explicit choice / 利用者による選択を記録する。"""
    st.session_state[key] = True


def _prepare_quick_z_defaults(numeric_options):
    """Apply automatic depth defaults only until explicitly chosen.

    水深列が利用可能になった際の初期値は、手動選択やJSON復元を上書きしない。
    """
    depth_available = "Depth_m" in numeric_options
    was_available = st.session_state.get("quick_visualizer_depth_available", False)
    if depth_available and not was_available and not st.session_state.get("quick_visualizer_z_explicit", False):
        st.session_state["quick_visualizer_z_axis"] = "Depth_m"
    st.session_state["quick_visualizer_depth_available"] = depth_available
    current_z = st.session_state.get("quick_visualizer_z_axis")
    if current_z not in numeric_options:
        current_z = "Depth_m" if depth_available else numeric_options[min(2, len(numeric_options) - 1)]
    if not st.session_state.get("quick_visualizer_reverse_z_explicit", False):
        st.session_state["quick_visualizer_reverse_z"] = current_z == "Depth_m"


def main():
    """Render the upload-first visualizer / アップロード優先の可視化画面を表示する。"""
    st.markdown('<style>[data-testid="stElementToolbar"] button[aria-label="Download as CSV"] '
                '{ display: none !important; }</style>', unsafe_allow_html=True)
    envgeo_utils.page_heading('User Data Check & Quick Visualizer', version)
    st.caption("Check uploaded data for quality and missing values, then explore it as 2D–4D figures. Use the other pages to compare with bundled datasets.")
    quick_settings.apply_pending()
    # Place restoration above the upload panel, as on the other pages.
    # 他ページと同様、復元欄をアップロード欄の上に置く。
    restore_slot = st.sidebar.empty()
    # Shared session upload and editable role assignment / 共通セッションの読込と列の役割設定。
    upload_controls = envgeo_user_data.sidebar_uploaded_data("quick_visualizer")
    uploaded_df = envgeo_user_data.render_upload_panel(
        "quick_visualizer",
        "Any numeric columns can be used for 2D/3D axes. Assign longitude, latitude, "
        "and depth below to enable the geographic 3D view.",
        clear_with_callback=True,
        container=upload_controls,
    )
    original_uploaded_df = uploaded_df.copy(deep=True)
    with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="quick_visualizer_load_settings"):
        quick_settings.render_settings_inspection(original_uploaded_df, version)
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df, {}, "quick_visualizer",
        optional_roles={
            "Longitude column (optional)": "Longitude_degE",
            "Latitude column (optional)": "Latitude_degN",
            "Depth column (optional)": "Depth_m",
        },
        container=upload_controls,
    )

    # Keep uploaded-marker controls independent of the current data filter.
    # アップロード用マーカー設定は、現在のData filteringとは独立して表示する。
    style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "quick_visualizer",
        marker_size_default=64,
        marker_size_min=4,
        marker_size_step=4,
        marker_shape_default="Circle",
        marker_opacity_default=0.6,
        outline_width_default=0.1,
        container=upload_controls,
    )

    _upl_to_combine = uploaded_df.copy() if not uploaded_df.empty else uploaded_df
    if not _upl_to_combine.empty:
        _upl_to_combine[_ORIGIN_COL] = "User-uploaded data"
    combined_df = envgeo_utils.combine_reference_and_uploaded_for_filtering(pd.DataFrame(), _upl_to_combine)
    combined_df = ensure_common_filter_columns(combined_df)
    if combined_df.empty:
        if st.session_state.get("quick_visualizer_upload_issue"):
            st.info("No uploaded data rows are available. Check the upload message in the sidebar.")
        else:
            st.info("To begin, upload a CSV/XLSX/XLS file using **Uploaded data overlay** in the sidebar.")
        st.download_button("Download CSV template", envgeo_utils.build_upload_template_csv(), "envgeo_seawater_upload_template.csv", "text/csv")
        return
    filter_result = envgeo_utils.sidebar_filter_and_display(
        combined_df,
        # The filter helper needs one reference profile for default ranges.
        # Upload-only mode uses the global profile but does not load its rows.
        envgeo_utils.data_source_GLOBAL,
        envgeo_utils.data_source_ENVGEO,
        envgeo_utils.data_source_AROUND_JAPAN,
        show_result_count=False,
        show_survey_area_map=False,
        prepared_downloads=True,
        record_filter_key="quick_visualizer",
        restored_filters=st.session_state.get("quick_visualizer_restored_filters"),
        restore_prefix=(f"quick_visualizer_restore::{st.session_state.get('quick_visualizer_restore_generation', 0)}"
                        if st.session_state.get("quick_visualizer_restored_filters") is not None else None),
    )
    filtered_df = filter_result[0]
    # Count uploaded rows from internal origin column; fall back to split_uploaded_rows if column absent.
    if _ORIGIN_COL in filtered_df.columns:
        _uploaded_count = int((filtered_df[_ORIGIN_COL] == "User-uploaded data").sum())
    else:
        _, _sel_upl = envgeo_utils.split_uploaded_rows(filtered_df)
        _uploaded_count = len(_sel_upl)

    numeric_options = numeric_columns(filtered_df)
    if len(numeric_options) < 2:
        st.warning("At least two numeric columns are required after filtering.")
        return
    _prepare_quick_z_defaults(numeric_options)
    # Reserve the data summary above the controls, while calculating its preview
    # after the shared maximum-row setting has been read.
    summary_container = st.container()
    st.subheader("Data overview and plots")
    # These settings are shared by the figure tabs; geographic-only controls are
    # kept beside their corresponding figure.
    with st.popover(":blue-background[**Shared figure controls (click to open)**]", **envgeo_utils.stretch_width_kwargs(st.popover)):
        st.markdown(envgeo_utils.AUTO_APPLY_NOTE)
        st.markdown("**Axes**")
        x_default = "Salinity" if "Salinity" in numeric_options else numeric_options[0]
        y_default = "d18O" if "d18O" in numeric_options else numeric_options[min(1, len(numeric_options) - 1)]
        z_default = "Depth_m" if "Depth_m" in numeric_options else numeric_options[min(2, len(numeric_options) - 1)]
        axis_left, axis_right = st.columns(2)
        with axis_left:
            x_column = st.selectbox("X axis", numeric_options, **select_default("quick_visualizer_x_axis", numeric_options.index(x_default), numeric_options), key="quick_visualizer_x_axis", help="Used by Custom 2D and 3D / 4D. The standard 2D plots use fixed axes; maps use geographic coordinates.")
            z_column = st.selectbox("Z axis", numeric_options, **select_default("quick_visualizer_z_axis", numeric_options.index(z_default), numeric_options), key="quick_visualizer_z_axis", on_change=_mark_quick_choice, args=("quick_visualizer_z_explicit",), help="Used by 3D / 4D. Geographic 3D uses depth instead.")
        with axis_right:
            y_column = st.selectbox("Y axis", numeric_options, **select_default("quick_visualizer_y_axis", numeric_options.index(y_default), numeric_options), key="quick_visualizer_y_axis", help="Used by Custom 2D and 3D / 4D. The standard 2D plots use fixed axes; maps use geographic coordinates.")
            isotope_style = st.selectbox("Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES, **select_default("quick_visualizer_isotope_label_style", 0, envgeo_utils.ISOTOPE_LABEL_STYLES), key="quick_visualizer_isotope_label_style")
        st.markdown("**Colors**")
        color_default = "Temperature_degC" if "Temperature_degC" in numeric_options else NO_COLOR
        color_options = [NO_COLOR] + numeric_options
        color_left, color_right = st.columns(2)
        with color_left:
            color_column = st.selectbox("Color / fourth dimension (optional)", color_options, **select_default("quick_visualizer_color_column", color_options.index(color_default), color_options), key="quick_visualizer_color_column")
        palette_options = envgeo_utils.get_plotly_colormap_options(None if color_column == NO_COLOR else color_column)
        with color_right:
            palette_label = st.selectbox(
                "Color palette", list(palette_options),
                **select_default("quick_visualizer_palette", list(palette_options).index(envgeo_utils.recommended_plotly_colormap_label(color_column)), list(palette_options)),
                key="quick_visualizer_palette", disabled=color_column == NO_COLOR,
                help="Applied consistently to the 2D, 3D/4D, and geographic figures.",
            )
            style["reverse_colormap"] = st.checkbox(
                "Reverse colormap", **widget_default("quick_visualizer_reverse_colormap", False), key="quick_visualizer_reverse_colormap",
                disabled=color_column == NO_COLOR,
                help="Reverse the color scale in all figures and maps.",
            )
        # Share the selected range across figures and maps.
        # 選択した色範囲を全ての図と地図で共有する。
        chosen_color_range = None
        invalid_color_range = False
        if color_column != NO_COLOR:
            values = pd.to_numeric(filtered_df[color_column], errors="coerce")
            values = values[np.isfinite(values)]
            if not values.empty:
                low, high = envgeo_utils.readable_color_range(values)
                st.markdown("Colorbar range")
                min_key = f"quick_visualizer_color_min::{color_column}"
                max_key = f"quick_visualizer_color_max::{color_column}"
                color_step, color_format = envgeo_utils.upload_color_input_format((low, high))
                left, right = st.columns(2)
                with left:
                    color_min = st.number_input("Color minimum", **widget_default(min_key, low), key=min_key, step=color_step, format=color_format)
                with right:
                    color_max = st.number_input("Color maximum", **widget_default(max_key, high), key=max_key, step=color_step, format=color_format)
                invalid_color_range = not (math.isfinite(color_min) and math.isfinite(color_max) and -1e100 <= color_min < color_max <= 1e100)
                if invalid_color_range:
                    st.warning("Color minimum must be less than color maximum. The automatic range is used until corrected; settings cannot be saved yet.")
                else:
                    chosen_color_range = [float(color_min), float(color_max)]
            else:
                st.caption("No valid values are available for the colorbar.")
        style["color_range"] = chosen_color_range
        if color_column != NO_COLOR:
            style["show_uploaded_missing_color"] = st.checkbox("Show uploaded points without color values", **widget_default("quick_upload_missing_color", True), key="quick_upload_missing_color", help="Fixed-color uploaded points are shown regardless of this option.")
        st.markdown("**Display**")
        display_left, display_right = st.columns(2)
        with display_left:
            maximum_rows = st.number_input(
                "Maximum plotted rows", min_value=100, max_value=50000, **widget_default("quick_visualizer_maximum_rows", 5000), key="quick_visualizer_maximum_rows", step=100,
                help="Each interactive figure uses at most this many filtered rows. Increase up to 50,000 when your browser can comfortably render the figure.",
            )
        with display_right:
            geographic_region = st.selectbox(
                "Map display region (2D and 3D)", ["Auto from uploaded data"] + list(envgeo_utils.MAP_REGION_PRESETS),
                **select_default("quick_visualizer_geographic_region", 0, ["Auto from uploaded data"] + list(envgeo_utils.MAP_REGION_PRESETS)), key="quick_visualizer_geographic_region",
                help="Sets the displayed longitude-latitude extent for the 2D and 3D maps; it does not filter rows.",
            )

    # Keep interactive figures responsive / インタラクティブ図の応答性を保つため表示行を制限する。
    displayed_df, sampled = sample_rows(filtered_df, int(maximum_rows))
    with summary_container:
        st.subheader("Filtered uploaded data")
        st.markdown(f":blue[{len(filtered_df):,} uploaded rows available]")
        if sampled:
            shown_uploads = int(displayed_df[_ORIGIN_COL].eq("User-uploaded data").sum()) if _ORIGIN_COL in displayed_df else 0
            st.info(
                f"Figure candidates: {len(displayed_df):,} of {len(filtered_df):,} filtered rows "
                f"(uploaded: {shown_uploads:,} / {_uploaded_count:,}). "
                f"Maximum plotted rows is {int(maximum_rows):,}. "
                "Increase the setting (up to 50,000) to plot more rows."
            )
            if shown_uploads < _uploaded_count:
                st.warning(
                    f"The upload contains more filtered rows than the figure limit: "
                    f"{_uploaded_count - shown_uploads:,} uploaded rows are not figure candidates. "
                    "The filtered CSV still contains all filtered rows."
                )
        else:
            st.markdown(
                f":blue[Figure candidates: all {len(displayed_df):,} filtered rows.] "
                f"(Maximum plotted rows: {int(maximum_rows):,}; adjustable up to 50,000)."
            )
        with st.expander("Figure candidates preview and filtered CSV", expanded=False):
            st.caption("The preview shows figure candidates. The CSV contains all filtered rows, including rows beyond the figure limit; it is the same CSV as in Data & Export.")
            envgeo_utils.render_csv_download_guidance()
            st.dataframe(
                envgeo_utils.arrow_display_dataframe(_user_facing_df(displayed_df)),
                **envgeo_utils.stretch_width_kwargs(st.dataframe),
            )
            quality_rows = envgeo_utils.get_quality_rows(filtered_df)
            st.caption(f"Quality-flagged rows: {len(quality_rows):,} / {len(filtered_df):,}. See Overview & Quality for details.")
            envgeo_utils.render_prepared_export("Download filtered uploaded data (CSV)", _user_facing_df(filtered_df).to_csv(index=False).encode("utf-8-sig"), "envgeo_seawater_filtered_uploaded_data.csv", "text/csv", key="quick_visualizer_preview_csv")

    # Use shared Streamlit-version-compatible tabs / 対応Streamlit版共通のタブ表示を使う。
    render_tab_style()
    envgeo_utils.render_card_tab_style()
    tab_overview, tab_explore, tab_3d, tab_map_2d, tab_map_3d, tab_data = st.tabs([
        "✅ Overview & Quality", "📈 2D Explore", "🧊 3D / 4D", "🗺️ 2D Map", "🌍 3D Map", "🗂️ Data & Export"
    ])
    with tab_overview:
        render_overview_and_quality(_user_facing_df(filtered_df), _uploaded_count)
    with tab_explore:
        st.subheader("2D Explore")
        plot_mode = st.segmented_control(
            "2D quick plot", ["Custom 2D", "Salinity-d18O", "Temperature-Salinity"], **widget_default("quick_visualizer_2d_mode", "Custom 2D"), key="quick_visualizer_2d_mode"
        )
        with st.popover("Figure controls", **envgeo_utils.stretch_width_kwargs(st.popover)):
            show_regression = st.checkbox("Show 2D linear regression", **widget_default("quick_visualizer_regression", False), key="quick_visualizer_regression")
        if plot_mode == "Salinity-d18O":
            x_plot, y_plot = "Salinity", "d18O"
        elif plot_mode == "Temperature-Salinity":
            x_plot, y_plot = "Salinity", "Temperature_degC"
        else:
            x_plot, y_plot = x_column, y_column
        if x_plot not in displayed_df.columns or y_plot not in displayed_df.columns:
            st.info(f"{plot_mode} requires {x_plot} and {y_plot}.")
        else:
            figure, count = create_2d(displayed_df, x_plot, y_plot, color_column, style, show_regression, palette_label)
            envgeo_utils.apply_plotly_isotope_labels(figure, isotope_style)
            st.markdown(f":blue[{quick_caption(displayed_df, [x_plot, y_plot], color_column, style)}]")
            if count == 0:
                st.info("No points can be plotted. Check the selected axes and the missing-color display settings in Shared figure controls.")
            st.plotly_chart(figure, config={"modeBarButtonsToRemove": ["toImage"]}, **envgeo_utils.stretch_width_kwargs(st.plotly_chart))
            envgeo_utils.render_prepared_plotly_image(figure, key="quick_visualizer_2d")
            download_figure(figure, "integrated_data_2d", "quick_visualizer_download_2d")
    with tab_3d:
        st.subheader("3D / 4D")
        with st.popover("Figure controls", **envgeo_utils.stretch_width_kwargs(st.popover)):
            reverse_z = st.checkbox("Reverse Z axis", **widget_default("quick_visualizer_reverse_z", "Depth_m" in z_column), key="quick_visualizer_reverse_z", on_change=_mark_quick_choice, args=("quick_visualizer_reverse_z_explicit",))
        figure, count = create_3d(displayed_df, x_column, y_column, z_column, color_column, style, reverse_z, palette_label)
        envgeo_utils.apply_plotly_isotope_labels(figure, isotope_style)
        st.markdown(f":blue[{quick_caption(displayed_df, [x_column, y_column, z_column], color_column, style)}]")
        if count == 0:
            st.info("No points can be plotted. Check the selected axes and the missing-color display settings in Shared figure controls.")
        st.caption(
            "3D camera controls: drag to rotate. Use the Plotly toolbar at the upper "
            "right to switch rotation, pan, zoom, or reset the camera. Modifier keys "
            "(Shift, Control, or Command) can change drag behavior; details vary by "
            "browser and operating system."
        )
        st.plotly_chart(figure, config={"modeBarButtonsToRemove": ["toImage"]}, **envgeo_utils.stretch_width_kwargs(st.plotly_chart))
        envgeo_utils.render_prepared_plotly_image(figure, key="quick_visualizer_3d")
        download_figure(figure, "integrated_data_3d_4d", "quick_visualizer_download_3d")
    with tab_map_2d:
        st.subheader("2D Map")
        with st.popover("Map controls (click to open)", **envgeo_utils.stretch_width_kwargs(st.popover)):
            map_mode = st.radio(
                "Map style", envgeo_utils.MAP_MODE_OPTIONS,
                **select_default("quick_visualizer_map_style", envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS), horizontal=True,
                key="quick_visualizer_map_style",
                help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style."),
            )
        _eff_05 = envgeo_utils.display_effective_map_style(map_mode)
        map_columns = ["Longitude_degE", "Latitude_degN"]
        if not set(map_columns).issubset(displayed_df.columns):
            st.info("Plotted: 0 / " + f"{len(displayed_df):,} candidate rows. Assign longitude and latitude columns to enable the 2D map.")
        else:
            map_figure, map_count = create_2d_map(displayed_df, color_column, palette_label, geographic_region, _eff_05, style)
            st.markdown(f":blue[{quick_caption(displayed_df, map_columns, color_column, style, geographic=True)}]")
            st.caption("Plotted counts eligible locations, including those outside the current map view.")
            if map_figure is None:
                st.info("No locations can be plotted. Check the longitude and latitude columns and the missing-color display settings in Shared figure controls.")
        if set(map_columns).issubset(displayed_df.columns) and map_figure is not None:
            envgeo_utils.apply_plotly_isotope_labels(map_figure, isotope_style)
            # Enable map zoom with the mouse wheel / マウスホイールで地図をズームする。
            st.plotly_chart(
                map_figure,
                config={"scrollZoom": True, "displayModeBar": True, "modeBarButtonsToRemove": ["toImage"]},
                **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
            )
            envgeo_utils.render_prepared_plotly_image(map_figure, key="quick_visualizer_map")
            download_figure(map_figure, "integrated_data_map", "quick_visualizer_download_map", help_text=envgeo_utils.MAP_HTML_HELP)
    with tab_map_3d:
        st.subheader("3D Map (Geographic 3D)")
        with st.popover("Figure controls", **envgeo_utils.stretch_width_kwargs(st.popover)):
            show_coastline = st.checkbox("Show coastline in geographic 3D view", **widget_default("quick_visualizer_show_coastline", True), key="quick_visualizer_show_coastline")
            center_option = st.radio(
                "Map longitude center", ["Atlantic (0°)", "Pacific (180°)"], **select_default("quick_visualizer_longitude_center", 0, ["Atlantic (0°)", "Pacific (180°)"]), key="quick_visualizer_longitude_center", horizontal=True,
                help="Pacific-centred mode places the dateline near the center of the map for a continuous view of the Pacific.",
            )
        # Geographic 3-D needs assigned longitude, latitude, and depth columns.
        # 地理3Dには経度・緯度・深度の列割当が必要である。
        required = {"Longitude_degE", "Latitude_degN", "Depth_m"}
        if not required.issubset(displayed_df.columns):
            st.info(f"Plotted: 0 / {len(displayed_df):,} candidate rows. Assign longitude, latitude, and depth columns in ‘Uploaded data columns’ to enable this view.")
        else:
            try:
                region_bounds = (
                    envgeo_utils.MAP_REGION_PRESETS[geographic_region]["bounds"]
                    if geographic_region in envgeo_utils.MAP_REGION_PRESETS
                    else None
                )
                figure, count = create_geographic(
                    displayed_df,
                    color_column,
                    style,
                    show_coastline,
                    region_bounds,
                    palette_label,
                    180 if center_option.startswith("Pacific") else 0,
                )
            except Exception as exc:
                st.warning(f"Geographic 3D view could not be created: {exc}")
            else:
                plotted_note = quick_caption(
                    displayed_df, ["Longitude_degE", "Latitude_degN", "Depth_m"], color_column, style, geographic=True,
                )
                st.markdown(f":blue[{plotted_note}]")
                st.caption("Plotted counts eligible locations, including those outside the current map view.")
                if count == 0:
                    st.info("No locations can be plotted. Check the longitude, latitude and depth columns and the missing-color display settings in Shared figure controls.")
                else:
                    envgeo_utils.apply_plotly_isotope_labels(figure, isotope_style)
                    st.caption(
                        "3D camera controls: drag to rotate. Use the Plotly toolbar at the upper "
                        "right to switch rotation, pan, zoom, or reset the camera. Modifier keys "
                        "(Shift, Control, or Command) can change drag behavior; details vary by "
                        "browser and operating system."
                    )
                    st.plotly_chart(figure, config={"modeBarButtonsToRemove": ["toImage"]}, **envgeo_utils.stretch_width_kwargs(st.plotly_chart))
                    envgeo_utils.render_prepared_plotly_image(figure, key="quick_visualizer_geographic")
                    download_figure(figure, "integrated_data_geographic_3d", "quick_visualizer_download_geographic", help_text=envgeo_utils.COASTLINE_HTML_HELP)
    with tab_data:
        st.subheader("Filtered uploaded dataset")
        st.caption("The table and CSV contain all filtered rows; figures use at most the configured maximum number of rows. This is the same CSV as in the preview above.")
        envgeo_utils.render_csv_download_guidance()
        st.dataframe(envgeo_utils.arrow_display_dataframe(_user_facing_df(filtered_df)), **envgeo_utils.stretch_width_kwargs(st.dataframe))
        envgeo_utils.render_prepared_export("Download filtered uploaded data (CSV)", _user_facing_df(filtered_df).to_csv(index=False).encode("utf-8-sig"), "envgeo_seawater_filtered_uploaded_data.csv", "text/csv", key="quick_visualizer_download_filtered")


    # Save configuration only; the original upload stays outside the JSON.
    # 設定だけを保存し、元のアップロードデータはJSONに含めない。
    st.subheader("Save Quick Visualizer settings")
    st.write("Save the filters, column assignments and figure settings as JSON. The original data are **not included**.")
    st.caption("Keep the **original CSV or Excel file** for restoring these settings. The filename uses the settings preparation time in UTC.")
    try:
        if invalid_color_range:
            raise ValueError("Enter a valid color range before saving.")
        mapping = {role: st.session_state[f"quick_visualizer_uploaded_column_{role}"]
                   for role in ("Longitude_degE", "Latitude_degN", "Depth_m")}
        marker_fields = {"color_mode": "color_mode", "color": "marker_color", "shape": "marker_shape",
                         "size": "marker_size", "outline_width": "outline_width",
                         "opacity": "marker_opacity", "outline_color": "outline_color"}
        marker = {name: st.session_state[f"quick_visualizer_uploaded_{suffix}"]
                  for name, suffix in marker_fields.items()}
        upload = {"fingerprint": fingerprint(original_uploaded_df), "mapping": mapping, "marker": marker}
        display = {"x_column": x_column, "y_column": y_column, "z_column": z_column,
                   "color_column": color_column, "colormap": palette_label,
                   "color_range": chosen_color_range,
                   "reverse_colormap": style["reverse_colormap"],
                   "show_uploaded_missing_color": style.get("show_uploaded_missing_color", True),
                   "isotope_style": isotope_style, "maximum_rows": int(maximum_rows),
                   "geographic_region": geographic_region, "plot_mode": plot_mode,
                   "regression": show_regression, "reverse_z": reverse_z, "map_style": map_mode,
                   "show_coastline": show_coastline, "longitude_center": center_option}
        snapshot = quick_settings.make_snapshot(upload,
            st.session_state.get(envgeo_utils._uploaded_filter_state_key("quick_visualizer"), {}),
            display, version)
        prepared = datetime.now(timezone.utc)
        snapshot["settings_prepared_at_utc"] = prepared.isoformat(timespec="microseconds")
        snapshot["code_sha256"] = quick_settings.code_fingerprints()
        envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
        data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2,
                          default=lambda value: value.item()).encode("utf-8")
        quick_settings.validate(json.loads(data))
    except (ValueError, TypeError, OverflowError, KeyError) as exc:
        st.warning(f"Settings cannot be saved yet: {exc}")
    else:
        filename = f"quick_visualizer_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
        envgeo_settings_compat.render_settings_download("Download Quick Visualizer settings (JSON)",
                                                       data, filename, key="quick_visualizer_settings_json")


if __name__ == "__main__":
    main()
