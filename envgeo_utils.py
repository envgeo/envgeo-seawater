#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utility functions for EnvGeo-Seawater.

This module keeps common app behavior in one place: dataset choices, version
metadata, data loading, quality normalization, d-excess calculation, map
styling, and reusable Streamlit table display.

EnvGeo-Seawater 共通処理モジュールです。
データセット選択肢、バージョン情報、データ読み込み、品質チェック、
d-excess 計算、地図表示設定、共通テーブル表示をここに集約します。

Maintainer: Toyoho Ishimura, Kyoto University
"""

# =============================================================================
# Version metadata / バージョン情報
# =============================================================================
APP_VERSION = "1.3.7.dev0"
APP_VERSION_DATE = "2026-12-28"
APP_VERSION_LABEL = APP_VERSION

# Backward-compatible alias used by older pages.
# 既存ページとの互換性を保つため、従来の version 変数も残します。
version = APP_VERSION


def page_heading(title, page_version, *, level=2):
    """Render a page heading with a quieter version label. / ページの見出しと控えめなバージョン表示を描く。"""
    from html import escape
    st.markdown(
        f'{"#" * level} {escape(title)} <span style="font-size:0.55em; font-weight:normal">({escape(str(page_version))})</span>',
        unsafe_allow_html=True,
    )


def format_year_filter_range(year_min, year_max):
    """Describe the selected year range or unavailable years. / 図題や報告用に選択年範囲または年不明を表記する。"""
    if st.session_state.get("_envgeo_year_filter_unavailable", False):
        return "Unknown"
    return f"{year_min}-{year_max}"

# =============================================================================
# Shared UI labels / 共通UIラベル
# =============================================================================
FIGURE_CONTROLS_LABEL = "Figure controls"
FIGURE_SCALE_SETTINGS_LABEL = "Figure scale settings"
MAP_DISPLAY_SETTINGS_LABEL = "Map display settings"
MAP_HTML_HELP = (
    "Online background map tiles require an internet connection in the saved HTML. "
    "Any coastline overlay included in the figure can be displayed offline."
)
COASTLINE_HTML_HELP = "Any coastline shown is included in the saved HTML; no online background map tiles are used."
SAFARI_PNG_NOTICE = (
    "On macOS Safari, PNG exports of WebGL figures may omit points or lines. "
    "This can affect 2D scatter plots with more than 1,000 points and 3D figures. "
    "If this happens, use Google Chrome or another browser to save the PNG."
)


def hide_direct_table_csv_downloads(table_key_prefix=None):
    """Require Prepare for CSV exports. / 表の操作を残し、CSV保存には準備を求める。"""
    scope = f'[class*="st-key-{table_key_prefix}"] ' if table_key_prefix else ""
    st.markdown(
        f'<style>{scope}[data-testid="stElementToolbar"] button[aria-label="Download as CSV"] '
        '{ display: none !important; }</style>',
        unsafe_allow_html=True,
    )


def render_prepared_export(label, data, file_name, mime, *, key, help=None,
                           preparation_key=None, ready=True, is_current=None):
    """Prepare an export after current widget changes have reached the server.

    The modal prevents changing settings between preparing and downloading.
    """
    prepare = st.button(label.replace("Download", "Prepare", 1), key=preparation_key or key,
                        help=help, disabled=not ready)
    if prepare and ready and (is_current is None or is_current()):
        @st.dialog("Download prepared file")
        def show_prepared_export():
            if is_current is not None and not is_current():
                st.info("Close this dialog and prepare a CSV for the updated table.")
                return
            st.caption("The file reflects the current settings. Close this dialog before changing settings.")
            st.download_button(label, data, file_name, mime, key=f"{key}_prepared", on_click="ignore")
        show_prepared_export()


def render_prepared_plotly_image(figure, *, key, package_factory=None, is_current=None):
    """Prepare a fresh Plotly figure with an explicit PNG button."""
    label = "Prepare section package (ZIP)" if package_factory else "Prepare image (PNG)"
    if st.button(label, key=f"{key}_prepare_png") and (is_current is None or is_current()):
        import base64
        import binascii
        from pathlib import Path
        from uuid import uuid4

        import streamlit.components.v1 as components
        from plotly.offline import get_plotlyjs

        # Each preparation owns its result, including fragment reruns.
        export_key = f"{key}_png_{uuid4().hex}"
        prepare_png = components.declare_component(
            "envgeo_png", path=str(Path(__file__).with_name("png_export"))
        )

        @st.dialog("Save prepared image", width="large")
        def show_prepared_image():
            if is_current is not None and not is_current():
                st.info("Close this dialog and prepare a package for the current section.")
                return
            st.warning(SAFARI_PNG_NOTICE)
            if package_factory:
                st.caption("Prepare PNG to save the section as currently drawn. Close this dialog before changing page settings.")
            else:
                st.caption("Adjust the figure if needed, choose Prepare PNG, then Download PNG. Close this dialog before changing page settings.")
            preview = st.empty()
            with preview:
                encoded = prepare_png(
                    library=get_plotlyjs(), figure=figure.to_json(),
                    height=int(figure.layout.height or 450), fixed=package_factory is not None, key=export_key,
                )
            if encoded:
                try:
                    png = base64.b64decode(encoded, validate=True)
                    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError
                except (ValueError, TypeError, binascii.Error):
                    st.error("Invalid PNG. Close this dialog and prepare the image again.")
                    return
                preview.empty()
                st.download_button(
                    "Download PNG", png, build_figure_filename(key), "image/png",
                    key=f"{export_key}_download", on_click="ignore",
                )
                if package_factory:
                    try:
                        data, filename = package_factory(png)
                    except ValueError as exc:
                        st.warning(f"Section package could not be prepared: {exc}")
                    else:
                        if is_current is None or is_current():
                            with st.container(key="vertical_section_zip_download"):
                                st.download_button(
                                    "Download section package (ZIP)", data, filename,
                                    "application/zip", key=f"{export_key}_zip", on_click="ignore",
                                )
                st.image(png)
        show_prepared_image()


def download_map_html_with_help(label, data, file_name, key, help_text=MAP_HTML_HELP, prepared=False):
    """Place a visible help control beside a map HTML download button. / 地図HTMLの保存ボタンの横にヘルプを表示する。"""
    download_col, help_col, _ = st.columns([3.3, 0.5, 8.2], gap="small", vertical_alignment="center")
    with download_col:
        download = render_prepared_export if prepared else st.download_button
        download(label, data, file_name, "text/html", key=key)
    with help_col:
        st.caption("\u200b", help=help_text)
CUSTOM_PLOT_SETTINGS_LABEL = "Custom plot settings"
DATA_RANGE_SETTINGS_LABEL = "Data range settings"
DATA_FILTERING_LABEL = "Data filtering"
MANUAL_FILTER_APPLY_NOTE = (
    ":red[Change filters, then click **Apply settings** above or below.]"
)
AUTO_APPLY_NOTE = ":blue[Changes in this section are applied automatically.]"
AUTO_APPLY_SCROLL_NOTE = f"{AUTO_APPLY_NOTE} :blue[Scroll to see all settings.]"
MAP_AREA_HELP_TEXT = "Map center, extent, colormap, and figure settings can be adjusted in the sidebar."
AREA_FILTER_MANUAL = "Manual / full data range"
AREA_FILTER_HELP_TEXT = (
    "Choose a preset to set the initial longitude and latitude range, "
    "then fine-tune the sliders if needed."
)
COLOR_PARAMETER_HELP_TEXT = (
    "Choose the variable used to color the plotted points or map markers."
)
COLORBAR_RANGE_HELP_TEXT = (
    "Set the displayed color range. Values outside the range use the end colors."
)
BACKGROUND_DATA_HELP_TEXT = (
    "Show the unfiltered dataset behind the currently filtered data for context."
)
MAP_STYLE_HELP_TEXT = (
    "Choose the background map style for the sampling-location map."
)
REGRESSION_HELP_TEXT = (
    "Add a simple least-squares regression line for quick visual reference."
)



import os
import socket
import time
import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache

import pandas as pd


def readable_color_range(values):
    """Round color limits outward and widen constant data / 色範囲を外側に丸め、定数なら広げる。"""
    numeric = pd.to_numeric(values, errors='coerce').replace([float('inf'), float('-inf')], float('nan')).dropna()
    if numeric.empty:
        return 0.0, 1.0
    low, high = float(numeric.min()), float(numeric.max())
    if low == high:
        margin = abs(low) * 0.05 if low else 0.01
        low, high = low - margin, high + margin
    span = high - low
    if not math.isfinite(span) or span <= 0:
        return low, high
    digits = max(2, min(324, 1 - math.floor(math.log10(span))))
    with localcontext() as context:
        context.prec = 750
        quantum = Decimal(1).scaleb(-digits)
        lower = Decimal(str(low)).quantize(quantum, rounding=ROUND_FLOOR)
        upper = Decimal(str(high)).quantize(quantum, rounding=ROUND_CEILING)
    return float(lower), float(upper)


def upload_color_input_format(color_range):
    """Choose precision for uploaded values / アップロード値に合わせて入力精度を決める。"""
    span = float(color_range[1]) - float(color_range[0])
    if not math.isfinite(span) or span <= 0:
        return 0.01, "%.2f"
    exponent = math.floor(math.log10(span)) - 1
    digits = max(max(0, -Decimal(str(value)).normalize().as_tuple().exponent)
                 for value in color_range)
    exponent = min(exponent, -2, -digits)
    step = 10.0 ** max(exponent, -300)
    return (step, "%.6e") if exponent < -12 else (step, f"%.{-exponent}f")
import streamlit as st
import numpy as np
import inspect
import math
import re
import unicodedata
from pathlib import Path
import envgeo_assets  # CWD-independent bundled-asset resolver
from datetime import datetime

import warnings # for M1/M2 Mac
# Shapely の内部計算（intersects, intersection, buffer等）から出る
# すべての RuntimeWarning を一括で非表示にする
warnings.filterwarnings("ignore", category=RuntimeWarning, module="shapely")
warnings.filterwarnings("ignore", message="invalid value encountered in") # メッセージ指定でも念押し


# =============================================================================
# Pandas compatibility / Pandas互換性設定
# =============================================================================


def fit_region_and_uploaded_locations(lon_bounds, lat_bounds, current_center, uploads):
    """Fit the current region and valid upload coordinates in a supported longitude frame. / 選択範囲と有効なアップロード地点を地図内に収める。"""
    lon = pd.to_numeric(uploads.get("Longitude_degE", pd.Series(dtype=float)), errors="coerce")
    lat = pd.to_numeric(uploads.get("Latitude_degN", pd.Series(dtype=float)), errors="coerce")
    valid = (np.isfinite(lon) & np.isfinite(lat) & lon.between(-180, 180) & lat.between(-90, 90)).fillna(False)
    if not valid.any():
        return None
    lon, lat = lon[valid].to_numpy(), lat[valid].to_numpy()
    west, east = map(float, lon_bounds)
    width = east - west
    candidates = []
    for center in (current_center, 180 if current_center == 0 else 0):
        domain_min, domain_max = center - 180, center + 180
        start = ((west - domain_min) % 360) + domain_min
        if width >= 360 or start + width > domain_max + 1e-8:
            left, right = domain_min, domain_max
        else:
            upload_lons = ((lon - domain_min) % 360) + domain_min
            left = min(start, float(upload_lons.min()))
            right = max(start + width, float(upload_lons.max()))
            margin = max(1.0, (right - left) * 0.03)
            left = max(domain_min, math.floor(left - margin))
            right = min(domain_max, math.ceil(right + margin))
        candidates.append((right - left, center, (int(left), int(right))))
    _, center, longitude = min(candidates, key=lambda item: item[0])
    south = min(float(lat_bounds[0]), float(lat.min()))
    north = max(float(lat_bounds[1]), float(lat.max()))
    margin = max(1.0, (north - south) * 0.03)
    latitude = (max(-90, math.floor(south - margin)), min(90, math.ceil(north + margin)))
    return center, longitude, latitude


def sampling_map_view(coordinates, region=None):
    """Fit locations and, when selected, the complete region across the dateline."""
    lon = pd.to_numeric(coordinates['Longitude_degE'], errors='coerce')
    lat = pd.to_numeric(coordinates['Latitude_degN'], errors='coerce')
    valid = lon.between(-180, 180) & lat.between(-90, 90)
    bounds = MAP_REGION_PRESETS.get(region, {}).get('bounds')
    if not valid.any() and bounds is None:
        return 36.0, 138.0, 4.0

    # The largest empty arc is excluded, leaving the shortest data extent.
    # 経度の最大空白区間を除き、地点を含む最短の範囲を求める。
    longitudes = np.mod(lon[valid].to_numpy(dtype=float), 360.0)
    if bounds is not None:
        west, east, south, north = bounds
        region_span = min(360.0, east - west)
        longitudes = np.r_[longitudes, west % 360.0, east % 360.0]
    longitudes = np.sort(longitudes)
    gaps = np.diff(np.r_[longitudes, longitudes[0] + 360.0])
    if bounds is not None and region_span < 360.0:
        # The excluded empty arc must not cross the interior of the region.
        midpoints = np.mod(longitudes + gaps / 2.0 - west, 360.0)
        gaps_for_choice = np.where(midpoints >= region_span, gaps, -1.0)
    else:
        gaps_for_choice = gaps
    gap_index = int(np.argmax(gaps_for_choice))
    start = longitudes[(gap_index + 1) % len(longitudes)]
    lon_span = 360.0 if bounds is not None and region_span >= 360.0 else 360.0 - float(gaps[gap_index])
    if lon_span == 360.0:
        start = 180.0
    center_lon = float((start + lon_span / 2.0 + 180.0) % 360.0 - 180.0)

    # Fit latitude in the Mercator projection used by the interactive map.
    # インタラクティブ地図のメルカトル投影上で緯度範囲を収める。
    latitude = lat[valid].to_numpy(dtype=float)
    if bounds is not None:
        latitude = np.r_[latitude, south, north]
    latitude = np.clip(latitude, -85.0511, 85.0511)
    mercator_y = np.degrees(np.arcsinh(np.tan(np.radians(latitude))))
    center_y = (float(mercator_y.min()) + float(mercator_y.max())) / 2.0
    center_lat = float(np.degrees(np.arctan(np.sinh(np.radians(center_y)))))
    lat_span = float(np.ptp(mercator_y))
    zoom_lon = math.log2((500.0 * 360.0) / (max(lon_span, 0.1) * 256.0))
    zoom_lat = math.log2((500.0 * 360.0) / (max(lat_span, 0.1) * 256.0))
    # Extra margin improves context and leaves room for the map colorbar.
    # 地図の背景とカラーバーのため、表示範囲に余白を持たせる。
    return center_lat, center_lon, max(1.0, min(15.0, min(zoom_lon, zoom_lat) - 1.4))


def _major_version(version_text):
    """Return the leading numeric component of a package version."""
    match = re.match(r"(\d+)", str(version_text))
    return int(match.group(1)) if match else 0


def configure_pandas_compatibility():
    """Enable future Pandas behavior only where the options are still needed.

    Pandas 3 uses these behaviors by default and warns when the former opt-in
    options are set. Pandas 2 still benefits from explicitly enabling them.
    """
    if _major_version(pd.__version__) < 3:
        pd.options.mode.copy_on_write = True
        pd.set_option("future.no_silent_downcasting", True)


# =============================================================================
# Streamlit display compatibility / Streamlit表示互換性
# =============================================================================
def stretch_width_kwargs(widget):
    """Return full-width arguments compatible with old and new Streamlit APIs.

    Streamlitの版に応じた、横幅いっぱいに表示する引数を返す。

    Use ``width="stretch"`` when the widget exposes that API. Otherwise, pass
    ``use_container_width=True``. Inspection handles widgets such as ``dataframe``
    whose older API already had a numeric ``width`` argument.
    """
    width_parameter = inspect.signature(widget).parameters.get("width")
    supports_stretch = width_parameter is not None and (
        "Width" in str(width_parameter.annotation)
        or width_parameter.default in {"stretch", "content"}
    )
    if supports_stretch:
        return {"width": "stretch"}
    return {"use_container_width": True}


def arrow_display_dataframe(df):
    """Return an Arrow-safe copy for Streamlit table display.

    Uploaded station, sample, or cruise identifiers commonly mix numeric and
    text values in one spreadsheet column (for example ``14`` and ``14_5``).
    PyArrow cannot serialize that mixed object column as a single type.  This
    helper converts only object columns in a display copy to pandas strings;
    the original dataframe remains unchanged for downloads and calculations.
    """
    display_df = df.copy()
    for column in display_df.columns:
        if pd.api.types.is_object_dtype(display_df[column]):
            display_df[column] = display_df[column].astype("string")
    return display_df


# =============================================================================
# Shared card-tab styling / 共通カード型タブのスタイル設定
# =============================================================================
def render_card_tab_style():
    """Render shared blue card-style tabs across the Seawater interface.

    Streamlitの版をまたいで、共通の青いカード型タブを表示する。

    Streamlit 1.63 changed tabs from BaseWeb controls to React Aria controls.
    Keep both selector families here so public pages retain the same appearance
    across the supported Streamlit range.
    """
    tab_css = """
        <style>
        div[data-baseweb="tab-list"] { gap: 0.25rem; flex-wrap: wrap; }
        div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(248, 249, 250, 0.95); color: #1f2937;
            border: 1px solid rgba(49, 51, 63, 0.22); border-radius: 6px 6px 0 0;
            padding: 0.35rem 0.65rem; min-height: 2.1rem; white-space: nowrap;
            font-weight: 600;
        }
        div[data-baseweb="tab-list"] button[role="tab"] p { margin: 0; color: inherit; }
        div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%);
            border-color: #4a90e2; color: #0b3e75;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(44, 49, 61, 0.96); color: rgba(245, 247, 250, 0.95);
            border-color: rgba(240, 244, 250, 0.26);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
            color: #e9f2ff; border-color: #76adff;
            box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
        }
        @media (prefers-color-scheme: dark) {
            div[data-baseweb="tab-list"] button[role="tab"] {
                background: rgba(44, 49, 61, 0.96); color: rgba(245, 247, 250, 0.95);
                border-color: rgba(240, 244, 250, 0.26);
            }
            div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
                background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
                color: #e9f2ff; border-color: #76adff;
                box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
            }
        }
        @media (max-width: 900px) {
            div[data-baseweb="tab-list"] button[role="tab"] { font-size: 0.86rem; padding: 0.30rem 0.52rem; }
        }
        /* Streamlit 1.63 uses data-baseweb="tab" directly.  Keep the
           role selector above for older Streamlit releases, then apply this
           more specific override for current releases. */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.25rem !important;
            flex-wrap: wrap !important;
            border-bottom: 1px solid rgba(49, 51, 63, 0.18) !important;
        }
        [data-testid="stTabs"] [data-baseweb="tab"],
        [data-testid="stTabs"] button[role="tab"] {
            background-color: rgba(248, 249, 250, 0.95) !important;
            background-image: none !important;
            color: #1f2937 !important;
            border: 1px solid rgba(49, 51, 63, 0.22) !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 0.35rem 0.65rem !important;
            min-height: 2.1rem !important;
            white-space: nowrap !important;
            font-weight: 600 !important;
        }
        [data-testid="stTabs"] [data-baseweb="tab"] p,
        [data-testid="stTabs"] button[role="tab"] p { color: inherit !important; }
        [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background-color: #ddeaff !important;
            background-image: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%) !important;
            border-color: #4a90e2 !important;
            border-bottom-color: #ddeaff !important;
            color: #0b3e75 !important;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35) !important;
        }
        @media (prefers-color-scheme: dark) {
            [data-testid="stTabs"] [data-baseweb="tab"],
            [data-testid="stTabs"] button[role="tab"] {
                background-color: rgba(44, 49, 61, 0.96) !important;
                color: rgba(245, 247, 250, 0.95) !important;
                border-color: rgba(240, 244, 250, 0.26) !important;
            }
            [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
            [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
                background-color: #1a314a !important;
                background-image: linear-gradient(180deg, #204061 0%, #1a314a 100%) !important;
                color: #e9f2ff !important;
                border-color: #76adff !important;
            }
        }
        /* Streamlit may render the tab buttons and its primary-colour
           highlight outside the expected wrapper.  These global selectors
           intentionally override that 1.63 structure as well. */
        [data-baseweb="tab"] {
            background-color: rgba(248, 249, 250, 0.95) !important;
            background-image: none !important;
            color: #1f2937 !important;
            border: 1px solid rgba(49, 51, 63, 0.22) !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 0.35rem 0.65rem !important;
            min-height: 2.1rem !important;
            font-weight: 600 !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #ddeaff !important;
            background-image: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%) !important;
            border-color: #4a90e2 !important;
            color: #0b3e75 !important;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35) !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
            background-color: transparent !important;
        }
        /* Streamlit 1.63+: tabs are React Aria controls, not BaseWeb tabs.
           The selected state is expressed by data-selected, and the default
           red/primary underline is a nested SelectionIndicator element. */
        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.25rem !important;
            flex-wrap: wrap !important;
            border-bottom: 1px solid rgba(49, 51, 63, 0.18) !important;
            padding-bottom: 0 !important;
        }
        [data-testid="stTabs"] [role="tablist"]::after {
            background-color: transparent !important;
            height: 0 !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] {
            height: auto !important;
            min-height: 2.1rem !important;
            padding: 0.35rem 0.65rem !important;
            background: rgba(248, 249, 250, 0.95) !important;
            color: #1f2937 !important;
            border: 1px solid rgba(49, 51, 63, 0.22) !important;
            border-radius: 6px 6px 0 0 !important;
            font-weight: 600 !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] p {
            margin: 0 !important;
            color: inherit !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator {
            height: 0 !important;
            background-color: transparent !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"][data-selected] {
            background: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%) !important;
            border-color: #4a90e2 !important;
            color: #0b3e75 !important;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35) !important;
        }
        @media (prefers-color-scheme: dark) {
            [data-testid="stTabs"] [data-testid="stTab"] {
                background: rgba(44, 49, 61, 0.96) !important;
                color: rgba(245, 247, 250, 0.95) !important;
                border-color: rgba(240, 244, 250, 0.26) !important;
            }
            [data-testid="stTabs"] [data-testid="stTab"][data-selected] {
                background: linear-gradient(180deg, #204061 0%, #1a314a 100%) !important;
                color: #e9f2ff !important;
                border-color: #76adff !important;
            }
        }
        </style>
        """
    # Page-wide Markdown CSS works in both supported Streamlit lines, whereas st.html()
    # may isolate the style node from sibling elements in newer releases.
    st.markdown(tab_css, unsafe_allow_html=True)


# =============================================================================
# Responsive container helper / 可変幅コンテナ補助
# =============================================================================
def bounded_container(max_width=850):
    """Return a container capped on desktop and fluid on narrow screens.

    Streamlit 1.63 accepts an integer container width and automatically caps it
    to the parent width. Older supported versions fall back to a normal
    container.

    PCでは指定幅を上限とし、狭い画面では親幅まで縮むコンテナを返します。
    """
    if "width" in inspect.signature(st.container).parameters:
        return st.container(width=max_width)
    return st.container()


configure_pandas_compatibility()



# =============================================================================
# Common filename helpers / ファイル名の共通整形
# =============================================================================


def safe_filename_text(value, fallback="figure", max_length=180):
    """Convert figure titles and filter labels to safe ASCII filename text.

    図タイトルやフィルタ条件の文字列を、保存用ファイル名として安全な形に整えます。
    """
    text = "" if value is None else str(value).strip()
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9._+=()-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")

    if not text:
        text = fallback

    return text[:max_length]


def build_figure_filename(prefix, subtitle=None, extension="png"):
    """Build a consistent download filename for figures.

    各ページの図保存ファイル名を、同じルールで作成します。
    """
    safe_prefix = safe_filename_text(prefix, fallback="figure")
    safe_extension = safe_filename_text(str(extension).lstrip("."), fallback="png").lower()

    stem = safe_prefix
    if subtitle is not None and str(subtitle).strip() != "":
        stem += f"_{safe_filename_text(subtitle, fallback='selection')}"
    if safe_extension in {"html", "png", "jpg", "jpeg", "svg", "webp"}:
        stem += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return f"{stem}.{safe_extension}"


def plotly_image_config(prefix, figure, options):
    """Keep the camera filename stable on selection reruns of the same plot."""
    state_key = f"_camera_export_{prefix}"
    signature = hash(figure.to_json())
    previous = st.session_state.get(state_key)
    if previous is None or previous[0] != signature:
        previous = (signature, build_figure_filename(prefix).removesuffix(".png"))
        st.session_state[state_key] = previous
    return {**options, "toImageButtonOptions": {"filename": previous[1]}}




# =============================================================================
# Dataset definitions and upload helpers / データセット定義とアップロード補助
# =============================================================================

# -------------------------------------------------------------------
# Data-source selector labels / データソース選択ラベル
# -------------------------------------------------------------------

data_source_ENVGEO       = "EnvGeo [ECS–Japan Sea]"
data_source_AROUND_JAPAN = "EnvGeo + Around Japan"
data_source_GLOBAL       = "EnvGeo + Global"


DATA_SOURCES = [
    data_source_ENVGEO,
    data_source_AROUND_JAPAN,
    data_source_GLOBAL,
]

# =============================================================================
# Data attribution and citations / データ出典と引用表示
# =============================================================================

# -------------------------------------------------------------------
# EnvGeo core dataset / EnvGeo中核データセット
# -------------------------------------------------------------------
# The selector uses the short EnvGeo label.  The primary publication remains
# visible separately so that the dataset identity never replaces its citation.
# 選択肢は短いEnvGeo表記にし、原典引用は別途明示して保持する。
refs_ENVGEO = (
    ':blue[EnvGeo Dataset:] Seawater isotope measurements analyzed under standardized analytical procedures '
    'by T. Ishimura (EnvGeo Laboratory). Planned expansion: the Pacific coast of Japan and the broader northwestern Pacific. '
    ':blue[Primary reference:] Kodama et al. (2024).'
)

# -------------------------------------------------------------------
# EnvGeo Dataset + Around Japan / EnvGeo Datasetと日本周辺比較データ
# -------------------------------------------------------------------
# The current EnvGeo core is represented by the cited Kodama et al. (2024)
# collection. Additional laboratory datasets will be added only after
# publication and provenance recording. Around Japan contains external
# regional reference data for comparison.
# 現在のEnvGeo中核は引用を伴うKodama et al. (2024)コレクションであり、
# 研究室データの追加は公表と来歴記録の後に行う。Around Japanは比較用の
# 外部地域参照データである。
refs_AROUND_JAPAN = (
    ':blue[Includes:] EnvGeo Dataset [ECS–Japan Sea] and cited regional reference datasets. '
    ':blue[References:] Kodama et al. (2024), Yamamoto et al. (2001), Sakamoto et al. (2019), '
    'Kodaira et al. (2016), Horikawa et al. (2023), Wakita et al. (2023).'
)

# -------------------------------------------------------------------
# Global data / 全球データ
# -------------------------------------------------------------------
refs_GLOBAL = (
    ':blue[Includes:] EnvGeo Dataset [ECS–Japan Sea], cited regional references, NASA GISS, '
    'CoralHydro2k, and CISE-LOCEAN V6. '
    ':blue[References:] Kodama et al. (2024), Yamamoto et al. (2001), Sakamoto et al. (2019), '
    'Kodaira et al. (2016), Horikawa et al. (2023), Wakita et al. (2023), and Sakamoto et al. (2022). '
    ':blue[Integrated with:] NASA GISS Global Seawater d18O Database (Jan 23, 2025), '
    'CoralHydro2k d18O Database (Atwood et al., 2026; v1.0.0), and '
    'CISE-LOCEAN V6 (SEANOE; file 133142).'
)


# =============================================================================
# Upload data schema and session keys / アップロードデータの列構成とセッションキー
# =============================================================================
STANDARD_UPLOAD_COLUMNS = [
    "Dataset",
    "reference",
    "Cruise",
    "Station",
    "Year",
    "Month",
    "Day",
    "Longitude_degE",
    "Latitude_degN",
    "Depth_m",
    "Temperature_degC",
    "Salinity",
    "d18O",
    "dD",
]

UPLOADED_DATA_LABEL = "Uploaded data"
UPLOADED_SOURCE_DATASET_COLUMN = "Uploaded source Dataset"
USER_EXCEL_DATA_LABEL = "User Excel data"
UPLOAD_NUMERIC_COLUMNS = [
    "Longitude_degE",
    "Latitude_degN",
    "Depth_m",
    "Temperature_degC",
    "Salinity",
    "d18O",
    "dD",
]
UPLOAD_SESSION_DATA_KEY = "envgeo_uploaded_data"
UPLOAD_SESSION_FILENAME_KEY = "envgeo_uploaded_filename"
LOCAL_USER_DATA_PATH_ENV = "ENVGEO_LOCAL_USER_DATA_PATH"
LOCAL_USER_DATA_DISABLE_ENV = "ENVGEO_DISABLE_LOCAL_USER_DATA"
DEFAULT_LOCAL_USER_DATA_PATH = envgeo_assets.asset_path("local_data/user_data.xlsx", required=False)
INTEGRATED_EMBEDDED_PAGE_KEY = "envgeo_integrated_embedded_page"


# -------------------------------------------------------------------
# Upload-column aliases / アップロード列名の別名
# -------------------------------------------------------------------
UPLOAD_COLUMN_ALIASES = {
    "Year": ["year"],
    "Day": ["day"],
    "Month": [
        "month",
        "sampling_month",
        "sample_month",
        "月",
    ],
    "Longitude_degE": [
        "longitude_dege",
        "longitude",
        "long",
        "lon",
        "x",
        "east_longitude",
        "longitude_e",
        "経度",
        "東経",
    ],
    "Latitude_degN": [
        "latitude_degn",
        "latitude",
        "lat",
        "y",
        "north_latitude",
        "latitude_n",
        "緯度",
        "北緯",
    ],
    "Depth_m": [
        "depth_m",
        "depth",
        "water_depth",
        "waterdepth",
        "sample_depth",
        "sampledepth",
        "depthmeter",
        "水深",
        "水深_m",
    ],
    "Temperature_degC": [
        "temperature_degc",
        "temperature",
        "temp",
        "temp_c",
        "temperature_c",
        "t",
        "水温",
        "水温_c",
    ],
    "Salinity": [
        "salinity",
        "sal",
        "psu",
        "s",
        "塩分",
    ],
    "d18O": [
        "d18o",
        "delta18o",
        "delta_18o",
        "o18",
        "δ18o",
        "δ18O",
    ],
    "dD": [
        "dd",
        "d2h",
        "delta_d",
        "d_h",
        "deuterium",
        "δd",
        "δD",
    ],
    "d-excess": [
        "d-excess",
        "dexcess",
        "d_excess",
        "d excess",
    ],
}


# =============================================================================
# Uploaded-column normalization / アップロード列名の標準化
# =============================================================================
def _normalize_column_label(label):
    """
    Normalize a column label for alias matching.

    列名の別名判定に使うため、空白・記号・大文字小文字の違いを吸収します。
    """
    text = str(label).strip()
    text = text.replace("δ", "delta")
    text = text.replace("Δ", "delta")
    text = text.replace("‰", "")
    normalized_chars = []
    for char in text.lower():
        if char.isalnum():
            normalized_chars.append(char)
        else:
            normalized_chars.append("_")
    normalized = "_".join(part for part in "".join(normalized_chars).split("_") if part)
    return normalized


def standardize_uploaded_column_names(df):
    """
    Rename common uploaded-data column aliases to EnvGeo-Seawater standard names.

    アップロードデータでよく使われる列名の別名を、EnvGeo-Seawaterの標準列名へ
    自動的に変換します。既に標準列がある場合は、その列を優先します。
    """
    df = df.copy()
    rename_map = {}
    previous_renames = df.attrs.get("standardized_column_renames", {})
    ambiguous_columns = df.attrs.get("uploaded_column_ambiguities", {}).copy()
    normalized_columns = [(column, _normalize_column_label(column)) for column in df.columns]
    claimed_columns = set()

    for standard_column, aliases in UPLOAD_COLUMN_ALIASES.items():
        normalized_aliases = {_normalize_column_label(standard_column)}
        normalized_aliases.update(_normalize_column_label(alias) for alias in aliases)
        candidates = [
            column for column, normalized in normalized_columns
            if normalized in normalized_aliases and column not in claimed_columns
        ]
        if len(candidates) > 1 and standard_column not in ambiguous_columns:
            # Preserve the original candidates through later revalidation.
            # 再検証でも元の候補列を残す。
            first = df[candidates[0]].astype(object)
            ambiguous_columns[standard_column] = {
                "columns": candidates,
                "values_differ": any(not first.equals(df[column].astype(object)) for column in candidates[1:]),
            }
        if standard_column in df.columns or len(candidates) != 1:
            continue
        source = candidates[0]
        rename_map[source] = standard_column
        claimed_columns.add(source)

    df = df.rename(columns=rename_map)
    df.attrs["standardized_column_renames"] = {**previous_renames, **rename_map}
    df.attrs["uploaded_column_ambiguities"] = ambiguous_columns
    return df


# =============================================================================
# Uploaded and local data reading / アップロード・ローカルデータの読込
# =============================================================================
def read_uploaded_table(uploaded_file, sheet_name=0):
    """Read an uploaded CSV or Excel table without saving it to disk. / アップロードされたCSVやExcelをディスクに保存せず読み込む。"""
    suffix = Path(getattr(uploaded_file, "name", "")).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file, sheet_name=sheet_name)
    raise ValueError("Unsupported file type. Upload a CSV, XLSX, or XLS file.")


def resolve_local_user_data_path(environ=None, default_path=None):
    """Return the configured optional local user-data path.

    ``ENVGEO_LOCAL_USER_DATA_PATH`` may point to a CSV, XLSX, or XLS file. If
    it is unset, ``local_data/user_data.xlsx`` is used only when that file
    exists. Relative environment paths are resolved from the application root.
    """
    environ = os.environ if environ is None else environ
    disabled = str(environ.get(LOCAL_USER_DATA_DISABLE_ENV, "")).strip().lower()
    if disabled in {"1", "true", "yes", "on"}:
        return None
    app_root = Path(__file__).resolve().parent
    configured = str(environ.get(LOCAL_USER_DATA_PATH_ENV, "")).strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else app_root / path

    path = Path(default_path) if default_path is not None else DEFAULT_LOCAL_USER_DATA_PATH
    return path if path.exists() else None


def read_local_user_table(path):
    """Read an optional local CSV or Excel table without modifying it."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Local user-data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Local user data must be a CSV, XLSX, or XLS file.")


def load_local_user_data(path, dataset_label=USER_EXCEL_DATA_LABEL):
    """Load local user data and assign its dataset category explicitly."""
    prepared = prepare_uploaded_data(read_local_user_table(path))
    prepared["Dataset"] = dataset_label
    return prepared


# =============================================================================
# Upload template generation / アップロード用テンプレート作成
# =============================================================================
def build_upload_template_csv():
    """Return a small seawater upload template for spreadsheet applications."""
    template = pd.DataFrame(
        [
            {
                "Dataset": UPLOADED_DATA_LABEL,
                "reference": "Your reference",
                "Cruise": "Cruise ID",
                "Station": "Station ID",
                "Year": 2026,
                "Month": 1,
                "Day": 1,
                "Longitude_degE": 135.0,
                "Latitude_degN": 35.0,
                "Depth_m": 10.0,
                "Temperature_degC": 20.0,
                "Salinity": 34.5,
                "d18O": 0.0,
                "dD": 0.0,
            }
        ],
        columns=STANDARD_UPLOAD_COLUMNS,
    )
    return template.to_csv(index=False).encode("utf-8-sig")


MAP_REGION_AUTO = "Auto from filtered data"
MAP_REGION_PRESETS = {
    "Japan and surrounding area": {
        "bounds": (120.0, 155.0, 20.0, 50.0),
        "description_ja": "日本周辺を広めに表示します。",
    },
    "ECS - Japan Sea": {
        "bounds": (120.0, 145.0, 20.0, 47.0),
        "description_ja": "東シナ海から日本海を中心に表示します。",
    },
    "East China Sea": {
        "bounds": (118.0, 132.0, 23.0, 34.0),
        "description_ja": "東シナ海を中心に表示します。",
    },
    "Sea of Japan": {
        "bounds": (127.0, 143.0, 34.0, 48.0),
        "description_ja": "日本海を中心に表示します。",
    },
    "Kuroshio region": {
        "bounds": (120.0, 150.0, 20.0, 38.0),
        "description_ja": "黒潮および黒潮続流の西部域を表示します。",
    },
    "Oyashio region": {
        "bounds": (140.0, 165.0, 35.0, 55.0),
        "description_ja": "親潮から亜寒帯西部北太平洋を表示します。",
    },
    "Okhotsk Sea": {
        "bounds": (135.0, 165.0, 43.0, 62.0),
        "description_ja": "オホーツク海周辺を表示します。",
    },
    "Bering Sea": {
        # 198.0 は -180..180 表記での -162.0 (162W) を 0..360 側に伸ばした
        # 表現。実際の抽出は (lon >= 160E) OR (lon <= -162W) の OR 条件で
        # 行うため、北大西洋など無関係な海域が緯度だけで混入しない。
        # 198.0 is -162.0 (162W) expressed on the 0..360 side. The actual
        # row filter applies an OR condition — (lon >= 160E) OR
        # (lon <= -162W) — so unrelated basins like the North Atlantic are
        # not swept in by latitude alone.
        "bounds": (160.0, 198.0, 51.0, 66.0),
        "description_ja": "ベーリング海周辺（東経160度以東または西経162度以西、北緯51-66度）を表示します。",
    },
    "North Pacific": {
        "bounds": (120.0, 240.0, 0.0, 65.0),
        "description_ja": "日本から北太平洋東部までを表示します。",
    },
    "Western North Pacific": {
        "bounds": (115.0, 180.0, 0.0, 65.0),
        "description_ja": "日本周辺から西部北太平洋を表示します。",
    },
    "Tropical Pacific": {
        "bounds": (120.0, 290.0, -25.0, 25.0),
        "description_ja": "熱帯太平洋を広く表示します。",
    },
    "Equatorial Pacific": {
        "bounds": (120.0, 290.0, -10.0, 10.0),
        "description_ja": "赤道太平洋を中心に表示します。",
    },
    "South Pacific": {
        "bounds": (140.0, 290.0, -60.0, 0.0),
        "description_ja": "南太平洋を広く表示します。",
    },
    "Indo-Pacific": {
        "bounds": (20.0, 290.0, -45.0, 35.0),
        "description_ja": "インド洋から太平洋を広く表示します。",
    },
    "Indian Ocean": {
        "bounds": (20.0, 120.0, -45.0, 30.0),
        "description_ja": "インド洋全域を表示します。",
    },
    "Arabian Sea": {
        "bounds": (45.0, 80.0, 5.0, 30.0),
        "description_ja": "アラビア海を中心に表示します。",
    },
    "Bay of Bengal": {
        "bounds": (78.0, 100.0, 5.0, 25.0),
        "description_ja": "ベンガル湾を中心に表示します。",
    },
    "North Atlantic": {
        "bounds": (-85.0, 20.0, 0.0, 70.0),
        "description_ja": "北大西洋を広く表示します。",
    },
    "South Atlantic": {
        "bounds": (-70.0, 25.0, -60.0, 5.0),
        "description_ja": "南大西洋を広く表示します。",
    },
    "Equatorial Atlantic": {
        "bounds": (-60.0, 15.0, -15.0, 15.0),
        "description_ja": "赤道大西洋を中心に表示します。",
    },
    "Mediterranean Sea": {
        "bounds": (-6.0, 37.0, 30.0, 46.0),
        "description_ja": "地中海を中心に表示します。",
    },
    "Arctic Ocean": {
        "bounds": (-180.0, 180.0, 65.0, 90.0),
        "description_ja": "北極海を全球経度で表示します。",
    },
    "Nordic Seas": {
        "bounds": (-25.0, 25.0, 60.0, 82.0),
        "description_ja": "グリーンランド海・ノルウェー海周辺を表示します。",
    },
    "Southern Ocean": {
        "bounds": (-180.0, 180.0, -80.0, -40.0),
        "description_ja": "南大洋を全球経度で表示します。",
    },
    "Antarctic margin": {
        "bounds": (-180.0, 180.0, -78.0, -55.0),
        "description_ja": "南極周辺の海域を表示します。",
    },
    "Southern Ocean - Atlantic sector": {
        "bounds": (-70.0, 20.0, -80.0, -40.0),
        "description_ja": "南大洋の大西洋セクターを表示します。",
    },
    "Southern Ocean - Indian sector": {
        "bounds": (20.0, 150.0, -80.0, -40.0),
        "description_ja": "南大洋のインド洋セクターを表示します。",
    },
    "Southern Ocean - Pacific sector": {
        "bounds": (150.0, 290.0, -80.0, -40.0),
        "description_ja": "南大洋の太平洋セクターを表示します。",
    },
    "Global": {
        "bounds": (-180.0, 180.0, -90.0, 90.0),
        "description_ja": "全球を表示します。",
    },
}


# =============================================================================
# Map region presets / 地図表示海域プリセット
# =============================================================================
def map_region_view(region_label):
    """
    Return map center and approximate zoom for a named lon/lat region preset.

    地図表示用の海域プリセット名から、中心座標と概略ズームを返します。
    Bounds are stored as (lon_min, lon_max, lat_min, lat_max).
    """
    preset = MAP_REGION_PRESETS[region_label]
    lon_min, lon_max, lat_min, lat_max = preset["bounds"]
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    if center_lon > 180:
        center_lon -= 360
    elif center_lon < -180:
        center_lon += 360

    lon_span = max(lon_max - lon_min, 0.1)
    lat_span = max(lat_max - lat_min, 0.1)
    zoom_lon = math.log2((1200 * 360) / (lon_span * 256))
    zoom_lat = math.log2((700 * 180) / (lat_span * 256))
    zoom = max(1, min(15, min(zoom_lon, zoom_lat) - 0.8))

    if lon_span >= 300:
        center_lon = 0.0
        zoom = 1.0 if lat_span > 40 else 1.8

    return center_lat, center_lon, zoom


def area_filter_bounds(region_label, lon_min, lon_max, lat_min, lat_max):
    """
    Return slider-friendly lon/lat bounds for a Data filtering area preset.

    Data filtering 用のエリアプリセットを、現在のデータ範囲に合わせて
    Longitude / Latitude スライダーの初期値として使える範囲に変換します。
    """
    lon_min = float(lon_min)
    lon_max = float(lon_max)
    lat_min = float(lat_min)
    lat_max = float(lat_max)

    if region_label == AREA_FILTER_MANUAL or region_label not in MAP_REGION_PRESETS:
        return lon_min, lon_max, lat_min, lat_max

    preset_lon_min, preset_lon_max, preset_lat_min, preset_lat_max = (
        MAP_REGION_PRESETS[region_label]["bounds"]
    )

    # Match the preset longitude frame to the dataset when possible.
    # 可能な範囲で、プリセット経度をデータ側の経度表現に合わせます。
    if lon_min >= 0 and lon_max > 180:
        if preset_lon_min < 0:
            preset_lon_min += 360
        if preset_lon_max < 0:
            preset_lon_max += 360
    elif lon_min < 0 and lon_max <= 180:
        if preset_lon_min > 180:
            preset_lon_min -= 360
        if preset_lon_max > 180:
            preset_lon_max -= 360

    preset_crosses_dateline = preset_lon_min > preset_lon_max
    if preset_crosses_dateline:
        selected_lon_min, selected_lon_max = lon_min, lon_max
    else:
        selected_lon_min = max(lon_min, float(preset_lon_min))
        selected_lon_max = min(lon_max, float(preset_lon_max))
        if selected_lon_min >= selected_lon_max:
            selected_lon_min, selected_lon_max = lon_min, lon_max

    selected_lat_min = max(lat_min, float(preset_lat_min))
    selected_lat_max = min(lat_max, float(preset_lat_max))
    if selected_lat_min >= selected_lat_max:
        selected_lat_min, selected_lat_max = lat_min, lat_max

    return selected_lon_min, selected_lon_max, selected_lat_min, selected_lat_max


# =============================================================================
# Longitude and dateline handling / 経度・日付変更線の処理
# =============================================================================
def normalize_longitude_deg(lon):
    """
    経度を -180..180 と 0..360 のどちらの表記で受け取っても、
    [-180, 180) の正準表現へ正規化する共通ヘルパー。

    Normalize longitude value(s) into the canonical [-180, 180) range,
    regardless of whether the input uses the -180..180 or 0..360
    convention. Works with a plain number, a numpy array, or a pandas
    Series (preserving its index), so the same helper can normalize both
    an area-filter preset's scalar bounds and a DataFrame's
    Longitude_degE column before comparing them.
    """
    lon_numeric = lon.astype(float) if hasattr(lon, "astype") else float(lon)
    # Preserve values already in the canonical range; arithmetic on these
    # values can introduce a visible floating-point artifact in CSV exports.
    # 正規範囲内は計算せず元の数値を保つ。180°は従来どおり−180°へ統一する。
    with np.errstate(invalid="ignore"):
        wrapped = ((lon_numeric + 180.0) % 360.0) - 180.0
    in_range = (lon_numeric >= -180.0) & (lon_numeric < 180.0)
    if isinstance(lon_numeric, pd.Series):
        return lon_numeric.where(in_range, wrapped)
    if np.isscalar(lon_numeric):
        return lon_numeric if in_range else wrapped
    return np.where(in_range, lon_numeric, wrapped)


def region_preset_crosses_dateline(region_label):
    """
    指定したエリアプリセットの経度範囲が日付変更線(180度/-180度)を
    またぐかどうかを返す。

    Return whether a named MAP_REGION_PRESETS entry's longitude span
    crosses the antimeridian. Such presets are stored with lon_max > 180
    (e.g. Bering Sea's 198.0 stands for -162.0) to signal that their real
    extent wraps past 180/-180, and must be matched with an OR condition
    rather than a simple min/max range.
    """
    if region_label not in MAP_REGION_PRESETS:
        return False
    _, lon_max, _, _ = MAP_REGION_PRESETS[region_label]["bounds"]
    return lon_max > 180.0


def region_preset_longitude_mask(lon_values, region_label):
    """
    エリアプリセットの経度範囲に基づく行マスクを返す。

    日付変更線をまたぐプリセット（例: Bering Sea）は、単一の
    Longitude range スライダーでは表現できないため、東側の弧
    (経度 >= 東端) OR 西側の弧 (経度 <= 西端) の OR 条件で判定する。
    normalize_longitude_deg() で正規化してから比較するため、データが
    -180..180 と 0..360 のどちらの表記でも正しく同じ海域を抽出できる。
    日付変更線をまたがない通常のプリセットは、単純な範囲判定のまま
    (既存のスライダー挙動を変えない)。

    Return a boolean mask selecting rows inside an area-filter preset's
    longitude span. Presets that cross the antimeridian (e.g. Bering Sea)
    cannot be expressed by a single Longitude range slider, so they are
    matched with an OR condition — the eastern arm (lon >= east bound) OR
    the western arm (lon <= west bound) — after normalizing both the data
    and the preset bounds with normalize_longitude_deg(), so the same
    real-world sea area is extracted whether the data uses -180..180 or
    0..360 longitude. Ordinary (non-crossing) presets keep the simple
    min/max range check, matching the existing slider-based behavior.
    """
    lon_norm = normalize_longitude_deg(pd.to_numeric(lon_values, errors="coerce"))

    if region_label not in MAP_REGION_PRESETS:
        return pd.Series(True, index=lon_norm.index) if hasattr(lon_norm, "index") else np.ones_like(lon_norm, dtype=bool)

    lon_min, lon_max, _, _ = MAP_REGION_PRESETS[region_label]["bounds"]

    # Measure eastward from the western edge; this also handles 180° endpoints
    # and full-longitude presets without treating +180° as -180° twice.
    # 西端から東向きの距離で判定し、180度の端点と全球経度も正しく扱う。
    span = lon_max - lon_min
    if span >= 360:
        return pd.notna(lon_norm)
    distance = (lon_norm - normalize_longitude_deg(lon_min)) % 360.0
    return distance <= span + 1e-9


# =============================================================================
# Quality control and isotope calculations / 品質管理と同位体計算
# =============================================================================
QUALITY_FLAG_COLUMN = "Quality_Flags"
QUALITY_ORIGINAL_VALUE_COLUMN = "Quality_Original_Values"

QUALITY_VALUE_RULES = {
    "Depth_m": {
        "valid_range": (0, None),
        "flag": "Depth_m outside valid range; converted to NaN",
        "description_ja": "水深が0 m未満の場合は不適切値としてNaNに変換します。",
    },
    "Temperature_degC": {
        "valid_range": (-5, 45),
        "flag": "Temperature_degC outside valid range; converted to NaN",
        "description_ja": "水温が-5から45 degCの範囲外の場合はNaNに変換します。",
    },
    "Salinity": {
        "valid_range": (0, 50),
        "flag": "Salinity outside valid range; converted to NaN",
        "description_ja": "塩分が0から50の範囲外の場合はNaNに変換します。",
    },
}


def quality_flag_criteria_text():
    """
    Return compact quality-flag criteria for UI footnotes.

    品質フラグの判定基準を、ページ下部に置ける短い注記として返します。
    """
    return (
        "Quality flags: invalid values are converted to NaN "
        "(Depth_m < 0, Temperature_degC outside -5 to 45, Salinity outside 0 to 50). "
        "Out-of-range or non-finite coordinates are retained and flagged; unreadable "
        "numeric values are recorded in quality details. For uploads, infinite isotope values "
        "and invalid years are treated as missing. Invalid month or day numbers are flagged."
    )


def render_quality_flag_criteria_note():
    """
    Render a small Streamlit note explaining quality flag criteria.

    Sidebar-filtered datasetなどの下に置くための小さな注記です。
    """
    st.caption(quality_flag_criteria_text())


def normalize_quality_values(df):
    """
    Convert known invalid or sentinel values to NaN while preserving the
    original values in quality-report columns.

    既知の不適切値・欠損コードをNaNに変換し、元の値と理由を
    `Quality_Flags` と `Quality_Original_Values` に残します。
    これにより、可視化では異常値を除きつつ、元データ精査用の
    手がかりを失わないようにします。
    """
    df = df.copy()
    df[QUALITY_FLAG_COLUMN] = ""
    df[QUALITY_ORIGINAL_VALUE_COLUMN] = ""

    empty_series = pd.Series(index=df.index, dtype="float64")
    quality_rules = {
        "Depth_m": (
            df.get("Depth_m", empty_series) < 0,
            QUALITY_VALUE_RULES["Depth_m"]["flag"],
        ),
        "Temperature_degC": (
            ~df.get("Temperature_degC", empty_series).between(-5, 45)
            & df.get("Temperature_degC", empty_series).notna(),
            QUALITY_VALUE_RULES["Temperature_degC"]["flag"],
        ),
        "Salinity": (
            ~df.get("Salinity", empty_series).between(0, 50)
            & df.get("Salinity", empty_series).notna(),
            QUALITY_VALUE_RULES["Salinity"]["flag"],
        ),
    }

    for col, (mask, message) in quality_rules.items():
        if col not in df.columns:
            continue

        mask = mask.fillna(False)
        if not mask.any():
            continue

        original_values = df.loc[mask, col].astype(str)
        additions = message + " (original=" + original_values + ")"
        existing_flags = df.loc[mask, QUALITY_FLAG_COLUMN].astype(str)
        existing_values = df.loc[mask, QUALITY_ORIGINAL_VALUE_COLUMN].astype(str)

        df.loc[mask, QUALITY_FLAG_COLUMN] = [
            f"{old}; {message}" if old else message for old in existing_flags
        ]
        df.loc[mask, QUALITY_ORIGINAL_VALUE_COLUMN] = [
            f"{old}; {new}" if old else new for old, new in zip(existing_values, additions)
        ]
        df.loc[mask, col] = np.nan

    # Coordinate values must remain available for CSV and correction.  Flag
    # invalid coordinates without replacing them or changing the source rows.
    for col, lower, upper in (("Latitude_degN", -90, 90), ("Longitude_degE", -360, 360)):
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        invalid = values.notna() & ~values.between(lower, upper)
        if invalid.any():
            message = f"{col} outside valid range or non-finite; retained"
            originals = values.loc[invalid].astype(str)
            df.loc[invalid, QUALITY_FLAG_COLUMN] = [
                f"{old}; {message}" if old else message
                for old in df.loc[invalid, QUALITY_FLAG_COLUMN].astype(str)
            ]
            df.loc[invalid, QUALITY_ORIGINAL_VALUE_COLUMN] = [
                f"{old}; {message} (original={value})" if old else f"{message} (original={value})"
                for old, value in zip(df.loc[invalid, QUALITY_ORIGINAL_VALUE_COLUMN].astype(str), originals)
            ]

    return df


UPLOADED_D_EXCESS_ORIGINAL = "d-excess (uploaded)"


def add_d_excess(df, output_col="d-excess", d18o_col="d18O", dd_col="dD"):
    """Calculate d-excess without changing any uploaded source column. / アップロード元の列を変更せずd-excessを計算する。"""
    df = df.copy()
    if d18o_col not in df.columns or dd_col not in df.columns:
        df[output_col] = np.nan
    else:
        df[output_col] = coerce_numeric_values(df[dd_col]) - 8 * coerce_numeric_values(df[d18o_col])
    return df


def coerce_numeric_values(values):
    """Convert spreadsheet values after removing invisible Unicode spaces.

    Excel cells copied from formatted sources can contain non-breaking spaces
    such as U+00A0. They look numeric in the sheet but ``pd.to_numeric`` would
    otherwise coerce them to NaN.
    """
    if not isinstance(values, pd.Series):
        values = pd.Series(values)
    if pd.api.types.is_numeric_dtype(values.dtype):
        return pd.to_numeric(values, errors="coerce")
    cleaned = values.astype("string")
    # Use literal replacements instead of ``\u`` escapes in a regex. Pandas
    # may store strings with PyArrow, whose regex engine rejects those escapes.
    for whitespace in (" ", "\t", "\r", "\n", "\u00A0", "\u202F", "\u3000"):
        cleaned = cleaned.str.replace(whitespace, "", regex=False)
    cleaned = cleaned.str.replace("\u2212", "-", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


# =============================================================================
# Uploaded-data preparation / アップロードデータの整形
# =============================================================================
def prepare_uploaded_data(df, dataset_label=UPLOADED_DATA_LABEL):
    """Prepare uploaded seawater data for quality review and plotting.

    File reading is generic. This composition deliberately contains the
    seawater-specific numeric columns, quality rules, and d-excess calculation.
    """
    prepared = standardize_uploaded_column_names(df)
    rename_map = prepared.attrs.get("standardized_column_renames", {}).copy()

    # ``Dataset`` is the common sidebar's UI category, not a provenance field.
    # Always tag browser uploads consistently so they remain selectable and can
    # be separated from bundled rows after common filtering. Preserve a supplied
    # source value in its own column rather than silently discarding it.
    # ``Dataset``は共通サイドバーのUI分類であり、来歴欄ではない。ブラウザからの
    # アップロードには常に同じ分類を付け、共通フィルター後にも選択・分離できるようにする。
    # 元表にDataset値があれば、消さずに別列へ保持する。
    if "Dataset" in prepared.columns:
        source_dataset = prepared["Dataset"].copy()
        has_distinct_source_dataset = (
            source_dataset.notna()
            & source_dataset.astype(str).str.strip().ne("")
            & source_dataset.astype(str).str.strip().ne(dataset_label)
        )
        if has_distinct_source_dataset.any():
            prepared[UPLOADED_SOURCE_DATASET_COLUMN] = source_dataset
    prepared["Dataset"] = dataset_label

    # Replace '**' placeholders with NaN (same convention as main data loading)
    # プレースホルダ '**' をNaNへ置換する（メインデータの読み込みと同じ処理）
    prepared = prepared.mask(prepared.eq('**'), np.nan)

    # Preserve unreadable nonempty inputs before coercion. CSV/Excel default
    # NA tokens and the intentional ** placeholder are already missing here.
    # 空欄と既存の欠損コードを除き、数値化できない元値を記録する。
    unreadable_numeric = {}
    invalid_numeric = {}
    for column in ("Year", "Month", "Day", *UPLOAD_NUMERIC_COLUMNS, "d-excess"):
        if column in prepared.columns:
            source = prepared[column].copy()
            nonempty = source.notna() & source.astype("string").str.strip().ne("").fillna(False)
            numeric = coerce_numeric_values(source)
            unreadable = nonempty & numeric.isna()
            if unreadable.any():
                unreadable_numeric[column] = (unreadable, source)
            if column in ("d18O", "dD"):
                invalid = numeric.notna() & ~np.isfinite(numeric)
                reason = f"{column} is non-finite; treated as missing"
            elif column == "Year":
                in_range = numeric.between(1, 9999)
                invalid = numeric.notna() & (~in_range | (numeric.where(in_range) % 1 != 0))
                reason = "Year must be a whole number from 1 to 9999; treated as missing"
            else:
                continue
            if invalid.any():
                invalid_numeric[column] = (invalid, reason, source)
                # Mask invalid input before converting types or deriving values.
                # 型変換や派生値の計算前に不正値を欠測にする。
                prepared[column] = source.mask(invalid)

    # Convert Year and Month to nullable integers to prevent Arrow serialization errors
    # Year・Month を nullable 整数型に変換してArrowシリアライズエラーを防ぐ
    for col in ('Year', 'Month'):
        if col in prepared.columns:
            numbers = coerce_numeric_values(prepared[col])
            finite_integers = numbers.dropna()
            if np.isfinite(finite_integers).all() and (finite_integers % 1 == 0).all():
                numbers = numbers.astype('Int64')
            prepared[col] = numbers

    for column in UPLOAD_NUMERIC_COLUMNS:
        if column in prepared.columns:
            prepared[column] = coerce_numeric_values(prepared[column])

    # Preserve source coordinates and normalize valid alternate conventions.
    # 元の経度を保持し、有効な別表記だけを地図・フィルター用に正規化する。
    if "Longitude_degE" in prepared.columns:
        longitude = prepared["Longitude_degE"]
        convert = longitude.between(-360, 360) & ((longitude < -180) | (longitude >= 180))
        if convert.any():
            if "Longitude_original_degE" not in prepared.columns:
                prepared["Longitude_original_degE"] = longitude.copy()
            prepared.loc[convert, "Longitude_degE"] = normalize_longitude_deg(longitude[convert])

    previous_flags = prepared.get(QUALITY_FLAG_COLUMN, pd.Series("", index=prepared.index)).fillna("").astype(str)
    previous_details = prepared.get(QUALITY_ORIGINAL_VALUE_COLUMN, pd.Series("", index=prepared.index)).fillna("").astype(str)
    prepared = normalize_quality_values(prepared)
    prepared[QUALITY_FLAG_COLUMN] = [_merge_quality_text(old, new) for old, new in zip(previous_flags, prepared[QUALITY_FLAG_COLUMN])]
    prepared[QUALITY_ORIGINAL_VALUE_COLUMN] = [_merge_quality_text(old, new) for old, new in zip(previous_details, prepared[QUALITY_ORIGINAL_VALUE_COLUMN])]

    def record_quality(mask, message, originals):
        flag_col = prepared.columns.get_loc(QUALITY_FLAG_COLUMN)
        detail_col = prepared.columns.get_loc(QUALITY_ORIGINAL_VALUE_COLUMN)
        for position in np.flatnonzero(np.asarray(mask, dtype=bool)):
            flag = prepared.iat[position, flag_col]
            details = prepared.iat[position, detail_col]
            detail = f"{message} (original={originals.iloc[position]})"
            prepared.iat[position, flag_col] = _merge_quality_text(flag, message)
            prepared.iat[position, detail_col] = _merge_quality_text(details, detail)

    for column, (mask, originals) in unreadable_numeric.items():
        record_quality(mask, f"{column} could not be read as a number", originals)
    for mask, reason, originals in invalid_numeric.values():
        record_quality(mask, reason, originals)
    for column, lower, upper in (("Month", 1, 12), ("Day", 1, 31)):
        if column in prepared.columns:
            numeric = coerce_numeric_values(prepared[column])
            invalid = numeric.notna() & (~numeric.between(lower, upper) | (numeric % 1 != 0))
            if invalid.any():
                record_quality(invalid, f"{column} outside valid integer range {lower}-{upper}; retained", prepared[column])
    # An existing uploaded-value column takes precedence on CSV re-import.
    # CSV再読込・列対応変更時も元の値を再計算値で上書きしない。
    if UPLOADED_D_EXCESS_ORIGINAL not in prepared.columns:
        prepared[UPLOADED_D_EXCESS_ORIGINAL] = prepared.get("d-excess", pd.Series(np.nan, index=prepared.index))
    prepared = add_d_excess(prepared)
    prepared.attrs["standardized_column_renames"] = rename_map
    return prepared


def apply_uploaded_column_mapping(df, column_mapping):
    """Copy user-selected source columns into standard roles and revalidate.

    ``column_mapping`` uses standard EnvGeo column names as keys and uploaded
    source-column names as values. Source columns are retained so experimental
    parameters remain available for later custom plots.
    """
    mapped = df.copy()
    existing_flags = mapped.get(
        QUALITY_FLAG_COLUMN,
        pd.Series("", index=mapped.index, dtype="object"),
    ).fillna("").astype(str)
    existing_original_values = mapped.get(
        QUALITY_ORIGINAL_VALUE_COLUMN,
        pd.Series("", index=mapped.index, dtype="object"),
    ).fillna("").astype(str)
    applied_mapping = {}

    for target_column, source_column in column_mapping.items():
        if not source_column:
            continue
        if source_column not in mapped.columns:
            raise KeyError(f"Uploaded column not found: {source_column}")
        if source_column != target_column:
            mapped[target_column] = mapped[source_column]
        applied_mapping[target_column] = source_column

    mapped = prepare_uploaded_data(mapped)
    mapped[QUALITY_FLAG_COLUMN] = [
        _merge_quality_text(old, new)
        for old, new in zip(existing_flags, mapped[QUALITY_FLAG_COLUMN])
    ]
    mapped[QUALITY_ORIGINAL_VALUE_COLUMN] = [
        _merge_quality_text(old, new)
        for old, new in zip(
            existing_original_values,
            mapped[QUALITY_ORIGINAL_VALUE_COLUMN],
        )
    ]
    mapped.attrs["manual_column_mapping"] = applied_mapping
    return mapped


def _merge_quality_text(existing, new):
    """Combine quality messages while avoiding exact repeated content."""
    existing = str(existing).strip()
    new = str(new).strip()
    if not existing:
        return new
    if not new or new in existing:
        return existing
    if existing in new:
        return new
    return f"{existing}; {new}"


def get_quality_rows(df):
    """Return only rows carrying one or more quality flags."""
    if df is None or df.empty or QUALITY_FLAG_COLUMN not in df.columns:
        columns = getattr(df, "columns", None)
        return pd.DataFrame(columns=columns)
    flags = df[QUALITY_FLAG_COLUMN].fillna("").astype(str).str.strip()
    return df.loc[flags.ne("")].copy()


# =============================================================================
# Dataset-overlap screening / データセット間の重複候補スクリーニング
# =============================================================================
# These columns deliberately remain separate from QUALITY_FLAG_COLUMN.  A
# possible duplicate is not an invalid measurement: it is a provenance and
# integration question that requires review of the source records.
OVERLAP_FLAG_COLUMN = "Overlap_Flag"
OVERLAP_CANDIDATE_COUNT_COLUMN = "Overlap_Candidate_Count"
OVERLAP_CANDIDATE_IDS_COLUMN = "Overlap_Candidate_IDs"
OVERLAP_CANDIDATE_DATASETS_COLUMN = "Overlap_Candidate_Datasets"
# Display-only provenance keys / 表示専用の来歴キー
# Keep a stable link from the combined display table back to its immutable
# bundled source row. They are intentionally not shown in normal figures or
# exports. / 統合表示表と変更しない元行を結び、通常の図や出力には表示しない。
OVERLAP_SOURCE_COLUMN = "_EnvGeo_Overlap_Source"
OVERLAP_SOURCE_ROW_COLUMN = "_EnvGeo_Overlap_Source_Row"

OVERLAP_DISPLAY_ALL = "Show all records (default)"
OVERLAP_DISPLAY_ONE_TO_ONE = "Hide one-to-one rounding-compatible candidates (recommended)"
OVERLAP_DISPLAY_STRONG = "Hide Strong candidates broadly (screening use)"

_CISE_V6_SOURCE = "CISE-LOCEAN V6 global"
_CISE_V6_PRIORITY_PAIRS = "dataset/73_CISE_LOCEAN_V6_priority_pairs.csv"

# File, display name, and smallest scope / ファイル、表示名、最小収録範囲
_BUNDLED_FILES = {
    "EnvGeo Dataset [ECS–Japan Sea]": (
        "dataset/01_ECS_JAPAN_SEA_Kodam_et_al_2024.xlsx", "EnvGeo Dataset", data_source_ENVGEO,
    ),
    "Around Japan": ("dataset/11_AROUND_JAPAN_PUB_v03_20261229.xlsx", "Around Japan", data_source_AROUND_JAPAN),
    "Wakita (Tsugaru Strait)": (
        "dataset/12_Wakita_Tsugaru_20250404.csv", "Around Japan", data_source_AROUND_JAPAN,
    ),
    "NASA GISS global": ("dataset/71_GLOBA_NASA_20260226.xlsx", "Global (NASA GISS)", data_source_GLOBAL),
    "CoralHydro2k global": ("dataset/71_GLOBAL_Atwood_et_al_2026_v02.xlsx", "Global (CoralHydro2k)", data_source_GLOBAL),
    "Global other reports": ("dataset/72_GLOBAL_RECENT_REPORTS_20260302.xlsx", "Global (other reports)", data_source_GLOBAL),
    _CISE_V6_SOURCE: ("dataset/73_CISE_LOCEAN_V6_133142.csv", "Global (CISE-LOCEAN V6)", data_source_GLOBAL),
}
BUNDLED_OVERLAP_SOURCES = tuple(_BUNDLED_FILES)


def _read_bundled_observations(source):
    """Read a bundled table with source IDs / 同梱表に出典と原典IDを付けて読み込む。"""
    filename, display_name, _ = _BUNDLED_FILES[source]
    path = envgeo_assets.asset_path(filename)
    if source == "Wakita (Tsugaru Strait)":
        frame = pd.read_csv(path, float_precision="round_trip", dtype={"Station": str, "Time": str})
        row_ids = frame["Wakita_Original_Excel_Row"]
        # Keep source values and mask only held fields / 原典値を残し、保留項目だけ欠測扱いにする。
        for field, reason, original in (
            ("Salinity", "Wakita Salinity Hold Reason", "Wakita Source Salinity"),
            ("Depth_m", "Wakita Depth Hold Reason", "Wakita Source Depth_m"),
        ):
            held = frame[reason].notna()
            frame[original] = frame[field].where(held)
            frame.loc[held, field] = np.nan
    elif source == _CISE_V6_SOURCE:
        frame = pd.read_csv(path, float_precision="round_trip", dtype={"Station": str, "Time": str})
        row_ids = frame["Source_row"]
        # Preserve values before masking the held fields / 保留項目の原典値を残して欠測扱いにする。
        held = frame["CISE Isotope Hold Reason"].notna()
        frame["CISE Source d18O"] = frame["d18O"].where(held)
        frame["CISE Source d-excess"] = frame["CISE_d_excess"].where(held)
        frame.loc[held, ["d18O", "CISE_d_excess"]] = np.nan
        frame = prepare_uploaded_data(frame, dataset_label=display_name)
    else:
        frame = pd.read_excel(path)
        row_ids = frame.index
    frame["Dataset"] = display_name
    frame[OVERLAP_SOURCE_COLUMN] = source
    frame[OVERLAP_SOURCE_ROW_COLUMN] = row_ids
    return frame


def read_bundled_overlap_source(source):
    """Return one cited source indexed by source ID / 1出典を原典IDで参照できる形で返す。"""
    frame = _read_bundled_observations(source)
    rows = frame.loc[frame[OVERLAP_SOURCE_COLUMN].eq(source)].set_index(OVERLAP_SOURCE_ROW_COLUMN)
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate row identifiers in {source}")
    return rows.rename_axis(None)


# Keep existing display exclusions confined to their validated pairs.
# 表示上の除外は検証済みの既存の組み合わせに限る。
OVERLAP_BUNDLED_SOURCE_PAIRS = (
    ("Around Japan", "NASA GISS global"),
    ("Around Japan", "CoralHydro2k global"),
    ("NASA GISS global", "CoralHydro2k global"),
)

OVERLAP_DEFAULT_CRITERIA = {
    # Compare recorded coordinates directly, rather than a distance conversion:
    # source files commonly preserve location only to one decimal degree.
    "max_latitude_difference_deg": 0.1,
    "max_longitude_difference_deg": 0.1,
    # Source workbooks may record the same bottle/depth at different precision
    # (for example 20.1 m versus 20 m).  ±5 m is the initial strong-screen
    # setting; the audit UI permits a stricter ±1 m screen when required.
    "max_depth_difference_m": 5.0,
    "max_salinity_difference": 0.1,
    "max_d18o_difference": 0.1,
    # A broader screen is useful for human review, but is never a basis for
    # automatic exclusion.  The UI will expose these values in v1.3.5.
    "review_max_latitude_difference_deg": 0.2,
    "review_max_longitude_difference_deg": 0.2,
    "review_max_depth_difference_m": 10.0,
    "review_max_salinity_difference": 0.2,
    "review_max_d18o_difference": 0.2,
}

OVERLAP_AUDIT_COLUMNS = [
    "Candidate_ID", "Candidate_Class", "Review_Difference_Category", "Difference_Fields", "Candidate_Reason",
    "Left_Source", "Left_Reference", "Left_Citation", "Left_Citation_Field", "Left_Row",
    "Right_Source", "Right_Reference", "Right_Citation", "Right_Citation_Field", "Right_Row",
    "Year", "Month", "Latitude_Difference_deg", "Longitude_Difference_deg", "Depth_Difference_m",
    "Salinity_Difference", "d18O_Difference",
    "Latitude_Rounding_Allowance_deg", "Longitude_Rounding_Allowance_deg",
    "Depth_Rounding_Allowance_m", "Salinity_Rounding_Allowance", "d18O_Rounding_Allowance",
    "Rounding_Compatible", "One_to_One_Rounding_Match",
    "Coordinate_Depth_Strong_Exceeded", "Salinity_Strong_Exceeded", "d18O_Strong_Exceeded",
    "Salinity_Right_minus_Left", "d18O_Right_minus_Left", "Salinity_d18O_Change_Direction",
]


def _observed_rounding_half_unit(value):
    """Estimate half a displayed decimal unit from a numeric source value.

    Spreadsheet readers usually preserve the numeric value but not every Excel
    display-format detail.  This deliberately conservative estimate uses the
    visible decimal places of the supplied value: 36.3 implies ±0.05, while
    0.18 implies ±0.005.  It is an audit aid, never a measurement-uncertainty
    model or a replacement for source documentation.
    """
    if pd.isna(value):
        return np.nan
    text = format(float(value), ".12f").rstrip("0").rstrip(".")
    decimals = len(text.partition(".")[2])
    return 0.5 * (10.0 ** (-decimals))


def _rounding_compatible(difference, left_value, right_value):
    """Return whether a difference can be explained by both reported precisions."""
    allowance = _observed_rounding_half_unit(left_value) + _observed_rounding_half_unit(right_value)
    return _within_overlap_limit(difference, allowance), allowance


def overlap_criteria_text(criteria=None):
    """Return a compact, auditable description of an overlap screen.

    Only pairs with usable, equal Year and Month are considered.  This is
    intentionally conservative: rows without time metadata may be shown in a
    future manual-review workflow, but are never silently treated as matches.
    """
    values = _resolved_overlap_criteria(criteria)
    return (
        "Overlap candidates require the same valid Year and Month; "
        f"strong candidates are within {values['max_latitude_difference_deg']:g}° latitude, "
        f"{values['max_longitude_difference_deg']:g}° longitude, "
        f"{values['max_depth_difference_m']:g} m depth, "
        f"{values['max_salinity_difference']:g} salinity, and "
        f"{values['max_d18o_difference']:g}‰ d18O. "
        "Candidates require provenance review and are not automatically removed."
    )


def _resolved_overlap_criteria(criteria=None):
    """Merge caller-supplied screening values with documented defaults."""
    values = OVERLAP_DEFAULT_CRITERIA.copy()
    if criteria:
        unknown = set(criteria).difference(values)
        if unknown:
            raise KeyError(f"Unknown overlap criterion: {sorted(unknown)}")
        values.update(criteria)
    for key, value in values.items():
        if float(value) < 0:
            raise ValueError(f"Overlap criterion {key} must be non-negative")
    for strict_key, review_key in (
        ("max_latitude_difference_deg", "review_max_latitude_difference_deg"),
        ("max_longitude_difference_deg", "review_max_longitude_difference_deg"),
        ("max_depth_difference_m", "review_max_depth_difference_m"),
        ("max_salinity_difference", "review_max_salinity_difference"),
        ("max_d18o_difference", "review_max_d18o_difference"),
    ):
        if float(values[review_key]) < float(values[strict_key]):
            raise ValueError(f"{review_key} must be at least {strict_key}")
    return values


OVERLAP_REQUIRED_FIELDS = ("Latitude_degN", "Longitude_degE", "Year", "Month", "Depth_m", "Salinity", "d18O")


def _overlap_screen_frame(df):
    """Create a numeric working frame without altering the source DataFrame. / 元データを変更せず、数値判定用の表を作る。"""
    required = OVERLAP_REQUIRED_FIELDS
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError("Overlap screening requires columns: " + ", ".join(missing))

    work = pd.DataFrame({"Source_Row": df.index.to_numpy(), "_position": np.arange(len(df))})
    # Citation fields are retained for source-level review but never used as a
    # matching criterion. Some CoralHydro2k rows have no shortened `reference`
    # value while retaining a full `Dataset citation`; keep both raw reference
    # and a non-destructive, clearly-labelled citation fallback.
    if "reference" in df.columns:
        work["Reference"] = df["reference"].fillna("").astype(str).to_numpy()
    else:
        work["Reference"] = ""
    citation = pd.Series("", index=df.index, dtype="object")
    citation_field = pd.Series("", index=df.index, dtype="object")
    for field in ("reference", "reference_full", "Dataset citation"):
        if field not in df.columns:
            continue
        values = df[field].fillna("").astype(str).str.strip()
        use_values = citation.eq("") & values.ne("")
        citation.loc[use_values] = values.loc[use_values]
        citation_field.loc[use_values] = field
    work["Citation"] = citation.to_numpy()
    work["Citation_Field"] = citation_field.to_numpy()
    for column in required:
        work[column] = coerce_numeric_values(df[column]).to_numpy()

    work["Year"] = work["Year"].where(work["Year"].between(1, 9999))
    work["Month"] = work["Month"].where(work["Month"].between(1, 12))
    work["Longitude_degE"] = normalize_longitude_deg(work["Longitude_degE"])
    return work


def overlap_input_summary(df):
    """Summarize the same input eligibility used by the overlap screen. / 重複確認で使用する入力対象と除外数を集計する。"""
    if df is None or df.empty:
        return {"total": 0, "eligible": 0, "excluded": 0,
                "missing_by_field": {field: 0 for field in OVERLAP_REQUIRED_FIELDS}, "periods": set()}
    work = _overlap_screen_frame(df)
    missing = work[list(OVERLAP_REQUIRED_FIELDS)].isna()
    eligible = ~missing.any(axis=1)
    periods = set(map(tuple, work.loc[eligible, ["Year", "Month"]].to_numpy()))
    return {"total": len(work), "eligible": int(eligible.sum()), "excluded": int((~eligible).sum()),
            "missing_by_field": {field: int(missing[field].sum()) for field in OVERLAP_REQUIRED_FIELDS},
            "periods": periods}


def screen_giss_coral_provenance(giss, coral):
    """Find one-to-one review leads for incomplete GISS-derived Coral records.

    GISS由来のCoral観測を来歴で照合し、必須項目が欠けた一対一の確認候補を返す。
    """
    keys = ["Study", "Latitude_degN", "Longitude_degE", "Year", "Depth_m", "d18O"]
    giss_work = _overlap_screen_frame(giss)
    coral_work = _overlap_screen_frame(coral)
    coral_metadata = coral.reindex(columns=["Data provenance notes", "CoralHydro2k ID"])
    coral_work["Provenance"] = coral_metadata["Data provenance notes"].fillna("").astype(str).to_numpy()
    coral_work["CoralHydro2k ID"] = coral_metadata["CoralHydro2k ID"].to_numpy()

    # Compare only explicit study labels and finite observation keys. / 明記された文献名と有効な観測値だけで照合する。
    for work, source in ((giss_work, giss), (coral_work, coral)):
        work["Study"] = work["Reference"].str.casefold().str.replace(r"[\W_]+", "", regex=True).replace("", np.nan)
        work["Day"] = coerce_numeric_values(source.reindex(columns=["Day"])["Day"]).to_numpy(
            dtype=float, na_value=np.nan,
        )
        month = coerce_numeric_values(source["Month"]).to_numpy(dtype=float, na_value=np.nan)
        work["Invalid_Month"] = ~np.isnan(month) & ~np.isin(month, np.arange(1, 13))
        work[keys[1:]] = work[keys[1:]].replace([np.inf, -np.inf], np.nan)
    # A database mention alone does not establish origin. / データベース名の言及だけでは出典とみなさない。
    giss_origin = coral_work["Provenance"].str.strip().str.match(
        r"(?:GISS Database(?:[.,]|$)|Data (?:from|retrieved from) (?:the )?GISS Database\b)",
        case=False,
    )
    coral_work = coral_work.loc[giss_origin]
    pairs = giss_work.dropna(subset=keys).merge(coral_work.dropna(subset=keys), on=keys, suffixes=("_GISS", "_Coral"))

    # Known dates must agree; an unknown month supplies no matching evidence. / 既知の日付は一致を求め、月の欠測は一致根拠にしない。
    month_giss, month_coral = pairs["Month_GISS"], pairs["Month_Coral"]
    compatible_month = month_giss.eq(month_coral) | month_giss.isna().ne(month_coral.isna())
    day_conflict = pairs["Day_GISS"].notna() & pairs["Day_Coral"].notna() & pairs["Day_GISS"].ne(pairs["Day_Coral"])
    salinity_conflict = pairs["Salinity_GISS"].notna() & pairs["Salinity_Coral"].notna() & pairs["Salinity_GISS"].ne(pairs["Salinity_Coral"])
    pairs = pairs.loc[compatible_month & ~day_conflict & ~salinity_conflict
                      & ~pairs["Invalid_Month_GISS"] & ~pairs["Invalid_Month_Coral"]]

    # Check uniqueness before limiting to incomplete pairs. / 欠測ありに絞る前に一対一か確認する。
    pairs = pairs.loc[~pairs["_position_GISS"].duplicated(keep=False)
                      & ~pairs["_position_Coral"].duplicated(keep=False)].copy()
    missing_columns = ["Month_GISS", "Salinity_GISS", "Month_Coral", "Salinity_Coral"]
    pairs = pairs.loc[pairs[missing_columns].isna().any(axis=1)].copy()
    for side in ("GISS", "Coral"):
        fields = [f"Month_{side}", f"Salinity_{side}"]
        pairs[f"Missing_{side}"] = [
            ", ".join(field for field, missing in zip(("Month", "Salinity"), row) if missing)
            for row in pairs[fields].isna().itertuples(index=False, name=None)
        ]
    pairs["Month evidence"] = np.where(
        pairs["Month_GISS"].isna() | pairs["Month_Coral"].isna(), "Month unknown on one side", "Recorded months agree",
    )
    return pairs.rename(columns={"Source_Row_GISS": "GISS row", "Source_Row_Coral": "Coral row",
                                 "Reference_GISS": "GISS study", "Reference_Coral": "Coral study"})[
        ["GISS row", "Coral row", "CoralHydro2k ID", "GISS study", "Coral study",
         "Year", "Month_GISS", "Month_Coral", "Month evidence", "Depth_m", "d18O",
         "Latitude_degN", "Longitude_degE", "Missing_GISS", "Missing_Coral", "Provenance"]
    ].reset_index(drop=True)


def _longitude_difference_deg(left_lon, right_lon):
    """Return the smallest absolute longitude difference across the dateline."""
    return abs(((left_lon - right_lon + 180.0) % 360.0) - 180.0)


def _within_overlap_limit(value, limit):
    """Compare a measured difference with an inclusive user-facing limit."""
    return bool(value <= float(limit) or np.isclose(value, float(limit), rtol=0.0, atol=1e-12))


def _classify_overlap_differences(latitude_difference, longitude_difference, depth_difference,
                                  salinity_difference, d18o_difference, criteria):
    """Classify review candidates by value differences and retain location flags.

    Salinity and δ18O exceedance form the mutually exclusive category.  A
    coordinate/depth exceedance is deliberately a separate flag: it can occur
    together with any value category and should not turn a salinity-only case
    into an opaque ``Multiple differences`` result.  All outputs are
    descriptive only and do not decide whether a pair is a duplicate.
    """
    coordinate_depth_exceeded = any(
        not _within_overlap_limit(difference, criteria[criterion_name])
        for difference, criterion_name in (
            (latitude_difference, "max_latitude_difference_deg"),
            (longitude_difference, "max_longitude_difference_deg"),
            (depth_difference, "max_depth_difference_m"),
        )
    )
    salinity_exceeded = not _within_overlap_limit(
        salinity_difference, criteria["max_salinity_difference"]
    )
    d18o_exceeded = not _within_overlap_limit(
        d18o_difference, criteria["max_d18o_difference"]
    )
    exceeded = []
    for label, difference, criterion_name in (
        ("Latitude", latitude_difference, "max_latitude_difference_deg"),
        ("Longitude", longitude_difference, "max_longitude_difference_deg"),
        ("Depth", depth_difference, "max_depth_difference_m"),
        ("Salinity", salinity_difference, "max_salinity_difference"),
        ("δ18O", d18o_difference, "max_d18o_difference"),
    ):
        if not _within_overlap_limit(difference, criteria[criterion_name]):
            exceeded.append(label)

    if not salinity_exceeded and not d18o_exceeded:
        category = (
            "Coordinate/depth difference only"
            if coordinate_depth_exceeded
            else "All strong criteria met"
        )
    elif salinity_exceeded and not d18o_exceeded:
        category = "Salinity difference"
    elif d18o_exceeded and not salinity_exceeded:
        category = "δ18O difference"
    else:
        category = "Multiple differences"
    return category, "; ".join(exceeded), {
        "Coordinate_Depth_Strong_Exceeded": coordinate_depth_exceeded,
        "Salinity_Strong_Exceeded": salinity_exceeded,
        "d18O_Strong_Exceeded": d18o_exceeded,
    }


def _salinity_d18o_change_direction(salinity_right_minus_left, d18o_right_minus_left):
    """Describe pairwise change direction without inferring a mixing process."""
    if np.isclose(salinity_right_minus_left, 0.0) or np.isclose(d18o_right_minus_left, 0.0):
        return "One or both changes are zero"
    if np.sign(salinity_right_minus_left) == np.sign(d18o_right_minus_left):
        return "Same signed changes"
    return "Opposite signed changes"


def screen_dataset_pair_for_overlaps(left_df, right_df, left_source, right_source, criteria=None):
    """Return an audit table of possible cross-dataset duplicate records.

    The function is read-only with respect to both input tables.  It compares
    only rows sharing a valid Year--Month, evaluates the recorded latitude and
    longitude differences, then evaluates depth, salinity and d18O.  ``Strong
    candidate`` means every strict criterion is met; ``Review candidate``
    satisfies only the broader review envelope.  Neither class asserts that
    records are duplicates or removes a row.
    異なるデータセット間の重複候補を監査用の表にまとめる。
    """
    values = _resolved_overlap_criteria(criteria)
    if left_df is None or right_df is None or left_df.empty or right_df.empty:
        return pd.DataFrame(columns=OVERLAP_AUDIT_COLUMNS)

    left = _overlap_screen_frame(left_df)
    right = _overlap_screen_frame(right_df)
    left = left.dropna(subset=list(OVERLAP_REQUIRED_FIELDS))
    right = right.dropna(subset=list(OVERLAP_REQUIRED_FIELDS))
    if left.empty or right.empty:
        return pd.DataFrame(columns=OVERLAP_AUDIT_COLUMNS)

    rows = []
    for (year, month), left_group in left.groupby(["Year", "Month"], sort=True):
        right_group = right[(right["Year"] == year) & (right["Month"] == month)]
        if right_group.empty:
            continue

        for _, left_row in left_group.iterrows():
            latitude_differences = abs(right_group["Latitude_degN"] - left_row["Latitude_degN"])
            longitude_differences = ((right_group["Longitude_degE"] - left_row["Longitude_degE"] + 180.0) % 360.0 - 180.0).abs()
            geographic_candidates = right_group.loc[
                (latitude_differences <= values["review_max_latitude_difference_deg"] + 1e-12)
                & (longitude_differences <= values["review_max_longitude_difference_deg"] + 1e-12)
            ]
            for _, right_row in geographic_candidates.iterrows():
                latitude_difference = abs(left_row["Latitude_degN"] - right_row["Latitude_degN"])
                longitude_difference = _longitude_difference_deg(left_row["Longitude_degE"], right_row["Longitude_degE"])
                depth_difference = abs(left_row["Depth_m"] - right_row["Depth_m"])
                salinity_right_minus_left = right_row["Salinity"] - left_row["Salinity"]
                d18o_right_minus_left = right_row["d18O"] - left_row["d18O"]
                salinity_difference = abs(salinity_right_minus_left)
                d18o_difference = abs(d18o_right_minus_left)
                strict = (
                    _within_overlap_limit(latitude_difference, values["max_latitude_difference_deg"])
                    and _within_overlap_limit(longitude_difference, values["max_longitude_difference_deg"])
                    and _within_overlap_limit(depth_difference, values["max_depth_difference_m"])
                    and _within_overlap_limit(salinity_difference, values["max_salinity_difference"])
                    and _within_overlap_limit(d18o_difference, values["max_d18o_difference"])
                )
                review = (
                    _within_overlap_limit(latitude_difference, values["review_max_latitude_difference_deg"])
                    and _within_overlap_limit(longitude_difference, values["review_max_longitude_difference_deg"])
                    and _within_overlap_limit(depth_difference, values["review_max_depth_difference_m"])
                    and _within_overlap_limit(salinity_difference, values["review_max_salinity_difference"])
                    and _within_overlap_limit(d18o_difference, values["review_max_d18o_difference"])
                )
                if not review:
                    continue
                candidate_class = "Strong candidate" if strict else "Review candidate"
                latitude_rounding_compatible, latitude_rounding_allowance = _rounding_compatible(
                    latitude_difference, left_row["Latitude_degN"], right_row["Latitude_degN"]
                )
                longitude_rounding_compatible, longitude_rounding_allowance = _rounding_compatible(
                    longitude_difference, left_row["Longitude_degE"], right_row["Longitude_degE"]
                )
                depth_rounding_compatible, depth_rounding_allowance = _rounding_compatible(
                    depth_difference, left_row["Depth_m"], right_row["Depth_m"]
                )
                salinity_rounding_compatible, salinity_rounding_allowance = _rounding_compatible(
                    salinity_difference, left_row["Salinity"], right_row["Salinity"]
                )
                d18o_rounding_compatible, d18o_rounding_allowance = _rounding_compatible(
                    d18o_difference, left_row["d18O"], right_row["d18O"]
                )
                rounding_compatible = all((
                    latitude_rounding_compatible, longitude_rounding_compatible,
                    depth_rounding_compatible, salinity_rounding_compatible,
                    d18o_rounding_compatible,
                ))
                rounding_score = sum((
                    latitude_difference / latitude_rounding_allowance,
                    longitude_difference / longitude_rounding_allowance,
                    depth_difference / depth_rounding_allowance,
                    salinity_difference / salinity_rounding_allowance,
                    d18o_difference / d18o_rounding_allowance,
                ))
                difference_category, difference_fields, exceeded_flags = _classify_overlap_differences(
                    latitude_difference, longitude_difference, depth_difference,
                    salinity_difference, d18o_difference, values,
                )
                left_position = int(left_row["_position"])
                right_source_position = int(right_row["_position"])
                rows.append({
                    "Candidate_ID": f"{left_source}:{left_position}--{right_source}:{right_source_position}",
                    "Candidate_Class": candidate_class,
                    "Review_Difference_Category": difference_category,
                    "Difference_Fields": difference_fields,
                    "Candidate_Reason": "same valid Year-Month; recorded coordinates and measurement values within screening criteria",
                    "Left_Source": str(left_source), "Left_Reference": left_row["Reference"],
                    "Left_Citation": left_row["Citation"], "Left_Citation_Field": left_row["Citation_Field"],
                    "Left_Row": left_row["Source_Row"],
                    "Right_Source": str(right_source), "Right_Reference": right_row["Reference"],
                    "Right_Citation": right_row["Citation"], "Right_Citation_Field": right_row["Citation_Field"],
                    "Right_Row": right_row["Source_Row"],
                    "Year": int(year), "Month": int(month),
                    "Latitude_Difference_deg": latitude_difference, "Longitude_Difference_deg": longitude_difference,
                    "Depth_Difference_m": depth_difference,
                    "Salinity_Difference": salinity_difference, "d18O_Difference": d18o_difference,
                    "Latitude_Rounding_Allowance_deg": latitude_rounding_allowance,
                    "Longitude_Rounding_Allowance_deg": longitude_rounding_allowance,
                    "Depth_Rounding_Allowance_m": depth_rounding_allowance,
                    "Salinity_Rounding_Allowance": salinity_rounding_allowance,
                    "d18O_Rounding_Allowance": d18o_rounding_allowance,
                    "Rounding_Compatible": rounding_compatible,
                    "One_to_One_Rounding_Match": False,
                    "_Rounding_Match_Score": rounding_score,
                    **exceeded_flags,
                    "Salinity_Right_minus_Left": salinity_right_minus_left,
                    "d18O_Right_minus_Left": d18o_right_minus_left,
                    "Salinity_d18O_Change_Direction": _salinity_d18o_change_direction(
                        salinity_right_minus_left, d18o_right_minus_left
                    ),
                })

    audit = pd.DataFrame(rows, columns=OVERLAP_AUDIT_COLUMNS + ["_Rounding_Match_Score"])
    if audit.empty:
        return audit
    eligible = audit.loc[
        audit["Candidate_Class"].eq("Strong candidate")
        & audit["Rounding_Compatible"].eq(True)
    ].sort_values(["Year", "Month", "_Rounding_Match_Score", "Candidate_ID"], kind="stable")
    used_left, used_right = set(), set()
    for index, candidate in eligible.iterrows():
        left_key = (candidate["Year"], candidate["Month"], candidate["Left_Source"], candidate["Left_Row"])
        right_key = (candidate["Year"], candidate["Month"], candidate["Right_Source"], candidate["Right_Row"])
        if left_key in used_left or right_key in used_right:
            continue
        audit.loc[index, "One_to_One_Rounding_Match"] = True
        used_left.add(left_key)
        used_right.add(right_key)
    return audit.drop(columns="_Rounding_Match_Score").sort_values(
        ["Candidate_Class", "Year", "Month", "Latitude_Difference_deg", "Longitude_Difference_deg", "Depth_Difference_m"],
        kind="stable",
    ).reset_index(drop=True)


def annotate_overlap_candidates(df, audit_table, source_label):
    """Return a copy of ``df`` annotated from an overlap audit table.

    This is an explanatory flag only. It never drops, changes, or de-duplicates
    measurements. Optional display modes can use the candidate information for
    reversible sensitivity checks, but they do not confirm or permanently hide
    any record.
    """
    annotated = df.copy()
    annotated[OVERLAP_FLAG_COLUMN] = ""
    annotated[OVERLAP_CANDIDATE_COUNT_COLUMN] = 0
    annotated[OVERLAP_CANDIDATE_IDS_COLUMN] = ""
    annotated[OVERLAP_CANDIDATE_DATASETS_COLUMN] = ""
    if audit_table is None or audit_table.empty:
        return annotated

    is_left = audit_table["Left_Source"].astype(str).eq(str(source_label))
    is_right = audit_table["Right_Source"].astype(str).eq(str(source_label))
    relevant = audit_table.loc[is_left | is_right].copy()
    if relevant.empty:
        return annotated

    for row_index, group in relevant.groupby(
        np.where(is_left.loc[relevant.index], relevant["Left_Row"], relevant["Right_Row"]), sort=False
    ):
        # Source index values may be strings or non-consecutive spreadsheet IDs.
        mask = annotated.index == row_index
        if not mask.any():
            continue
        classes = group["Candidate_Class"].astype(str)
        other_sources = np.where(
            group["Left_Source"].astype(str).eq(str(source_label)),
            group["Right_Source"].astype(str), group["Left_Source"].astype(str),
        )
        annotated.loc[mask, OVERLAP_FLAG_COLUMN] = (
            "Strong candidate" if (classes == "Strong candidate").any() else "Review candidate"
        )
        annotated.loc[mask, OVERLAP_CANDIDATE_COUNT_COLUMN] = len(group)
        annotated.loc[mask, OVERLAP_CANDIDATE_IDS_COLUMN] = "; ".join(group["Candidate_ID"].astype(str))
        annotated.loc[mask, OVERLAP_CANDIDATE_DATASETS_COLUMN] = "; ".join(sorted(set(other_sources)))
    return annotated


# =============================================================================
# Reversible overlap-candidate display / 可逆的な重複候補表示
# =============================================================================
# These helpers calculate candidates only when a user selects a display mode.
# They never modify source workbooks or measurements. / 利用者が表示モードを
# 選んだ時だけ候補を計算し、元workbook・測定値は変更しない。

# Metadata-completeness tie-breaker / メタデータ充実度による残存行の選択
# This is a deterministic display rule, not a scientific quality ranking.
# 科学的な品質順位ではなく、表示用に残す行を一定にするための規則。
def _overlap_information_score(record):
    """Return a transparent completeness score for reversible display choices.

    The score is not a scientific quality score.  It only supplies a stable
    tie-breaker when an overlap candidate must have one display row retained.
    Source records are never edited or deleted.
    """
    fields = (
        "reference", "reference_full", "Dataset citation",
        "Publication DOI or URL", "Data provenance notes", "Cruise",
        "Station", "Date", "Day", "Bottle", "Temperature_degC", "dD",
        "Notes", "PI", "remarks by TI",
    )
    return sum(
        field in record.index
        and pd.notna(record[field])
        and str(record[field]).strip().lower() not in {"", "nan", "none"}
        for field in fields
    )


def _overlap_retained_source(left_source, left_record, right_source, right_record):
    """Choose the more completely documented row for a display-only screen."""
    left_score = _overlap_information_score(left_record)
    right_score = _overlap_information_score(right_record)
    if left_score > right_score:
        return "left"
    if right_score > left_score:
        return "right"

    # A deterministic tie-breaker prevents a changing result between runs.
    # The curated Around Japan table is preferred, then CoralHydro2k, then
    # NASA GISS; this precedence has no effect when metadata differs.
    priority = {"Around Japan": 0, "CoralHydro2k global": 1, "NASA GISS global": 2}
    return "left" if priority.get(left_source, 99) <= priority.get(right_source, 99) else "right"


# Cached bundled-source audit / 同梱データ監査のキャッシュ
# The potentially expensive cross-source screen starts only after a display
# mode is selected, then its result is reused during the current app session.
# 計算負荷のある候補抽出は表示モード選択後だけ行い、そのセッション中は再利用する。
@st.cache_data(show_spinner=False)
def bundled_overlap_display_candidates():
    """Build cached display-only candidates for the three bundled core sources.

    This expensive audit is intentionally called only after a user opts into a
    duplicate-display mode.  It reads source workbooks without writing to them.
    """
    labels = dict.fromkeys(label for pair in OVERLAP_BUNDLED_SOURCE_PAIRS for label in pair)
    sources = {label: read_bundled_overlap_source(label) for label in labels}
    audit_tables = [
        screen_dataset_pair_for_overlaps(sources[left], sources[right], left, right)
        for left, right in OVERLAP_BUNDLED_SOURCE_PAIRS
    ]
    audit_tables = [table for table in audit_tables if not table.empty]
    audit = pd.concat(audit_tables, ignore_index=True) if audit_tables else pd.DataFrame()
    if audit.empty:
        return pd.DataFrame(columns=[OVERLAP_SOURCE_COLUMN, OVERLAP_SOURCE_ROW_COLUMN, "Display_Mode"])

    results = []
    for _, candidate in audit.iterrows():
        left_source, right_source = candidate["Left_Source"], candidate["Right_Source"]
        left_row, right_row = candidate["Left_Row"], candidate["Right_Row"]
        retained = _overlap_retained_source(
            left_source, sources[left_source].loc[left_row],
            right_source, sources[right_source].loc[right_row],
        )
        hidden_source, hidden_row = (
            (right_source, right_row) if retained == "left" else (left_source, left_row)
        )
        common = {
            OVERLAP_SOURCE_COLUMN: hidden_source,
            OVERLAP_SOURCE_ROW_COLUMN: hidden_row,
            "Retained_Source": left_source if retained == "left" else right_source,
            "Candidate_ID": candidate["Candidate_ID"],
        }
        if bool(candidate["One_to_One_Rounding_Match"]):
            results.append({**common, "Display_Mode": OVERLAP_DISPLAY_ONE_TO_ONE})
        if candidate["Candidate_Class"] == "Strong candidate":
            results.append({**common, "Display_Mode": OVERLAP_DISPLAY_STRONG})
    return pd.DataFrame(results).drop_duplicates(
        subset=[OVERLAP_SOURCE_COLUMN, OVERLAP_SOURCE_ROW_COLUMN, "Display_Mode"]
    )


# Display-only row filtering / 表示だけを対象とした行フィルタリング
# Return a copy with selected bundled candidates hidden. Source workbooks,
# uploaded data, and original measurement values are not changed.
# 選んだ同梱候補だけをコピー上で非表示にし、元workbook・アップロード・測定値は変更しない。
def filter_bundled_overlap_display_rows(df, display_mode):
    """Hide opted-in overlap candidates without mutating any source values.

    Returns ``(filtered_dataframe, hidden_row_count)``. Browser-uploaded rows
    remain visible even when a re-uploaded CSV retains bundled provenance keys.
    Other untracked rows remain visible. The broad Strong mode is deliberately
    labelled as a screen, not a confirmed duplicate decision.
    元の値を変更せず、指定された同梱重複候補を非表示にする。
    """
    result = df.copy()
    if (
        display_mode == OVERLAP_DISPLAY_ALL
        or OVERLAP_SOURCE_COLUMN not in result.columns
        or OVERLAP_SOURCE_ROW_COLUMN not in result.columns
    ):
        return result, 0
    candidates = bundled_overlap_display_candidates()
    targets = candidates.loc[candidates["Display_Mode"].eq(display_mode)]
    if targets.empty:
        return result, 0
    target_keys = set(zip(targets[OVERLAP_SOURCE_COLUMN], targets[OVERLAP_SOURCE_ROW_COLUMN]))
    row_keys = list(zip(result[OVERLAP_SOURCE_COLUMN], result[OVERLAP_SOURCE_ROW_COLUMN]))
    matching = pd.Series(row_keys, index=result.index).isin(target_keys)
    if "Dataset" in result.columns:
        uploaded = result["Dataset"].eq(UPLOADED_DATA_LABEL).fillna(False)
        matching &= ~uploaded
    keep = ~matching
    return result.loc[keep].copy(), int((~keep).sum())


# =============================================================================
# Uploaded-data session state / アップロードデータのセッション管理
# =============================================================================
def store_uploaded_data(df, filename=None, state=None):
    """Keep prepared upload data in the current Streamlit session only."""
    state = st.session_state if state is None else state
    state[UPLOAD_SESSION_DATA_KEY] = df.copy()
    state[UPLOAD_SESSION_FILENAME_KEY] = filename


def get_uploaded_data(state=None):
    """Return a copy of upload data shared by EnvGeo pages in this session."""
    state = st.session_state if state is None else state
    uploaded_df = state.get(UPLOAD_SESSION_DATA_KEY)
    if not isinstance(uploaded_df, pd.DataFrame):
        return pd.DataFrame()
    return uploaded_df.copy()


def get_uploaded_filename(state=None):
    """Return the source filename recorded for the current session upload."""
    state = st.session_state if state is None else state
    return state.get(UPLOAD_SESSION_FILENAME_KEY)


def clear_uploaded_data(state=None):
    """Remove shared upload data from the current Streamlit session."""
    state = st.session_state if state is None else state
    state.pop(UPLOAD_SESSION_DATA_KEY, None)
    state.pop(UPLOAD_SESSION_FILENAME_KEY, None)



# =============================================================================
# Main dataset loading / 主データセットの読込
# Cache isotope data for rapid access. / 同位体データを高速表示用にcacheする。
# =============================================================================
def _exclude_cise_v6_predecessors(coral, v6):
    """Use reviewed pairs in the integrated view / 統合表示に照合済みの対応表を適用する。"""
    pairs = pd.read_csv(envgeo_assets.asset_path(_CISE_V6_PRIORITY_PAIRS))
    old_ids = pairs["CoralHydro2k ID"]
    new_ids = pairs["V6 Source_row"]
    replaced = coral["CoralHydro2k ID"].isin(old_ids)
    if (
        len(pairs) != 27
        or not old_ids.is_unique
        or not new_ids.is_unique
        or replaced.sum() != len(pairs)
        or not old_ids.isin(coral["CoralHydro2k ID"]).all()
        or not v6["Source_row"].is_unique
        or not new_ids.isin(v6["Source_row"]).all()
    ):
        raise ValueError("CISE-LOCEAN V6 priority pairs no longer match the bundled sources.")
    return coral.loc[~replaced].copy()


@st.cache_data
def _load_isotope_data_cached(
    ref_data,
    sheet_num=0,
    local_user_data_cache_token=None,
):
    """
    Load isotope datasets based on the selected reference source.
    Results are cached to ensure near-instantaneous retrieval on subsequent calls.
    Args:
        ref_data (str): Identifier for the data source (e.g., EnvGeo, EnvGeo + Global).
        sheet_num (int): Index of the Excel sheet to load. Defaults to 0.
        local_user_data_cache_token: Path/stat fingerprint used only to
            invalidate this cache when the configured local table changes.
    Returns:
        pd.DataFrame: Loaded dataset.
    """

    
    if ref_data not in DATA_SOURCES:
        return pd.DataFrame()

    selected_scope = DATA_SOURCES.index(ref_data)
    bundled_frames = {
        source: _read_bundled_observations(source)
        for source, (_, _, minimum_scope) in _BUNDLED_FILES.items()
        if DATA_SOURCES.index(minimum_scope) <= selected_scope
    }
    if _CISE_V6_SOURCE in bundled_frames:
        # Give V6 priority in Global while keeping the cited sources available for audit.
        # GlobalではV6を優先し、照合用の出典別データは保持する。
        coral_source = "CoralHydro2k global"
        bundled_frames[coral_source] = _exclude_cise_v6_predecessors(
            bundled_frames[coral_source], bundled_frames[_CISE_V6_SOURCE],
        )
    frames = list(bundled_frames.values())

    # Optional always-loaded user table for local operation.
    # ローカル実行時に常時読み込む任意のユーザー表
    # ``local_user_data_cache_token`` participates in Streamlit's cache key.
    # The path is resolved again here so the loader keeps a single source of
    # truth for its optional input.
    _ = local_user_data_cache_token
    file_user_excel = resolve_local_user_data_path()
    
    df_user_excel = None
    if file_user_excel is not None:
        try:
            # Match the former local-workbook structure: read the table beside
            # the bundled sources, assign its Dataset category, concatenate it
            # below, then apply the shared cleaning pipeline to the full frame.
            candidate_user_excel = read_local_user_table(file_user_excel)
            # The bundled public template intentionally contains no rows.
            # Do not add an empty or all-NA table to pd.concat(): newer pandas
            # versions warn that their dtype inference for such inputs will
            # change, while the table contributes no observations.
            if not candidate_user_excel.dropna(how="all").empty:
                candidate_user_excel['Dataset'] = USER_EXCEL_DATA_LABEL
                candidate_user_excel[OVERLAP_SOURCE_COLUMN] = USER_EXCEL_DATA_LABEL
                candidate_user_excel[OVERLAP_SOURCE_ROW_COLUMN] = candidate_user_excel.index
                df_user_excel = candidate_user_excel
        except Exception as exc:
            # A local configuration error must not prevent public data loading.
            st.warning(f"Local user Excel data could not be loaded: {exc}")

    if df_user_excel is not None:
        frames.append(df_user_excel)
    df = pd.concat(frames, ignore_index=True)

    # -------------------------------------------------------------------
    # Data cleaning / データの整形
    # -------------------------------------------------------------------
    try:
        # Replace placeholders ('**') with NaN / プレースホルダ ('**') をNaNへ置換する
        df = df.mask(df.eq('**'), np.nan)
        
        # Enforce numeric conversion for safety (applies to all datasets) / 安全のため数値列を明示的に数値化する
        target_cols = ['d18O', 'dD', 'Longitude_degE', 'Latitude_degN', 
                       'Depth_m', 'Temperature_degC', 'Salinity']
        
        for col in target_cols:
            if col in df.columns:
                # Remove invisible spreadsheet spaces before numeric conversion.
                df[col] = coerce_numeric_values(df[col])

        df = normalize_quality_values(df)
        df = add_d_excess(df)
        
        # Standardize categorical columns as strings / カテゴリ列を文字列として標準化する
        str_cols = ['Station', 'Date', 'Cruise', "Transect", "reference"]
        for col in str_cols:
            if col in df.columns:
                # Using None instead of an empty string facilitates gap detection in plots
                df[col] = df[col].astype(str).replace('nan', None) 
                
        return df # Return full cleaned dataframe without dropping rows

    except Exception as e:
        # Display a detailed error message for troubleshooting / 詳細エラーを表示する
        st.error(f"Error loading file: {e}")
        return pd.DataFrame()


def _local_user_data_cache_token():
    """Return a stable fingerprint for the optional local user table. / 任意のローカル利用者データの変更検出用指紋を返す。"""
    path = resolve_local_user_data_path()
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        # Keep the unresolved path in the key. The cached loader will report
        # the normal, user-facing read warning for an inaccessible file.
        return (str(path), None, None)
    return (str(path), stat.st_mtime_ns, stat.st_size)


def load_isotope_data(ref_data, sheet_num=0):
    """Load isotope data and refresh the cache when local user data changes. / 同位体データを読み、ローカル利用者データの変更時にキャッシュを更新する。"""
    return _load_isotope_data_cached(
        ref_data,
        sheet_num,
        _local_user_data_cache_token(),
    )


# Preserve the existing public cache-clear interface used by tests and local
# workflows while the cached implementation remains private.
load_isotope_data.clear = _load_isotope_data_cached.clear



# =============================================================================
# Coastline loading / 海岸線データの読込
# =============================================================================
@st.cache_data
def load_coastline_data(ref_data, resolution="50m"):
    """Load shared Natural Earth coastline coordinates from CSV.

    ``ref_data`` remains in the signature for compatibility with existing pages.
    All regions currently use the same global coastline coordinate file.
    """
    _ = ref_data
    coastline_files = {
        "50m": "world_coastline_coordinates_50m.csv",
        "110m": "world_coastline_coordinates_110m.csv",
    }
    if resolution not in coastline_files:
        st.error(
            f"Unsupported coastline resolution: {resolution}. "
            "Choose '50m' or '110m'."
        )
        return [], []

    coastline_path = envgeo_assets.asset_path(
        "coastline", coastline_files[resolution]
    )

    try:
        df_coast = pd.read_csv(coastline_path)
        return df_coast['Longitude'].tolist(), df_coast['Latitude'].tolist()
    except Exception as e:
        st.error(f"Failed to load the coastline file: {coastline_path.name} - {e}")
        return [], []
    



# =============================================================================
# Shared Plotly layout / 共通Plotlyレイアウト
# =============================================================================

def apply_common_layout(fig, ref_data, z_min, z_max, x_range=None, y_range=None):
    """
    Applies unified visual styling and dynamic camera perspectives 
    to all Plotly 3D plots based on the selected dataset.
    """
    is_Global = (ref_data == data_source_GLOBAL)
    
    # -------------------------------------------------------------------
    # Perspective and aspect ratio / 視点とアスペクト比
    # -------------------------------------------------------------------
    if is_Global:
        # [Global View] High-altitude perspective overlooking Japan from the Pacific
        camera_setting = dict(
            eye=dict(x=1.2, y=-0.8, z=2.2), # High Z-value for a bird's-eye view
            center=dict(x=0, y=0, z=-0.1)
        )
        target_aspectratio = dict(x=2, y=1, z=0.5)
    else:
        # [Regional View] Lower-altitude perspective centered over Japan (Southwest tilt)
        camera_setting = dict(
            eye=dict(x=-0.8, y=-0.8, z=2.2), # Closer to vertical for detailed regional view
            center=dict(x=0, y=0, z=-0.1)
        )
        target_aspectratio = dict(x=1, y=1, z=1)

    # -------------------------------------------------------------------
    # Scene configuration / Scene設定
    # -------------------------------------------------------------------
    scene_dict = dict(
        aspectmode='manual',
        aspectratio=target_aspectratio,
        zaxis=dict(range=[z_min, z_max]),
        xaxis_title='Longitude E',
        yaxis_title='Latitude N',
        zaxis_title='Water Depth',
        camera=camera_setting
    )
    
    # Apply axis constraints (if specific ranges are provided for regional filtering) / 明示的な範囲指定がある場合は軸範囲を適用する
    if x_range:
        scene_dict['xaxis'] = dict(range=x_range)
    if y_range:
        scene_dict['yaxis'] = dict(range=y_range)
        
    # -------------------------------------------------------------------
    # Final layout update / 最終レイアウト設定
    # -------------------------------------------------------------------
    fig.update_layout(
        scene=scene_dict,
        width=700,
        height=600,
        margin=dict(r=20, l=10, b=10, t=10)
    )
    
    return fig




# =============================================================================
# Colourscale selection / カラースケール選択
# =============================================================================

ISOTOPE_LABEL_STYLES = ("(‰)", "/ ‰", "×1000")


def isotope_figure_label(parameter, style="(‰)", reference=None, *, plotly=False):
    """Format known isotope labels without changing data / 同位体の図ラベルだけを変更する。"""
    symbols = {"d18O": "δ¹⁸O", "dD": "δD", "d-excess": "d-excess"}
    if parameter not in symbols:
        return str(parameter)
    label = symbols[parameter]
    if reference:
        label += f"<sub>{reference}</sub>" if plotly else rf"$_{{\mathrm{{{reference}}}}}$"
    if style == "/ ‰":
        return f"{label} / ‰"
    if style == "×1000":
        return f"10³ × {label}"
    return f"{label} (‰)"


def apply_plotly_isotope_labels(figure, style="(‰)"):
    """Format known Plotly axes and colorbars / 既知の軸とカラーバーの表記を統一する。"""
    aliases = {
        "d18O": "d18O", "δ18O": "d18O", "δ¹⁸O": "d18O", "δ18O (‰)": "d18O",
        "dD": "dD", "δD": "dD", "δD (‰)": "dD",
        "d-excess": "d-excess", "d-excess (‰)": "d-excess",
    }
    def change(title):
        if title is not None and title.text in aliases:
            title.text = isotope_figure_label(aliases[title.text], style, plotly=True)
    for name in ("xaxis", "yaxis", "zaxis"):
        axis = getattr(figure.layout, name, None)
        if axis is not None:
            change(axis.title)
        scene_axis = getattr(figure.layout.scene, name, None)
        if scene_axis is not None:
            change(scene_axis.title)
    change(figure.layout.coloraxis.colorbar.title)
    for trace in figure.data:
        marker = getattr(trace, "marker", None)
        if marker is not None and hasattr(marker, "colorbar"):
            change(marker.colorbar.title)
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None:
            change(colorbar.title)
    return figure


def apply_japanese_font_fallback(figure):
    """Add a Japanese fallback to figure text without changing global settings.

    図の日本語を補完し、アプリ全体のフォント設定は変更しない。
    """
    import importlib.util
    from pathlib import Path
    import re
    from matplotlib import font_manager
    from matplotlib.text import Text

    japanese_text = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
    texts = [text for text in figure.findobj(match=Text) if japanese_text.search(text.get_text())]
    if not texts:
        return True

    # The dependency bundles IPAex Gothic for Cloud and installed applications.
    # Cloudやインストール版では依存パッケージ同梱のIPAexを使用する。
    spec = importlib.util.find_spec("japanize_matplotlib")
    font_name = None
    if spec and spec.origin:
        font_path = Path(spec.origin).parent / "fonts" / "ipaexg.ttf"
        if font_path.is_file():
            if not any(font.fname == str(font_path) for font in font_manager.fontManager.ttflist):
                font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    if not font_name:
        # Existing local environments can use their installed Japanese font.
        # 既存のローカル環境ではインストール済み日本語フォントを使用する。
        available = {font.name for font in font_manager.fontManager.ttflist}
        font_name = next((name for name in (
            "Hiragino Sans", "Yu Gothic", "YuGothic", "Noto Sans CJK JP", "IPAexGothic"
        ) if name in available), None)
    if not font_name:
        return False
    for text in texts:
        # MathText uses a single primary font for non-math text, unlike the
        # normal renderer's glyph fallback; mixed Japanese/math needs it first.
        # 数式を含む文字列の通常部分は先頭フォントのみで描画されるため、
        # 日本語フォントを先頭に置いて欠字を防ぐ。
        families = text.get_fontfamily()
        if text.get_parse_math() and text.get_text().count("$") >= 2:
            families = [font_name, *families]
        else:
            families = [*families, font_name]
        text.set_fontfamily(list(dict.fromkeys(families)))
    return True



def get_custom_colorscale(selected_item):
    """
    Returns a custom colorscale tailored to the selected parameter.
    For depth-related items, the scale is optimized to highlight subtle 
    variations in shallow layers.
    """
    
    # Standard colourscale for non-depth parameters. / 深度以外の既定カラースケール。
    standard_scale = [
        'darkblue', 'blue', 'lightblue', 'lightgreen', 
        'green', 'yellow', 'orange', 'red'
    ]

    # Depth-optimised scale with enhanced shallow-water resolution.
    # 浅海の変化を見やすくした深度用カラースケール。
    # Colors are mapped to normalized values (0.0 to 1.0) / 色は0.0から1.0の正規化値に対応させる
    # The gradients are compressed between 0.0 and 0.3 to maximize / 0.0から0.3に勾配を圧縮して
    # visual contrast in the upper water column (shallow layers) / 表層から浅層のコントラストを強める
    
    depth_keywords = ['Depth_m', 'Water Depth', 'depth']
    
    if selected_item in depth_keywords:
        depth_scale = [
            [0.0, 'red'],         # Surface
            [0.02, 'pink'],
            [0.05, 'orange'],
            [0.1, 'yellow'],
            [0.15, 'lightgreen'],
            [0.3, 'lightblue'],
            [0.6, 'blue'],
            [1.0, 'darkblue']     # Deep water
        ]
        return depth_scale
    
    return standard_scale


CMOCEAN_COLORMAP_VARIABLE_SUGGESTIONS = {
    "Temperature_degC": "cmocean thermal",
    "Temperature": "cmocean thermal",
    "Temp": "cmocean thermal",
    "Salinity": "cmocean haline",
    "Depth_m": "cmocean deep",
    "Water Depth": "cmocean deep",
    "depth": "cmocean deep",
    "d18O": "cmocean balance",
    "dD": "cmocean balance",
    "d-excess": "cmocean delta",
}


def get_plotly_colormap_options(selected_item=None):
    """
    Return reusable Plotly colorscale choices for EnvGeo-Seawater pages.

    EnvGeo-Seawaterの各ページで使い回すPlotly用カラースケール候補を返します。
    cmocean系の名前はPlotlyに組み込まれているため、追加依存なしで利用できます。
    """
    return {
        "EnvGeo variable default": get_custom_colorscale(selected_item),
        "EnvGeo shallow depth": get_custom_colorscale("Depth_m"),
        "cmocean thermal": "thermal",
        "cmocean haline": "haline",
        "cmocean deep": "deep",
        "cmocean dense": "dense",
        "cmocean balance": "balance",
        "cmocean delta": "delta",
        "cmocean oxy": "oxy",
        "cmocean matter": "matter",
        "Jet": "jet",
        "Turbo": "Turbo",
        "Viridis": "Viridis",
        "Plasma": "Plasma",
        "Cividis": "Cividis",
        "RdYlBu": "RdYlBu_r",
    }


def recommended_plotly_colormap_label(selected_item):
    """
    Return the default colormap label for a selected variable.

    既存図との連続性を保つため、初期値はEnvGeo標準にします。
    cmocean系は選択肢として残し、ユーザーが必要に応じて切り替えます。
    """
    return "EnvGeo variable default"


def suggested_cmocean_colormap_label(selected_item):
    """
    Return a cmocean suggestion for a selected oceanographic variable.

    選択された海洋データ変数に対して、試用候補となるcmocean名を返します。
    """
    return CMOCEAN_COLORMAP_VARIABLE_SUGGESTIONS.get(selected_item)


def get_plotly_colormap(selected_item=None, colormap_label=None, reverse=False):
    """
    Resolve a selected colormap label to a Plotly colorscale.

    選択されたカラーマップ名を、Plotlyで使えるcolorscaleへ変換します。
    """
    options = get_plotly_colormap_options(selected_item)
    if colormap_label is None:
        colormap_label = recommended_plotly_colormap_label(selected_item)
    scale = options.get(colormap_label, options["EnvGeo variable default"])
    return reverse_plotly_colorscale(scale) if reverse else scale


def reverse_plotly_colorscale(scale):
    """Reverse named or explicit Plotly scales without mutating the input. / 入力を変更せずPlotlyの色尺度を反転する。"""
    if isinstance(scale, str):
        from plotly.colors import get_colorscale
        scale = get_colorscale(scale)
    if not scale:
        return scale
    if isinstance(scale[0], str):
        return list(reversed(scale))
    return [[1.0 - float(position), color] for position, color in reversed(scale)]


def get_matplotlib_colormap(selected_item=None, colormap_label=None):
    """
    Resolve a selected colormap label to a Matplotlib colormap.

    選択されたカラーマップ名を、Matplotlibで使えるcolormapへ変換します。
    cmoceanが使えない環境では、EnvGeo標準カラーマップへ戻します。
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if colormap_label is None:
        colormap_label = recommended_plotly_colormap_label(selected_item)

    envgeo_default = mcolors.LinearSegmentedColormap.from_list(
        f"envgeo_{selected_item or 'default'}",
        get_custom_colorscale(selected_item),
    )
    if colormap_label == "EnvGeo variable default":
        return envgeo_default
    # Use the same shallow-enhanced palette for any chosen variable.
    # 選択した項目にかかわらず浅層強調カラーマップを使う。
    if colormap_label == "EnvGeo shallow depth":
        return mcolors.LinearSegmentedColormap.from_list(
            "envgeo_shallow_depth", get_custom_colorscale("Depth_m")
        )

    cmocean_names = {
        "cmocean thermal": "thermal",
        "cmocean haline": "haline",
        "cmocean deep": "deep",
        "cmocean dense": "dense",
        "cmocean balance": "balance",
        "cmocean delta": "delta",
        "cmocean oxy": "oxy",
        "cmocean matter": "matter",
    }
    if colormap_label in cmocean_names:
        try:
            import cmocean

            return getattr(cmocean.cm, cmocean_names[colormap_label])
        except Exception:
            return envgeo_default

    matplotlib_names = {
        "Jet": "jet",
        "Turbo": "turbo",
        "Viridis": "viridis",
        "Plasma": "plasma",
        "Cividis": "cividis",
        "RdYlBu": "RdYlBu_r",
    }
    try:
        return plt.get_cmap(matplotlib_names.get(colormap_label, colormap_label))
    except Exception:
        return envgeo_default




# =============================================================================
# Map style configuration / 地図スタイル設定
# =============================================================================

# Offline mode is listed first; pages must pass index=MAP_MODE_DEFAULT_INDEX to the widget.
# オフラインを先頭に置きつつ、既定値は "Standard" を維持する。
MAP_MODE_OPTIONS = [
    "Coastline (offline)",
    "Standard",
    "Satellite",
    "Bathymetry (Sea)",
    "Contour (GSI)",
]
MAP_MODE_DEFAULT = "Standard"
MAP_MODE_DEFAULT_INDEX = MAP_MODE_OPTIONS.index(MAP_MODE_DEFAULT)  # = 1

MAP_MODE_DESCRIPTIONS_JA = {
    "Coastline (offline)": (
        "同梱50m海岸線CSVと緯経線のみで表示します。通信不要です。 / "
        "Offline: bundled 50 m coastline CSV only, no external tiles."
    ),
    "Standard": "APIキー不要のOpenStreetMap背景です。",
    "Satellite": "USGSの衛星画像タイルを使います。",
    "Bathymetry (Sea)": "Esri World Ocean Baseの海底地形背景を使います。",
    "Contour (GSI)": "国土地理院の標準地図タイルを使います。",
}

# -------------------------------------------------------------------
# Connectivity check and offline fallback / 通信確認とオフライン縮退
# -------------------------------------------------------------------

_CONNECTIVITY_CACHE_INTERVAL_S = 60  # re-check at most once per minute / 1分以内に重複確認しない
_CONNECTIVITY_TIMEOUT_S = 3

# Per-mode tile hosts used for connectivity checks.
# モードごとの接続確認先ホスト（モードに対応するタイルサーバー）。
_MODE_TILE_HOSTS: dict = {
    "Standard":          ("tile.openstreetmap.org",                  443),
    "Satellite":         ("basemap.nationalmap.gov",                 443),
    "Bathymetry (Sea)":  ("services.arcgisonline.com",               443),
    "Contour (GSI)":     ("cyberjapandata.gsi.go.jp",                443),
}
_DEFAULT_TILE_HOST = ("tile.openstreetmap.org", 443)


@lru_cache(maxsize=64)
def _check_connectivity_cached(bucket: int, host: str, port: int) -> bool:
    """Inner check keyed to (time-bucket, host, port). Use check_online_connectivity() instead.
    (時間バケット, ホスト, ポート)をキーにキャッシュ。直接呼ばず check_online_connectivity() を使うこと。
    Sockets are closed immediately after the connection test.
    接続確認後にソケットを即座にクローズする。
    """
    try:
        conn = socket.create_connection((host, port), timeout=_CONNECTIVITY_TIMEOUT_S)
        conn.close()
        return True
    except OSError:
        return False


def check_online_connectivity(mode: str = "Standard") -> bool:
    """Return True if the tile server for *mode* is reachable. Result cached for ~60 s.

    Uses the mode-specific tile host (e.g. Satellite → basemap.nationalmap.gov).
    Falls back to the OSM host for unknown modes.

    モードに対応するタイルサーバーに接続できる場合 True を返す。
    約60秒キャッシュ。未知のモードはOSMホストで代替確認する。
    """
    host, port = _MODE_TILE_HOSTS.get(mode, _DEFAULT_TILE_HOST)
    bucket = int(time.time()) // _CONNECTIVITY_CACHE_INTERVAL_S
    return _check_connectivity_cached(bucket, host, port)


def resolve_map_mode(map_mode: str):
    """Resolve effective map mode, falling back to offline if needed.

    Returns (effective_mode, fell_back). fell_back=True means an online mode
    was requested but connectivity to *that mode's* tile server is unavailable;
    pages should show OFFLINE_FALLBACK_WARNING to the user in that case.

    オンラインモードが選ばれたが、そのモードのタイルサーバーに通信できない場合、
    ("Coastline (offline)", True) を返す。ページ側で警告を表示すること。
    """
    if map_mode == "Coastline (offline)":
        return map_mode, False
    if not check_online_connectivity(map_mode):
        return "Coastline (offline)", True
    return map_mode, False


# -------------------------------------------------------------------
# Coastline overlays / 海岸線オーバーレイ
# -------------------------------------------------------------------
# Warning message displayed when falling back to offline mode.
# オフライン縮退時に表示する警告文。
OFFLINE_FALLBACK_WARNING = (
    "⚠️ Online map tiles are unavailable. Showing the local coastline map."
)


def display_effective_map_style(map_mode):
    """Show the actual map style and warn when an online style is unavailable."""
    effective_mode, fell_back = resolve_map_mode(map_mode)
    if fell_back:
        st.warning(OFFLINE_FALLBACK_WARNING)
    st.caption(f"Map style: {effective_mode}")
    return effective_mode


def add_coastline_overlay(fig) -> bool:
    """Overlay the bundled 50 m coastline CSV as a Scattermapbox trace.

    Idempotent: if a trace named ``_coastline_overlay`` already exists on
    *fig*, the function returns True without adding a duplicate.
    冪等: すでに _coastline_overlay トレースが存在する場合は追加せず True を返す。

    Applied to all map modes so that coastlines and observation points remain
    visible even when tile loading fails in the browser.
    全地図モードに重ね、タイル取得がブラウザ側で失敗しても海岸線が残るようにする。

    Returns True if the overlay is present (added now or already existed),
    False if coastline data is unavailable.
    データが利用できなかった場合は False を返す（例外は発生しない）。
    """
    import plotly.graph_objects as go  # avoid circular import at module load time

    # Idempotency guard — do not add a second trace if one already exists.
    if any(getattr(t, "name", None) == "_coastline_overlay" for t in fig.data):
        return True

    lon, lat = load_coastline_data(None, resolution="50m")
    if not lon:
        return False
    fig.add_trace(
        go.Scattermapbox(
            lon=lon,
            lat=lat,
            mode="lines",
            line=dict(width=0.8, color="rgba(70,70,70,0.55)"),
            showlegend=False,
            hoverinfo="none",
            name="_coastline_overlay",
        )
    )
    return True


def plot_bundled_coastline(ax, *, transform=None, zorder=None, resolution="50m", **kwargs):
    """Plot the bundled coastline CSV onto a Cartopy Axes (or any Axes-like object).

    Retrieves coordinate data via :func:`load_coastline_data` and calls
    ``ax.plot(lon, lat, ...)`` with the supplied keyword arguments.
    Does **not** invoke Cartopy's shapefile downloader.
    バンドル済み海岸線CSVをMatplotlib/Cartopy Axesに描画する。
    Cartopyのダウンローダーは呼び出さない。

    Parameters
    ----------
    ax:
        Matplotlib/Cartopy Axes (or any duck-typed object with a ``plot`` method).
    transform:
        Cartopy coordinate reference system (e.g. ``ccrs.PlateCarree()``).
    zorder:
        Drawing order passed to ``ax.plot``.
    resolution:
        Coastline CSV resolution tag forwarded to :func:`load_coastline_data`.
    **kwargs:
        Any additional keyword arguments forwarded to ``ax.plot``.

    Returns
    -------
    bool
        True if the coastline was plotted, False if no data was available.
    """
    lon, lat = load_coastline_data(None, resolution=resolution)
    if not lon:
        return False
    plot_kwargs = dict(kwargs)
    if transform is not None:
        plot_kwargs["transform"] = transform
    if zorder is not None:
        plot_kwargs["zorder"] = zorder
    ax.plot(lon, lat, **plot_kwargs)
    return True


# -------------------------------------------------------------------
# Self-contained Plotly HTML export / 自己完結Plotly HTML出力
# -------------------------------------------------------------------

_PLOTLY_HTML_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "responsive": True,
}


def figure_to_self_contained_html(fig) -> bytes:
    """Return self-contained HTML bytes for *fig* with Plotly.js embedded inline.

    Uses ``include_plotlyjs=True`` so the saved file works offline without a CDN.
    The Plotly toolbar and scroll-zoom are always enabled in the saved file.

    Plotly.jsを埋め込んだ自己完結HTML（バイト列）を返す。
    保存後もCDN不要でオフライン閲覧・操作が可能。

    Parameters
    ----------
    fig:
        A Plotly figure object (``plotly.graph_objects.Figure`` or compatible).

    Returns
    -------
    bytes
        UTF-8-encoded HTML with Plotly.js inlined (~4–5 MB).
    """
    # Export a copy so viewport sizing never changes the figure shown in Streamlit.
    import plotly.graph_objects as go
    export_fig = go.Figure(fig)
    # Plotly's default figure dimensions apply when an axis is not specified.
    original_width = float(export_fig.layout.width or 700)
    original_height = float(export_fig.layout.height or 450)
    aspect_ratio = original_width / original_height
    has_3d_scene = any(getattr(trace, "type", "") in {
        "scatter3d", "surface", "mesh3d", "cone", "streamtube", "volume", "isosurface"
    } for trace in export_fig.data)
    export_fig.update_layout(width=None, height=None, autosize=True)
    html_str = export_fig.to_html(
        include_plotlyjs=True,
        full_html=True,
        config={**_PLOTLY_HTML_CONFIG, "toImageButtonOptions": {"filename": build_figure_filename("envgeo_plot").removesuffix(".png")}},
        default_width="100%",
        default_height="100%",
    )
    container_css = (
        "body > div { width: 100%; height: 100%; flex: none; } "
        if has_3d_scene else
        f"body > div {{ width: min(100vw, {aspect_ratio * 100:.12g}vh); "
        f"aspect-ratio: {original_width:.12g} / {original_height:.12g}; flex: none; }} "
    )
    viewport_css = (
        "<style>html, body { width: 100%; height: 100%; margin: 0; } "
        "body { display: flex; align-items: center; justify-content: center; } "
        + container_css +
        ".plotly-graph-div { width: 100%; height: 100%; }</style>"
    )
    html_str = html_str.replace("</head>", viewport_css + "</head>", 1)
    return html_str.encode("utf-8")


# -------------------------------------------------------------------
# Plotly map layout and tiles / Plotly地図レイアウトとタイル
# -------------------------------------------------------------------
def add_graticule_overlay(fig, lat_step: int = 30, lon_step: int = 30) -> None:
    """Add lat/lon graticule lines to the Plotly Mapbox figure.

    Intended for offline (white-bg) mode where no tile background is present.
    Each parallel and meridian is drawn as an independent line segment group,
    using None separators, to avoid artefacts across the antimeridian.

    オフライン地図（白背景）用の経緯線オーバーレイ。
    日付変更線をまたぐ描画アーティファクトを避けるため、
    None区切りで各線を独立した線分として描く。
    """
    import plotly.graph_objects as go  # avoid circular import at module load time

    lons_g: list = []
    lats_g: list = []

    # Parallels — horizontal lines at each lat_step degree
    for lat in range(-90, 91, lat_step):
        for lon in range(-180, 181):
            lons_g.append(float(lon))
            lats_g.append(float(lat))
        lons_g.append(None)
        lats_g.append(None)

    # Meridians — vertical lines at each lon_step degree
    # Split at the poles to keep each meridian as a tidy segment.
    for lon in range(-180, 181, lon_step):
        for lat in range(-90, 91):
            lons_g.append(float(lon))
            lats_g.append(float(lat))
        lons_g.append(None)
        lats_g.append(None)

    fig.add_trace(
        go.Scattermapbox(
            lon=lons_g,
            lat=lats_g,
            mode="lines",
            line=dict(width=0.4, color="rgba(150,150,150,0.35)"),
            showlegend=False,
            hoverinfo="none",
            name="_graticule_overlay",
        )
    )


def standardize_map_colorbars(fig):
    """Keep map colorbars readable over any basemap without shrinking the map. / 地図を縮めず、背景上でも読みやすいカラーバーにする。"""
    style = dict(x=0.98, xanchor="right", y=0.5, yanchor="middle",
                 len=0.7, thickness=15, bgcolor="rgba(255,255,255,0.75)",
                 bordercolor="rgba(150,150,150,0.5)", borderwidth=1,
                 # Dark text on the white box, also in Streamlit's dark theme.
                 # 白い枠の上なので、ダークテーマでも文字は濃色にする。
                 tickfont=dict(color=LIGHT_FIGURE_INK),
                 title=dict(font=dict(color=LIGHT_FIGURE_INK)))
    # Map legends also sit on white boxes / 地図の凡例も白枠のため濃色にする。
    fig.update_layout(legend_font_color=LIGHT_FIGURE_INK, legend_title_font_color=LIGHT_FIGURE_INK)
    for key in fig.layout:
        if key.startswith("coloraxis") and getattr(fig.layout, key, None) is not None:
            getattr(fig.layout, key).colorbar.update(style)
    for trace in fig.data:
        marker = getattr(trace, "marker", None)
        if marker is not None and getattr(marker, "showscale", False):
            marker.colorbar.update(style)
    return fig


def apply_map_style(fig, map_mode):
    """Apply the selected background tile layer to the Mapbox figure.

    Handles offline fallback internally via resolve_map_mode().  Pages should
    call resolve_map_mode() first and show OFFLINE_FALLBACK_WARNING when
    fell_back is True.  All tile sources have been verified for web-use
    licensing.  Note: CARTO basemaps now require an API key; Standard uses OSM.

    resolve_map_mode() でオフライン縮退を処理する。ページ側は先に
    resolve_map_mode() を呼び、fell_back=True なら警告を表示すること。
    """
    effective_mode, _ = resolve_map_mode(map_mode)

    if effective_mode == "Coastline (offline)":
        # Offline: white background only — no external tile URL at all.
        # オフライン: 白背景のみ。外部タイルURLは一切設定しない。
        fig.update_layout(mapbox_style="white-bg")

    elif effective_mode == "Standard":
        fig.update_layout(mapbox_style="open-street-map")

    elif effective_mode == "Satellite":
        fig.update_layout(
            mapbox_style="white-bg",
            mapbox_layers=[{
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    # USGS
                    "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}"],
                "sourceattribution": "USGS",
            }]
        )

    elif effective_mode == "Bathymetry (Sea)":
        fig.update_layout(
            mapbox_style="white-bg",
            mapbox_layers=[{
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    # Esri World Ocean Base
                    "https://services.arcgisonline.com/arcgis/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}"
                ],
                "sourceattribution": "Tiles &copy; Esri &mdash; Sources: GEBCO, NOAA, CHS, OSU, UNH, CSUMB, National Geographic, DeLorme, NAVTEQ, and Esri",
            }]
        )

    elif effective_mode == "Contour (GSI)":
        fig.update_layout(
            mapbox_style="white-bg",
            mapbox_layers=[{
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    # Geospatial Information Authority of Japan (GSI) tiles
                    "https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"],
                "sourceattribution": "国土地理院 (GSI)",
            }]
        )

    # Unified layout settings for maximum map area
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))

    # Always overlay the bundled coastline so position reference is visible even
    # when online tile fetching fails in the browser.  Idempotent — safe to call
    # even if the page already added the overlay.
    add_coastline_overlay(fig)

    return fig


def apply_standard_map_layout(fig, height=480):
    """Apply the reusable full-width Plotly Mapbox layout used by map pages.

    Keep the legend inside the map so it remains readable without causing
    Plotly to reserve an external margin and shrink the geographic viewport.
    凡例を地図内に重ね、外側余白による地図領域の縮小を防ぐ。
    """
    fig.update_layout(
        mapbox=dict(domain=dict(x=[0.0, 1.0], y=[0.0, 1.0])),
        margin=dict(l=0, r=0, t=0, b=0, autoexpand=False),
        autosize=True,
        height=height,
        legend=dict(
            x=0.01,
            y=0.01,
            xanchor="left",
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(150,150,150,0.5)",
            borderwidth=1,
            # Dark text on the white legend box, also in the dark theme.
            # 白い凡例枠の上なので、ダークテーマでも文字は濃色にする。
            font=dict(color=LIGHT_FIGURE_INK),
        ),
    )
    return fig



# =============================================================================
# Cache management / キャッシュ管理
# =============================================================================

def clear_app_cache():
    """Clear Streamlit data caches for the current process. / 現在のプロセスのStreamlitデータキャッシュを消去する。"""
    st.cache_data.clear()



# =============================================================================
# Depth-profile segmentation / 深度プロファイルの分割
# Insert NaN rows between observation groups to prevent false line connections.
# 観測群の間にNaN行を入れ、誤った線の接続を防ぐ。
# =============================================================================

def insert_gap_rows(df):
    """
    Inserts blank (NaN-filled) rows at the boundaries of observation groups
    to prevent visual artifacts (unintended line connections) in plots.
    """
    # [Safety measure] Reset index to ensure sequential processing / [安全対策] 連続処理のためにインデックスを振り直す
    df = df.reset_index(drop=True)

    # Columns used to define a unique observation group / グループを識別する列
    check_cols = ['Latitude_degN', 'Longitude_degE', 'Year', 'Month', 'reference']
    

    # Create a temporary dataframe for boundary detection / 境界検出用の一時DataFrameを作成する
    tmp_check = df[check_cols].copy()
    
    # [Crucial] Convert NaN to strings consistently / [重要] NaNを一貫した文字列に変換する
    # This keeps grouping stable even for datasets with missing metadata (e.g., NASA) / メタデータ欠損を含むデータセットでも安定してグループ化できる
    for col in check_cols:
        tmp_check[col] = tmp_check[col].fillna('UNKNOWN').astype(str)

    # Detect row-to-row transitions: does the current row differ from the previous one? / 前の行と異なるかどうかでグループ境界を検出する
    is_new_group = tmp_check.ne(tmp_check.shift()).any(axis=1)

    # Get indices for group starts (excluding the first row) / 先頭行を除くグループ開始位置を取得する
    new_group_indices = df.index[is_new_group].tolist()
    if 0 in new_group_indices:
        new_group_indices.remove(0)


    # 空白行を挿入（インデックスに0.5を足して間に挟み込む）
    # Create placeholder rows with fractional indices to insert them in between
    # Using 0.5 offset ensures they are sorted correctly between original rows
    # Concatenate and sort to weave the blank rows into the dataset / 連結して並べ替え、空白行をデータ列の間に差し込む
    gap_indices = [i - 0.5 for i in new_group_indices]
    new_index = sorted(df.index.tolist() + gap_indices)
    
    df_final = df.reindex(new_index).reset_index(drop=True)
    
    return df_final

   

# =============================================================================
# Filtered-data statistics and reports / 絞り込みデータの統計とレポート
# =============================================================================
def summarize_filtered_data(df):
    """
    Return compact statistics for sidebar-filtered data.

    サイドバーで抽出されたデータの概要統計を返します。
    Streamlit表示から切り離しておくことで、pytestで確認しやすくします。
    """
    stats_columns = ["d18O", "dD", "d-excess", "Salinity", "Temperature_degC", "Depth_m"]
    summary = {}

    for col in stats_columns:
        if col not in df.columns:
            continue

        # Preserve source rows while excluding non-finite numbers from statistics.
        # 元の行は保持し、統計には有限な数値だけを使用する。
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        summary[col] = {
            "count": int(values.count()),
            "mean": np.nan if values.empty else float(values.mean()),
            "std": np.nan if values.empty else float(values.std(ddof=0)),
            "min": np.nan if values.empty else float(values.min()),
            "max": np.nan if values.empty else float(values.max()),
        }

    if QUALITY_FLAG_COLUMN in df.columns:
        flags = df[QUALITY_FLAG_COLUMN].fillna("").astype(str)
        quality_flag_count = int((flags != "").sum())
    else:
        quality_flag_count = 0

    return {
        "row_count": int(len(df)),
        "quality_flag_count": quality_flag_count,
        "statistics": summary,
    }


def filtered_statistics_dataframe(summary):
    """
    Convert sidebar-filtered summary statistics into a table.

    サイドバー抽出データの統計情報を、表示・CSV/PDF出力しやすい表へ変換します。
    """
    statistic_rows = []
    for col, values in summary["statistics"].items():
        statistic_rows.append(
            {
                "Parameter": col,
                "Count": values["count"],
                "Mean": values["mean"],
                "Stdev": values["std"],
                "Min": values["min"],
                "Max": values["max"],
            }
        )

    if not statistic_rows:
        return pd.DataFrame(columns=["Parameter", "Count", "Mean", "Stdev", "Min", "Max"])

    return pd.DataFrame(statistic_rows)


def build_filtered_report_tables(df, filter_conditions=None, selected_counts=None):
    """
    Build report tables for sidebar-filtered data.

    フィルタ済みデータのCSV/PDFレポートに使う表を作ります。
    """
    summary = summarize_filtered_data(df)
    overview_df = pd.DataFrame(
        [
            {"Item": "Report generated", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {"Item": "Rows", "Value": summary["row_count"]},
            {"Item": "Quality flags", "Value": summary["quality_flag_count"]},
        ]
    )

    if filter_conditions is None:
        filter_conditions = {}
    filter_df = pd.DataFrame(
        [{"Item": key, "Value": value} for key, value in filter_conditions.items()]
    )

    if selected_counts is None:
        selected_counts = {}
    selected_counts_df = pd.DataFrame(
        [{"Item": key, "Value": value} for key, value in selected_counts.items()]
    )

    statistics_df = filtered_statistics_dataframe(summary)
    return overview_df, filter_df, selected_counts_df, statistics_df


def build_filtered_report_csv(df, filter_conditions=None, selected_counts=None):
    """
    Return a UTF-8 BOM CSV report for sidebar-filtered data.

    Excelで開きやすいようにUTF-8 BOM付きCSVとして返します。
    """
    overview_df, filter_df, selected_counts_df, statistics_df = build_filtered_report_tables(
        df,
        filter_conditions,
        selected_counts,
    )

    overview_export = overview_df.copy()
    overview_export.insert(0, "Section", "Overview")
    filter_export = filter_df.copy()
    filter_export.insert(0, "Section", "Filter Conditions")
    selected_counts_export = selected_counts_df.copy()
    selected_counts_export.insert(0, "Section", "Filtered Data Counts")
    statistics_export = statistics_df.rename(columns={"Parameter": "Item"}).copy()
    statistics_export.insert(0, "Section", "Statistics")

    return pd.concat(
        [overview_export, filter_export, selected_counts_export, statistics_export],
        ignore_index=True,
        sort=False,
    ).to_csv(index=False).encode("utf-8-sig")


def render_filtered_report_download(
    df,
    filter_conditions=None,
    selected_counts=None,
    key_prefix="filtered_data",
    prepared=False,
    on_demand=False,
):
    """
    Render a CSV download button for sidebar-filtered data.

    各ページで再利用できる、フィルタ済みデータ概要CSVのダウンロードボタンです。
    """
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M")
    def build_csv():
        return build_filtered_report_csv(df, filter_conditions, selected_counts)

    download = render_prepared_export if prepared and not on_demand else st.download_button
    download(
        "Download filtered-data summary CSV",
        data=build_csv if on_demand else build_csv(),
        file_name=f"envgeo_filtered_data_summary_{timestamp}.csv",
        mime="text/csv",
        key=f"{key_prefix}_download_filtered_summary_csv",
        help="Export filter conditions, row counts, quality-flag counts, and summary statistics as CSV.",
        **({"on_click": "ignore"} if on_demand else {}),
    )



# =============================================================================
# Data-table display / データ表の表示
# =============================================================================

def render_csv_download_guidance():
    st.caption(
        'For reuse or upload to another page, use the download buttons. '
        'The table toolbar may add a row-number column.'
    )


def display_separate_filtered_tables(reference_df, uploaded_df, required_columns, plot_name,
                                     uploaded_extra_required=(), reference_condition=None,
                                     uploaded_condition=None, condition_reason='Not displayed by plot settings',
                                     uploaded_required_columns=None, require_finite=False,
                                     uploaded_condition_reason=None, plot_description=None,
                                     dataframe_keys=False, widget_key_prefix=None,
                                     prepared_downloads=False, on_demand=False, revision_key=None):
    """Display filtered rows separately, marking invalid plot inputs.

    必要に応じて無限大も無効な入力として記録する。
    ``widget_key_prefix`` can distinguish UI generations without changing filenames.
    """
    widget_key_prefix = widget_key_prefix or plot_name
    if revision_key is None:
        render_csv_download_guidance()
    else:
        hide_direct_table_csv_downloads(f'{widget_key_prefix}_filtered_')
        st.caption("Open a table, then prepare its CSV. The download opens in a separate dialog.")
    revision = st.session_state[revision_key] if revision_key is not None else None

    def build_table(frame, suffix, extra):
        table = frame.copy()
        reasons = pd.Series('', index=table.index, dtype=object)
        base_columns = uploaded_required_columns if suffix == 'uploaded' and uploaded_required_columns is not None else required_columns
        for col in dict.fromkeys([*base_columns, *extra]):
            values = table[col] if col in table else pd.Series(float('nan'), index=table.index)
            numeric = pd.to_numeric(values, errors='coerce')
            # Pages with finite-only plots can opt in without changing other pages.
            # 非有限値を除くページだけが指定し、他ページの判定は維持する。
            if require_finite:
                numeric = numeric.replace([np.inf, -np.inf], np.nan)
            missing = numeric.isna()
            reasons.loc[missing] = reasons.loc[missing].apply(
                lambda text: (text + '; ' if text else '') + f'Missing or invalid {col}'
            )
        condition = uploaded_condition if suffix == 'uploaded' else reference_condition
        if condition is not None:
            excluded = ~condition(table).fillna(False)
            # Permit row-specific upload reasons without changing existing callers.
            # 他のページは従来どおり、必要なページだけ行別の除外理由を使う。
            reason_source = (uploaded_condition_reason if suffix == 'uploaded' and uploaded_condition_reason is not None else condition_reason)
            if callable(reason_source):
                details = reason_source(table).reindex(table.index).fillna('Not displayed by plot settings')
                reasons.loc[excluded] = [
                    (text + '; ' if text else '') + str(detail)
                    for text, detail in zip(reasons.loc[excluded], details.loc[excluded])
                ]
            else:
                reasons.loc[excluded] = reasons.loc[excluded].apply(
                    lambda text: (text + '; ' if text else '') + reason_source
                )
        table['Plotted'] = reasons.eq('')
        table['Plot exclusion reason'] = reasons
        # Keep page-local grouping identifiers out of user-facing exports.
        # ページ内だけで使うグループ識別子は表・CSVに含めない。
        if plot_name == 'depth_profile':
            table = table.drop(columns=['_envgeo_depth_profile_group', '_envgeo_depth_profile_method', '_envgeo_depth_profile_row'], errors='ignore')
        return table

    def render_dataset(label, frame, suffix, extra):
        key = f"{widget_key_prefix}_filtered_{suffix}"

        def render_table(table):
            plot_label = plot_description or {'ts_diagram': 'the T–S diagram',
                          'custom_parameter_plot': 'the custom parameter plot',
                          'depth_profile': 'the depth profile',
                          'isotope_hydrographic_map': 'the static map'}.get(plot_name, plot_name)
            st.caption(f'Plotted refers to {plot_label}; all filtered rows are included.')
            display = table.astype(str).replace(['<NA>', 'nan', 'NaT', 'None'], '')
            if dataframe_keys or revision_key is not None:
                with st.container(key=f'{key}_table'):
                    st.dataframe(display, **stretch_width_kwargs(st.dataframe))
            else:
                st.dataframe(display, **stretch_width_kwargs(st.dataframe))

        download_label = f'Download filtered {suffix} data (CSV)'
        file_name = f'{plot_name}_{suffix}.csv'
        if on_demand:
            # Opening the table reruns only this panel. / 表を開いたときはこの欄だけを再実行する。
            @st.fragment
            def render_table_panel():
                table = None
                panel = st.expander(label, key=f'{key}_panel', on_change="rerun")
                if panel.open:
                    with panel:
                        table = build_table(frame, suffix, extra)
                        render_table(table)
                if revision_key is not None:
                    # A previous run's button cannot prepare this run's CSV.
                    # 前回の描画で表示されたボタンからは、今回のCSVを作れない。
                    def build_csv():
                        current_table = table if table is not None else build_table(frame, suffix, extra)
                        return current_table.to_csv(index=False).encode('utf-8-sig')

                    render_prepared_export(
                        download_label, build_csv, file_name, 'text/csv', key=f'{key}_csv',
                        preparation_key=f'{key}_prepare_{revision}', ready=table is not None,
                        is_current=lambda: st.session_state.get(revision_key) == revision,
                    )

            render_table_panel()
            if revision_key is None:
                st.download_button(
                    download_label,
                    lambda: build_table(frame, suffix, extra).to_csv(index=False).encode('utf-8-sig'),
                    file_name=file_name, mime='text/csv', key=f'{key}_csv', on_click="ignore",
                )
        else:
            table = build_table(frame, suffix, extra)
            with st.expander(label, expanded=False):
                render_table(table)
                download = render_prepared_export if prepared_downloads else st.download_button
                download(download_label, table.to_csv(index=False).encode('utf-8-sig'),
                         file_name=file_name, mime='text/csv', key=f'{key}_csv')

    render_dataset('Filtered reference dataset (CSV)', reference_df, 'reference', ())
    if not uploaded_df.empty:
        render_dataset('Filtered uploaded dataset (CSV)', uploaded_df, 'uploaded', uploaded_extra_required)



def display_isotope_table(df, title="Filtered dataset (CSV)"):
    """
    Format and render the dataframe in a Streamlit expander.
    Includes integer conversion for dates and string-casting to prevent Arrow errors.
    """
    with st.expander(title, expanded=False):
        # Define priority columns (Safety check included for missing columns) / 欠損列に配慮しつつ優先列を定義する
        target_cols = [
            'reference','Cruise', 'Station', 'Date', 'Year', 'Month', 
            'Longitude_degE', 'Latitude_degN', 'Depth_m', 
            'Temperature_degC', 'Salinity', 'd18O', 'dD', 'd-excess',
            QUALITY_FLAG_COLUMN, QUALITY_ORIGINAL_VALUE_COLUMN
        ]
        
        # Extract only existing columns to avoid KeyError / KeyErrorを避けるため存在する列だけを抜き出す
        available_cols = [c for c in target_cols if c in df.columns]
        df_display = df[available_cols].copy()
        
        # Convert date fields to nullable integers. / 年月をnullable整数へ変換する。
        for col in ['Year', 'Month']:
            if col in df_display.columns:
                df_display[col] = pd.to_numeric(df_display[col], errors='coerce').astype('Int64')
        
        # Cast values for stable Streamlit Arrow display. / Arrow表示を安定させるため文字列化する。
        df_display = df_display.astype(str)

        # Show missing values as blank cells. / 欠損値は空欄として表示する。
        df_display = df_display.replace(['<NA>', 'nan', 'None'], '')

        st.dataframe(df_display)
        render_quality_flag_criteria_note()


# =============================================================================
# Data filtering and selection summary / データ絞り込みと選択結果の要約
# Figure styling remains in individual page scripts. / 図の調整は各ページで行う。
# =============================================================================
# Preserve NaN gap rows in every filter condition to maintain depth-profile segmentation.
# 各フィルター条件で`df[col].isna()`を残し、深度プロファイルのgap rowを保持する。


# -------------------------------------------------------------------
# Uploaded-data filter support / アップロードデータの絞り込み補助
# -------------------------------------------------------------------
def _uploaded_filter_state_key(filter_key):
    """Return the session-state key used by a page's uploaded-data filter."""
    return f"uploaded_data_filter::{filter_key}"


def uploaded_dataset_selected(filter_key, state=None):
    """Return whether the shared Dataset chooser includes uploaded rows."""
    state = st.session_state if state is None else state
    return bool(
        state.get(_uploaded_filter_state_key(filter_key), {}).get(
            "include_uploaded_dataset", False
        )
    )


def combine_reference_and_uploaded_for_filtering(reference_df, uploaded_df):
    """Build a page-local dataframe for one common filtering workflow.

    This does not modify the loaded reference data or the session upload.  It
    simply lets the Dataset selector and range controls operate on both row
    sources during the current page run.
    読み込んだ参照データやセッション内アップロードは変更せず、現在のページ実行時だけ
    Dataset選択と範囲指定を両方の行に適用できるDataFrameを作る。
    """
    reference_copy = reference_df.copy()
    if uploaded_df is None or uploaded_df.empty:
        return reference_copy

    uploaded_copy = uploaded_df.copy()
    # A frame containing only empty/all-NA rows contributes no observations.
    # Excluding it avoids Pandas' future dtype-inference warning while keeping
    # ordinary gap rows in a non-empty frame unchanged.
    # 空行・全NA行だけのDataFrameは観測値を持たない。これを結合対象から外すことで、
    # Pandasの将来のdtype推論警告を避けつつ、データを持つDataFrame内のgap rowは保持する。
    frames = [
        frame
        for frame in (reference_copy, uploaded_copy)
        if not frame.dropna(how="all").empty
    ]
    if not frames:
        return reference_copy
    if len(frames) == 1:
        return frames[0]

    # Pandas also warns when an otherwise non-empty input has a column that is
    # entirely NA while another input contributes values for that column. Drop
    # such columns only for the concat operation, then restore the complete
    # input schema and its original order afterwards.
    # Pandasは、片方の入力に全NAの列があり他方が同じ列へ値を持つ場合にも警告する。
    # 結合時だけその列を外し、後から元の列集合と順番を復元する。
    column_order = list(dict.fromkeys(column for frame in frames for column in frame.columns))
    concat_frames = [frame.dropna(axis=1, how="all") for frame in frames]
    combined = pd.concat(concat_frames, ignore_index=True, sort=False)
    for column in column_order:
        if column not in combined.columns:
            combined[column] = pd.NA
    return combined.reindex(columns=column_order)


def split_uploaded_rows(filtered_df, dataset_label=UPLOADED_DATA_LABEL):
    """Return reference rows and selected uploaded rows from a filtered frame."""
    if filtered_df is None or filtered_df.empty:
        empty = pd.DataFrame(columns=getattr(filtered_df, "columns", None))
        return empty, empty.copy()
    upload_mask = filtered_df["Dataset"].eq(dataset_label)
    return (
        filtered_df.loc[~upload_mask].copy(),
        filtered_df.loc[upload_mask].copy(),
    )


MISSING_FILTER_FIELDS = {
    "Year": "Sampling year",
    "Month": "Sampling month",
    "Depth_m": "Water depth",
    "Temperature_degC": "Water temperature",
}
MISSING_FILTER_INCLUDE = "include_unknown"
MISSING_FILTER_REQUIRE = "require_known"
MISSING_FILTER_POLICIES = {
    MISSING_FILTER_INCLUDE: "Include unknown values",
    MISSING_FILTER_REQUIRE: "Require known values for selected fields",
}


def validate_missing_filter_settings(filters):
    """Validate optional policy settings. / 任意の欠測設定を検証する。"""
    policy = filters.get("missing_value_policy", MISSING_FILTER_INCLUDE)
    fields = filters.get("missing_value_fields", list(MISSING_FILTER_FIELDS))
    if not isinstance(policy, str) or policy not in MISSING_FILTER_POLICIES:
        raise ValueError("Invalid filter missing_value_policy.")
    if (not isinstance(fields, list)
            or any(not isinstance(field, str) or field not in MISSING_FILTER_FIELDS for field in fields)
            or len(fields) != len(set(fields))):
        raise ValueError("Invalid filter missing_value_fields.")


def missing_filter_flags(frame, fields):
    """Identify unknown filter values. / 絞り込み項目の不明値を判定する。"""
    return pd.DataFrame(
        {
            field: ~np.isfinite(pd.to_numeric(
                frame.get(field, pd.Series(np.nan, index=frame.index)), errors="coerce"
            ).to_numpy(dtype=float, na_value=np.nan))
            for field in fields
        },
        index=frame.index,
    )


def filter_uploaded_data_for_sidebar(
    uploaded_df, filter_key, state=None, respect_visibility=True
):
    """Apply the common Data filtering choices to an uploaded-data copy.

    Uploaded rows remain independent from the reference dataframe: this helper
    only determines which uploaded rows are rendered as an overlay.  A missing
    uploaded column is deliberately ignored, so a partially mapped upload can
    still be used by pages that do not need that particular measurement.
    """
    if uploaded_df is None:
        return pd.DataFrame()

    result = uploaded_df.copy()
    state = st.session_state if state is None else state
    settings = state.get(_uploaded_filter_state_key(filter_key), {})
    if (
        settings.get("uploaded_dataset_mode", False)
        and not settings.get("include_uploaded_dataset", False)
    ):
        return result.iloc[0:0].copy()
    if respect_visibility and not settings.get("show", True):
        return result.iloc[0:0].copy()
    include_uploaded_dataset = settings.get("include_uploaded_dataset", False)
    if not settings.get("apply_reference_filters", False) and not include_uploaded_dataset:
        return result

    # Dataset, reference, and Transect choices identify bundled reference
    # records. Uploads are normally labelled "Uploaded data" and can omit a
    # reference field, so applying those choices would hide every overlay by
    # default. Month is a shared physical field and is safe to apply when it is
    # supplied by the upload.
    categorical_filters = {"Month": settings.get("selected_months")}
    for column, selected_values in categorical_filters.items():
        if column in result.columns and selected_values is not None:
            result = result[result[column].isin(selected_values)].copy()

    numeric_filters = {
        "Year": settings.get("year_range"),
        "Longitude_degE": settings.get("longitude_range"),
        "Latitude_degN": settings.get("latitude_range"),
        "Depth_m": settings.get("depth_range"),
        "Salinity": settings.get("salinity_range"),
        "d18O": settings.get("d18o_range"),
        "Temperature_degC": settings.get("temperature_range"),
    }
    for column, value_range in numeric_filters.items():
        if column not in result.columns or value_range is None:
            continue
        values = pd.to_numeric(result[column], errors="coerce")
        result = result[values.between(value_range[0], value_range[1])].copy()
    if settings.get("missing_value_policy") == MISSING_FILTER_REQUIRE:
        fields = settings.get("missing_value_fields", MISSING_FILTER_FIELDS)
        result = result.loc[~missing_filter_flags(result, fields).any(axis=1)].copy()
    return result


def render_missing_filter_decisions(frame, flags, excluded, policy, prepared, *, on_demand=False):
    """Show and export missing-value decisions. / 欠測行の採否を表示・保存する。"""
    unknown = flags.any(axis=1)
    label = MISSING_FILTER_POLICIES[policy]
    with st.expander("Missing-value decisions", expanded=False):
        st.caption(
            "These decisions cover rows that passed the other data filters. "
            "A row can have more than one unknown field. Plot and interpolation "
            "eligibility are reported separately."
        )
        st.write(
            f"{label}. Accepted: {(~excluded).sum():,} · "
            f"Accepted with unknown values: {(unknown & ~excluded).sum():,} · "
            f"Excluded for unknown values: {excluded.sum():,}"
        )
        if not flags.empty:
            st.caption("Unknown by field: " + " · ".join(
                f"{MISSING_FILTER_FIELDS[field]}: {count:,}"
                for field, count in flags.sum().items()
            ))

        def build_csv():
            identifiers = [
                "Dataset", "Uploaded source Dataset", "reference", "Cruise", "Station",
                "Bottle", "Source_row", "Longitude_degE", "Latitude_degN", *MISSING_FILTER_FIELDS,
            ]
            decisions = frame.reindex(columns=identifiers).copy()
            decisions.insert(0, "Row before missing-value policy", np.arange(1, len(frame) + 1))
            decisions["Missing value policy"] = label
            decisions["Accepted by data filters"] = ~excluded
            unknown_fields = pd.Series("", index=frame.index)
            for field in flags:
                unknown_fields += np.where(flags[field], f"{field}; ", "")
            decisions["Filter decision reason"] = np.where(
                excluded, "Excluded: unknown " + unknown_fields.str.rstrip("; "),
                np.where(unknown, "Accepted with unknown " + unknown_fields.str.rstrip("; "),
                         "Matches filter conditions"),
            )
            return decisions.to_csv(index=False).encode("utf-8-sig")

        download = render_prepared_export if prepared and not on_demand else st.download_button
        download(
            "Download missing-value decisions (CSV)",
            build_csv if on_demand else build_csv(),
            file_name="envgeo_missing_value_decisions.csv",
            mime="text/csv",
            key="sidebar_missing_value_decisions_csv",
            **({"on_click": "ignore"} if on_demand else {}),
        )


# -------------------------------------------------------------------
# Shared sidebar filter / 共通サイドバー絞り込み
# -------------------------------------------------------------------
def invalid_month_exclusion_table(rows):
    """Prepare a user-facing copy of rows rejected at the month-filter stage. / 月フィルターで除外された行を表示用にコピーする。"""
    table = rows.copy()
    dataset = table.get("Dataset", pd.Series("", index=table.index)).fillna("").astype(str)
    source = table.get(OVERLAP_SOURCE_COLUMN, pd.Series("", index=table.index)).fillna("").astype(str)
    source = source.where(source.str.strip().ne(""), dataset)
    if "_EnvGeoDataOrigin" in table.columns:
        origin = table["_EnvGeoDataOrigin"].fillna("").astype(str)
        source = source.where(~origin.eq("User-uploaded data"), UPLOADED_DATA_LABEL)
    source = source.where(~dataset.eq(UPLOADED_DATA_LABEL), UPLOADED_DATA_LABEL)
    source = source.where(source.str.strip().ne(""), "Unknown")
    label = "Data source"
    while label in table.columns:
        label += " (filter)"
    table.insert(0, label, source)
    internal = [c for c in table.columns if c in {
        OVERLAP_SOURCE_COLUMN, OVERLAP_SOURCE_ROW_COLUMN, "_EnvGeoDataOrigin"
    } or str(c).startswith("_envgeo_depth_profile_")]
    table = table.drop(columns=internal, errors="ignore")
    first = [c for c in (label, "Month", QUALITY_FLAG_COLUMN, QUALITY_ORIGINAL_VALUE_COLUMN)
             if c in table.columns]
    return table.loc[:, first + [c for c in table.columns if c not in first]]


WATER_DEPTH_SLIDER_STEP_M = 10


def water_depth_slider_limits(values, initial_range=None):
    """Share depth slider limits with settings preview / 水深の入力範囲を設定の試算と共有する。"""
    low, high = (0, 0) if values.empty else (math.floor(values.min()), math.ceil(values.max()))
    maximum = high + 1 if low == high else high
    default = (low, maximum) if low == high else (max(0, low), high)
    if initial_range is not None:
        # Keep both Mapping bounds reachable in 10 m steps. / Mappingの両端を10 m刻みで選択可能にする。
        step = WATER_DEPTH_SLIDER_STEP_M
        low = (min(low, initial_range[0]) // step) * step
        maximum = math.ceil(max(maximum, initial_range[1]) / step) * step
        default = initial_range
    return default, low, maximum


def upload_spatial_filter_reasons(frame, filters):
    """Report failed upload bounds without discarding missing values.

    欠測を保持し、アップロード観測が外れた範囲を示す。
    """
    lon, lat, depth = (
        pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
        for _, values in frame.reindex(columns=["Longitude_degE", "Latitude_degN", "Depth_m"]).items()
    )
    lon = lon.where(~lon.between(-360, 360), normalize_longitude_deg(lon))
    invalid = (lon.notna() & ~lon.between(-180, 180)) | (lat.notna() & ~lat.between(-90, 90))
    custom = filters.get("upload_spatial_ranges")
    ranges = custom or filters
    prefix = "uploaded" if custom else "shared"
    preset = AREA_FILTER_MANUAL if custom else filters.get("area_filter_preset", AREA_FILTER_MANUAL)
    outside_lon = pd.Series(False, index=frame.index)
    outside_lat = outside_lon.copy()
    if custom or filters.get("apply_upload_geography", True):
        if "longitude_range" in ranges and not region_preset_crosses_dateline(preset):
            outside_lon = ~lon.between(*ranges["longitude_range"])
        if "latitude_range" in ranges:
            outside_lat = ~lat.between(*ranges["latitude_range"])
        if preset != AREA_FILTER_MANUAL:
            _, _, south, north = MAP_REGION_PRESETS[preset]["bounds"]
            outside_lon |= ~region_preset_longitude_mask(lon, preset)
            outside_lat |= ~lat.between(south, north)
    outside_depth = pd.Series(False, index=frame.index)
    if "depth_range" in ranges:
        outside_depth = ~depth.between(*ranges["depth_range"]) & depth.notna()
    reasons = pd.Series("", index=frame.index, dtype=object)
    for mask, label in (
        (outside_lon & lon.notna() & ~invalid, "longitude"),
        (outside_lat & lat.notna() & ~invalid, "latitude"),
        (outside_depth, "depth"),
    ):
        current = reasons.loc[mask]
        reasons.loc[mask] = current.where(current.eq(""), current + "; ") + f"Outside {prefix} {label} range"
    return reasons


def sidebar_filter_and_display(
    df1,
    ref_data,
    data_source_ENVGEO,
    data_source_AROUND_JAPAN,
    uploaded_df=None,
    uploaded_filter_key=None,
    uploaded_dataset_label=None,
    show_result_count=True,
    details_expander_label="📊 Details and statistics of filtered data",
    area_preset_key=None,
    allow_upload_geographic_bypass=False,
    restored_filters=None,
    restore_prefix=None,
    show_survey_area_map=True,
    record_filter_key=None,
    prepared_downloads=False,
    initial_depth_range=None,
    depth_widget_key=None,
    enable_upload_spatial_ranges=False,
    on_empty_upload_filters=None,
    on_demand_reports=False,
    preserve_reference_selection=False,
    render_filter_review=None,
):
    """Render shared sidebar filters and return filtered data plus UI settings.

    NaN rows are retained by filters so depth-profile gap rows remain separated.
    フィルター後もNaN行を残し、深度プロファイルのgap rowを維持する。

    Args:
        df1 (pd.DataFrame): The original dataset.
        ref_data (str): Current active data source identifier.
        data_source_ENVGEO: Selector label for the EnvGeo core dataset.
        data_source_AROUND_JAPAN: Constant for Around Japan dataset.
        uploaded_df: Optional separately managed uploaded rows for an overlay.
        uploaded_filter_key: Page-specific key for the uploaded overlay state.
        uploaded_dataset_label: Optional Dataset chooser label for uploaded rows.
        show_result_count: Whether to render the default filtered-row count.
            件数表示を呼び出し側が行う場合はFalseにする。
        show_survey_area_map: Whether to show the bundled EnvGeo survey map.

    Returns:
        tuple: (filtered_df, map_settings, colorscale_configs)
    """

    # Isolate restored widget state to this page and restoration generation.
    # 復元した入力状態を対象ページと復元回ごとに分離する。
    saved = restored_filters or {}
    effective_upload_filters = {}

    def stop_for_empty_data(message="⚠️ no data found."):
        if on_empty_upload_filters is not None:
            # Leave the audit accessible when every observation is rejected.
            # 全観測が除外された場合も採否表を確認できるようにする。
            with empty_upload_audit_box.container():
                on_empty_upload_filters(effective_upload_filters)
        st.warning(message)
        st.stop()

    def restore_key(name):
        return f"{restore_prefix}::{name}" if restore_prefix else None
    def restored_options(name, options, default):
        value = saved.get(name, default)
        if not isinstance(value, list):
            st.warning(f"Saved {name} is invalid; using the current default.")
            return default
        missing = [v for v in value if v not in options]
        if missing:
            st.warning(f"Some saved {name} values are unavailable: {missing}")
        return [v for v in value if v in options]
    def restored_range(name, default, minimum, maximum):
        value = saved.get(name, default)
        if not isinstance(value, (list, tuple)) or len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
            st.warning(f"Saved {name} is invalid; using the current default.")
            return default
        low, high = value
        if low > high or low < minimum or high > maximum:
            st.warning(f"Saved {name} is outside the available range; using the current default.")
            return default
        return (type(minimum)(low), type(maximum)(high))

    # Unify the dateline representation on a copy without changing source files.
    # 日付変更線の表記をコピー上で統一し、元ファイルは変更しない。
    df1 = df1.copy()
    # Non-finite values do not define filter bounds; retain their original
    # values as missing-like rows so each plot can report its own exclusions.
    def finite_numeric(column):
        return pd.to_numeric(df1[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

    if "Longitude_degE" in df1.columns:
        lon = pd.to_numeric(df1["Longitude_degE"], errors="coerce")
        valid = lon.between(-360, 360)
        df1.loc[valid, "Longitude_degE"] = normalize_longitude_deg(lon[valid])


    # A sibling of the form allows a functional download button even when
    # the month filter removes every row and stops the rest of the page.
    month_exclusion_box = st.sidebar.empty()
    empty_upload_audit_box = st.empty() if on_empty_upload_filters is not None else None
    with st.sidebar.form("parameter", clear_on_submit=False):
        
        
        st.header(DATA_FILTERING_LABEL)
        st.caption(MANUAL_FILTER_APPLY_NOTE)

        # ---------------------------------------------------------------
        # Duplicate-candidate display / 重複候補の表示
        # Default keeps every record. Opt-in modes are display-only and use
        # cached bundled-source audits; no source workbook is altered.
        # 既定では全記録を保持し、選択時だけキャッシュ済み監査を使う表示処理。
        # ---------------------------------------------------------------
        with st.expander("Duplicate-candidate display", expanded=False):
            st.caption(
                "This display filter applies only to bundled data. Uploaded data "
                "are not automatically checked for overlap; use Data Overlap Check "
                "to compare them with a selected bundled EnvGeo dataset."
            )
            st.caption(
                "Fixed screening criteria — Strong: latitude/longitude ≤0.1°, "
                "depth ≤5 m, salinity difference ≤0.1, δ18O difference ≤0.1‰. "
                "Review: latitude/longitude ≤0.2°, depth ≤10 m, salinity "
                "difference ≤0.2, δ18O difference ≤0.2‰."
            )
            overlap_display_mode = st.radio(
                "Bundled-data overlap display",
                options=(
                    OVERLAP_DISPLAY_ALL,
                    OVERLAP_DISPLAY_ONE_TO_ONE,
                    OVERLAP_DISPLAY_STRONG,
                ),
                index=((OVERLAP_DISPLAY_ALL, OVERLAP_DISPLAY_ONE_TO_ONE, OVERLAP_DISPLAY_STRONG).index(saved.get("overlap_display_mode")) if saved.get("overlap_display_mode") in (OVERLAP_DISPLAY_ALL, OVERLAP_DISPLAY_ONE_TO_ONE, OVERLAP_DISPLAY_STRONG) else 0),
                key=restore_key("overlap_display_mode"),
                help=(
                    "This is a reversible display filter for bundled datasets only. "
                    "It never edits, deletes, or changes source measurements."
                ),
            )
            st.caption(
                "Recommended: hide only one-to-one candidates whose recorded "
                "differences are compatible with inferred rounding precision."
            )
            if overlap_display_mode == OVERLAP_DISPLAY_STRONG:
                st.warning(
                    "Strong screening can include one-to-many candidates. Use it "
                    "for sensitivity checks, not as a confirmed de-duplication result."
                )
        
        submit_top = st.form_submit_button(
            "Apply settings",
            type="primary",
            **stretch_width_kwargs(st.form_submit_button),
        )

        # -------------------------------------------------------------------
        # Dataset filtering / データセットの絞り込み
        # -------------------------------------------------------------------
        df1, hidden_overlap_rows = filter_bundled_overlap_display_rows(
            df1, overlap_display_mode
        )
        if overlap_display_mode != OVERLAP_DISPLAY_ALL:
            st.caption(
                f"Display-only overlap screen: {hidden_overlap_rows:,} bundled rows hidden. "
                "Choose ‘Show all records’ to restore them immediately."
            )
        
        df1["Dataset"] = df1["Dataset"].fillna("no_name")
        df1["Dataset"] = df1["Dataset"].replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'})
        Transect_list = df1["Dataset"].unique().tolist()

        with st.expander("Select sub-dataset", expanded=False):
            Transect_list = df1["Dataset"].dropna().unique().tolist()
            if (
                uploaded_dataset_label is not None
                and uploaded_dataset_label not in Transect_list
            ):
                Transect_list.append(uploaded_dataset_label)
            selected_dataset = st.multiselect('Choose datasets', Transect_list, default=restored_options('selected_dataset', Transect_list, Transect_list), key=restore_key('selected_dataset'))
            user_excel_count = int(
                df1["Dataset"].eq(USER_EXCEL_DATA_LABEL).sum()
            )
            if user_excel_count:
                st.caption(
                    f"{USER_EXCEL_DATA_LABEL}: {user_excel_count:,} rows loaded "
                    "from the always-loaded local table."
                )

            
        # When a page supplies uploaded rows in its local filter dataframe,
        # Uploaded data behaves exactly like any other sub-dataset.
        df1 = df1[df1["Dataset"].isin(selected_dataset)
                   | df1['Dataset'].isna()]
        
        if df1.empty:
            stop_for_empty_data()
            
        
        # -------------------------------------------------------------------
        # Reference filtering / 出典の絞り込み
        # -------------------------------------------------------------------
        # Bundled seawater records retain their original source-reference
        # labels. Keep a visible fallback for optional local/browser uploads
        # that do not provide a reference.
        if "reference" not in df1.columns:
            df1["reference"] = "No reference recorded"
        df1["reference"] = df1["reference"].fillna("No reference recorded")
        df1["reference"] = df1["reference"].replace(
            {"nan": "No reference recorded", "None": "No reference recorded", "": "No reference recorded"}
        )
        reference_list = sorted(df1["reference"].dropna().unique().tolist())

        reference_key = restore_key('selected_references')
        reference_default = restored_options('selected_references', reference_list, reference_list)
        if preserve_reference_selection:
            reference_key = f"{reference_key or 'mapping_references'}::{ref_data}"
            options_key = "mapping_reference_options"
            previous_key, previous_options = st.session_state.get(options_key, (None, []))
            if reference_key in st.session_state:
                if previous_key == reference_key and previous_options != reference_list:
                    submitted = st.session_state[reference_key]
                    if set(submitted) == set(previous_options):
                        st.session_state[reference_key] = reference_list
                    else:
                        st.session_state[reference_key] = [ref for ref in submitted if ref in reference_list]
                reference_default = None
            st.session_state[options_key] = (reference_key, reference_list)

        with st.expander("Reference / Citation", expanded=False):
            selected_references = st.multiselect(
                "Reference",
                reference_list,
                default=reference_default,
                key=reference_key,
                help=(
                    "Filter bundled seawater records by their original source "
                    "reference label. Full citations remain available in the "
                    "source metadata and documentation."
                ),
            )
        df1 = df1[df1["reference"].isin(selected_references)]

        if df1.empty:
            stop_for_empty_data()


        # -------------------------------------------------------------------
        # Transect filtering / 航海区の絞り込み
        # -------------------------------------------------------------------
        df1["Transect"] = df1["Transect"].fillna("no_name")
        df1["Transect"] = df1["Transect"].replace({'nan': 'no_name', 'None': 'no_name', '': 'no_name'})
        Transect_list = df1["Transect"].unique().tolist()

        with st.expander("Area / Transect", expanded=False):
            Transect_list = df1["Transect"].dropna().unique().tolist()
            selected_cruise = st.multiselect('Cruise / Area / Transect', Transect_list, default=restored_options('selected_cruise', Transect_list, Transect_list), key=restore_key('selected_cruise'))
        df1 = df1[(df1['Transect'].isin(selected_cruise))
                   | df1['Transect'].isna()]
    
        if df1.empty:
            stop_for_empty_data()
            
    
  
        # -------------------------------------------------------------------
        # Survey-area map for the EnvGeo core dataset / EnvGeo中核データの調査海域地図
        # -------------------------------------------------------------------
        if show_survey_area_map:
            with st.expander("Area map: EnvGeo Dataset [ECS–Japan Sea]", expanded=False):
                st.write('Cruise tracks and study area (2015–2021)')
                st.caption('Click top right to expand.')
                st.image(str(envgeo_assets.asset_path("data/sites_20230515.gif")))


            

        # -------------------------------------------------------------------
        # Year filtering / 年の絞り込み
        # -------------------------------------------------------------------
        year_values = finite_numeric('Year').dropna()
        st.session_state["_envgeo_year_filter_unavailable"] = bool(year_values.empty)
        if year_values.empty:
            min_df_year, max_df_year = 0, 0
        else:
            min_df_year = int(year_values.min())
            max_df_year = int(year_values.max())
        
        # Expand a single-value range so the slider remains valid.
        # 値が一つだけの場合は、スライダーが有効になるよう範囲を広げる。
        if min_df_year == max_df_year:
            slider_min = min_df_year - 1
            slider_max = max_df_year + 1
        else:
            slider_min = min_df_year
            slider_max = max_df_year
        
        if year_values.empty:
            sld_year_min, sld_year_max = 0, 0
            st.caption("Year: No year data available; year filtering is unavailable.")
        else:
            sld_year_min, sld_year_max = st.slider(
                label='Year',
                min_value=slider_min,
                max_value=slider_max,
                value=restored_range('year_range', (min_df_year, max_df_year), slider_min, slider_max), key=restore_key('year_range')
            )
        

        # Apply year range and retain missing values / 年の範囲を適用し、欠損値を保持する
        df1 = df1[
            ((df1['Year'] >= sld_year_min) & (df1['Year'] <= sld_year_max))
            | finite_numeric('Year').isna()
        ]
    
        if df1.empty:
            stop_for_empty_data()

        # -------------------------------------------------------------------
        # Month filtering / 月の絞り込み
        # -------------------------------------------------------------------
        month_list = list(range(1, 13))
        
        # Multi-select segmented control / 複数選択セグメントコントロール
        selected_months = st.segmented_control(
            label="Month",
            options=month_list,
            selection_mode="multi",
            default=restored_options('selected_months', month_list, month_list), key=restore_key('selected_months')
        )
                
        
  
            
        # Invalid recorded month values cannot match any selectable month.
        month_values = finite_numeric('Month')
        invalid_months = month_values.notna() & (~month_values.between(1, 12) | (month_values % 1 != 0))
        if invalid_months.any():
            rejected_rows = df1.loc[invalid_months]
            with month_exclusion_box.container():
                st.warning(
                    f"Excluded by month filter: {len(rejected_rows):,} rows with invalid month values. "
                    "Open the details below to inspect them."
                )

                def render_month_details():
                    panel = st.expander(
                        "Rows excluded for invalid month", expanded=False,
                        **({"key": "mapping_invalid_month_panel", "on_change": "rerun"} if on_demand_reports else {}),
                    )
                    if on_demand_reports and not panel.open:
                        return
                    with panel:
                        rejected = invalid_month_exclusion_table(rejected_rows)
                        st.caption(
                            "Rows are shown after dataset, reference, transect and year filters, "
                            "before the month and later filters. Quality details may be empty for reference data."
                        )
                        st.dataframe(arrow_display_dataframe(rejected), **stretch_width_kwargs(st.dataframe))
                        download = render_prepared_export if prepared_downloads and not on_demand_reports else st.download_button

                        def build_csv():
                            return rejected.to_csv(index=False).encode("utf-8-sig")

                        download(
                            "Download excluded rows (CSV)",
                            build_csv if on_demand_reports else build_csv(),
                            file_name="invalid_month_excluded_rows.csv", mime="text/csv",
                            **({"key": "invalid_month_excluded_rows_csv", "on_click": "ignore"} if on_demand_reports
                               else {"key": "invalid_month_excluded_rows_csv"} if prepared_downloads else {}),
                        )

                if on_demand_reports:
                    st.fragment(render_month_details)()
                else:
                    render_month_details()

        # Apply selected months and retain missing values / 選択月を適用し、欠損値を保持する
        if selected_months:
            # Keep inserted gap rows and observations with an unknown month.
            # 挿入したgap rowと、月が不明な観測値を保持する。
            df1 = df1[df1['Month'].isin(selected_months) | finite_numeric('Month').isna()]
        else:
            # 月が一つも選ばれていない場合でも、空白行や月不明データだけは残す
            df1 = df1[finite_numeric('Month').isna()]
            
        if df1.empty:
            stop_for_empty_data()
    
    

        # -------------------------------------------------------------------
        # Longitude filtering / 経度の絞り込み
        # -------------------------------------------------------------------
        
        # Determine integer slider bounds from numeric coordinates.
        # 数値化した座標から、操作しやすい整数のスライダー範囲を求める。
        lon_values = finite_numeric('Longitude_degE').dropna()
        lat_values = finite_numeric('Latitude_degN').dropna()
        lon_values = lon_values[lon_values.between(-180, 180)]
        lat_values = lat_values[lat_values.between(-90, 90)]
        if lon_values.empty:
            min_df_lon, max_df_lon = -180, 180
        else:
            min_df_lon = int(math.floor(lon_values.min()))
            max_df_lon = int(math.ceil(lon_values.max()))
        if lat_values.empty:
            min_df_lat, max_df_lat = -90, 90
        else:
            max_df_lat = int(math.ceil(lat_values.max()))
            min_df_lat = int(math.floor(lat_values.min()))

        # Prevent st.slider crash when all values share the same coordinate
        if min_df_lon == max_df_lon:
            if max_df_lon < 180:
                max_df_lon += 1
            else:
                min_df_lon -= 1
        if min_df_lat == max_df_lat:
            if max_df_lat < 90:
                max_df_lat += 1
            else:
                min_df_lat -= 1

        # A finite out-of-range coordinate cannot be located geographically.
        # Retain the full row for plots/CSV without treating it as in-region.
        def invalid_coordinate_row(frame):
            lon = pd.to_numeric(frame['Longitude_degE'], errors='coerce')
            lat = pd.to_numeric(frame['Latitude_degN'], errors='coerce')
            return ((lon.notna() & ~lon.between(-180, 180)) |
                    (lat.notna() & ~lat.between(-90, 90))).fillna(False)

        area_filter_preset = st.selectbox(
            "Area filter preset",
            [AREA_FILTER_MANUAL] + list(MAP_REGION_PRESETS),
            key=restore_key("area_filter_preset") or area_preset_key,
            index=([AREA_FILTER_MANUAL] + list(MAP_REGION_PRESETS)).index(saved.get("area_filter_preset")) if saved.get("area_filter_preset") in [AREA_FILTER_MANUAL] + list(MAP_REGION_PRESETS) else 0,
            help=AREA_FILTER_HELP_TEXT,
        )
        apply_upload_geography = True
        upload_spatial_ranges = None
        if enable_upload_spatial_ranges and uploaded_df is not None and not uploaded_df.empty:
            with st.expander("Uploaded observation ranges", expanded=False):
                saved_ranges = saved.get("upload_spatial_ranges")
                separate_ranges = st.checkbox(
                    "Use separate latitude, longitude and depth ranges for uploaded data",
                    value=saved_ranges is not None,
                    key=restore_key("separate_upload_spatial_ranges") or f"{uploaded_filter_key}::separate_spatial_ranges",
                )
                st.caption(
                    "These ranges affect which uploaded observations enter the analysis. "
                    "They do not set the map extent. Select Apply settings to switch to separate ranges."
                )
                if separate_ranges:
                    saved_ranges = saved_ranges or {}
                    upload_depth = pd.to_numeric(uploaded_df.get("Depth_m", pd.Series(dtype=float)), errors="coerce")
                    known_depth = upload_depth[np.isfinite(upload_depth)]
                    default_depth = initial_depth_range or (0, 10)
                    depth_range = saved_ranges.get("depth_range", default_depth)
                    max_depth = max(float(depth_range[1]), float(default_depth[1]),
                                    float(math.ceil(known_depth.max())) if not known_depth.empty else 0.0)
                    upload_spatial_ranges = {}
                    for field, label, extent, default, step in (
                        ("longitude_range", "Uploaded longitude (°)", (-180.0, 180.0), (-180.0, 180.0), 0.01),
                        ("latitude_range", "Uploaded latitude (°)", (-90.0, 90.0), (-90.0, 90.0), 0.01),
                        ("depth_range", "Uploaded water depth (m)", (0.0, max_depth), depth_range, 0.1),
                    ):
                        upload_spatial_ranges[field] = list(st.slider(
                            label, *extent, value=tuple(map(float, saved_ranges.get(field, default))), step=step,
                            key=restore_key(f"upload::{field}") or f"{uploaded_filter_key}::upload::{field}",
                        ))
        if allow_upload_geographic_bypass and uploaded_dataset_label is not None:
            apply_upload_geography = st.checkbox(
                "Apply geographic filters to uploaded data",
                value=bool(saved.get('apply_upload_geography', True)),
                key=restore_key('apply_upload_geography') or f"{uploaded_filter_key}::apply_upload_geography",
                disabled=upload_spatial_ranges is not None,
                help=("When off, uploaded data remain subject to the other filters, "
                      "but not the region preset or longitude and latitude ranges."),
            )
            if not apply_upload_geography and upload_spatial_ranges is None and uploaded_dataset_label in selected_dataset:
                st.caption("Geographic filters do not apply to uploaded data; other filters still apply. Displayed uploads may contribute to statistics and regression.")
        bypass_upload_geography = not apply_upload_geography or upload_spatial_ranges is not None
        effective_upload_filters.update(area_filter_preset=area_filter_preset,
                                        apply_upload_geography=apply_upload_geography)
        if upload_spatial_ranges is not None:
            effective_upload_filters["upload_spatial_ranges"] = upload_spatial_ranges
        (
            default_lon_min,
            default_lon_max,
            default_lat_min,
            default_lat_max,
        ) = area_filter_bounds(
            area_filter_preset,
            min_df_lon,
            max_df_lon,
            min_df_lat,
            max_df_lat,
        )
        default_lon_min = int(math.floor(default_lon_min))
        default_lon_max = int(math.ceil(default_lon_max))
        default_lat_min = int(math.floor(default_lat_min))
        default_lat_max = int(math.ceil(default_lat_max))
        
        # Slider configuration / スライダー設定
        sld_lon_min, sld_lon_max = st.slider(
            label='Longitude',  # ラベルを少し自然に
            min_value=min_df_lon,
            max_value=max_df_lon,
            value=restored_range('longitude_range', (default_lon_min, default_lon_max), min_df_lon, max_df_lon),
            step=1,
            key=restore_key(f'longitude::{area_filter_preset}') or f"filter_longitude::{area_filter_preset}",
            disabled=region_preset_crosses_dateline(area_filter_preset),
            # formatは指定しないことでエラーを回避
        )
        effective_upload_filters["longitude_range"] = (sld_lon_min, sld_lon_max)

        # Apply longitude range and retain missing values / 経度範囲を適用し、欠損値を保持する
        if region_preset_crosses_dateline(area_filter_preset):
            # 単一の Longitude range スライダーでは日付変更線をまたぐ範囲を
            # 表現できないため、このプリセットではスライダー値ではなく
            # プリセット自身の経度範囲を OR 条件で直接適用する
            # (緯度は下のスライダーで通常通り絞り込む)。
            # A single Longitude range slider cannot express a span that
            # crosses the antimeridian, so for these presets longitude is
            # matched by the preset's own east/west arms (OR condition)
            # instead of the slider values above; latitude still narrows
            # normally via its own slider below.
            st.caption(
                f"'{area_filter_preset}' spans the antimeridian (dateline); "
                "longitude is matched by the preset's own east/west arms "
                "rather than the slider above."
            )
        else:
            df1 = df1[
                ((df1['Longitude_degE'] >= sld_lon_min) & (df1['Longitude_degE'] <= sld_lon_max))
                | finite_numeric('Longitude_degE').isna()
                | invalid_coordinate_row(df1)
                | (df1['Dataset'].eq(uploaded_dataset_label) if bypass_upload_geography else False)
            ]
        if area_filter_preset != AREA_FILTER_MANUAL:
            # Apply the preset even if its bounds do not overlap the data range.
            # データ範囲と重ならない場合も、プリセットの経度範囲を適用する。
            df1 = df1[
                region_preset_longitude_mask(df1['Longitude_degE'], area_filter_preset)
                | finite_numeric('Longitude_degE').isna()
                | invalid_coordinate_row(df1)
                | (df1['Dataset'].eq(uploaded_dataset_label) if bypass_upload_geography else False)
            ]
    

        if df1.empty:
            stop_for_empty_data()


        # -------------------------------------------------------------------
        # Latitude filtering / 緯度の絞り込み
        # -------------------------------------------------------------------
        
        # Slider configuration / スライダー設定
        sld_lat_min, sld_lat_max = st.slider(
            label='Latitude',
            min_value=min_df_lat,
            max_value=max_df_lat,
            value=restored_range('latitude_range', (default_lat_min, default_lat_max), min_df_lat, max_df_lat),
            step=1,
            key=restore_key(f'latitude::{area_filter_preset}') or f"filter_latitude::{area_filter_preset}",
        )
        effective_upload_filters["latitude_range"] = (sld_lat_min, sld_lat_max)
        

        # Apply latitude range and retain missing values / 緯度範囲を適用し、欠損値を保持する
        latitude_mask = ((df1['Latitude_degN'] >= sld_lat_min) & (df1['Latitude_degN'] <= sld_lat_max))
        if area_filter_preset != AREA_FILTER_MANUAL:
            # The slider may show the data extent when there is no overlap.
            # 重複範囲がない場合もプリセットの緯度条件を適用する。
            _, _, preset_lat_min, preset_lat_max = MAP_REGION_PRESETS[area_filter_preset]["bounds"]
            latitude_mask &= df1['Latitude_degN'].between(preset_lat_min, preset_lat_max)
        df1 = df1[latitude_mask | finite_numeric('Latitude_degN').isna() | invalid_coordinate_row(df1)
                  | (df1['Dataset'].eq(uploaded_dataset_label) if bypass_upload_geography else False)]

        if df1.empty:
            stop_for_empty_data()
        

        # -------------------------------------------------------------------
        # Water-depth filtering / 水深の絞り込み
        # -------------------------------------------------------------------

        # Use floor/ceiling bounds and integer steps for broad depth ranges.
        # 広い水深範囲を扱いやすくするため、切り下げ・切り上げした整数刻みを使う。
        default_value, min_depth, slider_max = water_depth_slider_limits(
            finite_numeric('Depth_m').dropna(), initial_depth_range
        )
        depth_initial = restored_range("depth_range", default_value, min_depth, slider_max)
        if depth_widget_key is not None:
            # Carry a valid submitted range across a change to the slider's bounds.
            # 上下限が変わっても、範囲内の指定水深を引き継ぐ。
            bounds_key = "mapping_depth_widget_bounds"
            context = (ref_data, depth_widget_key)
            bounds = (min_depth, slider_max)
            previous_context, previous_bounds = st.session_state.get(bounds_key, (None, None))
            if previous_context == context and previous_bounds != bounds and depth_widget_key in st.session_state:
                selected_min, selected_max = st.session_state[depth_widget_key]
                if min_depth <= selected_min <= selected_max <= slider_max:
                    st.session_state[depth_widget_key] = (selected_min, selected_max)
                    depth_initial = None
            st.session_state[bounds_key] = (context, bounds)
        sld_depth_min, sld_depth_max = st.slider(
            label='Water Depth (m)',
            min_value=min_depth,
            max_value=slider_max,
            value=depth_initial,
            key=depth_widget_key or restore_key("depth_range"),
            step=WATER_DEPTH_SLIDER_STEP_M,
        )
        effective_upload_filters["depth_range"] = (sld_depth_min, sld_depth_max)
                
        df1 = df1[
            ((df1['Depth_m'] >= sld_depth_min) & (df1['Depth_m'] <= sld_depth_max))
            | finite_numeric('Depth_m').isna()
            | (df1['Dataset'].eq(uploaded_dataset_label) if upload_spatial_ranges is not None else False)
        ]
        if upload_spatial_ranges is not None:
            uploads = df1.loc[df1["Dataset"].eq(uploaded_dataset_label)]
            reasons = upload_spatial_filter_reasons(uploads, effective_upload_filters)
            df1 = df1.drop(index=reasons.index[reasons.ne("")])
        
        
        if df1.empty:
            stop_for_empty_data()






        # -------------------------------------------------------------------
        # Salinity filtering / 塩分の絞り込み
        # -------------------------------------------------------------------
        # Use integer bounds for a simpler salinity slider / 塩分スライダーを簡潔に保つため整数範囲を使う
        
        salinity_values = finite_numeric('Salinity').dropna()
        if salinity_values.empty:
            min_df_sal, max_df_sal = 0, 0
        else:
            min_df_sal = int(math.floor(salinity_values.min()))
            max_df_sal = int(math.ceil(salinity_values.max()))

        
        # Slider configuration / スライダー設定
        if min_df_sal == max_df_sal:
            slider_max_sal = max_df_sal + 1
        else:
            slider_max_sal = max_df_sal
        
        if min_df_sal == max_df_sal:
            default_sal = (min_df_sal, slider_max_sal)
        elif min_df_sal > 0:
            default_sal = (min_df_sal, max_df_sal)
        else:
            default_sal = (0, max_df_sal)
        
        sld_sal_min, sld_sal_max = st.slider(
            label='Salinity',
            min_value=min_df_sal,
            max_value=slider_max_sal,
            value=restored_range("salinity_range", default_sal, min_df_sal, slider_max_sal),
            key=restore_key("salinity_range"),
        )
        
        df1 = df1[
            ((df1['Salinity'] >= sld_sal_min) & (df1['Salinity'] <= sld_sal_max))
            | finite_numeric('Salinity').isna()
        ]


        if df1.empty:
            stop_for_empty_data()

        
        # -------------------------------------------------------------------
        # d18O filtering / d18Oの絞り込み
        # -------------------------------------------------------------------
        
        # 1. Normalize values to numeric values and convert blanks to NaN.
        #    数値へ正規化し、空欄をNaNへ変換する。
        df1['d18O'] = pd.to_numeric(df1['d18O'], errors='coerce')
        
        # 2. Determine slider bounds from non-missing values.
        #    NaNを除いた値からスライダー範囲を求める。
        d18o_data = finite_numeric('d18O').dropna()
        if not d18o_data.empty:
            min_df_d18O = float(math.floor(d18o_data.min() * 10) / 10.0)
            max_df_d18O = float(math.ceil(d18o_data.max() * 10) / 10.0)
        else:
            min_df_d18O, max_df_d18O = -10.0, 10.0

        # 3. Create the slider / スライダーを作成する
        sld_d18O_min, sld_d18O_max = st.slider(
            label='d18O (VSMOW)',
            min_value=float(min_df_d18O - 2.0),
            max_value=float(max_df_d18O + 2.0),
            value=restored_range("d18o_range", (float(min_df_d18O), float(max_df_d18O)), float(min_df_d18O - 2.0), float(max_df_d18O + 2.0)),
            key=restore_key("d18o_range"),
            step=0.1,
            format="%.1f"
        )

        # 4. Apply the range while retaining missing values.
        #    範囲内の値と欠損値を保持する。
        mask_d18O = (
            ((df1['d18O'] >= sld_d18O_min) & (df1['d18O'] <= sld_d18O_max))
            | finite_numeric('d18O').isna()
        )
        df1 = df1[mask_d18O]
        
        if df1.empty:
            stop_for_empty_data()

        # -------------------------------------------------------------------
        # Temperature filtering / 水温の絞り込み
        # Non-numeric values are converted to NaN before the range is calculated.
        # 数値以外はNaNへ変換してから範囲を計算する。
        # -------------------------------------------------------------------
        # 1. Normalize values to numeric values / 数値へ正規化する
        df1['Temperature_degC'] = pd.to_numeric(df1['Temperature_degC'], errors='coerce')

        # 2. Select valid numeric values / 有効な数値だけを取り出す
        temp_valid = finite_numeric('Temperature_degC').dropna()

        # 3. Determine bounds, including a safe empty-data fallback.
        #    空データ時の安全な既定値を含めて範囲を決める。
        if not temp_valid.empty:
            min_df_temp = float(temp_valid.min())
            max_df_temp = float(temp_valid.max())
        else:
            # Safe fallback when no valid temperature is available.
            # 有効な水温がない場合の安全な既定値。
            min_df_temp, max_df_temp = 0.0, 40.0

        # 4. Expand a single-value range so the slider remains valid.
        #    値が一つだけの場合は、スライダーが有効になるよう範囲を広げる。
        if min_df_temp == max_df_temp:
            min_df_temp -= 0.1
            max_df_temp += 0.1

        # 5. Create the slider / スライダーを作成する
        sld_temp_min, sld_temp_max = st.slider(
            label='Temperature (C)',
            min_value=min_df_temp,
            max_value=max_df_temp,
            value=restored_range("temperature_range", (min_df_temp, max_df_temp), min_df_temp, max_df_temp),
            key=restore_key("temperature_range"),
            format="%.1f",
            step=0.1
        )

        # 6. Apply the range while retaining missing values.
        #    範囲内の値と欠損値を保持する。
        df1 = df1[
            ((df1['Temperature_degC'] >= sld_temp_min) & (df1['Temperature_degC'] <= sld_temp_max))
            | finite_numeric('Temperature_degC').isna()
        ]
            
        
        if df1.empty:
            stop_for_empty_data()

        # Update visibility in the browser while keeping both settings in the submit form.
        # 送信前にブラウザで表示を切り替え、欠測方針と対象項目は同じフォームに保持する。
        st.markdown("""
            <style>
            .st-key-missing_filter_controls:has(input[type="radio"][value="0"]:checked)
              .st-key-missing_filter_fields {
                display: none;
            }
            </style>
        """, unsafe_allow_html=True)
        with st.expander("Missing-value handling", expanded=False):
            with st.container(key="missing_filter_controls"):
                missing_policy = st.radio(
                    "Unknown filter values",
                    list(MISSING_FILTER_POLICIES),
                    index=list(MISSING_FILTER_POLICIES).index(
                        saved.get("missing_value_policy", MISSING_FILTER_INCLUDE)
                    ),
                    format_func=MISSING_FILTER_POLICIES.__getitem__,
                    key=restore_key("missing_value_policy"),
                )
                with st.container(key="missing_filter_fields"):
                    missing_fields = st.multiselect(
                        "Fields for the missing-value policy",
                        list(MISSING_FILTER_FIELDS),
                        default=restored_options("missing_value_fields", list(MISSING_FILTER_FIELDS),
                                                 list(MISSING_FILTER_FIELDS)),
                        format_func=MISSING_FILTER_FIELDS.__getitem__,
                        key=restore_key("missing_value_fields"),
                        help="Applies after the other filters. Select the fields that must be known in strict mode.",
                    )
        if restored_filters is not None and "missing_value_policy" not in saved:
            st.caption("Older settings use the default: Include unknown values.")

        # The upload is never merged into df1.  It can nevertheless follow the
        # same filter choices for display, which keeps large uploads from
        # burdening map/section selectors unnecessarily.
        # Pages that expose uploads as a normal sub-dataset (currently the
        # vertical section workflow) use that single chooser for both display
        # and calculation.  Keep the separate overlay controls only for the
        # other native-overlay pages, where no Dataset chooser is available.
        show_uploaded_data = True
        apply_reference_filters = False
        if uploaded_filter_key is not None and uploaded_dataset_label is None:
            uploaded_count = 0 if uploaded_df is None else len(uploaded_df)
            with st.expander("Uploaded data", expanded=False):
                show_uploaded_data = st.checkbox(
                    "Show uploaded data",
                    value=True,
                    key=f"{uploaded_filter_key}::show_uploaded_data",
                    disabled=uploaded_count == 0,
                )
                apply_reference_filters = st.checkbox(
                    "Apply current data filters to uploaded data",
                    value=False,
                    key=f"{uploaded_filter_key}::apply_uploaded_filters",
                    disabled=uploaded_count == 0,
                    help=(
                        "Filters only the upload overlay. Uploaded rows are not "
                        "added to interpolation, statistics, or reference data."
                    ),
                )
                if uploaded_count:
                    st.caption(
                        f"{uploaded_count:,} uploaded rows available for the overlay."
                    )
                else:
                    st.caption("No uploaded data is currently available.")

        if uploaded_filter_key is not None or record_filter_key is not None:
            st.session_state[_uploaded_filter_state_key(uploaded_filter_key or record_filter_key)] = {
                "show": show_uploaded_data,
                "apply_reference_filters": apply_reference_filters,
                "uploaded_dataset_mode": uploaded_dataset_label is not None,
                "include_uploaded_dataset": (
                    uploaded_dataset_label in selected_dataset
                    if uploaded_dataset_label is not None
                    else False
                ),
                "selected_dataset": list(selected_dataset),
                "selected_references": list(selected_references),
                "overlap_display_mode": overlap_display_mode,
                "area_filter_preset": area_filter_preset,
                "apply_upload_geography": apply_upload_geography,
                "selected_cruise": list(selected_cruise),
                "selected_months": list(selected_months) if selected_months else [],
                "year_range": (sld_year_min, sld_year_max),
                "longitude_range": (sld_lon_min, sld_lon_max),
                "latitude_range": (sld_lat_min, sld_lat_max),
                "depth_range": (sld_depth_min, sld_depth_max),
                "salinity_range": (sld_sal_min, sld_sal_max),
                "d18o_range": (sld_d18O_min, sld_d18O_max),
                "temperature_range": (sld_temp_min, sld_temp_max),
                "missing_value_policy": missing_policy,
                "missing_value_fields": list(missing_fields),
                **({"upload_spatial_ranges": upload_spatial_ranges} if upload_spatial_ranges is not None else {}),
            }

 
        
        submit_bottom = st.form_submit_button(
            "Apply settings!",
            type="primary",
            **stretch_width_kwargs(st.form_submit_button),
        )
        submitted = submit_top or submit_bottom
        
    # -------------------------------------------------------------------
    # Sidebar form complete / サイドバーフォーム終了
    # -------------------------------------------------------------------
    
    
    
    

    # -------------------------------------------------------------------
    # Data-selection status / 選択データの状態
    # -------------------------------------------------------------------
    # Validate the filtered result / 絞り込み結果を検証する
    missing_flags = missing_filter_flags(df1, missing_fields)
    unknown_rows = missing_flags.any(axis=1)
    excluded_unknown = unknown_rows & (missing_policy == MISSING_FILTER_REQUIRE)
    effective_upload_filters.update(missing_value_policy=missing_policy, missing_value_fields=list(missing_fields))
    render_missing_filter_decisions(
        df1, missing_flags, excluded_unknown, missing_policy, prepared_downloads, on_demand=on_demand_reports
    )
    df1 = df1.loc[~excluded_unknown].copy()
    df_empty = df1.empty

    data_found_num = str(len(df1["Dataset"]))
    uploaded_filtered_count = 0
    if uploaded_dataset_label is not None and "Dataset" in df1.columns:
        uploaded_filtered_count = int(
            df1["Dataset"].eq(uploaded_dataset_label).sum()
        )

    
    if df_empty:
        stop_for_empty_data("no data found")
    elif show_result_count:
        if uploaded_dataset_label is not None:
            st.write(
                f"{data_found_num} data found "
                f"(Uploaded data: {uploaded_filtered_count})"
            )
        else:
            st.write(data_found_num,'data found')
    if render_filter_review is not None:
        render_filter_review(df1, st.session_state[_uploaded_filter_state_key(uploaded_filter_key)])
        
        
        
        


    # -------------------------------------------------------------------
    # Filtered-data report / 絞り込みデータのレポート
    # -------------------------------------------------------------------

    def render_details_contents():
        # Count rows by transect only when needed. / 必要時のみTransect別に集計する。
        d_select_add2 = df1["Transect"].value_counts().to_dict()
        # 月を複数選択した場合は、表示・レポート・図タイトルで使いやすい文字列へ整形する
        # Format selected months for display, reporting, and figure titles.
        month_display = ", ".join(map(str, sorted(selected_months))) if selected_months else "None"
        selected_cruise_indicate =str(list(selected_cruise[:]))

        filter_conditions = {
            "Unknown filter values": MISSING_FILTER_POLICIES[missing_policy],
            "Fields for the missing-value policy": ", ".join(missing_fields),
            "Accepted with unknown values": str((unknown_rows & ~excluded_unknown).sum()),
            "Excluded for unknown values": str(excluded_unknown.sum()),
            "Year": format_year_filter_range(sld_year_min, sld_year_max),
            "Month": f"[{month_display}]",
            "Longitude_degE": f"{sld_lon_min}-{sld_lon_max}",
            "Latitude_degN": f"{sld_lat_min}-{sld_lat_max}",
            "Depth_m": f"{sld_depth_min}-{sld_depth_max}",
            "Salinity": f"{sld_sal_min}-{sld_sal_max}",
            "d18O": f"{sld_d18O_min}-{sld_d18O_max}",
            "Temperature_degC": f"{sld_temp_min}-{sld_temp_max}",
            "Filtered data (Cruise, papers)": selected_cruise_indicate,
        }
        if upload_spatial_ranges is not None:
            for field, label in (("longitude_range", "Uploaded longitude (°)"),
                                 ("latitude_range", "Uploaded latitude (°)"),
                                 ("depth_range", "Uploaded water depth (m)")):
                low, high = upload_spatial_ranges[field]
                filter_conditions[label] = f"{low:g} to {high:g}"
        summary = summarize_filtered_data(df1)
        metric_cols = st.columns(2)
        metric_cols[0].metric("Rows", f"{summary['row_count']:,}")
        metric_cols[1].metric("Quality flags", f"{summary['quality_flag_count']:,}")

        st.markdown("**Filter conditions**")
        st.dataframe(
            pd.DataFrame(
                [{"Item": key, "Value": value} for key, value in filter_conditions.items()]
            ),
            hide_index=True,
            **stretch_width_kwargs(st.dataframe),
        )

        st.markdown("**Filtered data counts by dataset**")
        df_selected_counts = pd.DataFrame(
            [{"Dataset": key, "Rows": value} for key, value in d_select_add2.items()]
        )
        if not df_selected_counts.empty:
            st.dataframe(
                df_selected_counts,
                hide_index=True,
                **stretch_width_kwargs(st.dataframe),
            )

        st.markdown("**Summary statistics**")
        df_stats = filtered_statistics_dataframe(summary)
        if not df_stats.empty:
            numeric_cols = ["Mean", "Stdev", "Min", "Max"]
            df_stats[numeric_cols] = df_stats[numeric_cols].round(3)
            st.dataframe(df_stats, **stretch_width_kwargs(st.dataframe))
        render_filtered_report_download(
            df1,
            filter_conditions,
            selected_counts=d_select_add2,
            key_prefix="sidebar_filtered_data", prepared=prepared_downloads, on_demand=on_demand_reports,
        )

    if on_demand_reports:
        @st.fragment
        def render_details_panel():
            panel = st.expander(details_expander_label, key="mapping_filter_summary_panel", on_change="rerun")
            if panel.open:
                with panel:
                    render_details_contents()

        render_details_panel()
    else:
        with st.expander(details_expander_label, expanded=False):
            render_details_contents()

    # -------------------------------------------------------------------
    # Returned filter settings / 返却するフィルター設定
    # -------------------------------------------------------------------
    return (
        df1,                   # フィルタリング後のデータフレーム
        # Filter settings for subsequent display and calculation / 後の表示・計算に使うフィルター設定
        sld_year_min, sld_year_max, 
        selected_months, 
        sld_lon_min, sld_lon_max, 
        sld_lat_min, sld_lat_max, 
        sld_depth_min, sld_depth_max, 
        sld_sal_min, sld_sal_max, 
        sld_d18O_min, sld_d18O_max,      # ← フィルタリングで使ったd18O範囲
        sld_temp_min, sld_temp_max, 
        selected_cruise, 
        submitted                        # フォームの送信状態
    )


from contextlib import contextmanager
from functools import wraps
from threading import RLock

_matplotlib_page_lock = RLock()


@contextmanager
def synchronized_matplotlib_render():
    """Serialize figure rendering and restore temporary Matplotlib settings. / 図の描画を順次処理し、一時的な設定を戻す。"""
    import matplotlib

    with _matplotlib_page_lock, matplotlib.rc_context():
        yield


def synchronized_matplotlib_page(function):
    """Serialize static-figure pages and restore their temporary Matplotlib settings. / 静的図のページ処理を直列化し、一時的な描画設定を戻す。"""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with synchronized_matplotlib_render():
            return function(*args, **kwargs)
    return wrapped


def new_matplotlib_figure(*args, **kwargs):
    """Create an Agg figure outside pyplot's process-global figure registry. / pyplotの共有図一覧を使わずAggの図を作る。"""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(*args, **kwargs)
    FigureCanvasAgg(fig)
    return fig


def ensure_figure_renderer(fig):
    """Use a raster canvas if the current canvas cannot provide a renderer. / 描画器がない場合はラスタ形式のキャンバスを使う。"""
    if not callable(getattr(fig.canvas, "get_renderer", None)):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def add_title_space_preserving_axes(fig, gap_inches=0.12, margin_inches=0.12):
    """Add space above the axes for the figure title without resizing the axes. / 軸の大きさを変えずに図題の余白を追加する。"""
    import re
    title = fig._suptitle
    if title is None or not title.get_visible():
        return 0.0
    title.set_in_layout(False)
    renderer = ensure_figure_renderer(fig)
    width, height = fig.get_size_inches()
    original_text = title.get_text()
    # Keep math expressions intact when wrapping long headings.
    wrapped = []
    for paragraph in original_text.split('\n'):
        tokens = re.findall(r'\$[^$]*\$|[^\s$]+', paragraph)
        current = ''
        for token in tokens:
            if not token.startswith('$'):
                title.set_text(token)
                if title.get_window_extent(renderer).width > (width - 2 * margin_inches) * fig.dpi:
                    if current:
                        wrapped.append(current)
                        current = ''
                    chunk = ''
                    for char in token:
                        title.set_text(chunk + char)
                        if chunk and title.get_window_extent(renderer).width > (width - 2 * margin_inches) * fig.dpi:
                            wrapped.append(chunk)
                            chunk = char
                        else:
                            chunk += char
                    current = chunk
                    continue
            candidate = (current + ' ' + token).strip()
            title.set_text(candidate)
            if current and title.get_window_extent(renderer).width > (width - 2 * margin_inches) * fig.dpi:
                wrapped.append(current)
                current = token
            else:
                current = candidate
        wrapped.append(current)
    title.set_text('\n'.join(wrapped))
    renderer = ensure_figure_renderer(fig)
    title_height = title.get_window_extent(renderer).height / fig.dpi
    top = max((ax.get_tightbbox(renderer).y1 / fig.dpi for ax in fig.axes if ax.get_visible()), default=0.0)
    top = max([top] + [ax.title.get_window_extent(renderer).y1 / fig.dpi for ax in fig.axes if ax.get_visible() and ax.title.get_text()])
    extra = max(0.0, top + gap_inches + title_height + margin_inches - height)
    if extra:
        positions = [(ax, ax.get_position().frozen()) for ax in fig.axes]
        fig.set_size_inches(width, height + extra, forward=True)
        for ax, box in positions:
            ax.set_position([box.x0, box.y0 * height / (height + extra), box.width, box.height * height / (height + extra)])
    title.set_verticalalignment('top')
    title.set_position((0.5, 1 - margin_inches / (height + extra)))
    # Include the title when Streamlit or savefig crops to the visible bounds.
    title.set_in_layout(True)
    return extra


# Dark text for figures and boxes fixed to white / 白背景固定の図・枠の文字色
LIGHT_FIGURE_INK = "#262730"


def apply_light_figure_ink(fig, ink=LIGHT_FIGURE_INK):
    """Keep text dark on a Plotly figure whose background is fixed to white.

    Streamlit's default chart theme switches text to a light colour in dark
    mode, which is unreadable on a white figure.  Call this after the last
    layout update that sets titles, just before ``st.plotly_chart``.
    白背景固定の図では、Streamlitのダークテーマで文字が淡色になり読めない。
    タイトルを設定する最後の更新の後、表示直前に呼び、文字色を濃色に固定する。
    """
    fig.update_layout(font_color=ink, title_font_color=ink,
                      legend_font_color=ink, legend_title_font_color=ink)
    fig.update_xaxes(tickfont_color=ink, title_font_color=ink)
    fig.update_yaxes(tickfont_color=ink, title_font_color=ink)
    for axis in ("xaxis", "yaxis", "zaxis"):
        fig.update_scenes(**{f"{axis}_tickfont_color": ink, f"{axis}_title_font_color": ink})
    fig.update_coloraxes(colorbar_tickfont_color=ink, colorbar_title_font_color=ink)
    for trace in fig.data:
        marker = getattr(trace, "marker", None)
        if marker is not None and getattr(marker, "showscale", None):
            marker.colorbar.update(tickfont=dict(color=ink), title=dict(font=dict(color=ink)))
    return fig
