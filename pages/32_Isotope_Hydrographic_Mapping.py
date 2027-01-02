#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isotope and hydrographic mapping visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの同位体・水理パラメーター地図表示ページです。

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

import cartopy.crs as ccrs
import cartopy.io.shapereader as shapereader
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shapely
import streamlit as st
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError
from shapely.affinity import translate

import envgeo_assets
from envgeo_contour_package_guide import show_contour_package_guide
from envgeo_contour_zip import (
    LAND_CROSSING,
    LAND_MASKED,
    OUTSIDE_SUPPORT,
    SIMPLEX_UNRESOLVED,
    UNCLASSIFIED_BLANK,
    build_contour_package,
)
import envgeo_mapping_settings
import envgeo_settings_compat
import envgeo_user_data
import envgeo_utils
from envgeo_ts_settings import select_default, widget_default

version = envgeo_utils.APP_VERSION

UPLOAD_COLOR_COLUMN = "__mapping_upload_color"
UPLOAD_COLOR_CHOICE = "mapping_upload_color_source"
OBSERVATION_EXPORT_REVISION = "mapping_observation_export_revision"

NASA_ENVIRONMENT_REASON = "NASA GISS environmental note (L)"
CORAL_ENVIRONMENT_REASON = "CoralHydro2k environmental metadata"
COASTAL_ENVIRONMENT_REASON = "Coastal shallow-water sampling (environmental note)"

CONTOUR_UNITS = {
    "d18O": "‰",
    "dD": "‰",
    "d-excess": "‰",
    "Temperature_degC": "°C",
    "Salinity": "PSS-78",
}

MAP_PARAMETER_LABELS = {
    "d18O": r"$\delta^{18}$O (VSMOW)",
    "dD": r"$\delta$D (VSMOW)",
    "d-excess": "d-excess",
    "Salinity": "Salinity",
    "Temperature_degC": "Temperature (degC)",
}

MAP_PARAMETER_PLOTLY_LABELS = {
    "d18O": "δ18O (‰)",
    "dD": "δD (‰)",
    "d-excess": "d-excess (‰)",
    "Salinity": "Salinity",
    "Temperature_degC": "Temperature (degC)",
}


# =============================================================================
# Map extent, styling, and legend helpers / 地図範囲・表示・凡例の補助関数
# =============================================================================
def add_source_legend(ax, reference_rows, uploaded_rows, uploaded_style,
                      selected_parameter, show_nodata, show_legend, position,
                      upload_only_color=False, contour=False):
    """Describe only point series actually drawn on the static map. / 静的地図に実際に描いた点系列だけを凡例に示す。"""
    if not show_legend:
        return
    handles = []
    if not reference_rows.empty:
        handles.append(Line2D([], [], linestyle='none', marker='o', markersize=np.sqrt(2 if contour else 10),
                              markerfacecolor='#777777', markeredgecolor='none',
                              label='Reference data'))
    if not uploaded_rows.empty:
        style = envgeo_user_data.reference_marker_style(
            uploaded_style, size=10, marker='o', alpha=0.7, color='#8C8C8C',
            outline_color='face', outline_width=1.0)
        use_colors = ((upload_only_color or style['color_mode'] == 'Use current colorbar when possible')
                      and selected_parameter in uploaded_rows.columns)
        values = pd.to_numeric(uploaded_rows[selected_parameter], errors='coerce') if use_colors else None
        has_visible = not use_colors or bool(np.isfinite(values).any()) or show_nodata
        if has_visible:
            face = '#777777' if use_colors and np.isfinite(values).any() else style['color']
            edge = face if style['outline_color'] == 'face' else style['outline_color']
            handles.append(Line2D([], [], linestyle='none', marker=style['marker'],
                                  markersize=np.sqrt(style['size']), markerfacecolor=face,
                                  markeredgecolor=edge,
                                  markeredgewidth=style['outline_width'],
                                  alpha=style['alpha'], label='Uploaded data'))
    if handles:
        ax.legend(handles=handles, loc=position.lower(), fontsize=10, framealpha=0.85)

def contour_is_narrow_band(drawable_cells):
    """Heuristically detect a thin contour in display-grid coordinates.

    表示格子上で細長いコンター領域を目安として検出する。
    """
    positions = np.argwhere(drawable_cells)
    if len(positions) < 3:
        return bool(len(positions))
    centered = positions.astype(float) - positions.mean(axis=0)
    lengths = np.linalg.svd(centered, compute_uv=False)
    return bool(lengths[0] > 0 and lengths[1] / lengths[0] < 0.05)

def safe_cartopy_extent(lon_min, lon_max, lat_min, lat_max, lon_domain_min, lon_domain_max):
    """
    Return a Cartopy-safe map extent.

    Cartopy may produce NaN axis limits when the longitude extent exactly matches
    the full projection domain, especially on Streamlit Cloud with 0-360 maps.
    This keeps the requested view visually unchanged while nudging the bounds
    slightly inside the projection seam.

    投影境界に触れる範囲をわずかに内側へ調整し、CartopyのNaN軸範囲を防ぎます。
    """
    lon_min = max(float(lon_domain_min), float(lon_min))
    lon_max = min(float(lon_domain_max), float(lon_max))
    lat_min = max(-90.0, float(lat_min))
    lat_max = min(90.0, float(lat_max))

    epsilon = 0.001
    lon_domain_span = float(lon_domain_max) - float(lon_domain_min)
    if (lon_max - lon_min) >= (lon_domain_span - epsilon):
        lon_min = float(lon_domain_min) + epsilon
        lon_max = float(lon_domain_max) - epsilon

    if lon_min >= lon_max:
        lon_min = float(lon_domain_min) + epsilon
        lon_max = float(lon_domain_max) - epsilon

    if lat_min >= lat_max:
        lat_min = max(-90.0, lat_min - epsilon)
        lat_max = min(90.0, lat_max + epsilon)

    return lon_min, lon_max, lat_min, lat_max

def set_cartopy_extent_safely(ax, extent):
    """
    Apply a map extent without crashing on Cartopy projection seam issues.

    Streamlit Cloud can raise ``ValueError: Axis limits cannot be NaN or Inf``
    for nearly global PlateCarree extents. If that happens, fall back to a
    global view so the figure still renders.

    投影境界の問題で失敗した場合は、全球表示にフォールバックします。
    """
    west, east, south, north = extent
    # Avoid projecting the Pacific seam at 360° back to the start of the domain.
    # Cartopyに渡す描画範囲だけを調整し、経度360°が西端に回り込むのを防ぐ。
    if east == 360.0:
        east -= 0.001
    try:
        ax.set_extent((west, east, south, north), crs=ccrs.PlateCarree())
        return True
    except ValueError:
        ax.set_global()
        return False

def map_display_preset_bounds(region_label, lon_center):
    """
    Convert a map-region preset to the longitude frame used by the map center.

    Map display presets change only the figure view. They do not change the
    sidebar data-filtering result.

    地域プリセットは地図の表示範囲だけを変え、サイドバーの絞り込み結果は変えません。
    """
    if region_label not in envgeo_utils.MAP_REGION_PRESETS:
        return None

    lon_min, lon_max, lat_min, lat_max = envgeo_utils.MAP_REGION_PRESETS[region_label]["bounds"]
    # A full-longitude preset must remain global under either map center.
    # 全球経度のプリセットは、どちらの地図中心でも全球範囲を保つ。
    if lon_max - lon_min >= 360:
        return ((-180.0, 180.0) if lon_center == 0 else (0.0, 360.0)), (float(lat_min), float(lat_max))
    if lon_center == 0:
        if lon_min > 180:
            lon_min -= 360
        if lon_max > 180:
            lon_max -= 360
        if lon_min > lon_max:
            lon_min, lon_max = -180.0, 180.0
    else:
        if lon_min < 0:
            lon_min += 360
        if lon_max < 0:
            lon_max += 360

    return (float(lon_min), float(lon_max)), (float(lat_min), float(lat_max))

def select_center_for_region_preset():
    """Avoid splitting a preset at the map seam / 地域範囲が地図の端で分断されるのを防ぐ。"""
    region = st.session_state.get("mapping_region_preset")
    preset = envgeo_utils.MAP_REGION_PRESETS.get(region)
    if not preset:
        return
    lon_min, lon_max, _, _ = preset["bounds"]
    if lon_min < 180 < lon_max:
        st.session_state["mapping_map_center"] = "Pacific (180°)"
    elif lon_min < 0 < lon_max and lon_max - lon_min < 360:
        st.session_state["mapping_map_center"] = "Atlantic (0°)"



def get_parameter_color_range_defaults(parameter, ref_data, data_source_global):
    """
    Return slider limits, default color range, and step for each map parameter.

    地図で色分けするパラメーターごとに、カラーバー範囲の初期値を返します。
    """
    if parameter == "d18O":
        default_range = (-5.0, 2.0) if ref_data == data_source_global else (-1.5, 1.0)
        return -20.0, 5.0, default_range, 0.1
    if parameter == "dD":
        default_range = (-50.0, 20.0) if ref_data == data_source_global else (-20.0, 10.0)
        return -200.0, 100.0, default_range, 1.0
    if parameter == "d-excess":
        return -30.0, 40.0, (-10.0, 25.0), 0.5
    if parameter == "Salinity":
        default_range = (0.0, 40.0) if ref_data == data_source_global else (30.0, 36.0)
        return 0.0, 50.0, default_range, 0.1
    if parameter == "Temperature_degC":
        default_range = (-5.0, 35.0) if ref_data == data_source_global else (-2.0, 30.0)
        return -5.0, 45.0, default_range, 0.5

    return -20.0, 20.0, (-5.0, 5.0), 0.1

def configure_map_gridlines(ax, longitude_spacing, latitude_spacing, font_size):
    """Set geographic grid spacing and labels / 経緯度の目盛り間隔と文字を調整する。"""
    grid = ax.gridlines(draw_labels=True, zorder=4)
    # Zero retains Cartopy's automatic geographic ticks.
    # 0の場合はCartopyの自動目盛りをそのまま使う。
    # Anchor geographic intervals at zero and cover both sides of the date line.
    # 0度を基準にして、日付変更線の両側に同じ間隔の目盛りを配置する。
    if longitude_spacing:
        n = int(math.floor(180.0 / longitude_spacing))
        grid.xlocator = FixedLocator(np.arange(-n, n + 1) * longitude_spacing)
    if latitude_spacing:
        n = int(math.floor(90.0 / latitude_spacing))
        grid.ylocator = FixedLocator(np.arange(-n, n + 1) * latitude_spacing)
    grid.xlabel_style = {"size": font_size}
    grid.ylabel_style = {"size": font_size}
    return grid


def upload_color_input_format(color_range):
    """Choose input precision from the color span / 色範囲に応じて入力精度を選ぶ。"""
    return envgeo_utils.upload_color_input_format(color_range)


# =============================================================================
# Bundled Natural Earth land mask / 同梱Natural Earth陸域マスク
# =============================================================================
# The shapefile is bundled in the repository so that the land mask can be drawn
# without any external Natural Earth download, even in offline environments.
# Path is resolved relative to this script's directory so it works regardless
# of the working directory when Streamlit launches the page.
_NE50M_LAND_DIR = envgeo_assets.asset_path(
    "coastline/natural_earth_50m_land", required=False
)
_NE50M_LAND_SHP = _NE50M_LAND_DIR / "ne_50m_land.shp"
_NE50M_LAND_REQUIRED_EXTS = (".shp", ".shx", ".dbf")

def _load_ne50m_land_geometries():
    """Return a list of Shapely geometries from the bundled NE 50m land shapefile.

    Returns an empty list (with a Streamlit warning) if any required component
    is missing.  Never fetches from the network.

    Rendering with an empty list degrades gracefully: the land mask is skipped,
    but coastlines and data points are still drawn.

    必要な同梱ファイルがない場合は陸域マスクだけを省略し、海岸線と観測点は表示します。
    """
    missing = [
        _NE50M_LAND_DIR / ("ne_50m_land" + ext)
        for ext in _NE50M_LAND_REQUIRED_EXTS
        if not (_NE50M_LAND_DIR / ("ne_50m_land" + ext)).exists()
    ]
    if missing:
        st.warning(
            "Land mask (Natural Earth 50m) could not be drawn: "
            f"missing bundled file(s): {[p.name for p in missing]}. "
            "Coastlines and data points are still displayed."
        )
        return []
    try:
        reader = shapereader.Reader(str(_NE50M_LAND_SHP))
        try:
            return list(reader.geometries())
        finally:
            # Close shapefile handles even when geometry loading fails.
            # 読み込み失敗時もシェープファイルを確実に閉じる。
            reader.close()
    except Exception as exc:
        st.warning(
            f"Land mask (Natural Earth 50m) could not be loaded: {exc}. "
            "Coastlines and data points are still displayed."
        )
        return []

def interpolate_contour_grid(points, values, longitude, latitude, land_geometries, lon_center, *, exclude_land_crossings=True, blank_codes=None):
    """Mask land-crossing contributions / 寄与点への経路が陸を横切る格子を空白にする。"""
    interpolator = LinearNDInterpolator(points, values)
    grid = interpolator(longitude, latitude)
    if blank_codes is not None:
        invalid = ~np.isfinite(grid)
        targets = np.column_stack((longitude[invalid], latitude[invalid]))
        blank_codes[invalid] = np.where(
            interpolator.tri.find_simplex(targets) < 0, OUTSIDE_SUPPORT, UNCLASSIFIED_BLANK,
        )
    if not exclude_land_crossings:
        return grid
    triangulation = interpolator.tri
    land = shapely.union_all(land_geometries)
    if lon_center == 180:
        # Move western land into the grid's 0–360° frame. / 西半球の陸域を0〜360°に移す。
        east = shapely.intersection(land, shapely.box(0, -90, 180, 90))
        west = shapely.intersection(land, shapely.box(-180, -90, 0, 90))
        land = shapely.union(east, translate(west, xoff=360))
    parts = shapely.get_parts(shapely.get_parts(land))
    land_index = shapely.STRtree(parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON])

    # Test only finite water grid points in bounded batches. / 有限な水域格子点を分割して判定する。
    land_parts = land_index.geometries
    shapely.prepare(land_parts)
    shapely.prepare(land)
    land_mask = shapely.contains_xy(land, longitude, latitude)
    grid[land_mask] = np.nan
    if blank_codes is not None:
        blank_codes[land_mask] = LAND_MASKED
    finite_rows, finite_cols = np.nonzero(np.isfinite(grid))
    for start in range(0, len(finite_rows), 2048):
        rows = finite_rows[start:start + 2048]
        cols = finite_cols[start:start + 2048]
        targets = np.column_stack((longitude[rows, cols], latitude[rows, cols]))
        simplices = triangulation.find_simplex(targets)
        # Leave unresolved boundary points blank. / 所属三角形が特定できない境界点は空白にする。
        inside = simplices >= 0
        grid[rows[~inside], cols[~inside]] = np.nan
        if blank_codes is not None:
            blank_codes[rows[~inside], cols[~inside]] = SIMPLEX_UNRESOLVED
        rows, cols = rows[inside], cols[inside]
        targets, simplices = targets[inside], simplices[inside]
        transforms = triangulation.transform[simplices]
        weights = np.einsum("nij,nj->ni", transforms[:, :2], targets - transforms[:, 2])
        weights = np.column_stack((weights, 1 - weights.sum(axis=1)))
        # Ignore numerical zero weights. / 丸め誤差程度の重みは寄与に含めない。
        target_ids, vertex_ids = np.nonzero(weights > 1e-10)
        vertices = points[triangulation.simplices[simplices[target_ids], vertex_ids]]
        paths = shapely.linestrings(np.stack((targets[target_ids], vertices), axis=1))
        path_ids, part_ids = land_index.query(paths)
        # Put prepared polygons first so repeated path checks use their spatial index.
        # 準備済みの陸ポリゴンを第1引数にして、経路ごとに索引を再利用する。
        intersects = shapely.intersects(land_parts[part_ids], paths[path_ids])
        path_ids, part_ids = path_ids[intersects], part_ids[intersects]
        # A nonzero path through the interior intersects without merely touching the boundary.
        # 海岸線に触れるだけの経路や長さゼロの経路は除外しない。
        crossing = (shapely.length(paths[path_ids]) > 0) & ~shapely.touches(land_parts[part_ids], paths[path_ids])
        blocked = target_ids[path_ids[crossing]]
        grid[rows[blocked], cols[blocked]] = np.nan
        if blank_codes is not None:
            blank_codes[rows[blocked], cols[blocked]] = LAND_CROSSING
    return grid


def contour_environmental_notes(frame):
    """Match environmental notes / 採水環境の注記を判定する。"""
    missing = pd.Series(pd.NA, index=frame.index, dtype="string")
    source = frame.get(envgeo_utils.OVERLAP_SOURCE_COLUMN, missing)
    bundled = frame["Dataset"].ne(envgeo_utils.UPLOADED_DATA_LABEL)
    notes = frame.get("Notes", missing).astype("string")
    location_type = frame.get("Location type", missing).astype("string").str.strip().str.casefold()
    description = frame.get("Location description", missing).astype("string")
    coral_type = location_type.isin({
        "river or estuary",
        "estuary",
        "estaurine or river data from near the coast, or samples heavily influenced by meltwater",
        "estuarine or river data from near the coast, or samples heavily influenced by meltwater",
    })
    # Accept both spellings in the source description. / 原典説明欄の表記ゆれを扱う。
    coral_description = description.str.contains(r"likely to be est(?:au|ua)rine or river data", case=False, na=False)
    nasa = bundled & source.eq("NASA GISS global") & notes.str.contains("(L)", regex=False, na=False)
    coral = bundled & source.eq("CoralHydro2k global") & (coral_type | coral_description)
    # Use the recorded environment across sources / 出典を問わず記録された採水環境を使う。
    environment = frame.get("Vertical", missing).astype("string").str.strip().str.casefold()
    coastal = bundled & environment.eq("coastal shallow water")
    return nasa.fillna(False), coral.fillna(False), coastal.fillna(False)


@st.fragment
def render_upload_decisions(inputs, filters, accepted=None):
    """Report filter, marker and interpolation decisions for every upload row.

    アップロード全行について抽出・点表示・補間の採否を示す。
    """
    accepted = pd.DataFrame() if accepted is None else accepted
    if inputs.empty:
        return

    def build_audit():
        audit = inputs.reindex(columns=[
            "Source_row", "Station", "Longitude_degE", "Latitude_degN", "Depth_m",
        ]).copy()
        audit.insert(0, "Upload row", np.arange(1, len(audit) + 1))
        audit["Accepted by data filters"] = audit.index.isin(accepted.index)
        rejected = ~audit["Accepted by data filters"]
        reasons = envgeo_utils.upload_spatial_filter_reasons(inputs, filters)
        if filters.get("missing_value_policy") == envgeo_utils.MISSING_FILTER_REQUIRE:
            flags = envgeo_utils.missing_filter_flags(inputs, filters.get("missing_value_fields", envgeo_utils.MISSING_FILTER_FIELDS))
            unknown = flags.apply(lambda row: ", ".join(row.index[row]), axis=1)
            reasons = reasons.mask(reasons.eq("") & unknown.ne(""), "Unknown required field: " + unknown)
        audit["Filter decision reason"] = "Matches filter conditions"
        audit.loc[rejected, "Filter decision reason"] = reasons.loc[rejected].replace("", "Excluded by another data filter")
        audit["Plotted"] = accepted.get("Plotted", pd.Series(dtype=bool)).reindex(audit.index, fill_value=False)
        audit["Plot exclusion reason"] = accepted.get(
            "Plot exclusion reason", pd.Series(dtype=object),
        ).reindex(audit.index, fill_value="Excluded by data filters")
        audit["Used in interpolation"] = accepted.get(
            "Used in interpolation", pd.Series(dtype="boolean"),
        ).reindex(audit.index).astype("boolean").mask(rejected, False)
        audit["Interpolation exclusion reason"] = accepted.get(
            "Interpolation exclusion reason", pd.Series("Not a contour map", index=accepted.index, dtype=object),
        ).reindex(audit.index, fill_value="Excluded by data filters")
        return audit

    panel = st.expander("Uploaded observation decisions (CSV)", key="mapping_upload_decisions_panel", on_change="rerun")
    if panel.open:
        with panel:
            audit = build_audit()
            st.caption(
                f"Uploaded: {len(audit):,} · Passed filters: {len(accepted):,} · "
                f"Static map markers: {audit['Plotted'].sum():,}"
                + (f" · Contour inputs: {audit['Used in interpolation'].sum():,}"
                   if "Used in interpolation" in accepted else "") + "."
            )
            st.caption("Upload row is the position in the loaded table, starting at 1. A blank interpolation status means the map is a scatter map.")
            st.dataframe(envgeo_utils.arrow_display_dataframe(audit), hide_index=True,
                         **envgeo_utils.stretch_width_kwargs(st.dataframe))
    st.download_button(
        "Download uploaded observation decisions (CSV)",
        lambda: build_audit().to_csv(index=False).encode("utf-8-sig"),
        file_name="mapping_uploaded_observation_decisions.csv", mime="text/csv",
        key="mapping_uploaded_observation_decisions_csv", on_click="ignore",
    )


def main():
    # =============================================================================
    # Page header / ページ見出し
    # =============================================================================
    # Invalidate observation CSV controls before drawing new results.
    # 新しい結果の描画前に、前回の観測CSVボタンを無効にする。
    export_revision = st.session_state.get(OBSERVATION_EXPORT_REVISION, 0) + 1
    st.session_state[OBSERVATION_EXPORT_REVISION] = export_revision
    # Streamlit retains the previous download controls during reruns.
    # Wait until the current figure or contour archive is ready to download.
    st.html("""
        <style>
        [data-testid="stApp"][data-test-script-state]:not([data-test-script-state="notRunning"])
            :is(.st-key-mapping_static_png_download, .st-key-mapping_contour_zip_download),
        [data-stale="true"]
            :is(.st-key-mapping_static_png_download, .st-key-mapping_contour_zip_download),
        :is(.st-key-mapping_static_png_download, .st-key-mapping_contour_zip_download)[data-stale="true"] {
            display: none !important;
        }
        </style>
    """)
    envgeo_mapping_settings.apply_pending()
    envgeo_mapping_settings.apply_pending_filter_review()
    # Keep these selections when the empty-result path skips the map widgets.
    # 0件で描画操作欄が省略されても、地図の種類と中心の選択を保持する。
    for key in ("mapping_map_type", "mapping_map_center"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    envgeo_utils.page_heading('Isotope & Hydrographic Mapping', version)
    restore_slot = st.sidebar.empty()
    st.caption(
        "Map d18O, dD, d-excess, salinity, temperature, and related seawater parameters."
    )
    st.button('Reload')

    # =============================================================================
    # Data-source selection / データソースの選択
    # =============================================================================
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL

    sources = (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL)
    ref_data = st.radio("Data source (see Home > About):", sources,
                        **select_default('mapping_data_source', 0, sources),
                        key='mapping_data_source', horizontal=True)
    if st.session_state.get('mapping_restored_source') not in (None, ref_data):
        if st.session_state.get('mapping_seen_json') is not None:
            st.session_state['mapping_blocked_json'] = st.session_state['mapping_seen_json']
        for key in ('mapping_restored_filters', 'mapping_restored_source', 'mapping_restore_generation'):
            st.session_state.pop(key, None)
        st.info('The data source changed, so restored filters were cleared.')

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
    df1 = envgeo_utils.load_isotope_data(ref_data)
   
    if df1.empty:
        st.warning("No data available for the selected conditions.")
        return
    # The sidebar copies its input before filtering. / サイドバーは絞り込み前に入力表をコピーする。
    bundled_original = df1

    embedded_in_integrated = (
        st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY)
        == "32_Isotope_Hydrographic_Mapping.py"
    )
    upload_controls = envgeo_user_data.sidebar_uploaded_data("mapping", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "iso_map",
            "Longitude and latitude columns are required to plot uploaded "
            "locations on the map. The currently selected map parameter "
            "(d18O, dD, etc.) is used for color when available.",
            clear_with_callback=True,
            container=upload_controls,
        )
    uploaded_original = uploaded_df.copy()
    if not embedded_in_integrated:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="mapping_load_settings"):
            envgeo_mapping_settings.render_settings_inspection(uploaded_original, version)
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {
            "Longitude column": "Longitude_degE",
            "Latitude column": "Latitude_degN",
        },
        "iso_map",
        optional_roles={"Depth (Depth_m)": "Depth_m"},
        color_column_key=UPLOAD_COLOR_CHOICE,
        color_controls_label="Static map controls",
        container=upload_controls,
        on_demand_quality=True,
    )
    # Preserve an upload-only numeric column without changing bundled data.
    # 同梱データを変更せず、アップロード専用の数値列を保持する。
    upload_color_source = st.session_state.get(UPLOAD_COLOR_CHOICE, envgeo_user_data.COLUMN_NOT_ASSIGNED)
    if upload_color_source != envgeo_user_data.COLUMN_NOT_ASSIGNED and upload_color_source in uploaded_df.columns:
        uploaded_df = uploaded_df.copy()
        uploaded_df[UPLOAD_COLOR_COLUMN] = pd.to_numeric(uploaded_df[upload_color_source], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Keep upload availability and color values before filtering.
    # アップロードの有無と色分け値はフィルター前に保持する。
    upload_color_values = uploaded_df[UPLOAD_COLOR_COLUMN].dropna() if UPLOAD_COLOR_COLUMN in uploaded_df else pd.Series(dtype=float)
    has_uploaded_data = not uploaded_df.empty
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df, "iso_map", enable_reference_match=True, container=upload_controls
    )

    restore_generation = st.session_state.get('mapping_restore_generation', 0)
    if has_uploaded_data:
        uploaded_depth = pd.to_numeric(uploaded_df.get('Depth_m', pd.Series(dtype=float)), errors='coerce')
        if not np.isfinite(uploaded_depth).any():
            upload_controls.info("No usable water depths were found in the uploaded data. "
                            "Open Uploaded data columns and assign the source column in metres to Depth (Depth_m).")

    # =============================================================================
    # Shared sidebar filtering / 共通サイドバーによるデータ絞り込み
    # =============================================================================
    if has_uploaded_data:
        filter_inputs = envgeo_utils.combine_reference_and_uploaded_for_filtering(df1, uploaded_df)
        upload_audit_inputs = filter_inputs.loc[filter_inputs["Dataset"].eq(envgeo_utils.UPLOADED_DATA_LABEL)]
    else:
        filter_inputs = df1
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
         filter_inputs,
         ref_data, data_source_ENVGEO, data_source_AROUND_JAPAN,
         uploaded_df=uploaded_df, uploaded_filter_key="isotope_mapping",
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True,
         details_expander_label="📊 Details and statistics of filtered data (CSV download)",
         area_preset_key="mapping_filter_area_preset",
         restored_filters=st.session_state.get('mapping_restored_filters'),
         restore_prefix=(f"mapping_restore::{st.session_state['mapping_restore_generation']}" if 'mapping_restore_generation' in st.session_state else None),
         initial_depth_range=envgeo_mapping_settings.INITIAL_DEPTH_RANGE,
         depth_widget_key=f'mapping_depth_range::{restore_generation}',
         enable_upload_spatial_ranges=True,
         on_demand_reports=True,
         preserve_reference_selection=True,
         render_filter_review=lambda rows, filters: envgeo_mapping_settings.render_filter_review(
             ref_data, bundled_original, uploaded_df, rows, filters
         ),
         on_empty_upload_filters=(lambda filters: render_upload_decisions(upload_audit_inputs, filters))
         if has_uploaded_data else None,
     )
    # Apply a named filter to the static-map initial view once.
    # 地域フィルターの変更時だけ静的地図の初期表示を連動する。
    # Read the effective selection recorded by the sidebar, including restored widgets.
    # 復元用ウィジェットを含め、サイドバーが記録した実際の選択値を使う。
    effective_filters = st.session_state.get(envgeo_utils._uploaded_filter_state_key('isotope_mapping'), {})
    filter_area = effective_filters.get('area_filter_preset', envgeo_utils.AREA_FILTER_MANUAL)
    previous_filter_area = st.session_state.get("mapping_last_filter_area_preset")
    if filter_area != previous_filter_area:
        if filter_area in envgeo_utils.MAP_REGION_PRESETS:
            st.session_state["mapping_region_preset"] = filter_area
            select_center_for_region_preset()
        st.session_state["mapping_last_filter_area_preset"] = filter_area
    # Use the selected integrated table for map and contour calculations.
    # アップロード行は、選択したマーカー書式で前景に重ね描きするために別途保持する。
    filtered_integrated_df = df1
    uploaded_df = filtered_integrated_df.loc[
        filtered_integrated_df["Dataset"].eq(envgeo_utils.UPLOADED_DATA_LABEL)
    ]

    map_parameter_candidates = [
        "d18O",
        "dD",
        "d-excess",
        "Salinity",
        "Temperature_degC",
    ]
    map_parameter_options = [
        item for item in map_parameter_candidates
        if item in df1.columns
    ]
    if not map_parameter_options:
        st.warning("No mappable isotope or hydrographic parameters are available.")
        return

    # Keep plot counts with the filtering details, before the map section.
    # 描画件数はフィルター情報とまとめ、地図セクションより上に表示する。
    parameter_count_slot = st.empty()
    upload_count_slot = st.empty()
    # Show upload quality before the map section / 品質確認は地図の見出しより上に表示する。
    if not uploaded_df.empty:
        _uploaded_quality_df = envgeo_utils.get_quality_rows(uploaded_df)
        @st.fragment
        def render_uploaded_quality():
            panel = st.expander("Uploaded data quality check", key="mapping_filtered_quality_panel", on_change="rerun")
            if not panel.open:
                return
            with panel:
                envgeo_utils.render_quality_flag_criteria_note()
                st.write(
                    f"Quality-flagged rows: {len(_uploaded_quality_df):,} / "
                    f"{len(uploaded_df):,}"
                )
                if _uploaded_quality_df.empty:
                    st.success("No uploaded rows triggered the current quality rules.")
                else:
                    st.dataframe(
                        envgeo_utils.arrow_display_dataframe(_uploaded_quality_df),
                        **envgeo_utils.stretch_width_kwargs(st.dataframe),
                    )

        render_uploaded_quality()

    # =============================================================================
    # Map parameter and type / 地図パラメーターと種類
    # =============================================================================
    st.subheader("Figure for Publications and Presentations")
    # =============================================================================
    # Map display controls / 地図表示の設定
    # =============================================================================
    # Style only the highlighted static-map control button.
    # 静的地図設定のボタンだけを淡い青と青い枠で強調する。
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
        /* Match the map-center heading size to the other section headings.
           地図中心の見出しの文字サイズを他の見出しに揃える。 */
        /* Use the same bold weight for section headings in the controls.
           設定内の各見出しの太さを統一する。 */
        .st-key-mapping_static_controls [data-testid="stMarkdownContainer"] strong {
            font-weight: 700;
        }
        .st-key-mapping_map_center [data-testid="stWidgetLabel"] p,
        .st-key-mapping_map_type [data-testid="stWidgetLabel"] p {
            font-size: 1rem;
            font-weight: 700;
        }
        </style>""",
        unsafe_allow_html=True,
    )
    # Static map settings sit above the figure without shifting it when opened.
    # 静的地図の設定は図の直上にまとめ、開閉時も図を移動させない。
    with st.popover(
        ":blue-background[**Static map controls (click to open)**]",
        **envgeo_utils.stretch_width_kwargs(st.popover),
    ):
        with st.container(height=320, border=False, key="mapping_static_controls"):
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            # Keep map type and center together at the top of the controls.
            # 地図の種類と中心を設定の最上部に横並びで配置する。
            map_type_col, map_center_col = st.columns(2)
            with map_type_col:
                map_type = st.radio(
                    "Map type",
                    ("Scatter Map", "Contour Map"),
                    key="mapping_map_type",
                    horizontal=True,
                )
            with map_center_col:
                center_option = st.radio(
                    "**Map center**",
                    ("Atlantic (0°)", "Pacific (180°)"),
                    key="mapping_map_center",
                    horizontal=True,
                    help=(
                        "Choose the central longitude of the static map: Atlantic (0°) "
                        "or Pacific (180°). This changes the map display and longitude "
                        "range, not the data filtering."
                    ),
                )
        
            exclude_nasa_x = st.checkbox(
                "Exclude NASA GISS (X) from contour interpolation",
                **widget_default("mapping_exclude_nasa_x", envgeo_mapping_settings.EXCLUDE_NASA_X_DEFAULT),
                key="mapping_exclude_nasa_x",
                disabled=map_type != "Contour Map",
                help=(
                    "Excludes NASA GISS observations from contour interpolation when their "
                    "source notes contain the exact text (X). On their own, (Dx) and (Ox) "
                    "do not trigger exclusion. Observations and their original notes "
                    "remain available in maps and CSVs."
                ),
            )
            exclude_environmental_notes = st.checkbox(
                "Exclude observations with coastal, freshwater or estuary notes from contour interpolation",
                **widget_default("mapping_exclude_environmental_notes", envgeo_mapping_settings.EXCLUDE_ENVIRONMENTAL_NOTES_DEFAULT),
                key="mapping_exclude_environmental_notes",
                disabled=map_type != "Contour Map",
                help=(
                    "For open-ocean mapping, exclude NASA GISS records marked (L), "
                    "CoralHydro2k records with corresponding river, estuary, or meltwater metadata, "
                    "and reference observations with a coastal shallow water sampling note. "
                    "The setting is off by default. Observation markers and CSVs retain the original measurements and notes."
                ),
            )
            exclude_land_crossings = st.checkbox(
                "Exclude land-crossing interpolation",
                **widget_default("mapping_exclude_land_crossings", envgeo_mapping_settings.EXCLUDE_LAND_CROSSINGS_DEFAULT),
                key="mapping_exclude_land_crossings",
                disabled=map_type != "Contour Map",
                help=(
                    "On by default. Leaves a grid point blank if a path to a contributing "
                    "observation crosses land on the bundled coastline. Turning this off may "
                    "allow observations on the other side of land to contribute."
                ),
            )
            lon_center = 0 if "Atlantic" in center_option else 180

            # Group the mapped parameter and colormap under one heading.
            # 描画項目とカラーマップを共通の見出しの下にまとめる。
            st.markdown("**Colors**")
            parameter_col, colors_col = st.columns(2)
            with parameter_col:
                # Independent columns are currently supported by scatter maps only.
                # 独自列は現時点では散布地図のみで選択できる。
                upload_color_label = f"Uploaded: {upload_color_source}"
                parameter_options = list(map_parameter_options)
                if map_type == "Scatter Map" and UPLOAD_COLOR_COLUMN in uploaded_df.columns:
                    parameter_options.append(upload_color_label)
                parameter_choice = st.selectbox(
                    "Mapped parameter",
                    parameter_options,
                    **select_default('mapping_mapped_parameter', 0, parameter_options),
                    key='mapping_mapped_parameter',
                    help=(
                        "Choose the seawater parameter plotted on the map. "
                        "The static map requires a value; the sampling location map "
                        "shows missing reference values in a fixed color."
                    ),
                )
            upload_only_color = parameter_choice == upload_color_label and upload_color_label in parameter_options
            selected_parameter = UPLOAD_COLOR_COLUMN if upload_only_color else parameter_choice
            parameter_display = str(upload_color_source) if upload_only_color else selected_parameter
            if upload_only_color:
                st.caption("Only uploaded data are color-coded; reference data use a fixed color.")
            with colors_col:
                colormap_options = envgeo_utils.get_plotly_colormap_options(parameter_display)
                selected_colormap_label = st.selectbox(
                    "Colormap",
                    list(colormap_options.keys()),
                    **select_default('mapping_colormap', list(colormap_options.keys()).index("Jet"), list(colormap_options.keys())),
                    key='mapping_colormap',
                    help=(
                        "Choose the color palette used for parameter maps. "
                        "cmocean palettes are designed for oceanographic data."
                    ),
                )
                reverse_colormap = st.checkbox("Reverse colormap", **widget_default('mapping_reverse_colormap', False), key="mapping_reverse_colormap")
            map_matplotlib_colormap = envgeo_utils.get_matplotlib_colormap(
                parameter_display,
                selected_colormap_label,
            )

            if reverse_colormap:
                map_matplotlib_colormap = map_matplotlib_colormap.reversed()

            # Reserve the color range here; its state key depends on the region below.
            # 色範囲をここに表示し、状態キーは後方の領域設定から決める。
            color_range_slot = st.container()
            contour_band_options = envgeo_mapping_settings.CONTOUR_COLOR_BAND_OPTIONS
            contour_color_bands = st.selectbox(
                "Contour color bands",
                contour_band_options,
                **select_default("mapping_contour_color_bands", 0, contour_band_options),
                key="mapping_contour_color_bands",
                disabled=map_type != "Contour Map",
                help="Sets the number of shaded bands on the contour map. "
                     "The interpolation grid and blank areas stay the same.",
            )

            reference_markers_key = "mapping_show_contour_reference_markers"
            show_contour_reference_markers = st.checkbox(
                "Show reference points on the contour map",
                **widget_default(reference_markers_key, envgeo_mapping_settings.SHOW_CONTOUR_REFERENCE_MARKERS_DEFAULT),
                key=reference_markers_key,
                disabled=map_type != "Contour Map",
                help="Shows reference observations on the static contour map. This only changes the markers. "
                     "When the map can show observations only, reference points stay visible.",
            )

            # Show upload-specific controls only when data has been uploaded.
            # アップロード専用の設定はデータがある場合だけ表示する。
            show_nodata_uploaded = True
            upload_markers_key = "mapping_show_contour_upload_markers"
            show_contour_upload_markers = st.session_state.get(
                upload_markers_key, envgeo_mapping_settings.SHOW_CONTOUR_UPLOAD_MARKERS_DEFAULT
            )
            if has_uploaded_data:
                show_contour_upload_markers = st.checkbox(
                    "Show uploaded points on the contour map",
                    **widget_default(upload_markers_key, envgeo_mapping_settings.SHOW_CONTOUR_UPLOAD_MARKERS_DEFAULT),
                    key=upload_markers_key,
                    disabled=map_type != "Contour Map",
                    help="Changes only the markers on the static contour map. Uploaded observations can still contribute to interpolation.",
                )
                # Preserve this choice when the map extent or center changes.
                # 地図範囲や中心を変更しても欠損地点の表示設定を保持する。
                show_nodata_uploaded = st.checkbox(
                    f"Show uploaded points without {parameter_display} values",
                    **widget_default('mapping_show_nodata_uploaded', True),
                    key="mapping_show_nodata_uploaded",
                    help="Show or hide uploaded points without the selected value in the static map. The sampling location map has its own legend controls.",
                )


            # Re-map longitudes into the visible 360-degree window of the selected map center.
            # 選択した地図中心で見えている 360 度の範囲に経度を並べ替える。
            def normalize_lon_to_center(lon, center):
                return ((np.asarray(lon) - (center - 180)) % 360) + (center - 180)

            # Pacific-centered maps use 0-360 so regional windows such as 120-240E remain selectable.
            # 太平洋中心では 0-360 を使い、120-240E のような範囲をそのまま選べるようにする。
            lon_slider_min = -180 if lon_center == 0 else 0
            lon_slider_max = 180 if lon_center == 0 else 360
        
            # --- 図のスケール設定 (表示は整数、内部計算は微小オフセットあり) ---
            if ref_data == data_source_ENVGEO:
                # 地図の描画範囲（日本海）
                map_lon_default = (120, 145)
                map_lat_default = (20, 45)

            elif ref_data == data_source_AROUND_JAPAN:
                # 地図の描画範囲（日本周辺）
                map_lon_default = (120, 180) if lon_center == 0 else (120, 240)
                map_lat_default = (0, 55)
    
            else:
                # 地図の描画範囲（全体）
                map_lon_default = (-180, 180) if lon_center == 0 else (0, 360)
                map_lat_default = (-90, 90)

            # The display extent is independent of the selected dataset.
            # 地図の表示範囲は選択したデータセットに関係なく全球から選べる。
            lat_slider_min, lat_slider_max = -90, 90

            dataset_lon_default = map_lon_default
            dataset_lat_default = map_lat_default

            st.markdown("**Map extent**")
            region_preset_options = ["Dataset default"] + list(envgeo_utils.MAP_REGION_PRESETS)
            region_col, fit_col = st.columns(2, vertical_alignment="bottom")
            with region_col:
                region_preset = st.selectbox(
                    "Region preset",
                    region_preset_options,
                    **select_default('mapping_region_preset', 0, region_preset_options),
                    key="mapping_region_preset",
                    on_change=select_center_for_region_preset,
                    help=(
                        "Set the map display extent from a common ocean-region preset. "
                        "The map center changes automatically when needed to show the region. "
                        "This changes only the figure view, not the sidebar-filtered data."
                    ),
                )
            preset_bounds = map_display_preset_bounds(region_preset, lon_center)
            if preset_bounds is not None:
                preset_lon_default, preset_lat_default = preset_bounds
                candidate_lon_default = (
                    max(lon_slider_min, int(math.floor(preset_lon_default[0]))),
                    min(lon_slider_max, int(math.ceil(preset_lon_default[1]))),
                )
                candidate_lat_default = (
                    max(lat_slider_min, int(math.floor(preset_lat_default[0]))),
                    min(lat_slider_max, int(math.ceil(preset_lat_default[1]))),
                )
                if (
                    candidate_lon_default[0] < candidate_lon_default[1]
                    and candidate_lat_default[0] < candidate_lat_default[1]
                ):
                    map_lon_default = candidate_lon_default
                    map_lat_default = candidate_lat_default
                else:
                    map_lon_default = dataset_lon_default
                    map_lat_default = dataset_lat_default

            map_state_key = f"map_display::{ref_data}::{lon_center}::{region_preset}"

            def apply_upload_fit():
                current_lon = st.session_state.get(f"{map_state_key}::longitude", map_lon_default)
                current_lat = st.session_state.get(f"{map_state_key}::latitude", map_lat_default)
                fitted = envgeo_utils.fit_region_and_uploaded_locations(current_lon, current_lat, lon_center, uploaded_df)
                if fitted is None:
                    st.session_state["mapping_upload_fit_message"] = "No filtered uploaded locations have valid coordinates."
                    return
                fitted_center, fitted_lon, fitted_lat = fitted
                st.session_state["mapping_map_center"] = (
                    "Atlantic (0°)" if fitted_center == 0 else "Pacific (180°)"
                )
                fitted_key = f"map_display::{ref_data}::{fitted_center}::{region_preset}"
                st.session_state[f"{fitted_key}::longitude"] = fitted_lon
                st.session_state[f"{fitted_key}::latitude"] = fitted_lat
                st.session_state["mapping_upload_fit_message"] = "Map extent fitted to the current region and valid uploaded locations."

            with fit_col:
                st.button(
                    "Fit region and uploaded locations",
                    on_click=apply_upload_fit,
                    help="Expand the current map extent to include filtered uploaded locations with valid coordinates. You can adjust the extent afterwards.",
                )
            if st.session_state.get("mapping_upload_fit_message"):
                st.caption(st.session_state.pop("mapping_upload_fit_message"))

            if upload_only_color:
                # Default to the uploaded values, including when filters hide all rows.
                # フィルターで全行が隠れた場合も元のアップロード値で範囲を決める。
                color_values = upload_color_values
                if color_values.empty:
                    color_range_default = (0.0, 1.0)
                else:
                    low, high = float(color_values.min()), float(color_values.max())
                    if low < high:
                        color_range_default = (low, high)
                    else:
                        # Equal limits cannot define a color scale.
                        # 全値が同じ場合だけ表示に必要な幅を設ける。
                        margin = abs(low) * 0.05 if low else 0.01
                        color_range_default = (low - margin, high + margin)
                color_range_min, color_range_max = -1e100, 1e100
                color_input_step, color_input_format = upload_color_input_format(color_range_default)
            else:
                color_range_min, color_range_max, color_range_default, color_range_step = (
                    get_parameter_color_range_defaults(selected_parameter, ref_data, data_source_GLOBAL)
                )
                color_input_step, color_input_format = 0.01, "%.2f"

            # Pair longitude and latitude controls to reduce scrolling.
            # 経度・緯度の設定を並べてスクロールを減らす。
            longitude_col, latitude_col = st.columns(2)
            with longitude_col:
                map_lon_raw = st.slider(
                    "Map Longitude",
                    lon_slider_min,
                    lon_slider_max,
                    **widget_default(f'{map_state_key}::longitude', tuple(map_lon_default)),
                    step=1,
                    key=f"{map_state_key}::longitude",
                )
            with latitude_col:
                map_lat_raw = st.slider(
                    "Map Latitude",
                    lat_slider_min,
                    lat_slider_max,
                    **widget_default(f'{map_state_key}::latitude', tuple(map_lat_default)),
                    step=1,
                    key=f"{map_state_key}::latitude",
                )

            with color_range_slot:
                color_key_suffix = f"{parameter_choice}::exact" if upload_only_color else parameter_choice
                # Numeric limits allow precise color-range selection.
                # 色範囲を数値で正確に指定できるようにする。
                color_min_col, color_max_col = st.columns(2)
                with color_min_col:
                    color_minimum = st.number_input(
                        "Color minimum", min_value=float(color_range_min),
                        max_value=float(color_range_max), **widget_default(f'{map_state_key}::color_min::{color_key_suffix}', float(color_range_default[0])),
                        step=color_input_step, format=color_input_format,
                        key=f"{map_state_key}::color_min::{color_key_suffix}",
                    )
                with color_max_col:
                    color_maximum = st.number_input(
                        "Color maximum", min_value=float(color_range_min),
                        max_value=float(color_range_max), **widget_default(f'{map_state_key}::color_max::{color_key_suffix}', float(color_range_default[1])),
                        step=color_input_step, format=color_input_format,
                        key=f"{map_state_key}::color_max::{color_key_suffix}",
                    )
                if color_minimum >= color_maximum:
                    st.warning("Color minimum must be less than color maximum.")
                    st.stop()
                selected_color_range = (color_minimum, color_maximum)
            st.markdown("**Colorbar and labels**")
            # Let publication figures omit headings without changing their data.
            # 図のデータを変えず、タイトルの表示だけを切り替える。
            show_map_title = st.checkbox(
                "Show figure title", **widget_default('mapping_show_figure_title', True), key="mapping_show_figure_title",
                help="Show or hide the static map title; labels remain visible.",
            )
            # Pair related label and colorbar controls in two columns.
            # ラベルとカラーバーの関連設定を２列に並べる。
            isotope_col, font_col = st.columns(2)
            with isotope_col:
                isotope_style = st.selectbox(
                    "Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES,
                    key="mapping_isotope_label_style",
                )
            with font_col:
                colorbar_font_size = st.number_input(
                    "Colorbar font size",
                    min_value=8,
                    max_value=20,
                    **widget_default(f'{map_state_key}::colorbar_font_size', 12),
                    step=1,
                    key=f"{map_state_key}::colorbar_font_size",
                    help="Adjust the label and tick font size of the parameter colorbar.",
                )
            thickness_col, length_col = st.columns(2)
            with thickness_col:
                # Use a shorter default for both Japan-region data sources.
                # 日本周辺の２種類のデータではカラーバーを短くする。
                colorbar_thickness_value = st.number_input(
                    "Colorbar thickness",
                    min_value=2,
                    max_value=10,
                    **widget_default(f'{map_state_key}::colorbar_thickness', 4),
                    step=1,
                    key=f"{map_state_key}::colorbar_thickness",
                    help=(
                        "Adjust the thickness of the horizontal parameter colorbar "
                        "in the Matplotlib scatter and contour maps."
                    ),
                )
            with length_col:
                colorbar_length_value = st.number_input(
                    "Colorbar length",
                    min_value=40,
                    max_value=100,
                    **widget_default(f'{map_state_key}::colorbar_length', 50 if ref_data in (data_source_ENVGEO, data_source_AROUND_JAPAN) else 90),
                    step=1,
                    key=f"{map_state_key}::colorbar_length",
                    help=(
                        "Adjust the displayed length of the horizontal parameter colorbar. "
                        "100 uses the full available width."
                    ),
                )

            st.markdown("**Legend**")
            legend_col, legend_location_col = st.columns(2)
            with legend_col:
                show_source_legend = st.checkbox(
                    'Show data source legend', **widget_default('mapping_show_source_legend', False), key='mapping_show_source_legend',
                    help='Show which markers represent reference and uploaded data on the static map.')
            with legend_location_col:
                source_legend_position = st.selectbox(
                    'Legend position', ['Upper right', 'Upper left', 'Lower right', 'Lower left'],
                    key='mapping_source_legend_position', disabled=not show_source_legend)

            # Control geographic grid labels independently from the colorbar.
            # 経緯度目盛りの表示をカラーバーとは別に調整する。
            st.markdown("**Map grid and ticks**")
            longitude_tick_col, latitude_tick_col = st.columns(2)
            with longitude_tick_col:
                longitude_tick_spacing = st.number_input(
                    "Longitude grid spacing (°)", min_value=0.0, max_value=180.0, **widget_default('mapping_longitude_tick_spacing', 0.0), step=1.0,
                    key="mapping_longitude_tick_spacing",
                    help="Spacing in degrees between longitude gridlines; 0 uses automatic spacing.",
                )
            with latitude_tick_col:
                latitude_tick_spacing = st.number_input(
                    "Latitude grid spacing (°)", min_value=0.0, max_value=90.0, **widget_default('mapping_latitude_tick_spacing', 0.0), step=1.0,
                    key="mapping_latitude_tick_spacing",
                    help="Spacing in degrees between latitude gridlines; 0 uses automatic spacing.",
                )
            # Bound grid density to keep small accidental inputs from exhausting memory.
            # 小さすぎる間隔による過剰な目盛り生成を防ぐ。
            if any(0 < spacing < 0.1 for spacing in (longitude_tick_spacing, latitude_tick_spacing)):
                st.error("Grid spacing must be 0 (automatic) or at least 0.1°.")
                st.stop()
            grid_tick_font_size = st.number_input(
                "Map tick font size", min_value=6, max_value=30, **widget_default('mapping_tick_font_size', 15), step=1,
                key="mapping_tick_font_size",
                help="Font size for longitude and latitude labels on the static map.",
            )

            parameter_min, parameter_max = selected_color_range
            colorbar_thickness = colorbar_thickness_value / 100
            colorbar_length = colorbar_length_value / 100

            # A small offset keeps full-domain Cartopy extents away from the projection seam.
            # 微小オフセットにより、Cartopy投影の境界線と完全一致する範囲を避ける。
            map_lon_min, map_lon_max = map_lon_raw[0] - 0.001, map_lon_raw[1] + 0.001
            map_lat_min, map_lat_max = map_lat_raw[0] - 0.001, map_lat_raw[1] + 0.001


    # Show the sidebar hint whenever a file is loaded, even if filters hide it.
    # 絞り込み後に対象行がなくても、アップロード時は設定場所を案内する。
    if has_uploaded_data:
        st.caption(":red[Uploaded data columns and marker styles can be adjusted in the sidebar.]")

    if upload_only_color:
        parameter_label = parameter_display
        parameter_plotly_label = parameter_display
    elif selected_parameter in ("d18O", "dD", "d-excess"):
        reference = "VSMOW" if selected_parameter in ("d18O", "dD") else None
        parameter_label = envgeo_utils.isotope_figure_label(selected_parameter, isotope_style, reference)
        parameter_plotly_label = envgeo_utils.isotope_figure_label(selected_parameter, isotope_style, reference, plotly=True)
    else:
        parameter_label = MAP_PARAMETER_LABELS.get(selected_parameter, selected_parameter)
        parameter_plotly_label = MAP_PARAMETER_PLOTLY_LABELS.get(selected_parameter, selected_parameter)


    # =============================================================================
    # Map preparation and drawing / 地図の準備と描画
    # =============================================================================


    # -----------------------------------------------------------------------------
    # Parameter availability / 選択パラメーターの有効値
    # -----------------------------------------------------------------------------
    # A static parameter map needs at least one finite value with valid
    # coordinates. Keep all filtered rows for the location map and CSV.
    _mapped_values = pd.to_numeric(
        filtered_integrated_df.get(selected_parameter, pd.Series(np.nan, index=filtered_integrated_df.index)),
        errors="coerce",
    )
    _mapped_lon = pd.to_numeric(filtered_integrated_df.get("Longitude_degE", pd.Series(np.nan, index=filtered_integrated_df.index)), errors="coerce")
    _mapped_lat = pd.to_numeric(filtered_integrated_df.get("Latitude_degN", pd.Series(np.nan, index=filtered_integrated_df.index)), errors="coerce")
    _mapped_valid = (np.isfinite(_mapped_values) & np.isfinite(_mapped_lon) & np.isfinite(_mapped_lat)
                     & _mapped_lon.between(-180, 180) & _mapped_lat.between(-90, 90)).fillna(False)
    static_map_available = bool(_mapped_valid.any())
    # -----------------------------------------------------------------------------
    # Figure title and file name / 図題とファイル名
    # -----------------------------------------------------------------------------
    main_title = f"{fig_title} - {parameter_display}"
    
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
    # A dateline-crossing filter uses the preset, not the disabled longitude slider.
    # 日付変更線をまたぐ場合は、無効のスライダーではなくプリセット範囲を記載する。
    title_conditions = sub_title
    if envgeo_utils.region_preset_crosses_dateline(filter_area):
        west, east, _, _ = envgeo_utils.MAP_REGION_PRESETS[filter_area]["bounds"]
        title_conditions = sub_title.replace(
            f"Lon:{sld_lon_min}-{sld_lon_max}", f"Lon:{west:g}°E–{360 - east:g}°W", 1
        )
    title_head = f"{main_title}\nFilter: {title_conditions}"
    upload_ranges = effective_filters.get("upload_spatial_ranges")
    if upload_ranges is not None:
        west, east = upload_ranges["longitude_range"]
        south, north = upload_ranges["latitude_range"]
        shallow, deep = upload_ranges["depth_range"]
        title_head += f"\nUpload ranges: Lon:{west:g}–{east:g}, Lat:{south:g}–{north:g}, D:{shallow:g}–{deep:g}m"
    title_head2 = title_head.replace('_', ' ')

    # File names for downloaded figures / 図保存用のファイル名
    safe_parameter_name = envgeo_utils.safe_filename_text(parameter_display)

    # -----------------------------------------------------------------------------
    # Uploaded-data preparation and quality check / アップロードデータの前処理と品質確認
    # -----------------------------------------------------------------------------
    uploaded_map_valid = pd.DataFrame()
    if not uploaded_df.empty:
        _has_position = {
            "Longitude_degE", "Latitude_degN"
        }.issubset(uploaded_df.columns)
        if _has_position:
            _udf = uploaded_df.copy()
            _udf["Longitude_degE"] = pd.to_numeric(
                _udf["Longitude_degE"], errors="coerce"
            )
            _udf["Latitude_degN"] = pd.to_numeric(
                _udf["Latitude_degN"], errors="coerce"
            )
            uploaded_map_valid = (
                _udf.dropna(subset=["Longitude_degE", "Latitude_degN"])
                .loc[lambda d: d["Latitude_degN"].between(-90, 90)
                     & d["Longitude_degE"].between(-180, 180)]
                .copy()
            )

    # Keep the requested extent inside the current longitude domain.
    # 完全な全球範囲によるCartopyの投影境界エラーを、安全な範囲へ調整して防ぐ。
    map_lon_min, map_lon_max, map_lat_min, map_lat_max = safe_cartopy_extent(
        map_lon_min,
        map_lon_max,
        map_lat_min,
        map_lat_max,
        lon_slider_min,
        lon_slider_max,
    )

    # Use identical visibility rules for counts and the downloadable tables.
    # 描画件数とCSVの描画状態に同じ表示条件を使う。
    reference_rows, upload_rows = envgeo_utils.split_uploaded_rows(
        filtered_integrated_df, envgeo_utils.UPLOADED_DATA_LABEL
    )
    upload_needs_parameter = (
        (upload_only_color or uploaded_style.get('match_reference', False)
         or uploaded_style['color_mode'] == 'Use current colorbar when possible')
        and selected_parameter in upload_rows.columns and not show_nodata_uploaded
    )
    upload_value_column = upload_color_source if upload_only_color else selected_parameter

    def visible_map_coordinates(frame):
        lon = pd.to_numeric(frame.get('Longitude_degE', pd.Series(np.nan, index=frame.index)), errors='coerce')
        lat = pd.to_numeric(frame.get('Latitude_degN', pd.Series(np.nan, index=frame.index)), errors='coerce')
        wrapped_lon = ((lon - (lon_center - 180)) % 360) + (lon_center - 180)
        return (np.isfinite(lon) & np.isfinite(lat) & lon.between(-180, 180) & lat.between(-90, 90) &
                wrapped_lon.between(map_lon_min, map_lon_max) &
                lat.between(map_lat_min, map_lat_max)).fillna(False)

    def visible_rows(frame, required):
        valid = visible_map_coordinates(frame)
        for column in required:
            values = frame.get(column, pd.Series(np.nan, index=frame.index))
            valid &= np.isfinite(pd.to_numeric(values, errors='coerce')).fillna(False)
        return valid

    if map_type == "Contour Map":
        contour_used = _mapped_valid.copy()
        reasons = pd.Series("", index=filtered_integrated_df.index)
        reasons.loc[~contour_used] = "Missing or invalid coordinates or mapped value"
        # Keep unknown-depth observations in exports, outside interpolation.
        # 水深不明の観測は出力に残し、補間から外す。
        known_depth = np.isfinite(pd.to_numeric(filtered_integrated_df['Depth_m'], errors='coerce')).fillna(False)
        depth_excluded = contour_used & ~known_depth
        contour_used &= known_depth
        reasons.loc[depth_excluded] = "Missing or invalid water depth"
        excluded_count = 0
        if exclude_nasa_x and {envgeo_utils.OVERLAP_SOURCE_COLUMN, "Notes"}.issubset(filtered_integrated_df.columns):
            nasa_source = (filtered_integrated_df[envgeo_utils.OVERLAP_SOURCE_COLUMN].eq("NASA GISS global")
                           & filtered_integrated_df["Dataset"].ne(envgeo_utils.UPLOADED_DATA_LABEL))
            x_note = filtered_integrated_df["Notes"].astype("string").str.contains(r"\(X\)", na=False)
            excluded = (contour_used & nasa_source & x_note).fillna(False)
            contour_used &= ~excluded
            reasons.loc[excluded] = "NASA GISS source note (X)"
            excluded_count = int(excluded.sum())
        nasa_environment_count = coral_environment_count = coastal_environment_count = 0
        if exclude_environmental_notes:
            nasa_environment, coral_environment, coastal_environment = contour_environmental_notes(filtered_integrated_df)
            # Count additional exclusions after coordinate, depth and quality checks.
            # 座標・水深・品質の判定後に、環境注記で追加除外した件数を数える。
            nasa_excluded = contour_used & nasa_environment
            coral_excluded = contour_used & coral_environment
            coastal_excluded = contour_used & coastal_environment & ~(nasa_environment | coral_environment)
            reasons.loc[nasa_excluded] = NASA_ENVIRONMENT_REASON
            reasons.loc[coral_excluded] = CORAL_ENVIRONMENT_REASON
            reasons.loc[coastal_excluded] = COASTAL_ENVIRONMENT_REASON
            contour_used &= ~(nasa_excluded | coral_excluded | coastal_excluded)
            nasa_environment_count = int(nasa_excluded.sum())
            coral_environment_count = int(coral_excluded.sum())
            coastal_environment_count = int(coastal_excluded.sum())
        for rows in (reference_rows, upload_rows):
            # Align rows before assignment. / 代入前に行を揃え、空の表を維持する。
            rows["Used in interpolation"] = contour_used.reindex(rows.index)
            rows["Interpolation exclusion reason"] = reasons.reindex(rows.index)

        # Average by map coordinate. / 表示経度系で同一座標の値を平均する。
        # Sort values and coordinates for reproducibility. / 再現性のため値と座標を整列する。
        contour_df = pd.DataFrame({
            "longitude": normalize_lon_to_center(_mapped_lon[contour_used], lon_center),
            "latitude": _mapped_lat[contour_used].to_numpy(),
            "value": _mapped_values[contour_used].to_numpy(),
        })
        contour_df = (
            contour_df.sort_values("value")
            .groupby(["longitude", "latitude"], as_index=False, sort=True)
            .mean()
        )
        st.caption(
            f"Contour candidates: {contour_used.sum():,} observations at "
            f"{len(contour_df):,} unique locations. "
            f"Excluded by NASA GISS (X) source note: {excluded_count:,} "
            f"(filter {'on' if exclude_nasa_x else 'off'}). "
            f"Excluded for unknown water depth: {int(depth_excluded.sum()):,}."
        )
        st.caption(
            f"Environmental-note filter {'on' if exclude_environmental_notes else 'off'}. "
            f"Excluded from interpolation: {nasa_environment_count:,} NASA GISS (L), "
            f"{coral_environment_count:,} CoralHydro2k, "
            f"{coastal_environment_count:,} coastal shallow-water sampling."
        )

    reference_required = [] if upload_only_color else [selected_parameter]
    upload_required = [upload_value_column] if upload_needs_parameter else []
    reference_visible = visible_rows(reference_rows, reference_required)
    upload_visible = visible_rows(upload_rows, upload_required)
    # Coastal screening can leave a map of observations only. / 沿岸注記で全候補を外したときも観測点を描く。
    static_markers_available = static_map_available and (
        map_type != "Contour Map" or contour_used.any() or coastal_environment_count > 0
    )
    hide_contour_upload_markers = map_type == "Contour Map" and not show_contour_upload_markers
    hide_contour_reference_markers = False

    # =============================================================================
    # Scatter or contour map / 散布図またはコンター地図
    # =============================================================================
    contour_has_cells = False
    if not static_map_available:
        st.info(
            f"The static map cannot be drawn: no rows have both a valid {parameter_display} "
            "value and valid coordinates. See the sampling location map below."
        )
    elif not static_markers_available:
        st.info("No observations remain for contour interpolation. "
                "See the sampling location map and filtered datasets below.")
    elif map_type == "Scatter Map":
        # -------------------------------------------------------------------------
        # Scatter map / 散布図
        # -------------------------------------------------------------------------
        # Build scatter-only rows here. / 散布図専用の行はここで抽出する。
        static_rows = df1 if upload_only_color else df1.dropna(subset=[selected_parameter])
        reference_map_rows = static_rows.loc[static_rows['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)]
        with envgeo_utils.synchronized_matplotlib_render():
            plt.rcParams["font.size"] = 15
            fig = envgeo_utils.new_matplotlib_figure(figsize=(12, 8), facecolor="white", dpi=150)

            ax = fig.add_subplot(
                1, 1, 1,
                projection=ccrs.PlateCarree(central_longitude=lon_center)
            )

            set_cartopy_extent_safely(
                ax,
                [map_lon_min, map_lon_max, map_lat_min, map_lat_max],
            )

            # Offline land mask from bundled NE 50m. / 同梱NE 50mの陸域マスクを使う。
            # Draw land below coastlines, gridlines and markers. / 陸域の上に海岸線・格子線・観測点を描く。
            _ne_geoms_sc = _load_ne50m_land_geometries()
            if _ne_geoms_sc:
                ax.add_geometries(
                    _ne_geoms_sc,
                    crs=ccrs.PlateCarree(),
                    facecolor="white",
                    edgecolor="none",
                    zorder=2,
                )
            envgeo_utils.plot_bundled_coastline(
                ax,
                transform=ccrs.PlateCarree(),
                zorder=3,
                color="0.35",
                linewidth=0.6,
            )
            configure_map_gridlines(ax, longitude_tick_spacing, latitude_tick_spacing, grid_tick_font_size)

            # Plot points in the longitude frame used by the selected map extent.
            # 選択した表示範囲と同じ経度系に変換して観測点を描画する。
            lon_wrapped = normalize_lon_to_center(reference_map_rows["Longitude_degE"].values, lon_center)

            if upload_only_color:
                ax.scatter(lon_wrapped, reference_map_rows["Latitude_degN"], c="#8C8C8C",
                           s=10, alpha=0.7, transform=ccrs.PlateCarree(), zorder=1)
                ax_scatter = plt.cm.ScalarMappable(
                    norm=plt.Normalize(vmin=parameter_min, vmax=parameter_max),
                    cmap=map_matplotlib_colormap,
                )
            else:
                ax_scatter = ax.scatter(
                    lon_wrapped, reference_map_rows["Latitude_degN"],
                    c=reference_map_rows[selected_parameter], cmap=map_matplotlib_colormap,
                    s=10, alpha=0.7, vmin=parameter_min, vmax=parameter_max,
                    transform=ccrs.PlateCarree(), zorder=1,
                )

            # Parameter colorbar / パラメーターのカラーバー
            cbar_scatter = fig.colorbar(
                ax_scatter,
                ax=ax,
                orientation="horizontal",
                pad=0.08,
                fraction=colorbar_thickness,
                shrink=colorbar_length,
                aspect=25,
                extend="neither",
            )
            cbar_scatter.set_label(parameter_label, fontsize=colorbar_font_size)
            cbar_scatter.ax.tick_params(labelsize=colorbar_font_size)

            # Uploaded overlay, drawn in the foreground / 前景に描くアップロードデータ
            if not uploaded_map_valid.empty:
                # Match map sample markers / 同梱地点の地図マーカーに合わせる。
                plot_upload_style = envgeo_user_data.reference_marker_style(uploaded_style, size=10, marker="o", alpha=0.7, color="#8C8C8C", outline_color="face", outline_width=1.0)
                _lon_up_sc = normalize_lon_to_center(
                    uploaded_map_valid["Longitude_degE"].values, lon_center
                )
                _use_color_sc = (
                    (upload_only_color or plot_upload_style["color_mode"] == "Use current colorbar when possible")
                    and selected_parameter in uploaded_map_valid.columns
                )
                if _use_color_sc:
                    _up_cv_sc = pd.to_numeric(
                        uploaded_map_valid[selected_parameter], errors="coerce"
                    )
                    _up_valid_sc = np.isfinite(_up_cv_sc).fillna(False)
                    if _up_valid_sc.any():
                        ax.scatter(
                            _lon_up_sc[_up_valid_sc.values],
                            uploaded_map_valid.loc[_up_valid_sc, "Latitude_degN"],
                            c=_up_cv_sc[_up_valid_sc],
                            cmap=map_matplotlib_colormap,
                            s=plot_upload_style["size"],
                            alpha=plot_upload_style["alpha"],
                            vmin=parameter_min,
                            vmax=parameter_max,
                            marker=plot_upload_style["marker"],
                            linewidths=plot_upload_style["outline_width"],
                            edgecolors=plot_upload_style["outline_color"],
                            transform=ccrs.PlateCarree(),
                            zorder=10,
                        )
                    if (~_up_valid_sc).any() and show_nodata_uploaded:
                        ax.scatter(
                            _lon_up_sc[~_up_valid_sc.values],
                            uploaded_map_valid.loc[~_up_valid_sc, "Latitude_degN"],
                            c=plot_upload_style["color"],
                            s=plot_upload_style["size"],
                            alpha=plot_upload_style["alpha"],
                            marker=plot_upload_style["marker"],
                            linewidths=plot_upload_style["outline_width"],
                            edgecolors=plot_upload_style["outline_color"],
                            transform=ccrs.PlateCarree(),
                            zorder=10,
                        )
                else:
                    ax.scatter(
                        _lon_up_sc,
                        uploaded_map_valid["Latitude_degN"],
                        c=plot_upload_style["color"],
                        s=plot_upload_style["size"],
                        alpha=plot_upload_style["alpha"],
                        marker=plot_upload_style["marker"],
                        linewidths=plot_upload_style["outline_width"],
                        edgecolors=plot_upload_style["outline_color"],
                        transform=ccrs.PlateCarree(),
                        zorder=10,
                    )

            add_source_legend(ax, reference_map_rows, uploaded_map_valid, uploaded_style,
                              selected_parameter, show_nodata_uploaded, show_source_legend,
                              source_legend_position, upload_only_color=upload_only_color)
            if show_map_title:
                # Leave room between the title and geographic labels.
                # タイトルと経度目盛りの間に余白を設ける。
                ax.set_title(title_head2, fontsize=15, pad=16)

            # Apply Japanese font fallback before display and export.
            # 画面表示と保存の前に日本語フォントを補完する。
            if not envgeo_utils.apply_japanese_font_fallback(fig):
                st.warning("A Japanese font is needed to display Japanese labels in the figure.")
            # Save scatter PNG. / 散布図をPNGで保存する。
            img_scatter = io.BytesIO()
            fig.savefig(img_scatter, format="png", dpi=300, bbox_inches="tight")
            img_scatter.seek(0)

            st.pyplot(fig)
        
        st.download_button(
            "Download Scatter Map",
            img_scatter,
            envgeo_utils.build_figure_filename(
                f"Fig_{safe_parameter_name}_scatter",
                f"{sub_title}_center{lon_center}"
            ),
            "image/png",
            key="mapping_static_png_download",
        )
    
    else:
        # -------------------------------------------------------------------------
        # Contour map / コンター地図
        # -------------------------------------------------------------------------
        lon_for_interp = contour_df["longitude"].to_numpy()
        lat_vals = contour_df["latitude"].to_numpy()
        val = contour_df["value"].to_numpy()
        # Match grid resolution to the map extent / 補間格子を表示範囲に合わせる。
        grid_lon = np.linspace(map_lon_min, map_lon_max, 360)
        
        # Interpolation grid / 補間グリッド
        grid_lat = np.linspace(map_lat_min, map_lat_max, 250)
        X, Y = np.meshgrid(grid_lon, grid_lat)
        
        # Attempt linear interpolation only. / 線形補間のみを試す。
        Z = None
        blank_codes = np.zeros(X.shape, dtype=np.uint8)
        land_geometries = _load_ne50m_land_geometries()
        if len(contour_df) >= 3 and (land_geometries or not exclude_land_crossings):
            try:
                points = np.column_stack((lon_for_interp, lat_vals))
                Z = interpolate_contour_grid(
                    points, val, X, Y, land_geometries, lon_center,
                    exclude_land_crossings=exclude_land_crossings, blank_codes=blank_codes,
                )
            except QhullError:
                # Degenerate geometry cannot form triangles. / 共線などでは三角形を作れない。
                pass
        narrow_contour = False
        if Z is not None:
            # Each drawable cell needs three finite corners. / 描画に有限な隅が3つ必要。
            valid_grid = np.isfinite(Z).astype(np.uint8)
            cell_corners = (valid_grid[:-1, :-1] + valid_grid[1:, :-1]
                            + valid_grid[:-1, 1:] + valid_grid[1:, 1:])
            drawable_cells = cell_corners >= 3
            contour_has_cells = bool(np.any(drawable_cells))
            narrow_contour = contour_has_cells and contour_is_narrow_band(drawable_cells)

        if not contour_has_cells:
            for rows in (reference_rows, upload_rows):
                candidates = rows["Used in interpolation"]
                rows.loc[candidates, ["Used in interpolation", "Interpolation exclusion reason"]] = (
                    False, "No contour area for linear interpolation"
                )

        # Keep interpolation outside the shared rendering lock.
        # 補間は共有の描画ロックの外で実行する。
        with envgeo_utils.synchronized_matplotlib_render():
            plt.rcParams["font.size"] = 15
            fig_contour = envgeo_utils.new_matplotlib_figure(figsize=(12, 8), facecolor="white", dpi=150)
            ax2 = fig_contour.add_subplot(
                1, 1, 1,
                projection=ccrs.PlateCarree(central_longitude=lon_center)
            )

            set_cartopy_extent_safely(
                ax2,
                [map_lon_min, map_lon_max, map_lat_min, map_lat_max],
            )

            if contour_has_cells:
                # Band count affects rendering only. / 色の段階数は描画にのみ使う。
                levels = np.linspace(parameter_min, parameter_max, contour_color_bands + 1)
                # Darken pale endpoints. / 淡い端色を暗くして白い空白と区別する。
                end_colors = map_matplotlib_colormap(np.array([0.0, 1.0]))
                brightness = end_colors[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
                end_colors[:, :3] *= (0.72 / np.maximum(brightness, 0.72))[:, None]
                contour_colormap = map_matplotlib_colormap.with_extremes(
                    under=end_colors[0], over=end_colors[1]
                )
                ax_cntr = ax2.contourf(
                    grid_lon,
                    grid_lat,
                    np.ma.masked_invalid(Z),
                    levels=levels,
                    cmap=contour_colormap,
                    corner_mask=True,
                    extend="both",
                    transform=ccrs.PlateCarree(),
                    alpha=0.85,
                    zorder=1
                )

            # Offline land mask from bundled NE 50m. / 同梱NE 50mの陸域マスクを使う。
            # Draw land over contours, below markers. / コンターの上、観測点の下に陸域を描く。
            if land_geometries:
                ax2.add_geometries(
                    land_geometries,
                    crs=ccrs.PlateCarree(),
                    facecolor="white",
                    edgecolor="none",
                    zorder=2,
                )
            envgeo_utils.plot_bundled_coastline(
                ax2,
                transform=ccrs.PlateCarree(),
                zorder=3,
                color="0.35",
                linewidth=0.6,
            )
            configure_map_gridlines(ax2, longitude_tick_spacing, latitude_tick_spacing, grid_tick_font_size)

            # Keep points when no contour can be drawn. / コンターが描けないときは観測点を残す。
            hide_contour_reference_markers = contour_has_cells and not show_contour_reference_markers
            reference_contour = pd.DataFrame({
                "Longitude_degE": _mapped_lon, "Latitude_degN": _mapped_lat,
                "Dataset": filtered_integrated_df["Dataset"],
            }).loc[_mapped_valid & filtered_integrated_df["Dataset"].ne(envgeo_utils.UPLOADED_DATA_LABEL)]
            if hide_contour_reference_markers:
                reference_contour = reference_contour.iloc[:0]
            if not reference_contour.empty:
                lon_wrapped = normalize_lon_to_center(reference_contour["Longitude_degE"].values, lon_center)
                ax2.scatter(
                    lon_wrapped,
                    reference_contour["Latitude_degN"],
                    c="black",
                    s=2 if contour_has_cells else 10,
                    alpha=0.3 if contour_has_cells else 0.7,
                    transform=ccrs.PlateCarree(),
                    zorder=5
                )
            if show_map_title:
                # Match the title spacing used on the scatter map.
                # 散布地図と同じタイトル間隔にする。
                ax2.set_title(title_head2, fontsize=15, pad=16)

            if contour_has_cells:
                num_ticks = 6
                raw_ticks = np.linspace(parameter_min, parameter_max, num_ticks)
                fixed_ticks = [round(t, 1) for t in raw_ticks]

                cbar = fig_contour.colorbar(
                    ax_cntr,
                    ax=ax2,
                    orientation="horizontal",
                    pad=0.08,
                    fraction=colorbar_thickness,
                    shrink=colorbar_length,
                    ticks=fixed_ticks,
                )
                cbar.ax.set_xticklabels([f"{t:.1f}" for t in fixed_ticks])
                cbar.set_label(
                    f"{parameter_label}\nTriangles show values outside the color range",
                    fontsize=colorbar_font_size,
                )
                cbar.ax.tick_params(labelsize=colorbar_font_size)

            # Apply marker visibility only here. / 点の表示設定は補間に適用しない。
            contour_upload_markers = uploaded_map_valid.iloc[:0] if hide_contour_upload_markers else uploaded_map_valid
            if not contour_upload_markers.empty:
                # Match map sample markers / 同梱地点の地図マーカーに合わせる。
                plot_upload_style = envgeo_user_data.reference_marker_style(uploaded_style, size=10, marker="o", alpha=0.7, color="#8C8C8C", outline_color="face", outline_width=1.0)
                _lon_up_ct = normalize_lon_to_center(
                    contour_upload_markers["Longitude_degE"].values, lon_center
                )
                _use_color_ct = (
                    plot_upload_style["color_mode"] == "Use current colorbar when possible"
                    and selected_parameter in contour_upload_markers.columns
                )
                if _use_color_ct:
                    _up_cv_ct = pd.to_numeric(
                        contour_upload_markers[selected_parameter], errors="coerce"
                    )
                    _up_valid_ct = np.isfinite(_up_cv_ct).fillna(False)
                    if _up_valid_ct.any():
                        ax2.scatter(
                            _lon_up_ct[_up_valid_ct.values],
                            contour_upload_markers.loc[_up_valid_ct, "Latitude_degN"],
                            c=_up_cv_ct[_up_valid_ct],
                            cmap=map_matplotlib_colormap,
                            s=plot_upload_style["size"],
                            alpha=plot_upload_style["alpha"],
                            vmin=parameter_min,
                            vmax=parameter_max,
                            marker=plot_upload_style["marker"],
                            linewidths=plot_upload_style["outline_width"],
                            edgecolors=plot_upload_style["outline_color"],
                            transform=ccrs.PlateCarree(),
                            zorder=10,
                        )
                    if (~_up_valid_ct).any() and show_nodata_uploaded:
                        ax2.scatter(
                            _lon_up_ct[~_up_valid_ct.values],
                            contour_upload_markers.loc[~_up_valid_ct, "Latitude_degN"],
                            c=plot_upload_style["color"],
                            s=plot_upload_style["size"],
                            alpha=plot_upload_style["alpha"],
                            marker=plot_upload_style["marker"],
                            linewidths=plot_upload_style["outline_width"],
                            edgecolors=plot_upload_style["outline_color"],
                            transform=ccrs.PlateCarree(),
                            zorder=10,
                        )
                else:
                    ax2.scatter(
                        _lon_up_ct,
                        contour_upload_markers["Latitude_degN"],
                        c=plot_upload_style["color"],
                        s=plot_upload_style["size"],
                        alpha=plot_upload_style["alpha"],
                        marker=plot_upload_style["marker"],
                        linewidths=plot_upload_style["outline_width"],
                        edgecolors=plot_upload_style["outline_color"],
                        transform=ccrs.PlateCarree(),
                        zorder=10,
                    )

            add_source_legend(ax2, reference_contour, contour_upload_markers, uploaded_style,
                              selected_parameter, show_nodata_uploaded, show_source_legend,
                              source_legend_position, contour=contour_has_cells)
            # Apply the same fallback to the contour map / 等値線図にも日本語フォントを補完する。
            if not envgeo_utils.apply_japanese_font_fallback(fig_contour):
                st.warning("A Japanese font is needed to display Japanese labels in the figure.")
            img_contour = io.BytesIO()
            fig_contour.savefig(img_contour, format="png", dpi=300, bbox_inches="tight")
            img_contour.seek(0)

            # Explain the displayed map. / 表示した地図の内容を案内する。
            if not exclude_land_crossings:
                st.warning(
                    "Land-crossing exclusion is off. Observations on the other side of land "
                    "may contribute to contour interpolation."
                )
            if contour_has_cells:
                land_note = (
                    "Grid points are left blank if a path to a contributing observation crosses land "
                    "on the bundled coastline. "
                    if exclude_land_crossings else ""
                )
                st.info(
                    "Contour colors are interpolated between sampling locations. "
                    f"{land_note}Interpret areas with sparse observations with caution."
                )
                if narrow_contour:
                    st.warning(
                        "The interpolated area is a narrow band because of the sampling "
                        "locations. Interpret it with caution; a scatter map may be more informative."
                    )
            elif contour_df.empty:
                st.info("No observations remain for contour interpolation. Only observation points are shown.")
            else:
                area_requirement = (
                    "the bundled land mask and a drawable area after screening for land crossings"
                    if exclude_land_crossings else "a drawable area in the selected map extent"
                )
                st.warning(
                    "Only observation points are shown. Linear interpolation needs at least "
                    f"three non-collinear locations and {area_requirement}."
                )
            st.pyplot(fig_contour)
        
        st.download_button(
            "Download Contour Map" if contour_has_cells else "Download Observation Map",
            img_contour,
            envgeo_utils.build_figure_filename(
                f"Fig_{safe_parameter_name}_{'contour' if contour_has_cells else 'observations'}",
                f"{sub_title}_center{lon_center}"
            ),
            "image/png",
            key="mapping_static_png_download",
        )

    
    if not static_markers_available or hide_contour_reference_markers:
        reference_visible[:] = False
    if not static_markers_available or hide_contour_upload_markers:
        upload_visible[:] = False
    total_rows = len(reference_rows) + len(upload_rows)
    plotted_rows = int(reference_visible.sum() + upload_visible.sum())
    parameter_count_slot.markdown(
        f":blue[Filtered plot: {plotted_rows:,} / {total_rows:,} plotted "
        f"({total_rows - plotted_rows:,} excluded; see filtered datasets for reasons).]"
    )
    if not upload_rows.empty:
        upload_count_slot.markdown(
            f":blue[Uploaded overlay: {int(upload_visible.sum()):,} / {len(upload_rows):,} "
            f"plotted ({len(upload_rows) - int(upload_visible.sum()):,} excluded).]"
        )

    # =============================================================================
    # Sampling-location map / 採取地点の地図
    # =============================================================================
    st.subheader('Sampling Location Map')

    # Keep map style available to the settings export while the map is closed.
    # 地図を閉じていても背景スタイルを設定に書き出せるようにする。
    with st.popover(
        "Map controls (click to open)", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        map_mode = st.radio(
            "Map style",
            envgeo_utils.MAP_MODE_OPTIONS,
            **select_default('map_style_32_auto', envgeo_utils.MAP_MODE_DEFAULT_INDEX, envgeo_utils.MAP_MODE_OPTIONS),
            horizontal=True,
            key="map_style_32_auto",
            help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style for the sampling-location map."),
        )
    # Opening the panel updates only the location map. / 開閉時は採水地点地図だけを更新する。
    @st.fragment
    def render_sampling_location_map():
        panel = st.expander("Show sampling locations", key="mapping_sampling_location_panel", on_change="rerun")
        if not panel.open:
            return
        with panel:
            effective_map_mode = envgeo_utils.display_effective_map_style(map_mode)
            map_plotly_colorscale = envgeo_utils.get_plotly_colormap(
                parameter_display,
                selected_colormap_label,
                reverse=reverse_colormap,
            )
            st.caption("The location map shows filtered points with valid coordinates; use its legend to hide points independently. CSV Plotted describes the static map above.")

            # -----------------------------------------------------------------------------
            # Automatic map extent / 地図範囲の自動計算
            # -----------------------------------------------------------------------------
            reference_location_rows = df1.loc[df1['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)]
            map_coordinates = reference_location_rows[["Longitude_degE", "Latitude_degN"]].apply(pd.to_numeric, errors="coerce")
            valid_map_coordinates = (np.isfinite(map_coordinates).fillna(False).all(axis=1)
                                     & map_coordinates["Latitude_degN"].between(-90, 90)
                                     & map_coordinates["Longitude_degE"].between(-180, 180)).fillna(False)
            _map_extent_srcs = [map_coordinates.loc[valid_map_coordinates]]
            extent_upload = uploaded_map_valid
            if not extent_upload.empty:
                _map_extent_srcs.append(
                    extent_upload[["Longitude_degE", "Latitude_degN"]]
                )
            _map_extent_df = pd.concat(_map_extent_srcs, ignore_index=True)
            # Use the shortest longitude arc for both sources, including the dateline.
            # The extra zoom level accounts for Mapbox's 512-pixel tiles and narrow views.
            center_lat, center_lon, auto_zoom = envgeo_utils.sampling_map_view(_map_extent_df, filter_area)
            if not _map_extent_df.empty:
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
            hover_data = {column: True for column in hover_columns if column in df1.columns}

            # -----------------------------------------------------------------------------
            # Plotly location map / Plotly採取地点地図
            # -----------------------------------------------------------------------------
            location_rows = reference_location_rows.loc[valid_map_coordinates.fillna(False)].copy()
            missing_location_rows = location_rows.iloc[0:0].copy()
            if not upload_only_color:
                color_values = pd.to_numeric(location_rows[selected_parameter], errors='coerce')
                valid_color = np.isfinite(color_values).fillna(False)
                missing_location_rows = location_rows.loc[~valid_color]
                location_rows = location_rows.loc[valid_color]
            if location_rows.empty:
                fig_map = go.Figure()
            else:
                fig_map = px.scatter_mapbox(
                    location_rows, lat="Latitude_degN", lon="Longitude_degE",
                    color=None if upload_only_color else selected_parameter,
                    color_continuous_scale=map_plotly_colorscale,
                    hover_data=hover_data, opacity=0.6, height=500,
                )
            # Explicit legend entries are retained when Plotly Express has one trace.
            # Plotly Expressの単一系列でも凡例を表示する。
            for trace in fig_map.data:
                trace.name = "Reference data"
                trace.showlegend = bool(len(location_rows))
            if not missing_location_rows.empty:
                fig_map.add_trace(go.Scattermapbox(
                    lat=missing_location_rows['Latitude_degN'],
                    lon=missing_location_rows['Longitude_degE'], mode='markers',
                    marker={'color': '#888888', 'size': 7, 'opacity': 0.85},
                    name='Reference data (no color value)',
                ))
            if upload_only_color:
                fig_map.update_traces(marker_color="#8C8C8C", name="Reference data", showlegend=True)

            # Apply the selected background style. / 選択した背景スタイルを適用する。
            fig_map = envgeo_utils.apply_map_style(fig_map, effective_map_mode)

            # Uploaded overlay / アップロードデータの重ね表示
            _plotly_color_range = (
                (parameter_min, parameter_max)
                if parameter_min < parameter_max
                else None
            )
            map_upload_style = uploaded_style
            if upload_only_color or (uploaded_style.get('match_reference', False) and location_rows.empty):
                # With no normal reference layer, still honor the missing-value toggle.
                map_upload_style = {**uploaded_style, 'match_reference': False,
                                    'color_mode': 'Use current colorbar when possible'}
            fig_map, _uploaded_plotly_count = envgeo_user_data.add_uploaded_map_overlay(
                fig_map,
                uploaded_map_valid,
                map_upload_style,
                color_column=selected_parameter,
                colorscale=map_plotly_colorscale,
                color_range=_plotly_color_range,
                show_nodata=True,
                match_missing_fixed=True,
                show_colorbar=upload_only_color or location_rows.empty,
                colorbar_title=parameter_plotly_label,
            )
            # Keep an uploaded-only colorbar within the map.
            # アップロード独自列のカラーバーを地図内に収める。
            for trace in fig_map.data:
                if trace.name == "Uploaded data" and trace.marker.showscale:
                    trace.marker.colorbar.update(x=0.98, xanchor="right", y=0.5, len=0.7,
                                                 bgcolor="rgba(255,255,255,0.75)")
            # Show the original column name in the missing-value legend.
            # 欠損値の凡例には内部名ではなく元の列名を表示する。
            if upload_only_color:
                for trace in fig_map.data:
                    if trace.name == f"Uploaded data (no {UPLOAD_COLOR_COLUMN})":
                        trace.name = f"Uploaded data (no {parameter_display})"
            if not uploaded_df.empty:
                if _uploaded_plotly_count:
                    st.markdown(
                        f":blue[Uploaded locations: {_uploaded_plotly_count:,} / "
                        f"{len(uploaded_df):,} plotted on the sampling location map.]"
                    )
                else:
                    st.caption(
                        ":gray[No uploaded locations are shown. Check coordinate values.]"
                    )

            # Keep the colorbar and legend inside the map, preserving map width.
            # カラーバーと凡例を地図内に置き、外側余白による圧縮を避ける。
            has_colored_locations = any(
                trace.type == 'scattermapbox' and trace.mode == 'markers'
                and (trace.marker.coloraxis is not None or bool(trace.marker.showscale))
                for trace in fig_map.data
            )
            fig_map.update_layout(
                mapbox=dict(
                    center=dict(lat=center_lat, lon=center_lon),
                    zoom=auto_zoom,
                    uirevision=f"mapping_sampling::{filter_area}",
                    domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
                ),
                margin=dict(l=0, r=0, t=0, b=0, autoexpand=False),
                autosize=True,
                showlegend=True,
                coloraxis_colorbar=dict(
                    title=parameter_plotly_label,
                    x=0.98,
                    xanchor='right',
                    bgcolor='rgba(255,255,255,0.75)',
                    bordercolor='rgba(150,150,150,0.5)',
                    borderwidth=1,
                ),
                # Put the legend at lower left to avoid the upper-right toolbar.
                # 凡例は右上のツールバーを避けて左下に置く。
                legend=dict(
                    x=0.01,
                    y=0.01,
                    xanchor='left',
                    yanchor='bottom',
                    bgcolor='rgba(255,255,255,0.85)',
                    bordercolor='rgba(150,150,150,0.5)',
                    borderwidth=1,
                ),
                coloraxis_cmin=parameter_min,
                coloraxis_cmax=parameter_max,
                coloraxis_showscale=has_colored_locations,
            )

            # The unique key prevents Streamlit element-ID collisions; wheel zoom is enabled.
            # 一意のkeyでStreamlit要素IDの重複を避け、ホイールズームを有効にする。
            fig_map = envgeo_user_data.standardize_sampling_map_legend(fig_map)
            fig_map = envgeo_utils.standardize_map_colorbars(fig_map)
            if location_rows.empty and missing_location_rows.empty and not _uploaded_plotly_count:
                st.info("No locations can be shown. Check coordinate values.")
            else:
                st.plotly_chart(
                    fig_map,
                    key=f"parameter_map_{selected_parameter}",
                    config=envgeo_utils.plotly_image_config("p32_parameter_map", fig_map, {'scrollZoom': True, 'displayModeBar': True}),
                    **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
                )

    render_sampling_location_map()

    # =============================================================================
    # Filtered-data table / 絞り込みデータ表
    # =============================================================================
    # Identify the downloadable tables / ダウンロード可能なデータ表の見出し。
    st.subheader("Filtered Datasets (CSV Download)")
    if has_uploaded_data:
        audit_rows = upload_rows.copy()
        audit_rows["Plotted"] = upload_visible
        plot_reason = pd.Series("Outside the displayed map extent", index=audit_rows.index)
        lon = pd.to_numeric(audit_rows["Longitude_degE"], errors="coerce")
        lat = pd.to_numeric(audit_rows["Latitude_degN"], errors="coerce")
        valid_coordinates = (lon.between(-180, 180) & lat.between(-90, 90)).fillna(False)
        plot_reason.loc[~valid_coordinates] = "Missing or invalid coordinates"
        if upload_required:
            values = pd.to_numeric(audit_rows[upload_value_column], errors="coerce")
            plot_reason.loc[visible_map_coordinates(audit_rows) & ~np.isfinite(values).fillna(False)] = "Missing or invalid mapped value"
        if not static_markers_available:
            plot_reason[:] = "Static map markers are unavailable"
        elif hide_contour_upload_markers:
            plot_reason[:] = "Uploaded points are hidden on the contour map"
        audit_rows["Plot exclusion reason"] = plot_reason.mask(upload_visible, "")
        render_upload_decisions(upload_audit_inputs, effective_filters, audit_rows)
    if static_markers_available:
        marker_exclusion_reason = "Invalid coordinates or outside the displayed map extent"
    elif static_map_available:
        marker_exclusion_reason = "No observations remain for contour interpolation"
    else:
        marker_exclusion_reason = f"No valid {parameter_display} values with valid coordinates for the static map"
    envgeo_utils.display_separate_filtered_tables(
        reference_rows.drop(columns=[UPLOAD_COLOR_COLUMN], errors='ignore'),
        upload_rows.drop(columns=[UPLOAD_COLOR_COLUMN], errors='ignore'),
        ['Longitude_degE', 'Latitude_degN'] if upload_only_color else ['Longitude_degE', 'Latitude_degN', selected_parameter],
        'isotope_hydrographic_map',
        uploaded_required_columns=['Longitude_degE', 'Latitude_degN'],
        uploaded_extra_required=[upload_color_source if upload_only_color else selected_parameter] if upload_needs_parameter else [],
        require_finite=True,
        reference_condition=visible_map_coordinates if static_markers_available and not hide_contour_reference_markers else lambda frame: pd.Series(False, index=frame.index),
        uploaded_condition=visible_map_coordinates if static_markers_available and not hide_contour_upload_markers else lambda frame: pd.Series(False, index=frame.index),
        condition_reason="Reference points are hidden on the contour map" if hide_contour_reference_markers else marker_exclusion_reason,
        uploaded_condition_reason="Uploaded points are hidden on the contour map" if hide_contour_upload_markers else marker_exclusion_reason,
        plot_description=("the static map's sample markers" if map_type == "Contour Map" else None),
        on_demand=True,
        revision_key=OBSERVATION_EXPORT_REVISION,
    )

    # Settings export / 設定の保存
    if not embedded_in_integrated:
        st.subheader('Save mapping settings')
        st.write('Save the current data selection, filters, map ranges, colors and marker settings as JSON. The original data are **not included**.')
        st.caption('If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring. The filename uses the settings preparation time in UTC.')
        display = {'map_type': map_type, 'map_center': center_option, 'mapped_parameter': parameter_choice,
                   'exclude_nasa_x': exclude_nasa_x,
                   'exclude_environmental_notes': exclude_environmental_notes,
                   'exclude_land_crossings': exclude_land_crossings,
                   'region_preset': region_preset, 'longitude_range': list(map_lon_raw),
                   'latitude_range': list(map_lat_raw), 'colormap': selected_colormap_label,
                   'reverse_colormap': reverse_colormap, 'color_range': list(selected_color_range),
                   'show_upload_missing': show_nodata_uploaded, 'show_contour_upload_markers': show_contour_upload_markers,
                   'show_contour_reference_markers': show_contour_reference_markers,
                   'contour_color_bands': contour_color_bands,
                   'show_title': show_map_title,
                   'isotope_style': isotope_style, 'colorbar_font_size': colorbar_font_size,
                   'colorbar_thickness': colorbar_thickness_value, 'colorbar_length': colorbar_length_value,
                   'show_legend': show_source_legend, 'legend_position': source_legend_position,
                   'longitude_tick_spacing': longitude_tick_spacing, 'latitude_tick_spacing': latitude_tick_spacing,
                   'tick_font_size': grid_tick_font_size, 'map_style': map_mode}
        def prepare_settings():
            # Defer the full-data fingerprint to export. / 全データの照合値は保存要求時に計算する。
            try:
                snapshot = envgeo_mapping_settings.make_snapshot(
                    ref_data, bundled_original, uploaded_original,
                    st.session_state.get(envgeo_utils._uploaded_filter_state_key('isotope_mapping'), {}),
                    display, st.session_state, version)
                prepared = datetime.now(timezone.utc)
                snapshot['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
                envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
                settings_text = json.dumps(
                    snapshot, ensure_ascii=False, allow_nan=False, indent=2,
                    default=lambda value: value.item(),
                )
                data = settings_text.encode('utf-8')
                envgeo_mapping_settings.validate(json.loads(data))
            except (ValueError, TypeError, OverflowError) as exc:
                st.warning(f'Settings cannot be saved yet: {exc}')
                return None
            filename = f"mapping_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
            return data, filename

        envgeo_settings_compat.render_settings_download_on_demand(
            'Download mapping settings (JSON)', prepare_settings, key='mapping_settings_json',
        )

        if map_type == "Contour Map" and contour_has_cells:
            show_contour_package_guide("32_isotope_hydrographic_mapping.md")

            @st.fragment
            def render_contour_zip():
                if st.session_state.get(OBSERVATION_EXPORT_REVISION) != export_revision:
                    return
                if not st.button("Prepare contour package (ZIP)", key=f"mapping_contour_zip_{export_revision}"):
                    return
                payload = prepare_settings()
                if payload is None:
                    return
                columns = [
                    "Dataset", envgeo_utils.OVERLAP_SOURCE_COLUMN,
                    envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN, "Source_row",
                    "Longitude_degE", "Latitude_degN", "Depth_m", selected_parameter,
                    "Used in interpolation", "Interpolation exclusion reason",
                ]
                tables = []
                for rows, visible in ((reference_rows, reference_visible), (upload_rows, upload_visible)):
                    if not rows.empty:
                        table = rows.reindex(columns=list(dict.fromkeys(columns)))
                        table["Plotted"] = visible
                        tables.append(table)
                observations = pd.concat(tables, ignore_index=True)
                data, filename = build_contour_package(
                    grid_lon, grid_lat, Z, blank_codes, observations, contour_df,
                    payload[0], img_contour.getvalue(),
                    {"parameter": selected_parameter, "unit": CONTOUR_UNITS.get(selected_parameter),
                     "app_version": version, "central_longitude": lon_center,
                     "land_crossing_exclusion": exclude_land_crossings,
                     "projection": type(ax2.projection).__name__,
                     "color_range": [float(parameter_min), float(parameter_max)],
                     "color_bands": int(contour_color_bands),
                     "corner_mask": True, "color_extend": "both"},
                )
                if st.session_state.get(OBSERVATION_EXPORT_REVISION) == export_revision:
                    st.download_button(
                        "Download contour package (ZIP)", data, filename,
                        "application/zip", key="mapping_contour_zip_download", on_click="ignore",
                    )

            render_contour_zip()


if __name__ == '__main__':
    main()
    
    
