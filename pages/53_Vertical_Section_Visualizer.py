#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vertical-section visualizer for EnvGeo-Seawater data.

Author: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30

Developed and improved with assistance from Codex.
Codexの支援を受けて作成・改良しています。

This file uses a lightweight bathymetry grid derived from the GEBCO 2025 Grid.
このファイルでは GEBCO 2025 Grid をもとに軽量化した海底地形グリッドを使用しています。
"""

import io
import json
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial import QhullError
from scipy.ndimage import gaussian_filter
from scipy.io import netcdf_file
from hashlib import sha256

import envgeo_assets
from envgeo_contour_package_guide import show_contour_package_guide
import envgeo_settings_compat
import envgeo_user_data
from envgeo_section_zip import build_section_package
import envgeo_utils
import envgeo_vertical_section_settings
from envgeo_ts_settings import select_default, widget_default

# =============================================================================
# Page configuration and scientific-data constants / ページ設定と科学データ定数
# =============================================================================
DEFAULT_GEBCO_PATH = envgeo_assets.asset_path("bathymetry/GEBCO_2025_6min.nc", required=False)
SECTION_EXPORT_REVISION = "vertical_section_export_revision"
SECTION_UNITS = {
    "d18O": "‰", "dD": "‰", "d-excess": "‰",
    "Temperature_degC": "°C", "Salinity": "PSS-78",
}
MAX_MAP_POINTS = 50000
# Keep a configurable limit for interactive maps and section interpolation.
# 対話地図と断面補間の負荷を抑えるため、設定可能な上限を設ける。
DEFAULT_MAX_ROWS_FOR_SECTION_PLOT = 5000
MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP = 10000
BATHY_SOURCE_OBSERVED = "Observed deepest samples"
BATHY_SOURCE_GEBCO = "Built-in GEBCO"
BATHY_SOURCE_UPLOAD = "Upload bathymetry CSV/Excel"
GEBCO_ATTRIBUTION = (
    "Bathymetry data source: GEBCO Compilation Group (2025), GEBCO 2025 Grid. "
    "GEBCO Grid data are in the public domain and may be used free of charge. "
    "The GEBCO Grid should not be used for navigation or any purpose involving safety at sea."
)
MAP_MODE_OPTIONS = envgeo_utils.MAP_MODE_OPTIONS
PLOTLY_MARKER_SYMBOLS = {
    "D": "diamond",
    "o": "circle",
    "s": "square",
    "^": "triangle-up",
    "*": "star",
    "X": "x",
}

# =============================================================================
# Section geometry and map helpers / 測線形状と地図の補助関数
# =============================================================================

def sample_points_for_map(df_points, max_points=MAX_MAP_POINTS):
    # Limit point count for maps so the interactive view stays responsive.
    # 対話地図の応答性を保つため、表示点数を制限する。
    if df_points.empty or len(df_points) <= max_points:
        return df_points
    return df_points.sample(max_points, random_state=42).sort_index()


def resolve_section_row_limit(user_value, hard_cap=MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP):
    # Use whichever is smaller: the user's setting or the hard cap. The
    # hard cap also serves as the UI widget's own max_value, so user_value
    # should rarely exceed it, but this keeps the actual gate safe
    # regardless of how that value was produced.
    # ユーザー設定値と内部上限の小さい方を使う。通常はUI側でも上限を設けるが、
    # 実際の計算前にも同じ制限を適用して安全性を保つ。
    return min(int(user_value), int(hard_cap))


def maybe_sample_points(df_points, max_points=None):
    # Return all points when no display cap is requested.
    # 表示上限が指定されなければ全点をそのまま返す。
    if max_points is None:
        return df_points
    return sample_points_for_map(df_points, max_points=max_points)


def lonlat_to_local_km(lon, lat, lon0, lat0, lat_ref):
    # Approximate lon/lat as local Cartesian coordinates (km) around a reference point.
    # 緯度経度を基準点まわりのローカル直交座標（km）へ近似変換する。
    x = (np.asarray(lon, dtype=float) - lon0) * 111.32 * np.cos(np.radians(lat_ref))
    y = (np.asarray(lat, dtype=float) - lat0) * 111.32
    return x, y


def normalize_section_vertices(section_vertices):
    # Normalize section vertices to [lat, lon] pairs and remove repeated consecutive points.
    # 測線頂点を[lat, lon]形式へ正規化し、連続する重複点を除く。
    normalized = []
    for vertex in section_vertices:
        if len(vertex) < 2:
            continue
        lat = float(vertex[0])
        lon = (float(vertex[1]) + 180.0) % 360.0 - 180.0
        if not normalized or (lat, lon) != tuple(normalized[-1]):
            normalized.append([lat, lon])
    return normalized


def build_section_polyline(section_vertices):
    # Convert the section polyline to local km coordinates and compute cumulative along-track distance.
    # 折れ線測線をローカルkm座標へ変換し、各頂点までの累積距離を計算する。
    vertices = normalize_section_vertices(section_vertices)
    if len(vertices) < 2:
        return None

    unwrapped_lons = np.degrees(np.unwrap(np.radians([lon for _, lon in vertices])))

    lat0, lon0 = vertices[0]
    lat_ref = float(np.mean([lat for lat, _ in vertices]))
    xs, ys = lonlat_to_local_km(
        unwrapped_lons,
        [lat for lat, _ in vertices],
        lon0,
        lat0,
        lat_ref,
    )
    xy = np.column_stack([xs, ys])
    diffs = np.diff(xy, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    valid_seg = seg_lengths > 1.0e-9
    if not np.any(valid_seg):
        return None

    keep_idx = np.concatenate([[True], valid_seg])
    xy = xy[keep_idx]
    vertices = [vertices[i] for i, keep in enumerate(keep_idx) if keep]
    diffs = np.diff(xy, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])

    return {
        "vertices_latlon": vertices,
        "xy_km": xy,
        "lat_ref": lat_ref,
        "origin_lon": lon0,
        "origin_lat": lat0,
        "seg_lengths": seg_lengths,
        "cumulative_km": cumulative,
        "length_km": float(cumulative[-1]),
    }


def section_vertices_from_ab(a_lat, a_lon, b_lat, b_lon):
    # Treat a straight A-B section as a two-vertex polyline internally.
    # 直線A–B測線も内部では2頂点の折れ線として扱う。
    return [[float(a_lat), float(a_lon)], [float(b_lat), float(b_lon)]]


def section_crosses_antimeridian(section_vertices):
    # 正規化した連続頂点の経度差が180度を超えていれば、その線分は日付変更
    # 線を直接横断しているとみなし、距離の局所平面近似を案内する。
    # Flag a polyline segment as crossing the antimeridian directly when
    # consecutive normalized longitude values differ by more than 180 degrees.
    # Longitude is unwrapped for the calculation; distances remain a local
    # planar approximation, particularly sensitive over long/polar sections.
    if not section_vertices:
        return False
    vertices = normalize_section_vertices(section_vertices)
    for i in range(len(vertices) - 1):
        lon_a = vertices[i][1]
        lon_b = vertices[i + 1][1]
        if abs(lon_a - lon_b) > 180.0:
            return True
    return False


def suggest_default_section_vertices(df):
    # Start near the densest local group of distinct stations, not the global extremes.
    # 世界全体の端点ではなく、異なる測点が最も集まる局所領域から初期測線を作る。
    points = df.reindex(columns=["Latitude_degN", "Longitude_degE"]).apply(
        pd.to_numeric, errors="coerce"
    )
    points = points.replace([np.inf, -np.inf], np.nan).dropna()
    points = points.loc[points["Latitude_degN"].between(-90, 90)].copy()
    if points.empty:
        return None
    points["Longitude_degE"] = (points["Longitude_degE"] + 180) % 360 - 180
    points = points.drop_duplicates().copy()
    # Five-degree cells keep the initial line local and prevent an automatic
    # section from unnecessarily straddling the antimeridian.
    # 5度区画に分け、初期測線が不必要に日付変更線をまたぐことを避ける。
    points["_lat_cell"] = np.floor((points["Latitude_degN"] + 90) / 5).clip(0, 35)
    points["_lon_cell"] = np.floor((points["Longitude_degE"] + 180) / 5)
    sizes = points.groupby(["_lat_cell", "_lon_cell"], sort=True).size()
    cell = sizes.idxmax()
    local = points.loc[(points["_lat_cell"] == cell[0]) & (points["_lon_cell"] == cell[1])]
    coords = local[["Latitude_degN", "Longitude_degE"]].to_numpy(dtype=float)
    if len(coords) == 1:
        lat, lon = coords[0]
        # Stay on one side of the seam even for a single point near ±180°.
        # 一地点の場合も±180度をまたがない短い東西線とする。
        lo, hi = max(-180.0, lon - 0.5), min(179.9999, lon + 0.5)
        return section_vertices_from_ab(lat, lo, lat, hi)
    center = coords.mean(axis=0)
    scaled = (coords - center) * [1.0, max(abs(np.cos(np.radians(center[0]))), 0.01)]
    try:
        _, _, vh = np.linalg.svd(scaled, full_matrices=False)
        scores = scaled @ vh[0]
    except np.linalg.LinAlgError:
        scores = scaled[:, 1]
    a, b = np.round(coords[int(np.argmin(scores))], 4), np.round(coords[int(np.argmax(scores))], 4)
    if np.array_equal(a, b):
        return section_vertices_from_ab(a[0], max(-180.0, a[1] - 0.5),
                                        a[0], min(179.9999, a[1] + 0.5))
    return section_vertices_from_ab(a[0], a[1], b[0], b[1])


# =============================================================================
# Point projection and corridor geometry / 地点の測線投影と観測帯の形状
# =============================================================================
def project_points_to_polyline(df, section_vertices, corridor_km):
    # 観測点を折れ線測線へ投影し、最も近い線分で along/cross-track を決める
    # Project observations onto a polyline section and assign along/cross-track from the nearest segment.
    if df.empty:
        return df.copy(), 0.0, None

    polyline = build_section_polyline(section_vertices)
    if polyline is None:
        return pd.DataFrame(), 0.0, None

    px, py = lonlat_to_local_km(
        df["Longitude_degE"],
        df["Latitude_degN"],
        polyline["origin_lon"],
        polyline["origin_lat"],
        polyline["lat_ref"],
    )
    points = np.column_stack([px, py])

    best_dist = np.full(len(points), np.inf, dtype=float)
    best_cross = np.zeros(len(points), dtype=float)
    best_along = np.zeros(len(points), dtype=float)

    # Compare periodic copies against each segment so points on either side of
    # the antimeridian use the same continuous longitude as the section.
    period_km = 360.0 * 111.32 * np.cos(np.radians(polyline["lat_ref"]))
    for i, seg_len in enumerate(polyline["seg_lengths"]):
        a = polyline["xy_km"][i]
        b = polyline["xy_km"][i + 1]
        ab = b - a
        if abs(period_km) > 1e-9:
            shift = np.round(((a[0] + b[0]) / 2 - points[:, 0]) / period_km)
        else:
            shift = np.zeros(len(points))
        for offset in (-1, 0, 1):
            wrapped = points.copy()
            wrapped[:, 0] += (shift + offset) * period_km
            ap = wrapped - a
            t = np.clip((ap @ ab) / (seg_len ** 2), 0.0, 1.0)
            delta = wrapped - (a + t[:, None] * ab)
            dist = np.hypot(delta[:, 0], delta[:, 1])
            cross_signed = (ap[:, 0] * ab[1] - ap[:, 1] * ab[0]) / seg_len
            along = polyline["cumulative_km"][i] + t * seg_len
            better = dist < best_dist
            best_dist[better] = dist[better]
            best_cross[better] = cross_signed[better]
            best_along[better] = along[better]

    projected = df.copy()
    projected["SectionDistance_km"] = best_along
    projected["CrossTrack_km"] = best_cross
    projected["DistanceFromA_km"] = best_along

    # corridor 判定は「線分(A-B)への実際の最近接距離」best_dist で行う。
    # 無限直線への垂線距離(best_cross)だけで判定すると、A/B の外側延長線
    # 上にある点は垂線距離が小さく見えてしまい、corridor 幅の外にある
    # にもかかわらず誤って混入する。
    # Gate the corridor on the true nearest-point distance to the finite
    # segment (best_dist), not the perpendicular distance to the infinite
    # line (best_cross) alone. Points beyond A or B on the line's
    # extension can have a small infinite-line perpendicular distance
    # while actually sitting far outside the intended corridor.
    within_corridor = best_dist <= corridor_km
    projected = projected[
        projected["SectionDistance_km"].between(0.0, polyline["length_km"])
        & within_corridor
    ].copy()

    return projected, polyline["length_km"], polyline


def densify_section_line(section_vertices, n_points=200):
    # 地図表示用に測線全体を等間隔でサンプリングする。
    # Sample the full section at equal intervals for map display.
    polyline = build_section_polyline(section_vertices)
    if polyline is None:
        return np.array([]), np.array([])

    distances_km = np.linspace(0.0, polyline["length_km"], n_points)
    return section_lonlat_at_distances(polyline, distances_km)


def section_lonlat_at_distances(polyline, distances_km):
    """Convert section distances to longitude and latitude. / 測線距離を経緯度へ変換する。"""
    cum = polyline["cumulative_km"]
    xy = polyline["xy_km"]
    sample_x = np.interp(distances_km, cum, xy[:, 0])
    sample_y = np.interp(distances_km, cum, xy[:, 1])

    # 極付近では cos(lat) が0に近づき経度換算が発散するため下限を設ける
    # Guard against cos(lat) collapsing to 0 near the poles, which would
    # otherwise blow up the longitude conversion below.
    cos_lat = np.cos(np.radians(polyline["lat_ref"]))
    if abs(cos_lat) < 1.0e-9:
        cos_lat = 1.0e-9
    lon = polyline["origin_lon"] + sample_x / (111.32 * cos_lat)
    lat = polyline["origin_lat"] + sample_y / 111.32 # 緯度一度当たりの距離（km）
    return lon, lat


def build_corridor_capsule_local_km(p0, p1, corridor_km, cap_points=16):
    # 線分 p0-p1 から距離 corridor_km 以内の領域（カプセル/スタジアム形）を
    # ローカルkm座標で返す。project_points_to_polyline() の best_dist
    # （有限線分への最近接距離）判定とちょうど一致する形状で、A/B端は
    # 半円キャップで閉じるため無限に延長されない。
    # Return the capsule/stadium-shaped region within corridor_km of the
    # finite segment p0-p1, in local km coordinates. This matches exactly
    # the best_dist (nearest distance to the finite segment) test used by
    # project_points_to_polyline(); the semicircular end caps at p0/p1 keep
    # the band finite instead of extending forever past A/B.
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    seg = p1 - p0
    length = float(np.hypot(seg[0], seg[1]))
    if length < 1.0e-9 or corridor_km <= 0:
        return None

    u = seg / length
    n = np.array([-u[1], u[0]])
    angle_n = float(np.degrees(np.arctan2(n[1], n[0])))

    left0 = p0 + n * corridor_km

    cap_p1_angles = np.linspace(angle_n, angle_n - 180.0, cap_points)
    cap_p0_angles = np.linspace(angle_n + 180.0, angle_n, cap_points)
    cap_p1 = p1 + corridor_km * np.column_stack(
        [np.cos(np.radians(cap_p1_angles)), np.sin(np.radians(cap_p1_angles))]
    )
    cap_p0 = p0 + corridor_km * np.column_stack(
        [np.cos(np.radians(cap_p0_angles)), np.sin(np.radians(cap_p0_angles))]
    )

    return np.vstack([left0[np.newaxis, :], cap_p1, cap_p0])


def polygon_has_dateline_seam(lons, threshold_deg=180.0):
    # 閉多角形の頂点を辺に沿って辿り、経度が180度を超えて飛ぶ辺が
    # あれば日付変更線の「縫い目」とみなす。通常のカプセル形状は
    # せいぜい数度しか経度が動かないため、これより大きな飛びは
    # normalize_longitude_deg() によるラップの副作用であり、その
    # ポリゴンは描画しない方が安全。
    # Walk a closed polygon's edges (including the closing edge) and flag
    # any edge whose longitude jumps more than threshold_deg. A normal
    # capsule spans at most a few degrees of longitude, so a larger jump
    # signals a dateline-wrap artifact from normalize_longitude_deg()
    # rather than a real edge — such a polygon is safer left undrawn.
    lons = np.asarray(lons, dtype=float)
    if lons.size < 2:
        return False
    closed = np.concatenate([lons, lons[:1]])
    return bool(np.any(np.abs(np.diff(closed)) > threshold_deg))


def build_corridor_band_polygons(section_vertices, corridor_km, cap_points=16):
    # 折れ線測線の各線分ごとにカプセル形の帯を作り、経緯度へ変換する。
    # 複数線分がある場合は線分ごとに別々のポリゴンとして返す（自己交差
    # などの複雑な結合形状は作らず、各線分の帯を単純に重ねて描く）。
    # 日付変更線をまたいで経度が大きく飛ぶポリゴンは描画対象から除く。
    # Build one capsule-shaped band per polyline segment and convert it to
    # lon/lat. Multi-segment lines get one polygon per segment (no complex
    # boolean union — overlapping bands at a bend are just drawn on top of
    # each other, which stays visually correct and avoids any risk from
    # self-intersecting geometry). Longitudes remain continuous at the seam.
    polyline = build_section_polyline(section_vertices)
    if polyline is None or corridor_km is None or corridor_km <= 0:
        return []

    cos_lat = np.cos(np.radians(polyline["lat_ref"]))
    if abs(cos_lat) < 1.0e-9:
        cos_lat = 1.0e-9

    xy = polyline["xy_km"]
    polygons = []
    for i in range(len(xy) - 1):
        local_polygon = build_corridor_capsule_local_km(
            xy[i], xy[i + 1], corridor_km, cap_points=cap_points
        )
        if local_polygon is None:
            continue

        lon_points = polyline["origin_lon"] + local_polygon[:, 0] / (111.32 * cos_lat)
        lat_points = polyline["origin_lat"] + local_polygon[:, 1] / 111.32
        # Keep the polygon continuous across 180° for the map renderer.

        if polygon_has_dateline_seam(lon_points):
            continue

        polygons.append(list(zip(lon_points.tolist(), lat_points.tolist())))

    return polygons


def build_corridor_band_trace(section_vertices, corridor_km, cap_points=16):
    # 帯ポリゴンを None 区切りの単一トレースにまとめ、鉛直プロファイル線
    # と同じ「軽量な単一トレース」方針を地図側でも保つ。
    # Combine the band polygons into a single None-separated trace, keeping
    # the same lightweight "one trace" approach used for the vertical
    # profile lines, but for the map.
    polygons = build_corridor_band_polygons(section_vertices, corridor_km, cap_points=cap_points)
    if not polygons:
        return None

    lons, lats = [], []
    for polygon in polygons:
        for lon, lat in polygon:
            lons.append(lon)
            lats.append(lat)
        lons.append(polygon[0][0])
        lats.append(polygon[0][1])
        lons.append(None)
        lats.append(None)

    return go.Scattermapbox(
        lon=lons,
        lat=lats,
        mode="lines",
        fill="toself",
        fillcolor="rgba(66,135,245,0.18)",
        line=dict(color="rgba(30,90,200,0.65)", width=1),
        hoverinfo="skip",
        name=f"Section corridor (±{corridor_km:.0f} km)",
    )


# =============================================================================
# Interactive section map / 対話型の測線選択地図
# =============================================================================
def extract_section_vertices_from_draw_result(draw_result):
    # Folium/streamlit-folium の描画結果から最後に引いた LineString の全頂点を取り出す
    # Extract all vertices of the latest drawn LineString from the Folium/streamlit-folium draw payload.
    if not draw_result:
        return None

    candidates = []
    if isinstance(draw_result, dict):
        for key in ("last_active_drawing", "last_drawn", "last_drawing"):
            value = draw_result.get(key)
            if value:
                candidates.append(value)

        drawings = draw_result.get("all_drawings")
        if isinstance(drawings, list) and drawings:
            candidates.extend(reversed(drawings))

    for item in candidates:
        geometry = item.get("geometry", item) if isinstance(item, dict) else None
        if not isinstance(geometry, dict):
            continue
        if geometry.get("type") != "LineString":
            continue
        coords = geometry.get("coordinates", [])
        if isinstance(coords, list) and len(coords) >= 2:
            vertices = []
            for coord in coords:
                if len(coord) >= 2:
                    vertices.append([float(coord[1]), float(coord[0])])
            if len(vertices) >= 2:
                return normalize_section_vertices(vertices)
    return None


def valid_map_coordinates(frame):
    """Select valid map positions without changing source rows / 元データを変えず有効な地図座標を選ぶ。"""
    coordinates = frame.reindex(columns=["Latitude_degN", "Longitude_degE"]).apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(coordinates).fillna(False).all(axis=1) & coordinates["Latitude_degN"].between(-90, 90).fillna(False)
    result = frame.loc[valid].copy()
    for column in coordinates.columns:
        result[column] = coordinates.loc[valid, column]
    return result


def render_ab_selector_map(df_points, map_mode, uploaded_df=None, uploaded_style=None):
    try:
        import folium
        from folium.plugins import Draw
        from streamlit_folium import st_folium
    except ImportError as exc:
        st.error(
            "Interactive map drawing requires `folium` and `streamlit-folium`. "
            "Use manual A-B endpoints, or install these packages in the local environment."
        )
        raise exc

    # 観測点群の中心を初期表示位置にして、線引き用の対話地図を作る
    # Build an interactive map centered on the observation cloud for drawing a section line.
    df_points = valid_map_coordinates(df_points)
    center_lat = float(df_points["Latitude_degN"].mean()) if not df_points.empty else 35.0
    if not df_points.empty:
        lon_radians = np.radians(pd.to_numeric(df_points["Longitude_degE"], errors="coerce").dropna())
        center_lon = float(np.degrees(np.arctan2(np.sin(lon_radians).mean(), np.cos(lon_radians).mean()))) if len(lon_radians) else 135.0
    else:
        center_lon = 135.0

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles=None)

    if map_mode == "Standard":
        folium.TileLayer("OpenStreetMap", name="Standard").add_to(fmap)
    elif map_mode == "Satellite":
        folium.TileLayer(
            tiles="https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
            attr="USGS",
            name="Satellite",
        ).add_to(fmap)
    elif map_mode == "Bathymetry (Sea)":
        folium.TileLayer(
            tiles="https://services.arcgisonline.com/arcgis/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Bathymetry (Sea)",
        ).add_to(fmap)
    elif map_mode == "Contour (GSI)":
        folium.TileLayer(
            tiles="https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png",
            attr="国土地理院 (GSI)",
            name="Contour (GSI)",
        ).add_to(fmap)
    # "Coastline (offline)" またはその他の未知モード: tiles=None のまま（白背景）
    # Folium にオフラインタイルは存在しないため、外部 URL は一切設定しない。
    # "Coastline (offline)" or unknown mode: keep tiles=None (white background).
    # Folium has no offline tile support — do not set any external tile URL.

    # 既存の測点を薄い青点で表示し、線を引く目安にする
    # Show observation points as faint blue markers to help the user place the section line.
    map_points = sample_points_for_map(df_points[["Latitude_degN", "Longitude_degE"]].dropna())
    for _, row in map_points.iterrows():
        folium.CircleMarker(
            location=[float(row["Latitude_degN"]), float(row["Longitude_degE"])],
            radius=3,
            color="royalblue",
            weight=1,
            fill=True,
            fill_opacity=0.5,
        ).add_to(fmap)

    # Show uploaded locations here too, so they can inform the A-B line choice.
    if uploaded_df is not None and not uploaded_df.empty:
        required_coordinates = {"Latitude_degN", "Longitude_degE"}
        if required_coordinates.issubset(uploaded_df.columns):
            uploaded_map_points = uploaded_df.copy()
            for column in required_coordinates:
                uploaded_map_points[column] = pd.to_numeric(
                    uploaded_map_points[column], errors="coerce"
                )
            uploaded_map_points = valid_map_coordinates(uploaded_map_points)
            uploaded_map_points = sample_points_for_map(
                uploaded_map_points,
                max_points=3000,
            )
            marker_color = (
                uploaded_style["color"] if uploaded_style else "#D4D4D4"
            )
            outline_color = (
                uploaded_style["outline_color"] if uploaded_style else "#111111"
            )
            marker_opacity = (
                float(uploaded_style["alpha"]) if uploaded_style else 0.95
            )
            # Match the selector-map reference stations / 測線選択地図の同梱測点に合わせる。
            match_reference = bool(uploaded_style and uploaded_style.get("match_reference"))
            if match_reference:
                marker_color = outline_color = "royalblue"
                marker_opacity = 0.5
            for _, row in uploaded_map_points.iterrows():
                folium.CircleMarker(
                    location=[
                        float(row["Latitude_degN"]),
                        float(row["Longitude_degE"]),
                    ],
                    radius=3 if match_reference else 6,
                    color=outline_color,
                    weight=1 if match_reference else 2,
                    fill=True,
                    fill_color=marker_color,
                    fill_opacity=marker_opacity,
                    tooltip="Uploaded data",
                ).add_to(fmap)

    # ユーザーには polyline だけ描かせ、断面線以外の図形は無効化する
    # Allow only polyline drawing so the user defines just a section line.
    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": {
                "shapeOptions": {
                    "color": "red",
                    "weight": 4,
                }
            },
            "polygon": False,
            "rectangle": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)

    return st_folium(fmap, width=None, height=420, key="ab_selector_map")


# =============================================================================
# Bathymetry and interpolation helpers / 海底地形と補間の補助関数
# =============================================================================
def load_bathymetry_table(uploaded_file):
    # ユーザーアップロードの簡易地形ファイル(CSV/Excel)を DataFrame に正規化する
    # Normalize a user-uploaded simple bathymetry file (CSV/Excel) into a standard DataFrame.
    if uploaded_file is None:
        return None, None

    suffix = uploaded_file.name.lower()
    if not suffix.endswith((".csv", ".txt", ".xlsx", ".xls")):
        return None, "Bathymetry file must be CSV or Excel."
    try:
        bio = io.BytesIO(uploaded_file.getvalue())
        if suffix.endswith((".csv", ".txt")):
            df = pd.read_csv(bio)
        else:
            df = pd.read_excel(bio)
    except Exception:
        # File readers may raise different errors for corrupt or mismatched formats.
        # 破損や拡張子の不一致で生じる読込エラーを画面の案内に変える。
        return None, "Bathymetry file could not be read. Check the file format and select a valid CSV or Excel file."

    col_map = {str(col).strip().lower(): col for col in df.columns}

    def pick_column(candidates):
        # 列名のゆらぎに対応するため、候補名の中から最初に一致したものを使う
        # Handle column-name variations by taking the first matching candidate.
        for candidate in candidates:
            if candidate in col_map:
                return col_map[candidate]
        return None

    lon_col = pick_column(["longitude_dege", "longitude", "lon", "x"])
    lat_col = pick_column(["latitude_degn", "latitude", "lat", "y"])
    depth_col = pick_column(["depth_m", "water_depth", "bathymetry_m", "bathymetry", "elevation_m", "z"])

    if not all([lon_col, lat_col, depth_col]):
        return None, "Bathymetry file needs lon/lat/depth columns."

    df_bathy = df[[lon_col, lat_col, depth_col]].copy()
    df_bathy.columns = ["Longitude_degE", "Latitude_degN", "BathymetryRaw"]
    df_bathy = df_bathy.apply(pd.to_numeric, errors="coerce").dropna()

    if df_bathy.empty:
        return None, "Bathymetry file has no usable numeric rows."

    # 負値の標高は海底深度へ反転し、正の値はすでに depth とみなしてそのまま使う
    # Convert negative elevations to positive water depth; keep positive values as already-downward depth.
    df_bathy["Bathymetry_m"] = np.where(
        df_bathy["BathymetryRaw"] < 0,
        -df_bathy["BathymetryRaw"],
        df_bathy["BathymetryRaw"],
    )
    return df_bathy[["Longitude_degE", "Latitude_degN", "Bathymetry_m"]], None


@st.cache_data(show_spinner=False)
def load_gebco_grid(nc_path):
    # GEBCO NetCDF をキャッシュして、再描画時の読み込み負荷を下げる
    # Cache the GEBCO NetCDF arrays to avoid repeated heavy disk reads.
    with netcdf_file(nc_path, "r", mmap=False) as nc:
        lon = np.array(nc.variables["lon"][:], dtype=float)
        lat = np.array(nc.variables["lat"][:], dtype=float)
        if "Height" in nc.variables:
            height_name = "Height"
        elif "elevation" in nc.variables:
            height_name = "elevation"
        else:
            raise KeyError("Bathymetry variable 'Height' or 'elevation' was not found in the NetCDF file.")
        height = np.array(nc.variables[height_name][:], dtype=float)
    return lon, lat, height


def crop_gebco_to_section(lon, lat, height, section_vertices, pad_deg=1.0):
    # 全球格子のまま補間せず、測線まわりだけを切り出して軽くする
    # Crop the global grid around the section before interpolation to reduce workload.
    lats = [lat for lat, _ in section_vertices]
    lons = np.degrees(np.unwrap(np.radians([lon for _, lon in section_vertices])))
    center_lon = float((min(lons) + max(lons)) / 2)
    lon = center_lon + (np.asarray(lon) - center_lon + 180) % 360 - 180
    order = np.argsort(lon)
    lon = lon[order]
    height = height[:, order]
    # Global grids may contain both -180 and +180 for the same meridian.
    # RegularGridInterpolator requires strictly increasing coordinates.
    lon, unique = np.unique(lon, return_index=True)
    height = height[:, unique]
    lon_min = min(lons) - pad_deg
    lon_max = max(lons) + pad_deg
    lat_min = min(lats) - pad_deg
    lat_max = max(lats) + pad_deg

    lon_mask = (lon >= lon_min) & (lon <= lon_max)
    lat_mask = (lat >= lat_min) & (lat <= lat_max)

    if lon_mask.sum() < 2 or lat_mask.sum() < 2:
        return lon, lat, height

    return lon[lon_mask], lat[lat_mask], height[np.ix_(lat_mask, lon_mask)]


def sample_netcdf_bathymetry_along_section(nc_path, section_vertices, xi):
    # 表示格子の各距離でGEBCOを補間し、海底線とマスクを格子列に合わせる。
    # Sample GEBCO at the plotted distances to align the seafloor with the grid.
    polyline = build_section_polyline(section_vertices)
    if polyline is None:
        return np.full_like(xi, np.nan, dtype=float)

    lon, lat, height = load_gebco_grid(nc_path)
    lon, lat, height = crop_gebco_to_section(lon, lat, height, section_vertices)
    interp = RegularGridInterpolator(
        (lat, lon),
        height,
        bounds_error=False,
        fill_value=np.nan,
    )

    sample_lon, sample_lat = section_lonlat_at_distances(polyline, xi)
    values = interp(np.column_stack([sample_lat, sample_lon]))
    # 標高が0以上（陸地）の場所は深度0mではなく NaN とする。0m を返すと、
    # 島や海岸線を跨ぐ断面でその位置の海底が海面直下に来てしまい、実際の
    # 観測データまでマスクで消えてしまう。
    # Land cells (height >= 0) become NaN, not 0 m depth. Returning 0 m
    # would place the "seafloor" right at the surface wherever the section
    # grazes land, masking real observations at that along-track position.
    return np.where(values < 0, -values, np.nan)


def sample_bathymetry_along_section(df_bathy, section_vertices, xi, corridor_km):
    # 点群の地形データを測線へ投影し、測線中央(cross-track=0)で深度を内挿する
    # Project point bathymetry onto the section and interpolate depth at cross-track = 0.
    if df_bathy is None or df_bathy.empty:
        return None

    bathy_projected, _, _ = project_points_to_polyline(df_bathy, section_vertices, corridor_km)
    if len(bathy_projected) < 3:
        return None

    points = (bathy_projected["SectionDistance_km"], bathy_projected["CrossTrack_km"])
    target = (xi, np.zeros_like(xi))
    try:
        z_nearest = griddata(points, bathy_projected["Bathymetry_m"], target, method="nearest")
    except Exception:
        # 点配置が退化（共線など）していると nearest すら失敗しうるため、
        # 海底線を諦めて呼び出し側のフォールバック（観測最深点など）に任せる。
        # Even "nearest" can fail on pathological (e.g. collinear) point
        # layouts; give up on this bathymetry source and let the caller
        # fall back (observed deepest samples) instead of raising.
        return None

    try:
        # 共線・退化した点配置では linear の三角測量 (Qhull) が失敗する
        # ことがあるため、その場合は nearest だけの結果へ安全に後退する。
        # Linear interpolation's Delaunay triangulation (Qhull) can raise
        # on collinear/degenerate point layouts; fall back to nearest-only
        # instead of letting the exception crash the page.
        z_linear = griddata(points, bathy_projected["Bathymetry_m"], target, method="linear")
    except Exception:
        return z_nearest

    return np.where(np.isnan(z_linear), z_nearest, z_linear)


# =============================================================================
# Depth limits and bottom profiles / 水深範囲と海底形状
# =============================================================================
def estimate_plot_depth_slider_max(
    df_section,
    section_mode,
    bathy_source,
    section_vertices,
    section_length_km,
    corridor_km,
    df_bathy_loaded,
):
    # サイドバーの縦軸上限を、海底地形の最大深度 + 200 m を基準に見積もる
    # Estimate the sidebar depth-axis upper bound from max seafloor depth + 200 m.
    if df_section.empty:
        return 100.0

    data_depth_max = float(df_section["Depth_m"].max())
    preview_xi = np.linspace(
        float(df_section["SectionDistance_km"].min()),
        float(df_section["SectionDistance_km"].max()),
        200,
    )

    bottom_profile = None
    if section_mode == "A-B section":
        if bathy_source == BATHY_SOURCE_GEBCO and section_vertices is not None and section_length_km > 0:
            try:
                bottom_profile = sample_netcdf_bathymetry_along_section(
                    DEFAULT_GEBCO_PATH,
                    section_vertices,
                    preview_xi,
                )
            except Exception:
                bottom_profile = None
        elif bathy_source == BATHY_SOURCE_UPLOAD and df_bathy_loaded is not None:
            bottom_profile = sample_bathymetry_along_section(
                df_bathy_loaded,
                section_vertices,
                preview_xi,
                corridor_km,
            )

    if bottom_profile is None:
        bottom_profile = build_bottom_profile_generic(df_section, "SectionDistance_km", preview_xi)
    if bottom_profile is None:
        bottom_profile = build_bottom_profile_from_observations(df_section, preview_xi)

    if bottom_profile is not None and np.isfinite(bottom_profile).any():
        return max(data_depth_max, float(np.nanmax(bottom_profile)) + 200.0)

    return max(100.0, data_depth_max + 200.0)


def include_overlay_depth_in_limit(current_limit, uploaded_points):
    """Permit the displayed depth to reach finite overlay points without changing its default. / 既定範囲を変えず、重ね描き点の有効な水深まで表示可能にする。"""
    if uploaded_points is None or uploaded_points.empty or "Depth_m" not in uploaded_points:
        return current_limit
    depths = pd.to_numeric(uploaded_points["Depth_m"], errors="coerce")
    finite_depths = depths[np.isfinite(depths)]
    return max(current_limit, float(finite_depths.max())) if not finite_depths.empty else current_limit


def build_bottom_profile_from_observations(df_points, xi):
    # 観測点の最深サンプルをつないで、簡易的な海底線を作る
    # Build a simple seafloor profile by linking the deepest observation at each along-track position.
    if df_points.empty:
        return None

    bottom_df = (
        df_points[["SectionDistance_km", "Depth_m"]]
        .dropna()
        .groupby("SectionDistance_km", as_index=False)["Depth_m"]
        .max()
        .sort_values("SectionDistance_km")
    )

    if len(bottom_df) < 2:
        return None

    return np.interp(
        xi,
        bottom_df["SectionDistance_km"].to_numpy(dtype=float),
        bottom_df["Depth_m"].to_numpy(dtype=float),
    )


def build_bottom_profile_generic(df_points, x_col, xi):
    # 任意の x 軸列に対して、各 x での最深観測深度から海底線を作る
    # Build a bottom profile from the deepest observed depth at each value of a generic x-axis column.
    if df_points.empty:
        return None

    bottom_df = (
        df_points[[x_col, "Depth_m"]]
        .dropna()
        .groupby(x_col, as_index=False)["Depth_m"]
        .max()
        .sort_values(x_col)
    )

    if len(bottom_df) < 2:
        return None

    return np.interp(
        xi,
        bottom_df[x_col].to_numpy(dtype=float),
        bottom_df["Depth_m"].to_numpy(dtype=float),
    )


def mask_below_bottom(z_grid, yi, bottom_profile):
    # 海底より下のグリッドを NaN にして、海中だけを描画対象にする
    # Mask grid cells below the seafloor so only the water column remains visible.
    if bottom_profile is None:
        return z_grid

    masked = z_grid.copy()
    depth_grid = np.tile(yi.reshape(-1, 1), (1, len(bottom_profile)))
    bottom_grid = np.tile(bottom_profile, (len(yi), 1))
    masked[depth_grid > bottom_grid] = np.nan
    return masked


# =============================================================================
# Section interpolation and contour settings / 断面の補間と等値線の設定
# =============================================================================
def interpolate_section_grid(df_section, target_col, x_grid, y_grid):
    """Interpolate within the sample hull. / 観測点の凸包内を線形補間する。"""
    points = df_section[["SectionDistance_km", "Depth_m"]].to_numpy(dtype=float)
    values = df_section[target_col].to_numpy(dtype=float)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(values)
    if valid.sum() >= 3:
        try:
            return griddata(points[valid], values[valid], (x_grid, y_grid), method="linear")
        except QhullError:
        # Collinear points lack 2D coverage. / 共線点では二次元補間ができない。
            pass
    return np.full(x_grid.shape, np.nan)


def prepare_section_grid(z_grid, yi, bottom_profile, smoothness):
    """Mask the seafloor and smooth finite cells. / 海底下を隠し、有限格子だけを平滑化する。"""
    masked = mask_below_bottom(z_grid, yi, bottom_profile)
    if smoothness > 0:
        return np.where(np.isfinite(masked), smooth_with_nan_gaps(masked, smoothness), np.nan)
    return masked


def smooth_with_nan_gaps(z_grid, sigma):
    # NaN（海底下や描画範囲外）を平滑化の重みから除外する正規化畳み込み。
    # 通常の gaussian_filter はNaNが周囲へにじみ出し、海底付近の有効な
    # データまでNaNにしてしまう。
    # Normalized convolution that excludes NaN cells from the smoothing
    # weights. A plain gaussian_filter call lets NaNs (below the seafloor,
    # outside the plotted range) bleed into and erase nearby valid data.
    if sigma is None or sigma <= 0:
        return z_grid

    nan_mask = ~np.isfinite(z_grid)
    if not np.any(nan_mask):
        return gaussian_filter(z_grid, sigma=sigma)

    filled = np.where(nan_mask, 0.0, z_grid)
    weights = np.where(nan_mask, 0.0, 1.0)
    smoothed_values = gaussian_filter(filled, sigma=sigma)
    smoothed_weights = gaussian_filter(weights, sigma=sigma)

    with np.errstate(invalid="ignore", divide="ignore"):
        result = smoothed_values / smoothed_weights
    result[smoothed_weights < 1.0e-6] = np.nan
    return result


def build_neat_colorbar_ticks(value_min, value_max, requested_count):
    """Return evenly spaced, human-readable tick values and labels."""
    value_min = float(value_min)
    value_max = float(value_max)
    if (
        not np.isfinite(value_min)
        or not np.isfinite(value_max)
        or value_max <= value_min
    ):
        return [], []

    requested_count = max(2, int(requested_count))
    raw_step = (value_max - value_min) / (requested_count - 1)
    magnitude = 10 ** np.floor(np.log10(raw_step))
    normalized_step = raw_step / magnitude
    nice_factor = next(
        factor
        for factor in (1.0, 2.0, 2.5, 5.0, 10.0)
        if normalized_step <= factor
    )
    step = nice_factor * magnitude
    start = np.ceil(value_min / step - 1.0e-10) * step
    end = np.floor(value_max / step + 1.0e-10) * step
    values = np.arange(start, end + step * 0.1, step)
    values = values[
        (values >= value_min - step * 1.0e-8)
        & (values <= value_max + step * 1.0e-8)
    ]
    if len(values) < 2:
        values = np.array([value_min, value_max])

    decimals = max(0, int(np.ceil(-np.log10(step))) + 1)
    decimals = min(decimals, 4)
    clean_values = [
        0.0 if abs(value) < 0.5 * 10 ** (-decimals) else float(value)
        for value in values
    ]
    labels = [f"{value:.{decimals}f}" for value in clean_values]
    return clean_values, labels


def section_contour_settings(value_min, value_max, target_col, requested_spacing=0.0):
    """Choose readable levels and enough decimal places to distinguish them. / 読みやすい等値線と区別可能な小数桁を選ぶ。"""
    span = float(value_max) - float(value_min)
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Contour range must have a finite positive width")
    if requested_spacing > 0:
        step = float(requested_spacing)
    else:
        raw = span / 10.0
        magnitude = 10 ** np.floor(np.log10(raw))
        step = next(f for f in (1, 2, 2.5, 5, 10) if raw / magnitude <= f) * magnitude
    step = float(f"{step:.12g}")
    start = float(f"{np.ceil(value_min / step - 1e-10) * step:.12g}")
    end = float(f"{np.floor(value_max / step + 1e-10) * step:.12g}")
    # A range smaller than one step still needs a valid, visible level.
    if start > end:
        start = end = float(value_min)
    base_digits = 0 if target_col in ("Year", "Month") else 1 if target_col == "Depth_m" else 2
    step_digits = max(0, -Decimal(str(step)).normalize().as_tuple().exponent)
    start_digits = max(0, -Decimal(str(start)).normalize().as_tuple().exponent)
    digits = min(12, max(base_digits, step_digits, start_digits))
    return {"start": start, "end": end, "size": step, "labelformat": f".{digits}f"}


def build_section_colorbar(
    target_col,
    z_min,
    z_max,
    length_percent,
    thickness_px,
    font_size,
    tick_count,
):
    """Build a compact horizontal colorbar with horizontal, neat tick labels. / 目盛りを横向きに整えたコンパクトなカラーバーを作る。"""
    tickvals, ticktext = build_neat_colorbar_ticks(z_min, z_max, tick_count)
    return {
        "title": {
            "text": target_col,
            "side": "top",
            "font": {"size": int(font_size)},
        },
        "orientation": "h",
        "y": -0.38,
        "x": 0.5,
        "xanchor": "center",
        "len": float(length_percent) / 100.0,
        "thickness": int(thickness_px),
        "thicknessmode": "pixels",
        "tickmode": "array",
        "tickvals": tickvals,
        "ticktext": ticktext,
        "tickangle": 0,
        "tickfont": {"size": int(font_size)},
        "ticks": "outside",
        "ticklen": 4,
    }


# 経度緯度だけでは、参照データとUploaded dataを統合した場合や、別航海・
# 別日時の再観測が同じ経緯度になった場合に、別キャストを誤って同じ
# プロファイル線で結んでしまう。ただし Dataset や Year のような単独では
# 弱い列だけでは「同一キャストだ」と判断できない（同じDataset・同じYear
# ・同座標の別キャストが誤接続されうる）。Station は単独で十分な識別子
# として扱うが、それが無い場合は Cruise/Transect と Date(またはYear+
# Month)の意味のある組合せを要求する。列が存在していても値が欠損して
# いる行は、識別できたことにはしない。
# Longitude/latitude alone cannot tell two casts apart when reference and
# uploaded data are combined, or when a different cruise/date happens to
# revisit the same coordinates. However, weak columns such as Dataset or
# Year alone are not sufficient evidence of "same cast" either (a
# same-Dataset, same-Year revisit at the same coordinates could still be
# a different cast). Station alone is treated as a sufficient identifier;
# otherwise a genuine combination of Cruise/Transect with a date (or
# Year+Month) is required. A column being present in the frame does not
# make a row identifiable if that row's own value is missing.
STATION_PROFILE_SOLO_ID_COLUMNS = ["Station"]
STATION_PROFILE_COMBO_ID_COLUMN_GROUPS = [
    ("Cruise", "Date"),
    ("Cruise", "Year", "Month"),
    ("Transect", "Date"),
    ("Transect", "Year", "Month"),
]
# 単独では不十分だが、識別できた行のキーをさらに細かくするために加える
# 補助列。これら単独では identifiable() を True にしない。
# Supplementary columns folded into the key for extra safety once a row is
# already identifiable by the rule above; on their own they never make a
# row identifiable.
STATION_PROFILE_SUPPLEMENTARY_ID_COLUMNS = ["Dataset", "Year", "Month", "Day"]


def _station_profile_column_present_mask(series):
    # 数値・日時型はNaN/NaTのみ欠損とみなす。文字列型は空文字や
    # 前後空白のみの値も欠損として扱う。
    # Numeric/datetime columns treat only NaN/NaT as missing. String
    # columns also treat an empty (or whitespace-only) value as missing.
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series.notna()
    return series.notna() & series.astype(str).str.strip().ne("")


def _station_profile_identifiable_mask(df_points):
    # Station が非欠損な行、または Cruise/Transect と Date(もしくは
    # Year+Month)の組合せが両方(全部)非欠損な行だけを True とする。
    # True only for rows where Station is present, or where every column
    # in at least one Cruise/Transect + Date (or Year+Month) combination
    # is present for that row.
    mask = pd.Series(False, index=df_points.index)
    for column in STATION_PROFILE_SOLO_ID_COLUMNS:
        if column in df_points.columns:
            mask = mask | _station_profile_column_present_mask(df_points[column])

    for group in STATION_PROFILE_COMBO_ID_COLUMN_GROUPS:
        if not all(column in df_points.columns for column in group):
            continue
        group_mask = pd.Series(True, index=df_points.index)
        for column in group:
            group_mask = group_mask & _station_profile_column_present_mask(df_points[column])
        mask = mask | group_mask

    return mask


def build_station_profile_trace(df_points):
    # 経度・緯度と、行ごとに十分な識別情報がある場合のみそのキャストID
    # (Station、またはCruise/Transect+Date系の組合せ、加えて分かる範囲
    # のDataset/Year/Month/Day)を合わせて同一キャストと判断し、深度で
    # ソートして結ぶ。十分な識別情報がない行は、別キャストを誤接続する
    # 危険があるため、安全側として線の対象から外す。
    # 測点ごとに別トレースにすると測点数分トレースが増えて重くなるため、
    # None区切りで1本のトレースにまとめる。
    # Identify a cast by longitude/latitude plus, only for rows that carry
    # enough identifying information (Station, or a Cruise/Transect+Date
    # style combination, plus whatever Dataset/Year/Month/Day is known),
    # then connect same-cast rows sorted by depth. Rows without enough
    # identifying information are excluded from any line — without it,
    # distinct casts could be wrongly joined. Using None-separated
    # segments keeps this a single trace instead of one per station,
    # which stays cheap even with many stations.
    required = {"Longitude_degE", "Latitude_degN", "SectionDistance_km", "Depth_m"}
    if df_points.empty or not required.issubset(df_points.columns):
        return None

    identifiable = _station_profile_identifiable_mask(df_points)
    if not identifiable.any():
        return None
    df_points = df_points.loc[identifiable]

    station_key = (
        df_points["Longitude_degE"].round(6).astype(str)
        + "_"
        + df_points["Latitude_degN"].round(6).astype(str)
    )
    key_columns = list(dict.fromkeys(
        STATION_PROFILE_SOLO_ID_COLUMNS
        + [column for group in STATION_PROFILE_COMBO_ID_COLUMN_GROUPS for column in group]
        + STATION_PROFILE_SUPPLEMENTARY_ID_COLUMNS
    ))
    for column in key_columns:
        if column in df_points.columns:
            station_key = station_key + "_" + df_points[column].astype(str)

    xs, ys = [], []
    for _, group in df_points.groupby(station_key):
        if len(group) < 2:
            continue
        ordered = group.sort_values("Depth_m")
        xs.extend(ordered["SectionDistance_km"].tolist())
        xs.append(None)
        ys.extend(ordered["Depth_m"].tolist())
        ys.append(None)

    if not xs:
        return None

    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line=dict(color="rgba(60,60,60,0.35)", width=1),
        hoverinfo="skip",
        showlegend=False,
        name="Station profile",
    )


# =============================================================================
# Plot construction helpers / 図作成の補助関数
# =============================================================================
def section_plot_bounds(xi, yi, df_points, uploaded_points=None, uploaded_style=None, display_depth_max=None):
    """Return the same initial axis bounds used by the plotted figure. / 図で使う初期の軸範囲を返す。"""
    x_values = [np.asarray(xi, dtype=float), pd.to_numeric(df_points["SectionDistance_km"], errors="coerce").to_numpy(dtype=float)]
    if uploaded_points is not None and not uploaded_points.empty and uploaded_style:
        x_values.append(pd.to_numeric(uploaded_points["SectionDistance_km"], errors="coerce").to_numpy(dtype=float))
    finite_x = np.concatenate(x_values)
    finite_x = finite_x[np.isfinite(finite_x)]
    x_min, x_max = float(finite_x.min()), float(finite_x.max())
    padding = max((x_max - x_min) * 0.04, 0.01)
    y_top = min(0.0, float(np.nanmin(yi)))
    y_bottom = float(display_depth_max) if display_depth_max is not None else float(np.nanmax(yi))
    return (x_min - padding, x_max + padding, y_top, y_bottom)


def add_section_range_columns(table, plotted_frame, bounds, rendered=True):
    """Classify point centres against initial bounds; absent plot rows stay blank. / 点の中心を初期表示範囲で分類し、図のない行は空欄にする。"""
    result = table.copy()
    result["Within plot range"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["Outside plot range reason"] = ""
    if not rendered or bounds is None or plotted_frame.empty:
        return result
    key = "_section_export_row_id"
    projected = plotted_frame.drop_duplicates(subset=[key]).set_index(key)
    x = pd.to_numeric(result[key].map(projected["SectionDistance_km"]), errors="coerce")
    depth = pd.to_numeric(result[key].map(projected["Depth_m"]), errors="coerce")
    eligible = result[key].isin(projected.index) & np.isfinite(x) & np.isfinite(depth)
    x_min, x_max, y_min, y_max = bounds
    outside_x = eligible & ((x < x_min) | (x > x_max))
    outside_depth = eligible & ((depth < y_min) | (depth > y_max))
    result.loc[eligible, "Within plot range"] = ~(outside_x | outside_depth)[eligible]
    result.loc[outside_x, "Outside plot range reason"] = "Outside displayed horizontal range"
    result.loc[outside_depth, "Outside plot range reason"] += np.where(
        outside_x[outside_depth], "; Outside displayed depth range", "Outside displayed depth range"
    )
    return result


def build_section_plot_export(section_data, uploaded_overlay, bounds=None):
    """Combine interpolation inputs and overlay-only points once per source row. / 補間入力と重ね描き専用点を元行ごとに一度だけ結合する。"""
    key = "_section_export_row_id"
    frames = [frame.copy() for frame in (section_data, uploaded_overlay) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    inputs = set(section_data[key]) if not section_data.empty else set()
    overlays = set(uploaded_overlay[key]) if not uploaded_overlay.empty else set()
    result = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates(subset=[key]).copy()
    result["Used in interpolation"] = result[key].isin(inputs)
    result["Shown as uploaded overlay"] = result[key].isin(overlays)
    if bounds is not None:
        result = add_section_range_columns(result, result, bounds)
    return result.drop(columns=[key])


def create_section_plot(
    z_grid,
    xi,
    yi,
    df_points,
    target_col,
    z_min,
    z_max,
    plot_type="color",
    bottom_profile=None,
    display_depth_max=None,
    xaxis_title="Distance along A-B (km)",
    hover_mode="ab",
    uploaded_points=None,
    uploaded_style=None,
    colorscale="Blues",
    colorbar_settings=None,
    legend_position="Above",
    figure_height=620,
    show_contour_labels=None,
    contour_spacing=0.0,
    mark_unavailable_bottom=False,
    bottom_label="Seafloor",
):
    # 断面のコンター図と測点、必要に応じて海底線・海底塗りつぶしを重ねる
    # Draw the section contours, sample markers, and optionally the seafloor line/fill.
    fig = go.Figure()
    top_margin = 70 if legend_position == "Above" else 40
    bottom_margin = 230 if legend_position == "Below" else 190
    plot_height = max(1, int(figure_height) - top_margin - bottom_margin)
    colorbar = dict(colorbar_settings or build_section_colorbar(
        target_col, z_min, z_max, 70, 20, 11, 5,
    ))
    # Keep the space below the axis constant when the figure height changes.
    # 図の高さを変えても横軸下の間隔を一定にする。
    colorbar["y"] = -130.0 / plot_height
    parameter_label = colorbar.get("title", {}).get("text", target_col)
    contour_levels = section_contour_settings(z_min, z_max, target_col, contour_spacing)
    if show_contour_labels is None:
        show_contour_labels = plot_type == "line"

    contour_kwargs = dict(
        z=z_grid,
        x=xi,
        y=yi,
        zmin=z_min,
        zmax=z_max,
        connectgaps=False,
        showlegend=False,
        name=parameter_label,
        hovertemplate=(f"{xaxis_title}: %{{x:.2f}}<br>Depth (m): %{{y:.1f}}<br>"
                       f"{parameter_label}: %{{z:.3f}}<extra></extra>"),
        colorbar=colorbar,
    )

    if plot_type == "color":
        # カラー断面表示
        # Filled color section.
        fig.add_trace(
            go.Contour(
                **contour_kwargs,
                colorscale=colorscale,
                autocontour=False,
                contours=dict(showlabels=show_contour_labels, coloring="heatmap", **contour_levels),
                line_width=0,
            )
        )
    else:
        # 等値線のみの表示
        # Contour-line-only display.
        fig.add_trace(
            go.Contour(
                **contour_kwargs,
                colorscale=colorscale,
                autocontour=False,
                contours=dict(
                    coloring="none",
                    showlabels=show_contour_labels,
                    labelfont=dict(size=12, color="black"),
                    **contour_levels,
                ),
            )
        )

    # 同一測点（同じ経度・緯度）を結ぶ薄い鉛直線を1トレースにまとめて追加し、
    # 実際のCTDキャスト等のプロファイル形状を見やすくする。
    # Add thin vertical lines connecting samples from the same station
    # (same lon/lat) as a single combined trace, so the underlying cast
    # profiles remain visible without adding one trace per station.
    profile_trace = build_station_profile_trace(df_points)
    if profile_trace is not None:
        fig.add_trace(profile_trace)

    fig.add_trace(
        go.Scatter(
            x=df_points["SectionDistance_km"],
            y=df_points["Depth_m"],
            mode="markers",
            marker=dict(size=6, color="black", opacity=0.65),
            name="Samples",
            customdata=np.column_stack([
                df_points["Longitude_degE"],
                df_points["Latitude_degN"],
                df_points.get("CrossTrack_km", pd.Series(np.zeros(len(df_points)))),
            ]),
            hovertemplate=(
                "Along: %{x:.2f}<br>"
                "Depth: %{y:.1f} m<br>"
                "Lon: %{customdata[0]:.4f}<br>"
                "Lat: %{customdata[1]:.4f}<br>"
                + ("Offset: %{customdata[2]:.2f} km<br>" if hover_mode == "ab" else "")
                + "<extra></extra>"
            ),
        )
    )

    uploaded_trace = None
    if uploaded_points is not None and not uploaded_points.empty and uploaded_style:
        marker_size = max(6.0, np.sqrt(float(uploaded_style["size"])))
        marker = {
            "size": marker_size,
            "symbol": PLOTLY_MARKER_SYMBOLS.get(
                uploaded_style["marker"], "diamond"
            ),
            "opacity": float(uploaded_style["alpha"]),
            "line": {
                "color": uploaded_style["outline_color"],
                "width": float(uploaded_style["outline_width"]),
            },
        }
        # Section sample markers use a fixed reference style.
        # 断面の同梱試料マーカーと同じ表示にする。
        if uploaded_style.get("match_reference", False):
            marker = {"size": 6, "color": "black", "opacity": 0.65}
        elif uploaded_style["color_mode"] == "Use current colorbar when possible":
            marker.update(
                color=uploaded_points[target_col],
                colorscale=colorscale,
                cmin=z_min,
                cmax=z_max,
                showscale=False,
            )
        else:
            marker["color"] = uploaded_style["color"]

        uploaded_trace = go.Scatter(
            x=uploaded_points["SectionDistance_km"],
            y=uploaded_points["Depth_m"],
            mode="markers",
            marker=marker,
            name="Uploaded data",
            customdata=np.column_stack([
                uploaded_points["Longitude_degE"],
                uploaded_points["Latitude_degN"],
                uploaded_points.get(
                    "CrossTrack_km",
                    pd.Series(np.zeros(len(uploaded_points))),
                ),
            ]),
            hovertemplate=(
                "Uploaded data<br>"
                "Along: %{x:.2f}<br>"
                "Depth: %{y:.1f} m<br>"
                "Lon: %{customdata[0]:.4f}<br>"
                "Lat: %{customdata[1]:.4f}<br>"
                + (
                    "Offset: %{customdata[2]:.2f} km<br>"
                    if hover_mode == "ab"
                    else ""
                )
                + "<extra></extra>"
            ),
        )

    # 海面付近を 0 m に合わせ、必要に応じて海底塗りつぶし分だけ描画下端を伸ばす
    # Anchor the top near 0 m and extend the lower limit when a seafloor fill is drawn.
    y_top = min(0.0, float(np.nanmin(yi)))
    y_bottom = float(display_depth_max) if display_depth_max is not None else float(np.nanmax(yi))

    xi = np.asarray(xi, dtype=float)
    bottom_values = (np.full(len(xi), np.nan) if bottom_profile is None
                     else np.asarray(bottom_profile, dtype=float))
    valid = np.isfinite(bottom_values)
    show_bottom_gaps = bottom_profile is not None or mark_unavailable_bottom
    # Cell boundaries match the columns used by the bottom mask.
    # 海底マスクと同じ格子列の境界を使う。
    edges = np.concatenate(([xi[0]], (xi[:-1] + xi[1:]) / 2.0, [xi[-1]]))
    if show_bottom_gaps:
        missing = ~valid
        transitions = np.diff(np.r_[False, missing, False].astype(int))
        for index, (start, end) in enumerate(zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))):
            fig.add_shape(type="rect", xref="x", yref="paper", x0=edges[start], x1=edges[end],
                          y0=0, y1=1, line_width=0, fillcolor="rgba(255, 180, 0, 0.18)", layer="above", name="Seafloor unavailable", legendgroup="seafloor_unavailable",
                          showlegend=index == 0)

    if bottom_profile is not None and valid.any():
        clipped_bottom = np.minimum(bottom_values, y_bottom)

        # 海底線そのもの
        # Seafloor line itself.
        fig.add_trace(
            go.Scatter(
                x=xi,
                y=clipped_bottom,
                mode="lines",
                connectgaps=False,
                line=dict(color="#4a4036", width=2),
                name=bottom_label,
            )
        )

        # 海底下を茶色で塗りつぶし、断面として見やすくする
        # Fill the subsurface area with brown shading for easier section interpretation.
        # Each finite run is a separate polygon so missing columns are not bridged.
        # 欠損列をまたがないよう、有効区間ごとに塗りつぶす。
        transitions = np.diff(np.r_[False, valid, False].astype(int))
        fill_x, fill_y = [], []
        for start, end in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
            xs = xi[start:end].tolist()
            ys = clipped_bottom[start:end].tolist()
            fill_x.extend([edges[start], *xs, edges[end], edges[end], edges[start], None])
            fill_y.extend([ys[0], *ys, ys[-1], y_bottom, y_bottom, None])
        fig.add_trace(
            go.Scatter(
                x=fill_x,
                y=fill_y,
                mode="lines",
                line=dict(color="rgba(0,0,0,0)"),
                fill="toself",
                fillcolor="rgba(110, 102, 89, 0.65)",
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if uploaded_trace is not None:
        fig.add_trace(uploaded_trace)

    # Outside legends use horizontal rows; inside legends stay within the plot.
    # 図外は横並び、図内は四隅に配置する。
    legend_locations = {
        "Above": dict(x=0.5, y=1 + 28.0 / plot_height, xanchor="center", yanchor="bottom", orientation="h"),
        "Below": dict(x=0.5, y=-185.0 / plot_height, xanchor="center", yanchor="top", orientation="h"),
        "Upper left": dict(x=0.06, y=0.94, xanchor="left", yanchor="top"),
        "Upper right": dict(x=0.94, y=0.94, xanchor="right", yanchor="top"),
        "Lower left": dict(x=0.06, y=0.06, xanchor="left", yanchor="bottom"),
        "Lower right": dict(x=0.94, y=0.06, xanchor="right", yanchor="bottom"),
        "None": {},
    }
    legend = dict(font=dict(family="Arial, sans-serif", size=10), **legend_locations[legend_position])
    # Freeze the horizontal extent across legend toggles, including overlay points.
    # 凡例で点を切り替えても横軸範囲が変わらないようにする。
    x_min, x_max, _, _ = section_plot_bounds(xi, yi, df_points, uploaded_points, uploaded_style, display_depth_max)
    fig.update_layout(
        xaxis_title=xaxis_title,
        xaxis=dict(title_standoff=18, range=[x_min, x_max]),
        yaxis_title="Depth (m)",
        # Keep the specified inverted depth range when traces are toggled.
        # 凡例で点を切り替えても水深の表示範囲を固定する。
        yaxis=dict(autorange=False, range=[y_bottom, y_top]),
        height=int(figure_height),
        # Leave room for the legend and for the colorbar below the x-axis title.
        # 凡例と横軸名の下にあるカラーバーのために余白を確保する。
        margin=dict(l=50, r=40, b=bottom_margin, t=top_margin),
        legend=legend,
        showlegend=legend_position != "None",
    )
    if plot_type == "line":
        # Line-only plots have no colorbar, so identify the contoured parameter.
        # カラーバーのない等値線図にも描画項目名を表示する。
        fig.add_annotation(x=0.5, y=-105.0 / plot_height, xref="paper", yref="paper",
                           text=parameter_label, showarrow=False, xanchor="center", yanchor="top")
    return fig


# =============================================================================
# Sampling-location map / 採取地点の地図
# =============================================================================
def create_station_map(
    df_points,
    section_vertices,
    sample_name="Samples in corridor",
    line_name="A-B Section",
    df_background=None,
    background_name="Filtered stations",
    max_background_points=None,
    max_foreground_points=None,
    map_mode="Standard",
    show_corridor=False,
    corridor_km=None,
):
    # 測点と A-B 線を同じ地図上に描き、どの観測点が断面に使われたか確認できるようにする
    # Plot samples and the A-B line together so the user can verify which points feed the section.
    fig = go.Figure()
    df_points = valid_map_coordinates(df_points)
    if df_background is not None:
        df_background = valid_map_coordinates(df_background)

    if df_background is not None and not df_background.empty:
        background_points = maybe_sample_points(df_background, max_background_points)
        fig.add_trace(
            go.Scattermapbox(
                lat=background_points["Latitude_degN"],
                lon=background_points["Longitude_degE"],
                mode="markers",
                marker=go.scattermapbox.Marker(size=6, color="lightgray", opacity=0.35),
                text=background_points["Station"] if "Station" in background_points.columns else "",
                name=background_name,
            )
        )

    if show_corridor and corridor_km is not None:
        # 描画順: 背景測点 → corridor帯 → corridor内測点 → 赤い測線 → A/Bマーカー。
        # 帯を先に描くことで、後から描く測点・測線を覆い隠さない。
        # Draw order: background points -> corridor band -> in-corridor
        # points -> red section line -> A/B markers, so the band never
        # covers the points or line drawn after it.
        corridor_trace = build_corridor_band_trace(section_vertices, corridor_km)
        if corridor_trace is not None:
            fig.add_trace(corridor_trace)

    if not df_points.empty:
        map_points = maybe_sample_points(df_points, max_foreground_points)
        fig.add_trace(
            go.Scattermapbox(
                lat=map_points["Latitude_degN"],
                lon=map_points["Longitude_degE"],
                mode="markers",
                marker=go.scattermapbox.Marker(size=9, color="blue", opacity=0.8),
                text=map_points["Station"] if "Station" in map_points.columns else "",
                name=sample_name,
            )
        )

    line_lon, line_lat = densify_section_line(section_vertices)
    fig.add_trace(
        go.Scattermapbox(
            lon=line_lon,
            lat=line_lat,
            mode="lines",
            line=dict(width=3, color="red"),
            name=line_name,
        )
    )

    fig.add_trace(
        go.Scattermapbox(
            lon=[section_vertices[0][1], section_vertices[-1][1]],
            lat=[section_vertices[0][0], section_vertices[-1][0]],
            mode="markers+text",
            marker=go.scattermapbox.Marker(size=12, color=["orange", "green"]),
            text=["A", "B"],
            textposition="top right",
            name="Section endpoints",
        )
    )

    lats = [lat for lat, _ in section_vertices]
    lons = np.degrees(np.unwrap(np.radians([lon for _, lon in section_vertices])))
    center_lat = float(np.mean(lats))
    center_lon = float(np.mean(lons))
    lon_span = max(lons) - min(lons)
    lat_span = max(lats) - min(lats)
    span = max(lon_span, lat_span, 0.2)
    zoom = 7 if span < 0.5 else 6 if span < 1.5 else 5 if span < 4 else 4

    fig.update_layout(
        mapbox=dict(
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        showlegend=True,
        dragmode="pan",
    )
    # 共通地図レイアウトを使い、他ページと同じ全幅・凡例表示にそろえる。
    # Use the shared layout so this map matches the other full-width map pages.
    fig = envgeo_utils.apply_standard_map_layout(fig, height=480)
    fig = envgeo_utils.apply_map_style(fig, map_mode)
    envgeo_utils.add_coastline_overlay(fig)
    _eff_53_fn, _ = envgeo_utils.resolve_map_mode(map_mode)
    if _eff_53_fn == "Coastline (offline)":
        envgeo_utils.add_graticule_overlay(fig)
    return fig


# =============================================================================
# Axis-based section inputs / 軸を使う断面の入力データ
# =============================================================================
def section_month_mask(frame):
    # Treat invalid months as unknown for both bundled and uploaded data.
    # 不正な月も、同梱・アップロードともに月不明として扱う。
    month = pd.to_numeric(frame.get("Month", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    return month.isna() | ~month.between(1, 12)


def prepare_axis_section(df_f, target_col, x_axis_option, distance_origin_df=None):
    # 元コード互換の Axis-based モード用に、選択軸を断面の x 軸へ整形する
    # Prepare the original axis-based section mode by turning the selected axis into the section x-axis.
    df_axis = df_f.copy()
    if df_axis.empty:
        df_axis["SectionDistance_km"] = pd.Series(dtype=float)
        return df_axis, 0.0
    if x_axis_option == "Distance_km":
        # 元コード同様、左下側の基準点から近似距離を計算する
        # Keep the reference-data origin when uploaded rows are included.
        origin_df = distance_origin_df if distance_origin_df is not None else df_axis
        origin_df = origin_df.dropna(
            subset=["Latitude_degN", "Longitude_degE"]
        ).sort_values(["Latitude_degN", "Longitude_degE"])
        if origin_df.empty:
            return pd.DataFrame(), 0.0
        b_lat = origin_df.iloc[0]["Latitude_degN"]
        b_lon = origin_df.iloc[0]["Longitude_degE"]
        df_axis["Distance_km"] = np.sqrt(
            ((df_axis["Latitude_degN"] - b_lat) * 111.1) ** 2
            + ((df_axis["Longitude_degE"] - b_lon) * 111.1 * np.cos(np.radians(b_lat))) ** 2
        )

    df_plot = df_axis.dropna(subset=[x_axis_option, "Depth_m", target_col]).copy()
    if df_plot.empty:
        return df_plot, 0.0

    df_plot["SectionDistance_km"] = df_plot[x_axis_option].astype(float)
    df_plot["CrossTrack_km"] = 0.0
    length = float(df_plot["SectionDistance_km"].max() - df_plot["SectionDistance_km"].min())
    return df_plot, length


def prepare_uploaded_axis_section(
    uploaded_df,
    target_col,
    x_axis_option,
    reference_df,
):
    """Place uploaded samples on the same axis coordinates as reference data."""
    required = {"Longitude_degE", "Latitude_degN", "Depth_m", target_col}
    if uploaded_df.empty or not required.issubset(uploaded_df.columns):
        return pd.DataFrame()

    uploaded_axis = uploaded_df.copy()
    numeric_columns = list(required)
    for column in numeric_columns:
        uploaded_axis[column] = pd.to_numeric(
            uploaded_axis[column], errors="coerce"
        )
    uploaded_axis = uploaded_axis.dropna(subset=numeric_columns)
    if uploaded_axis.empty:
        return uploaded_axis

    if x_axis_option == "Distance_km":
        reference_coords = reference_df.dropna(
            subset=["Longitude_degE", "Latitude_degN"]
        ).sort_values(["Latitude_degN", "Longitude_degE"])
        if reference_coords.empty:
            return pd.DataFrame()
        origin = reference_coords.iloc[0]
        origin_lat = float(origin["Latitude_degN"])
        origin_lon = float(origin["Longitude_degE"])
        uploaded_axis["Distance_km"] = np.sqrt(
            ((uploaded_axis["Latitude_degN"] - origin_lat) * 111.1) ** 2
            + (
                (uploaded_axis["Longitude_degE"] - origin_lon)
                * 111.1
                * np.cos(np.radians(origin_lat))
            )
            ** 2
        )

    uploaded_axis["SectionDistance_km"] = uploaded_axis[x_axis_option].astype(
        float
    )
    uploaded_axis["CrossTrack_km"] = 0.0
    return uploaded_axis


def preview_restore_section(saved, bundled, uploaded, source, bathy_file):
    """Check the saved section and dynamic input bounds before applying anything.

    保存条件の測線と動的な入力範囲を、設定の適用前に確認する。
    """
    reason, reference, user = envgeo_vertical_section_settings.preview_saved_filter_rows(
        saved, bundled, uploaded, source=source, bathymetry_file=bathy_file, gebco_path=DEFAULT_GEBCO_PATH)
    if reason:
        return reason
    display, geometry = saved['display'], saved['section']
    target = display['target']
    filtered = pd.concat([reference, user], ignore_index=True, sort=False)
    required = ['Longitude_degE', 'Latitude_degN', 'Depth_m', target]

    def eligible(frame):
        frame = frame.copy()
        if not display['include_unknown_month']:
            frame = frame.loc[~section_month_mask(frame)].copy()
        for column in required:
            if column not in frame:
                frame[column] = np.nan
            frame[column] = pd.to_numeric(frame[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        return frame.dropna(subset=required).loc[lambda f: f['Latitude_degN'].between(-90, 90)]

    ref_valid, upload_valid = eligible(reference), eligible(user)
    inputs = pd.concat([ref_valid, upload_valid], ignore_index=True, sort=False) if display['include_uploaded_interpolation'] else ref_valid
    vertices = geometry.get('vertices')
    if geometry['mode'] == 'A-B section':
        section, length, _ = project_points_to_polyline(inputs, vertices, display['corridor_km'])
        overlay, _, _ = project_points_to_polyline(upload_valid, vertices, display['corridor_km'])
    else:
        section, length = prepare_axis_section(inputs, target, geometry['axis'], distance_origin_df=filtered)
        overlay = prepare_uploaded_axis_section(upload_valid, target, geometry['axis'], filtered)
    if len(section) <= 5 or len(section) > display['max_rows']:
        return 'The saved section cannot be plotted with the selected data and row limit. Settings were not applied.'
    bathy = saved['bathymetry']
    source_name = bathy.get('source', BATHY_SOURCE_GEBCO)
    loaded = None
    if bathy['show'] and geometry['mode'] == 'A-B section' and source_name == BATHY_SOURCE_UPLOAD:
        loaded, error = load_bathymetry_table(bathy_file)
        if error:
            return 'The bathymetry file could not be read. Settings were not applied.'
    limit = estimate_plot_depth_slider_max(section, geometry['mode'], source_name, vertices, length, display['corridor_km'], loaded)
    limit = max(10.0, include_overlay_depth_in_limit(limit, overlay))
    if display['max_depth'] > limit:
        return 'The saved plotting depth is outside the available range. Settings were not applied.'
    values = section[target].dropna()
    defaults = {'d18O': (-5., 2.), 'dD': (-200., 100.), 'd-excess': (-30., 40.),
                'Salinity': (0., 42.), 'Temperature_degC': (-5., 40.)}
    low, high = defaults[target]
    low, high = min(low, float(values.min())), max(high, float(values.max()))
    if display['color_range'][0] < low or display['color_range'][1] > high:
        return 'The saved color range is outside the available range. Settings were not applied.'
    return None


def apply_pending_section_settings():
    """Apply a validated JSON snapshot when loading it or returning to the page.

    JSON読込時とページ復帰時に、検証済みの設定一式を反映する。
    """
    state = st.session_state
    saved = state.pop('vertical_section_pending_settings', None)
    if saved is None:
        if 'vertical_section_data_source' in state:
            return
        saved = state.get('vertical_section_restored_snapshot')
        if saved is None:
            return
        try:
            bundled = envgeo_utils.load_isotope_data(saved['source'])
        except Exception:
            bundled = None
        reason = envgeo_vertical_section_settings.check_inputs(
            saved, bundled, envgeo_utils.get_uploaded_data(), source=saved['source'],
            bathymetry_file=state.get('vertical_section_saved_bathy_file'), gebco_path=DEFAULT_GEBCO_PATH,
        )
        if reason:
            clear_restored_section_settings()
            st.warning(reason)
            return
    state['vertical_section_restored_snapshot'] = saved
    d, geometry, bathy = saved['display'], saved['section'], saved['bathymetry']
    state['vertical_section_data_source'] = saved['source']
    state['vertical_section_restored_filters'] = saved['filters']
    state['vertical_section_restored_source'] = saved['source']
    generation = state.get('vertical_section_restore_generation', 0) + 1
    state['vertical_section_restore_generation'] = generation
    # A fresh widget ID keeps the browser's previous slider value out of the restore.
    # 復元時はスライダーのIDを変え、ブラウザに残った前の値の再送を防ぐ。
    state[f'vertical_section_corridor::{generation}'] = d['corridor_km']
    fields = {'target': 'target_parameter', 'max_rows': 'max_rows',
              'include_unknown_month': 'include_unknown_month', 'include_uploaded_interpolation': 'include_uploaded_interpolation',
              'map_style': 'map_style', 'figure_height': 'figure_height', 'legend_position': 'legend_position',
              'isotope_style': 'isotope_label_style', 'show_color_labels': 'color_contour_labels',
              'show_line_labels': 'line_contour_labels', 'reverse_colormap': 'reverse_colormap',
              'colorbar_thickness': 'colorbar_thickness', 'colorbar_length': 'colorbar_length',
              'colorbar_font_size': 'colorbar_font_size', 'colorbar_tick_count': 'colorbar_tick_count',
              'show_corridor': 'show_corridor', 'resolution': 'resolution',
              'smoothing': 'smoothing', 'max_depth': 'plot_depth'}
    for field, suffix in fields.items():
        state[f'vertical_section_{suffix}'] = d[field]
    state['vertical_section_section_mode'] = geometry['mode']
    if geometry['mode'] == 'Axis-based':
        state['vertical_section_axis'] = geometry['axis']
    elif geometry['input'] == 'Manual':
        state['vertical_section_prefer_manual'] = True
        state['vertical_section_endpoint_mode'] = 'Manual'
        state['vertical_section_active_drawn_line'] = False
        for key, value in zip(('a_lat', 'a_lon', 'b_lat', 'b_lon'), (*geometry['vertices'][0], *geometry['vertices'][1])):
            state[f'vertical_section_{key}'] = value
        state['vertical_section_manual_line_seed'] = [geometry['vertices'][0], geometry['vertices'][1]]
    else:
        state['vertical_section_prefer_manual'] = False
        state['vertical_section_endpoint_mode'] = 'Draw on map'
        state['vertical_section_active_drawn_line'] = True
        state['v003_submitted_section_vertices'] = geometry['vertices']
        state.pop('vertical_section_manual_line_seed', None)
    state['vertical_section_show_seafloor'] = bathy['show']
    if bathy['show']:
        # Remount with the restored defaults so the browser displays them too.
        # 部品を復元値で再生成し、ブラウザの表示も一致させる。
        state.pop('vertical_section_bathy_source', None)
        state['vertical_section_saved_bathy_source'] = bathy['source']
        state['vertical_section_reuse_bathy_file'] = bathy['source'] == BATHY_SOURCE_UPLOAD
    state[f"vertical_section_colormap::{d['target']}"] = d['colormap']
    state[f"vertical_section_contour_spacing::{d['target']}"] = float(d['contour_interval'])
    state['vertical_section_pending_display'] = d
    if saved['upload'] is not None:
        for role, column in saved['upload']['mapping'].items():
            role = d['target'] if role == 'target' else role
            state[f'vertical_section_uploaded_column_{role}'] = column
        marker = {'match_reference': 'match_reference', 'color_mode': 'color_mode', 'color': 'marker_color',
                  'shape': 'marker_shape', 'size': 'marker_size', 'outline_width': 'outline_width',
                  'opacity': 'marker_opacity', 'outline_color': 'outline_color'}
        for field, suffix in marker.items():
            state[f'vertical_section_uploaded_{suffix}'] = saved['upload']['marker'][field]


def clear_restored_section_settings():
    """Clear restored filters and JSON without clearing uploaded data.

    アップロードデータを残し、復元フィルターとJSONを解除する。
    """
    for key in list(st.session_state):
        if key.startswith('vertical_section_restore::'):
            st.session_state.pop(key, None)
    for key in ('vertical_section_restored_filters', 'vertical_section_restored_source',
                'vertical_section_restore_generation', 'vertical_section_seen_json',
                'vertical_section_blocked_json', 'vertical_section_applied_json',
                'vertical_section_pending_settings', 'vertical_section_pending_display',
                'vertical_section_restored_snapshot'):
        st.session_state.pop(key, None)
    st.session_state['vertical_section_json_generation'] = st.session_state.get('vertical_section_json_generation', 0) + 1


def inspect_section_settings(bundled, uploaded, source):
    """Check JSON, inputs and dynamic bounds before scheduling restoration.

    JSON・入力・動的な範囲を確認してから復元を予約する。
    """
    key = f"vertical_section_settings_inspection::{st.session_state.get('vertical_section_json_generation', 0)}"
    with st.expander('Restore vertical section settings (JSON)', expanded=st.session_state.get(key) is not None):
        st.caption('First load the original observation data. For a bathymetry file, enable Show seafloor in Figure controls and select Bathymetry source → Upload bathymetry CSV/Excel. If the inputs match, the saved settings are applied once.')
        selected = st.file_uploader('Saved vertical section settings', type=['json'], key=key)
        if selected is None:
            for name in ('vertical_section_seen_json', 'vertical_section_blocked_json', 'vertical_section_applied_json'):
                st.session_state.pop(name, None)
        else:
            token = None
            try:
                raw = selected.getvalue()
                if len(raw) > 1_000_000:
                    raise ValueError('The settings file is too large.')
                token = (str(getattr(selected, 'file_id', '')), sha256(raw).hexdigest())
                if st.session_state.get('vertical_section_seen_json') != token:
                    st.session_state['vertical_section_seen_json'] = token
                    st.session_state.pop('vertical_section_blocked_json', None)
                def reject_constant(_value):
                    raise ValueError('Non-finite values are not allowed.')
                saved = envgeo_vertical_section_settings.validate(json.loads(raw.decode('utf-8'), parse_constant=reject_constant))
                bathy_file = st.session_state.get('vertical_section_saved_bathy_file')
                # The active uploader reflects this interaction before the figure controls run.
                # 図の設定欄より先に実行されるため、表示中の選択状態を優先する。
                if (st.session_state.get('vertical_section_show_seafloor', True)
                        and st.session_state.get('vertical_section_bathy_source') == BATHY_SOURCE_UPLOAD
                        and 'vertical_section_bathy_upload' in st.session_state):
                    current_bathy = st.session_state['vertical_section_bathy_upload']
                    if current_bathy is not None or not st.session_state.get('vertical_section_reuse_bathy_file'):
                        bathy_file = current_bathy
                # Check the saved source before changing the visible selection.
                # 画面の選択を変える前に、保存時のデータを読み込んで照合する。
                try:
                    saved_bundled = bundled if saved['source'] == source else envgeo_utils.load_isotope_data(saved['source'])
                except Exception:
                    saved_bundled = None
                reason = preview_restore_section(saved, saved_bundled, uploaded, saved['source'], bathy_file)
                if reason:
                    st.session_state['vertical_section_blocked_json'] = token
                    st.warning(reason)
                elif st.session_state.get('vertical_section_blocked_json') == token:
                    st.info('Remove the selected JSON and select it again to restore its settings.')
                elif st.session_state.get('vertical_section_applied_json') != token:
                    st.session_state['vertical_section_applied_json'] = token
                    st.session_state['vertical_section_pending_settings'] = saved
                    st.rerun()
                else:
                    st.success('The saved input data match. Settings were applied once on this visit.  '
                               'Returning to this page reapplies the saved settings.')
                if not reason:
                    status = envgeo_settings_compat.app_version_status(saved.get('app_version'), envgeo_utils.APP_VERSION)
                    saved_code = saved.get('code_sha256')
                    current_code = envgeo_vertical_section_settings.code_fingerprints() if saved_code is not None else None
                    if status == 'different' or (saved_code is not None and current_code is not None and saved_code != current_code):
                        st.warning('The app version or code differs from the saved settings. The resulting figure may differ.')
                    if status == 'missing' or saved_code is None or current_code is None:
                        st.info('App version or code information is unavailable; reproducibility cannot be checked fully.')
            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError, KeyError) as exc:
                if token is not None:
                    st.session_state['vertical_section_blocked_json'] = token
                st.error(f'Cannot read settings: {exc} Settings were not applied.')
        if st.session_state.get('vertical_section_restored_filters') is not None:
            st.button('Clear restored filters and selected JSON', key='vertical_section_clear_settings', on_click=clear_restored_section_settings)


def main():
    # Main app body: filters, section settings, interpolation, and map visualization.
    # アプリ本体：フィルター、断面条件、補間、地図表示を順に扱う。
    st.markdown('<style>[data-testid="stElementToolbar"] button[aria-label="Download as CSV"] '
                '{ display: none !important; }</style>', unsafe_allow_html=True)
    version = envgeo_utils.APP_VERSION
    export_revision = st.session_state.get(SECTION_EXPORT_REVISION, 0) + 1
    st.session_state[SECTION_EXPORT_REVISION] = export_revision
    # Streamlit keeps stale elements visible until a rerun has completed.
    st.html("""
        <style>
        [data-testid="stApp"][data-test-script-state]:not([data-test-script-state="notRunning"])
            .st-key-vertical_section_zip_download,
        [data-stale="true"] .st-key-vertical_section_zip_download,
        .st-key-vertical_section_zip_download[data-stale="true"] {
            display: none !important;
        }
        </style>
    """)
    apply_pending_section_settings()
    envgeo_utils.page_heading('Vertical Section Visualizer', version)
    st.caption("Interpret interpolated sections in light of sample locations, data coverage, and the selected settings.")

    ref_data_source = st.radio(
        "Select Data Source:",
        envgeo_utils.DATA_SOURCES,
        **select_default('vertical_section_data_source', 0, envgeo_utils.DATA_SOURCES),
        key='vertical_section_data_source',
        horizontal=True,
    )
    if st.session_state.get('vertical_section_restored_source') not in (None, ref_data_source):
        if st.session_state.get('vertical_section_seen_json') is not None:
            st.session_state['vertical_section_blocked_json'] = st.session_state['vertical_section_seen_json']
        for key in ('vertical_section_restored_filters', 'vertical_section_restored_source',
                    'vertical_section_restore_generation', 'vertical_section_restored_snapshot'):
            st.session_state.pop(key, None)
        st.info('The data source changed, so restored filters were cleared. Remove and reselect the JSON to restore it again.')
    try:
        df_raw = envgeo_utils.load_isotope_data(ref_data_source)
    except Exception as exc:
        st.error(f"Data loading error: {exc}")
        return

    target_state_key = "vertical_section_target_parameter"
    target_col = st.session_state.get(target_state_key, "d18O")
    # Read the map style before section controls so offline mode is handled.
    # 測線設定より先に地図スタイルを読み、オフライン表示に対応する。
    section_mode_key = "vertical_section_section_mode"
    section_mode = st.session_state.get(section_mode_key, "A-B section")
    _max_rows_key = "vertical_section_max_rows"
    _eff_53_early, _ = envgeo_utils.resolve_map_mode(
        st.session_state.get(
            "vertical_section_map_style",
            MAP_MODE_OPTIONS[envgeo_utils.MAP_MODE_DEFAULT_INDEX],
        )
    )
    # map_mode is set by the shared Map controls widget below (before the A-B selector).
    # A-B 入力前に配置した共通 Map controls widget が map_mode を設定する。
    embedded_in_integrated = (
        st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY)
        == "53_Vertical_Section_Visualizer.py"
    )
    restore_slot = st.sidebar.empty() if not embedded_in_integrated else None
    upload_controls = envgeo_user_data.sidebar_uploaded_data("vertical_section", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "vertical_section",
            "The vertical-section overlay requires longitude, latitude, depth, "
            f"and the selected target parameter ({target_col}).",
            clear_with_callback=True,
            container=upload_controls,
        )
    uploaded_original = uploaded_df.copy()
    if not embedded_in_integrated:
        with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="vertical_section_load_settings"):
            inspect_section_settings(df_raw, uploaded_original, ref_data_source)
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {
            "Longitude (Longitude_degE)": "Longitude_degE",
            "Latitude (Latitude_degN)": "Latitude_degN",
            "Depth (Depth_m)": "Depth_m",
            f"Target parameter ({target_col})": target_col,
        },
        "vertical_section",
        container=upload_controls,
    )
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "vertical_section",
        enable_reference_match=True,
        container=upload_controls,
    )

    # Use the same filtering form, selection widgets, and summary layout as the
    # other main visualization pages.
    # 他の主要可視化ページと同じフォーム・選択UI・統計表示を使う。
    filter_source_df = pd.concat(
        [df_raw.copy(), uploaded_df.copy()],
        ignore_index=True,
        sort=False,
    )
    filter_result = envgeo_utils.sidebar_filter_and_display(
        filter_source_df,
        ref_data_source,
        envgeo_utils.data_source_ENVGEO,
        envgeo_utils.data_source_AROUND_JAPAN,
        uploaded_df=uploaded_df,
        uploaded_filter_key="vertical_section",
        uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
        prepared_downloads=True,
        restored_filters=st.session_state.get('vertical_section_restored_filters'),
        restore_prefix=(f"vertical_section_restore::{st.session_state['vertical_section_restore_generation']}"
                        if 'vertical_section_restore_generation' in st.session_state else None),
    )
    df_f = filter_result[0]
    # Keep a stable, private row identifier through section projection.
    df_f = df_f.copy()
    df_f['_section_export_row_id'] = np.arange(len(df_f))
    uploaded_rows = df_f["Dataset"].eq(envgeo_utils.UPLOADED_DATA_LABEL)
    reference_df_f = df_f.loc[~uploaded_rows].copy()
    uploaded_df = df_f.loc[uploaded_rows].copy()
    # The shared form has already applied every selected filter to these rows.
    # 共通フォームにより、選択済みフィルターはこれらの行へすでに適用されている。
    uploaded_section_input_df = uploaded_df.copy()
    uploaded_selected = envgeo_utils.uploaded_dataset_selected("vertical_section")
    include_uploaded_in_section = False

    if not uploaded_df.empty:
        uploaded_quality_df = envgeo_utils.get_quality_rows(uploaded_df)
        with st.expander("Uploaded data quality check", expanded=False):
            envgeo_utils.render_quality_flag_criteria_note()
            st.write(f"Quality-flagged rows: {len(uploaded_quality_df):,} / {len(uploaded_df):,}")
            if uploaded_quality_df.empty:
                st.success("No uploaded rows triggered the current quality rules.")
            else:
                st.dataframe(envgeo_utils.arrow_display_dataframe(uploaded_quality_df), **envgeo_utils.stretch_width_kwargs(st.dataframe))

    # =============================================================================
    # Section defaults and sidebar controls / 測線初期値とサイドバー設定
    # =============================================================================
    # Compute default A–B vertices from filtered data or a geographic fallback.
    # フィルター後のデータからA–B端点の初期値を決め、空の場合は代替値を使う。
    required_section_columns = [
        "Longitude_degE", "Latitude_degN", "Depth_m", target_col,
    ]
    if not df_f.empty:
        section_geometry_df = reference_df_f if not reference_df_f.empty else df_f
        suggested_vertices = suggest_default_section_vertices(section_geometry_df)
        if suggested_vertices is None:
            default_a = section_geometry_df.sort_values(
                ["Longitude_degE", "Latitude_degN"]
            ).iloc[0]
            default_b = section_geometry_df.sort_values(
                ["Longitude_degE", "Latitude_degN"]
            ).iloc[-1]
        else:
            default_a = pd.Series(
                {
                    "Latitude_degN": float(suggested_vertices[0][0]),
                    "Longitude_degE": float(suggested_vertices[0][1]),
                }
            )
            default_b = pd.Series(
                {
                    "Latitude_degN": float(suggested_vertices[-1][0]),
                    "Longitude_degE": float(suggested_vertices[-1][1]),
                }
            )
    else:
        # Geographic fallback — used only to provide number_input defaults
        # before any data has loaded.  The early return below prevents the
        # section from ever being plotted in this state.
        default_a = pd.Series({"Latitude_degN": 35.0, "Longitude_degE": 130.0})
        default_b = pd.Series({"Latitude_degN": 40.0, "Longitude_degE": 140.0})
    section_vertices = None
    submitted_vertices_key = "v003_submitted_section_vertices"
    active_drawn_key = "vertical_section_active_drawn_line"
    manual_seed_key = "vertical_section_manual_line_seed"
    a_lat = a_lon = b_lat = b_lon = None
    section_ready_for_plot = True
    endpoint_mode = "Manual"  # default; overridden below for A-B section

    # Introduce the map workflow before its guidance and controls.
    # 測線地図の見出しを案内と設定より上に配置する。
    if section_mode == "A-B section":
        st.subheader("Section Selection Map")

    # Highlight the filter guidance directly before section controls.
    # 測線設定の直前に、事前フィルターの案内を強調する。
    st.markdown(":blue[**Before creating a section, use the filters to narrow the data by area, transect, and season or year.**]")
    # Share the same button styling with the figure controls.
    # 測線設定と図設定のボタンに同じ書式を適用する。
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
        .st-key-vertical_section_figure_controls [data-testid="stMarkdownContainer"] strong {
            font-weight: 700;
        }
    </style>""", unsafe_allow_html=True)
    # Place section definition immediately before the map used to select it.
    # 測線を指定する地図の直上に測線設定をまとめる。
    with st.popover(
        ":blue-background[**Section controls (click to open)**]",
        **envgeo_utils.stretch_width_kwargs(st.popover),
    ):
        st.markdown(envgeo_utils.AUTO_APPLY_NOTE)
        # Read the current mode before rendering its selector at the bottom.
        # 下部に表示する方式選択の現在値を先に使って入力欄を決める。
        x_axis_option = None
        # Pair section input with the plotting row limit.
        # 測線の入力方法と描画行数上限を横に並べる。
        input_col, row_limit_col = st.columns(2)
        with input_col:
            if section_mode == "Axis-based":
                x_axis_option = st.selectbox(
                    "X-axis for section", ["Longitude_degE", "Latitude_degN", "Distance_km"],
                    key="vertical_section_axis",
                )
            elif _eff_53_early == "Coastline (offline)":
                # Preserve the applied polyline until the user requests a manual line.
                # 確定済み折れ線は、手入力に切り替えるまで保持する。
                saved_line = st.session_state.get(submitted_vertices_key)
                if saved_line and st.session_state.get(active_drawn_key, False):
                    endpoint_mode = "Saved line"
                    st.info("Drawing an A–B line on the map is unavailable offline. The applied line is retained.")
                else:
                    endpoint_mode = "Manual"
                    st.info("Drawing an A–B line on the map is unavailable offline. Enter A and B coordinates manually.")
            else:
                # Explain endpoint order in the control help.
                # 端点の順序は設定のヘルプにまとめる。
                endpoint_mode = st.radio(
                    "A-B input", ["Manual", "Draw on map"],
                    **select_default('vertical_section_endpoint_mode',
                        0 if st.session_state.get("vertical_section_prefer_manual", False) else 1,
                        ["Manual", "Draw on map"]),
                    key="vertical_section_endpoint_mode",
                    horizontal=False,
                    help="For a drawn line, the first point becomes A and the last point becomes B.",
                )
                st.session_state["vertical_section_prefer_manual"] = endpoint_mode == "Manual"
                if endpoint_mode == "Manual":
                    st.session_state[active_drawn_key] = False

        if ref_data_source == envgeo_utils.data_source_ENVGEO:
            corridor_default = 30.0
        elif ref_data_source == envgeo_utils.data_source_AROUND_JAPAN:
            corridor_default = 100.0
        else:
            corridor_default = 150.0
        corridor_key = 'vertical_section_corridor'
        generation = st.session_state.get('vertical_section_restore_generation')
        if generation is not None:
            corridor_key = f'{corridor_key}::{generation}'
        corridor_km = st.slider(
            "Half-width of section corridor (km)", 1.0, 300.0, step=1.0,
            **widget_default(corridor_key, corridor_default), key=corridor_key,
        )
        # Pair independent display and missing-month options without changing defaults.
        # 表示と月欠損の設定を横に並べ、初期値は維持する。
        show_section_corridor = False
        display_col, month_col = st.columns(2)
        with display_col:
            if section_mode == "A-B section":
                show_section_corridor = st.checkbox(
                    "Show section corridor", **widget_default('vertical_section_show_corridor', True),
                    key='vertical_section_show_corridor',
                    help="Show the ±corridor half-width band around the A-B line on the Section Map below.",
                )
        with month_col:
            include_unknown_month = st.checkbox(
                "Include data with unknown month", **widget_default('vertical_section_include_unknown_month', True),
                help="Applies to reference and uploaded section data. Unknown years remain included.",
                key="vertical_section_include_unknown_month",
            )
        # This limit also controls whether the interactive selector can run.
        # 行数上限は測線選択地図の利用可否にも関わる。
        with row_limit_col:
            max_rows_for_section_plot = int(st.number_input(
                "Max valid rows for section plotting",
                min_value=100,
                max_value=MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP,
                **widget_default(_max_rows_key, DEFAULT_MAX_ROWS_FOR_SECTION_PLOT),
                step=100,
                key=_max_rows_key,
                help=(
                    "The valid-row limit for interactive map drawing (before the corridor) "
                    "and section interpolation (after the corridor). "
                    f"Capped at {MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP:,} "
                    "regardless of this setting, to keep interpolation "
                    "responsive on shared/Cloud environments."
                ),
            ))
        effective_max_rows_for_section_plot = resolve_section_row_limit(
            max_rows_for_section_plot
        )

        # Dataset selection and actual loaded rows are separate conditions.
        # データセットの選択と実際に読込済みの行を区別する。
        if uploaded_section_input_df.empty:
            st.caption("No uploaded rows are currently selected for the section.")
        else:
            include_uploaded_in_section = uploaded_selected and st.checkbox(
                "Include uploaded data in interpolation", **widget_default('vertical_section_include_uploaded_interpolation', True),
                key="vertical_section_include_uploaded_interpolation",
                help="When off, eligible uploaded points are shown on the section but do not affect interpolation. The unknown-month setting applies to both uses.",
            )

        # Keep the less-used axis-based option below the A-B default.
        # 標準のA-Bを上に置き、利用頻度の低い軸指定はその下に配置する。
        section_mode = st.radio(
            "Section mode", ["A-B section", "Axis-based"],
            **select_default(section_mode_key, 0, ["A-B section", "Axis-based"]),
            key=section_mode_key,
        )

    if section_mode == "Axis-based":
        st.markdown(":blue[Section mode: Axis-based]")

    # -------------------------------------------------------------------------
    # Empty-selection guard / 空の選択に対する保護
    # -------------------------------------------------------------------------
    # Sidebars must render first so that the page shows the filter controls and
    # an intelligible "No data" warning. The main-area content below is skipped
    # when there is nothing to plot.
    if df_f.empty:
        st.warning("No data remain after filtering.")
        return

    # =============================================================================
    # Section input and map controls / 断面入力と地図設定
    # =============================================================================
    # Prepare valid uploaded rows once.  These remain an overlay by default,
    # but can be explicitly included in the local section calculation below.
    # Keep all filtered rows for CSV; remove unknown months only from section inputs.
    # CSVには全行を残し、月不明の除外は断面入力のみに適用する。
    reference_section_input = reference_df_f
    uploaded_plot_input = uploaded_section_input_df
    if not include_unknown_month:
        reference_section_input = reference_df_f.loc[~section_month_mask(reference_df_f)]
        uploaded_plot_input = uploaded_section_input_df.loc[~section_month_mask(uploaded_section_input_df)]
    uploaded_section_source = pd.DataFrame()
    if set(required_section_columns).issubset(uploaded_plot_input.columns):
        uploaded_section_source = uploaded_plot_input.copy()
        for column in required_section_columns:
            uploaded_section_source[column] = pd.to_numeric(
                uploaded_section_source[column], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
        uploaded_section_source = uploaded_section_source.dropna(
            subset=required_section_columns
        )
        uploaded_section_source = uploaded_section_source.loc[uploaded_section_source["Latitude_degN"].between(-90, 90)]
        uploaded_section_source["SectionDataSource"] = "Uploaded"

    # Avoid extremely heavy section rendering on Streamlit Cloud when too many valid rows remain.
    # 有効行が多すぎる場合は、Streamlit Cloud上での極端な負荷を避ける。
    reference_section_input_valid = reference_section_input.copy()
    for column in required_section_columns:
        reference_section_input_valid[column] = pd.to_numeric(reference_section_input_valid[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    reference_section_source = reference_section_input_valid.dropna(
        subset=required_section_columns
    ).copy()
    reference_section_source = reference_section_source.loc[reference_section_source["Latitude_degN"].between(-90, 90)]
    reference_section_source["SectionDataSource"] = "Reference"
    if include_uploaded_in_section and not uploaded_section_source.empty:
        df_section_source = pd.concat(
            [reference_section_source, uploaded_section_source],
            ignore_index=True,
            sort=False,
        )
    else:
        df_section_source = reference_section_source

    # このフラグは「Draw on map」の対話地図（多数の CircleMarker 描画）を
    # 表示するかどうかだけをガードする。断面計算そのものは corridor 投影後
    # の実行数で別途ガードする（後述）。
    # This flag only guards whether to render the interactive "Draw on map"
    # widget (many CircleMarkers can be slow). The section calculation
    # itself is gated separately below, using the post-corridor row count.
    section_plot_allowed = len(df_section_source) <= max_rows_for_section_plot
    section_plot_blocked_message = (
        f"Interactive map drawing is disabled while more than {max_rows_for_section_plot} valid rows "
        f"remain after filtering. Current valid rows: {len(df_section_source)}. "
        f"Please narrow Dataset / Transect / Year / Month / Lat-Lon filters, or use Manual A-B input."
    )

    # -------------------------------------------------------------------------
    # Shared map controls / 共通地図設定
    # -------------------------------------------------------------------------
    # This single widget governs both the A-B offline preview map and the
    # Section Map below.  It must appear before the A-B selector so that
    # effective_mode can gate whether Folium or the Plotly preview is shown.
    # このウィジェット一つで A-B プレビュー地図と下部 Section Map の両方を制御する。
    # effective_mode の確定が A-B 入力の前に必要なため、A-B 入力より前に置く。
    with st.popover(
        "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        map_mode = st.radio(
            "Map style",
            MAP_MODE_OPTIONS,
            **select_default("vertical_section_map_style", envgeo_utils.MAP_MODE_DEFAULT_INDEX, MAP_MODE_OPTIONS),
            horizontal=True,
            key="vertical_section_map_style",
            help=getattr(
                envgeo_utils,
                "MAP_STYLE_HELP_TEXT",
                "Choose the background map style.",
            ),
        )
    _eff_53 = envgeo_utils.display_effective_map_style(map_mode)

    # Keep manual coordinates visible next to the preview map, outside the popover.
    # 手入力の座標欄をポップオーバー外へ出し、地図と同時に確認できるようにする。
    if section_mode == "A-B section":
        if endpoint_mode == "Saved line":
            section_vertices = normalize_section_vertices(st.session_state[submitted_vertices_key])
            a_lat, a_lon = section_vertices[0]
            b_lat, b_lon = section_vertices[-1]
            st.caption(f"Using the applied line ({len(section_vertices)} vertices).")
            if st.button("Switch to manual straight line", key="vertical_section_switch_manual"):
                st.session_state[manual_seed_key] = [section_vertices[0], section_vertices[-1]]
                for key, value in zip(('a_lat', 'a_lon', 'b_lat', 'b_lon'), (*section_vertices[0], *section_vertices[-1])):
                    st.session_state[f'vertical_section_{key}'] = value
                st.session_state[active_drawn_key] = False
                st.session_state["vertical_section_prefer_manual"] = True
                st.session_state["vertical_section_endpoint_mode"] = "Manual"
                st.rerun()
        elif endpoint_mode == "Manual":
            manual_seed = st.session_state.get(manual_seed_key)
            if manual_seed:
                default_a = pd.Series({"Latitude_degN": manual_seed[0][0], "Longitude_degE": manual_seed[0][1]})
                default_b = pd.Series({"Latitude_degN": manual_seed[-1][0], "Longitude_degE": manual_seed[-1][1]})
            st.caption("Section endpoints")
            col_a, col_b = st.columns(2)
            with col_a:
                a_lat = st.number_input("A lat", **widget_default('vertical_section_a_lat', float(default_a["Latitude_degN"])), key='vertical_section_a_lat', format="%.4f")
                a_lon = st.number_input("A lon", **widget_default('vertical_section_a_lon', float(default_a["Longitude_degE"])), key='vertical_section_a_lon', format="%.4f")
            with col_b:
                b_lat = st.number_input("B lat", **widget_default('vertical_section_b_lat', float(default_b["Latitude_degN"])), key='vertical_section_b_lat', format="%.4f")
                b_lon = st.number_input("B lon", **widget_default('vertical_section_b_lon', float(default_b["Longitude_degE"])), key='vertical_section_b_lon', format="%.4f")
        else:
            a_lat, a_lon = float(default_a["Latitude_degN"]), float(default_a["Longitude_degE"])
            b_lat, b_lon = float(default_b["Latitude_degN"]), float(default_b["Longitude_degE"])
        if endpoint_mode != "Saved line":
            section_vertices = section_vertices_from_ab(a_lat, a_lon, b_lat, b_lon)

    if section_mode == "A-B section":
        # ---------------------------------------------------------------------
        # A–B section preview / A–B測線のプレビュー
        # ---------------------------------------------------------------------
        # Map and section controls share the current mode and endpoints.
        # 地図と測線設定は同じモード・端点を使用する。

        if endpoint_mode in ("Manual", "Saved line"):
            # オフライン時: create_station_map() で Plotly 海岸線プレビュー地図を作成する。
            # A-B 端点から中心・ズームを自動計算するため、下部 Section Map と同じロジックを使う。
            # Offline: use create_station_map() for the Plotly coastline preview.
            # Centre and zoom are calculated from the A-B endpoints — same logic as Section Map.
            _preview_stations = df_f.dropna(subset=["Longitude_degE", "Latitude_degN"])
            _preview_fig = create_station_map(
                _preview_stations,
                section_vertices,
                sample_name="Filtered stations (preview)",
                line_name="A-B line",
                map_mode=_eff_53,
            )
            if endpoint_mode == "Saved line":
                st.caption("Section preview — the applied line is retained, including intermediate vertices.")
            else:
                st.caption("Section preview — adjust A and B coordinates above to position the line.")
            st.plotly_chart(
                _preview_fig,
                config={"scrollZoom": True, "modeBarButtonsToRemove": ["toImage"]},
                **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
            )
            envgeo_utils.render_prepared_plotly_image(_preview_fig, key="vertical_section_preview")

        elif endpoint_mode == "Draw on map":
            # Use the most recently drawn map line as the active A-B section.
            # 地図上で最後に引いた線を、現在のA–B測線として使う。
            if section_plot_allowed:
                # A drawn or edited line is not used until it is applied.
                # 描画・編集した測線はApplyを押すまで断面に反映されない。
                st.markdown(":blue[**Draw or edit a line, then click Apply drawn A-B line below the map.**]")
                try:
                    draw_result = render_ab_selector_map(
                        df_f,
                        map_mode,
                        uploaded_df=uploaded_df,
                        uploaded_style=uploaded_style,
                    )
                    drawn_vertices = extract_section_vertices_from_draw_result(draw_result)
                    submit_col, clear_col = st.columns(2)
                    with submit_col:
                        submitted_draw_line = st.button(
                            "Apply drawn A-B line",
                            disabled=drawn_vertices is None,
                            **envgeo_utils.stretch_width_kwargs(st.button),
                        )
                    with clear_col:
                        clear_drawn_line = st.button(
                            "Clear submitted line",
                            **envgeo_utils.stretch_width_kwargs(st.button),
                        )

                    if clear_drawn_line:
                        st.session_state.pop(submitted_vertices_key, None)
                        st.session_state[active_drawn_key] = False

                    if submitted_draw_line and drawn_vertices is not None:
                        st.session_state[submitted_vertices_key] = normalize_section_vertices(drawn_vertices)
                        st.session_state[active_drawn_key] = True
                        st.session_state.pop(manual_seed_key, None)

                    submitted_vertices = st.session_state.get(submitted_vertices_key)
                    if submitted_vertices is not None and len(submitted_vertices) >= 2:
                        section_vertices = normalize_section_vertices(submitted_vertices)
                        a_lat, a_lon = section_vertices[0]
                        b_lat, b_lon = section_vertices[-1]
                        st.success(
                            f"Using submitted section: A=({a_lat:.4f}, {a_lon:.4f}), "
                            f"B=({b_lat:.4f}, {b_lon:.4f}) · {len(section_vertices)} vertices"
                        )
                    else:
                        section_ready_for_plot = False
                        st.info("No section line has been applied yet.")
                except Exception as exc:
                    section_ready_for_plot = False
                    st.warning(f"Interactive line drawing is unavailable here: {exc}")
            else:
                # No drawn line can be submitted while the selector is blocked.
                # 測線選択が使えない場合、未確定の端点で断面を描画しない。
                section_ready_for_plot = False
                st.warning(section_plot_blocked_message)

    if section_mode == "A-B section":
        # Project observations onto the A-B line to create section-ready data.
        # 観測点をA–B線へ投影し、断面用データを作る。
        df_section, section_length_km, section_polyline = project_points_to_polyline(
            df_section_source,
            section_vertices,
            corridor_km,
        )
        status_label = "Samples inside A-B corridor"
        xaxis_title = "Distance along A-B (km)"
        hover_mode = "ab"
    else:
        # Keep the legacy axis-based section workflow available.
        # 従来の軸基準断面も選択できるように維持する。
        df_section, section_length_km = prepare_axis_section(
            df_section_source,
            target_col,
            x_axis_option,
            distance_origin_df=df_f,
        )
        status_label = "Samples used for axis section"
        xaxis_title = x_axis_option
        hover_mode = "axis"

    if section_mode == "A-B section":
        if section_ready_for_plot and not uploaded_section_source.empty:
            uploaded_section, _, _ = project_points_to_polyline(
                uploaded_section_source,
                section_vertices,
                corridor_km,
            )
        else:
            uploaded_section = pd.DataFrame()
    else:
        uploaded_section = prepare_uploaded_axis_section(
            uploaded_plot_input,
            target_col,
            x_axis_option,
            df_f,
        )

    # Draw uploaded rows again as the final outlined trace.  They may also be
    # part of df_section for interpolation, but this foreground trace keeps
    # their origin visible above contours, reference markers, and seafloor.
    uploaded_overlay_section = uploaded_section

    # Distinguish section candidates from points actually rendered below.
    # 断面の計算候補と、下の図で実際に描画された点を区別する。
    section_pending = section_mode == "A-B section" and not section_ready_for_plot
    uploaded_plot_status = None
    if section_pending:
        st.markdown(":blue[Section input: pending — apply a drawn A-B line to determine the rows.]")
    else:
        section_datasets = df_section.get("Dataset", pd.Series(index=df_section.index, dtype=object))
        uploaded_input_count = int(section_datasets.eq(envgeo_utils.UPLOADED_DATA_LABEL).sum())
        reference_input_count = len(df_section) - uploaded_input_count
        unknown_month_count = int(section_month_mask(df_section).sum())
        years = pd.to_numeric(df_section.get("Year", pd.Series(index=df_section.index, dtype=float)), errors="coerce")
        unknown_year_count = int(years.isna().sum())
        st.markdown(
            f":blue[Section input: {len(df_section):,} interpolation candidates "
            f"({reference_input_count:,} reference; {uploaded_input_count:,} uploaded).] "
            f"Unknown month: {unknown_month_count:,}; year: {unknown_year_count:,}."
        )
        if not uploaded_df.empty and not include_uploaded_in_section:
            st.markdown(
                f":blue[Uploaded points for overlay only: {len(uploaded_overlay_section):,} candidates; "
                "not used in interpolation.]"
            )
        if df_section.empty:
            # Offer a next step without guessing which missing value caused exclusion.
            # 除外原因を断定せず、確認すべき設定を示す。
            if df_section_source.empty:
                st.markdown(":blue[No section inputs are eligible. Check filters, required columns, and the unknown-month setting.]")
            elif section_mode == "A-B section":
                st.markdown(":blue[No section inputs are inside the corridor. Check the A-B line and corridor width.]")
            else:
                st.markdown(":blue[No section inputs are available. Check the selected axis and required values.]")
        st.markdown(
            ":blue[Section interpolation may combine observations from different seasons, "
            "years or cruises. Check the filters, especially for temperature.]"
        )

    # Keep supporting counts available without crowding the primary status.
    # 補助的な件数は詳細欄にまとめ、主な案内を読みやすく保つ。
    with st.expander("Section input and upload details", expanded=False):
        # Show each source through the same filtering → eligibility → section sequence.
        # 各データ源をフィルター後→必要項目・月設定→断面対象の順に表示する。
        reference_in_section = None if section_pending else int(
            df_section.get("Dataset", pd.Series(index=df_section.index, dtype=object))
            .ne(envgeo_utils.UPLOADED_DATA_LABEL).sum()
        )
        section_label = "In corridor" if section_mode == "A-B section" else "In section"
        reference_final = "pending" if section_pending else f"{reference_in_section:,}"
        st.caption(
            f"Reference: Filtered {len(reference_df_f):,} → Required values and month setting "
            f"{len(reference_section_source):,} → {section_label} {reference_final}."
        )
        if section_mode == "A-B section" and not section_pending:
            st.caption(f"A-B section length: {section_length_km:.2f} km.")
        if not uploaded_df.empty:
            uploaded_final = "pending" if section_pending else f"{len(uploaded_section):,}"
            st.caption(
                f"Uploaded: Filtered {len(uploaded_df):,} → Required values and month setting "
                f"{len(uploaded_section_source):,} → {section_label} {uploaded_final}."
            )
            if not section_pending and uploaded_section.empty:
                if uploaded_section_source.empty:
                    st.markdown(
                        ":blue[No uploaded rows are eligible. Check Uploaded data columns "
                        "in the sidebar and the unknown-month setting in Section controls.]"
                    )
                elif section_mode == "A-B section":
                    st.markdown(
                        ":blue[No eligible uploaded rows are inside the corridor. "
                        "Check the A-B line and corridor width in Section controls.]"
                    )
                else:
                    st.markdown(
                        ":blue[No uploaded rows are available for this section. "
                        "Check the selected axis and uploaded column mappings.]"
                    )
            st.caption(
                "Uploaded points are included in interpolation." if include_uploaded_in_section else
                "Uploaded points are shown as an overlay only and are not used in interpolation."
            )
            uploaded_plot_status = st.empty()

    # ── Section variable ──────────────────────────────────────────────────────
    # 数値サマリーと断面図の表示変数を視覚的に分け、図の直前で選択できるようにする。
    # Separate the numeric summary from the section-display variable and keep
    # the choice immediately before the plot controls.
    # This remains before the row-limit guard so users can switch variables
    # even when the current selection cannot be plotted.
    # Keep the figure controls above the section, with a bounded scrolling panel.
    # 断面図の直上に設定をまとめ、パネル内でスクロールできるようにする。
    st.subheader(
        "Vertical Section Plot",
        help=(
            "Colors show linear interpolation within the envelope of sample positions "
            "(the convex hull). Areas outside the envelope remain blank. "
            "Smoothing preserves that boundary. Sampling gaps inside the envelope can still "
            "be bridged by interpolation. Where seafloor depth is unavailable, "
            "values may be shown below the actual seafloor."
            " To save a PNG, choose Prepare image (PNG), then choose Prepare PNG and Download PNG in the dialog."
        ),
    )
    with st.popover(
        f':blue-background[**{getattr(envgeo_utils, "FIGURE_CONTROLS_LABEL", "Figure controls")} (click to open)**]',
        **envgeo_utils.stretch_width_kwargs(st.popover),
    ):
        figure_controls = st.container(height=240, border=False, key="vertical_section_figure_controls")
        with figure_controls:
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            st.markdown("**Plot parameter**")
            target_col = st.selectbox(
                "Target parameter",
                ["d18O", "Salinity", "Temperature_degC", "dD", "d-excess"],
                key=target_state_key,
                help="Changes the section plot, color scale, and map overlay.",
            )
            # Reserve positions for controls whose ranges depend on section data.
            # 断面データに依存する色・軸設定の表示位置を先に確保する。
            color_controls_slot = st.empty()
            axis_controls_slot = st.empty()
            st.markdown("**Interpolation**")
            interpolation_left, interpolation_right = st.columns(2)
            with interpolation_left:
                grid_res = st.select_slider("Resolution", options=[30, 50, 70, 90, 110, 130, 150, 180],
                                            **widget_default('vertical_section_resolution', 70), key='vertical_section_resolution')
            with interpolation_right:
                smoothness = st.slider("Smoothing (visual only)", 0.0, 5.0,
                                       **widget_default('vertical_section_smoothing', 0.0), key='vertical_section_smoothing')
            # Seafloor options affect which interpolated cells are masked.
            # 海底設定は補間格子のマスクに影響する。
            st.markdown("**Seafloor / bathymetry**")
            show_seafloor = st.checkbox("Show seafloor", **widget_default("vertical_section_show_seafloor", True), key="vertical_section_show_seafloor")
            uploaded_bathy = None
            bathy_source = BATHY_SOURCE_GEBCO
            bottom_is_observed = False
            if show_seafloor:
                # Keep the source choice when its widget is hidden.
                # 設定欄の非表示中も選択した地形を保持する。
                source_key = "vertical_section_bathy_source"
                bathy_options = [BATHY_SOURCE_OBSERVED, BATHY_SOURCE_GEBCO, BATHY_SOURCE_UPLOAD]
                initial_source = st.session_state.get(source_key, st.session_state.get("vertical_section_saved_bathy_source", BATHY_SOURCE_GEBCO))
                if initial_source not in bathy_options:
                    initial_source = BATHY_SOURCE_GEBCO
                bathy_source = st.selectbox(
                    "Bathymetry source", bathy_options, index=bathy_options.index(initial_source),
                    key=source_key,
                )
                st.session_state["vertical_section_saved_bathy_source"] = bathy_source
                if bathy_source == BATHY_SOURCE_UPLOAD:
                    uploaded_bathy = st.file_uploader(
                        "Upload bathymetry CSV/Excel", type=["csv", "txt", "xlsx", "xls"],
                        key="vertical_section_bathy_upload",
                        help="Columns like Longitude_degE, Latitude_degN, Depth_m are supported.",
                    )
                    # Reuse a file hidden by the seafloor toggle, with an explicit clear control.
                    # 海底をオフにして隠したファイルは再利用し、解除方法も表示する。
                    if uploaded_bathy is not None:
                        st.session_state["vertical_section_saved_bathy_file"] = uploaded_bathy
                        st.session_state["vertical_section_reuse_bathy_file"] = False
                    elif st.session_state.get("vertical_section_reuse_bathy_file"):
                        uploaded_bathy = st.session_state.get("vertical_section_saved_bathy_file")
                        if uploaded_bathy is not None:
                            st.caption(f"Using previously uploaded bathymetry: {uploaded_bathy.name}")
                            if st.button("Clear previous bathymetry file", key="vertical_section_clear_saved_bathy"):
                                st.session_state.pop("vertical_section_saved_bathy_file", None)
                                st.session_state["vertical_section_reuse_bathy_file"] = False
                                st.rerun()
                    else:
                        # The file was removed from the active uploader.
                        # 表示中のアップローダーで解除されたファイルは再利用しない。
                        st.session_state.pop("vertical_section_saved_bathy_file", None)
                if bathy_source == BATHY_SOURCE_GEBCO:
                    st.caption(GEBCO_ATTRIBUTION)
            elif st.session_state.get("vertical_section_saved_bathy_source") == BATHY_SOURCE_UPLOAD:
                if st.session_state.get("vertical_section_saved_bathy_file") is not None:
                    st.session_state["vertical_section_reuse_bathy_file"] = True
            st.markdown("**Figure formatting**")
            figure_height = st.number_input(
                "Figure height (px)", min_value=500, max_value=1200, **widget_default("vertical_section_figure_height", 620),
                step=20, key="vertical_section_figure_height",
                help="Adjust the height of the section plot and its downloaded image.",
            )
            legend_position = st.selectbox(
                "Legend position",
                ["Above", "Below", "Upper left", "Upper right", "Lower left", "Lower right", "None"],
                key="vertical_section_legend_position",
                help="Choose a position above or below the plot, inside a corner, or hide the legend.",
            )
            isotope_style = st.selectbox(
                "Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES,
                key="vertical_section_isotope_label_style",
            )

    # ここでの安全ガードは corridor 投影後に実際に griddata へ渡る行数
    # (len(df_section)) だけで判定する。投影前の件数 (section_plot_allowed)
    # は Draw-on-map 用の地図描画（上の expander 内）だけを別途ガードして
    # おり、ここで再利用すると「広いフィルタ×狭い corridor」の組み合わせを
    # 不要にブロックしてしまう。投影は軽量なベクトル演算なので、実コストの
    # 大きい griddata の直前でだけ、実際の入力行数を基準にブロックする。
    # The safety guard here is based solely on the row count AFTER corridor
    # projection (len(df_section)) — the number that actually reaches
    # griddata. The pre-projection count (section_plot_allowed) already
    # guards the Draw-on-map widget above; reusing it here as well would
    # block harmless wide-filter/narrow-corridor combinations for no
    # reason, since projection itself is a cheap vectorized step. Gate the
    # genuinely expensive step (griddata) on its real input size instead.
    if section_pending:
        return

    if len(df_section) > effective_max_rows_for_section_plot:
        hard_cap_note = (
            f" (clamped from your {max_rows_for_section_plot:,}-row setting by the "
            f"internal {MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP:,}-row hard cap)"
            if max_rows_for_section_plot > MAX_ROWS_FOR_SECTION_INTERPOLATION_HARD_CAP
            else ""
        )
        if uploaded_plot_status is not None:
            uploaded_plot_status.info("Uploaded points are not plotted because the section exceeds the row limit.")
        st.warning(
            f"Section plotting is disabled because {len(df_section):,} rows remain "
            f"inside the corridor/section window, exceeding the "
            f"{effective_max_rows_for_section_plot:,}-row limit used for "
            f"interpolation{hard_cap_note}. Please narrow the corridor half-width, "
            "the A-B section, or the Data filtering selection."
        )
        return

    df_bathy_loaded = None
    bathy_message = None
    if show_seafloor and section_mode == "A-B section" and bathy_source == BATHY_SOURCE_UPLOAD:
        # ユーザー地形ファイルを使う場合
        # Case 1: use user-uploaded bathymetry.
        df_bathy_loaded, bathy_error = load_bathymetry_table(uploaded_bathy)
        if bathy_error:
            bathy_message = bathy_error

    if not df_section.empty:
        slider_depth_max = estimate_plot_depth_slider_max(
            df_section,
            section_mode,
            bathy_source,
            section_vertices,
            section_length_km,
            corridor_km,
            df_bathy_loaded,
        )
        default_depth_max = min(slider_depth_max, max(10.0, float(df_section["Depth_m"].max())))
        slider_depth_max = include_overlay_depth_in_limit(slider_depth_max, uploaded_overlay_section)
        current_depth = st.session_state.get('vertical_section_plot_depth')
        if current_depth is not None and not 10.0 <= current_depth <= max(10.0, slider_depth_max):
            st.session_state['vertical_section_plot_depth'] = max(10.0, default_depth_max)
        with axis_controls_slot.container():
            st.markdown("**Axis range**")
            # Enter an exact displayed depth while retaining the automatic default.
            # 自動初期値を保ち、表示水深を数値で指定できるようにする。
            plot_depth_max = st.number_input(
                "Max plotting depth (m)",
                min_value=10.0,
                max_value=max(10.0, slider_depth_max),
                **widget_default('vertical_section_plot_depth', max(10.0, default_depth_max)),
                key='vertical_section_plot_depth',
                step=10.0,
            )
    else:
        plot_depth_max = 100.0

    if section_mode == "A-B section" and section_length_km == 0:
        st.error("A and B are identical. Please change the endpoints.")
        return

    if section_mode == "A-B section" and section_crosses_antimeridian(section_vertices):
        st.info("This section crosses the antimeridian. Distances use a local planar approximation, which may be inaccurate for long sections or near the poles. Crossing behavior has been checked with synthetic examples, but has not been globally validated with real-world data. Check the geometry and data coverage before interpretation.")

    section_colorscale = envgeo_utils.get_plotly_colormap(target_col)
    section_colorbar_settings = None
    section_rendered = False
    invalid_color_range = False
    initial_plot_bounds = None
    if len(df_section) > 5:
        # 測線方向距離 x 深度 の2次元格子を作って、そこへ観測値を補間する
        # Create a 2D grid of along-section distance and depth, then interpolate observations onto it.
        x_min = float(df_section["SectionDistance_km"].min())
        x_max = float(df_section["SectionDistance_km"].max())
        xi = np.linspace(x_min, x_max, grid_res)
        yi = np.linspace(0.0, plot_depth_max, grid_res)
        x_grid, y_grid = np.meshgrid(xi, yi)

        try:
            z_grid = interpolate_section_grid(df_section, target_col, x_grid, y_grid)

            if show_seafloor:
                # 海底線データは GEBCO -> upload -> 観測最深点 の順で優先する
                # Prioritize seafloor sources in this order: GEBCO -> upload -> deepest observations.
                if bathy_source == BATHY_SOURCE_GEBCO and section_mode == "A-B section":
                    try:
                        bottom_profile = sample_netcdf_bathymetry_along_section(
                            DEFAULT_GEBCO_PATH,
                            section_vertices,
                            xi,
                        )
                        if bottom_profile is not None and not np.isfinite(bottom_profile).any():
                            bottom_profile = None
                    except Exception:
                        bathy_message = "Built-in GEBCO could not be read."
                        bottom_profile = None
                elif df_bathy_loaded is not None and section_mode == "A-B section":
                    bottom_profile = sample_bathymetry_along_section(
                        df_bathy_loaded,
                        section_vertices,
                        xi,
                        corridor_km,
                    )
                    if bottom_profile is not None and not np.isfinite(bottom_profile).any():
                        bottom_profile = None
                else:
                    bottom_is_observed = True
                    bottom_profile = build_bottom_profile_generic(df_section, "SectionDistance_km", xi)

                if bottom_profile is None:
                    if bathy_source == BATHY_SOURCE_GEBCO and section_mode == "A-B section" and bathy_message is None:
                        bathy_message = "Built-in GEBCO returned no valid profile here."
                    bottom_profile = build_bottom_profile_from_observations(df_section, xi)
                    bottom_is_observed = True
                    if bathy_source == BATHY_SOURCE_UPLOAD and section_mode == "A-B section":
                        fallback_note = ("Uploaded bathymetry is unavailable; observed deepest samples are used as an approximate line, not actual seafloor depth."
                                         if bottom_profile is not None else "Uploaded bathymetry is unavailable, and an observed-depth line could not be estimated.")
                        bathy_message = f"{bathy_message} {fallback_note}" if bathy_message else fallback_note
                    elif bathy_source == BATHY_SOURCE_GEBCO and section_mode == "A-B section":
                        bathy_message = ((bathy_message or "Built-in GEBCO is unavailable.") +
                                         (" Observed deepest samples are used as an approximate line, not actual seafloor depth."
                                          if bottom_profile is not None else " An observed-depth line could not be estimated."))
                elif bathy_source == BATHY_SOURCE_UPLOAD and section_mode == "A-B section" and df_bathy_loaded is None:
                    fallback_note = "Uploaded bathymetry is unavailable; observed deepest samples are used as an approximate line, not actual seafloor depth."
                    bathy_message = f"{bathy_message} {fallback_note}" if bathy_message else fallback_note
            else:
                bottom_profile = None

            raw_contour_grid = z_grid
            z_grid = prepare_section_grid(z_grid, yi, bottom_profile, smoothness)

            valid_vals = df_section[target_col].dropna()
            d_min = float(valid_vals.min()) if not valid_vals.empty else -10.0
            d_max = float(valid_vals.max()) if not valid_vals.empty else 35.0
            default_color_ranges = {
                "d18O": (-5.0, 2.0),
                "dD": (-200.0, 100.0),
                "d-excess": (-30.0, 40.0),
                "Salinity": (0.0, 42.0),
                "Temperature_degC": (-5.0, 40.0),
            }
            scale_min_default, scale_max_default = default_color_ranges.get(target_col, (d_min, d_max))
            scale_min = float(min(scale_min_default, d_min))
            scale_max = float(max(scale_max_default, d_max))
            value_min = float(max(scale_min, d_min))
            value_max = float(min(scale_max, d_max))
            if value_min >= value_max:
                value_min, value_max = scale_min, scale_max
            pending_display = st.session_state.pop('vertical_section_pending_display', None)
            min_key = f"vertical_section_color_min::{target_col}::{value_min:.12g}::{scale_min:.12g}::{scale_max:.12g}"
            max_key = f"vertical_section_color_max::{target_col}::{value_max:.12g}::{scale_min:.12g}::{scale_max:.12g}"
            if pending_display is not None:
                st.session_state[min_key], st.session_state[max_key] = pending_display['color_range']
            with color_controls_slot.container():
                st.markdown("**Colors**")
                # Separate numeric bounds make small changes precise.
                # 最小値・最大値を分けて入力し、細かい調整を可能にする。
                color_left, color_right = st.columns(2)
                with color_left:
                    z_min = st.number_input(
                        "Color minimum", min_value=scale_min, max_value=scale_max,
                        **widget_default(min_key, value_min), step=0.01, format="%.2f", key=min_key,
                    )
                with color_right:
                    z_max = st.number_input(
                        "Color maximum", min_value=scale_min, max_value=scale_max,
                        **widget_default(max_key, value_max), step=0.01, format="%.2f", key=max_key,
                    )
                if z_min >= z_max:
                    invalid_color_range = True
                    st.warning("Color minimum must be less than the maximum; using the automatic range until corrected.")
                    z_min, z_max = value_min, value_max
                st.markdown("**Contour lines**")
                label_color_col, label_line_col = st.columns(2)
                with label_color_col:
                    show_color_labels = st.checkbox("Show values on Color plot", **widget_default("vertical_section_color_contour_labels", False),
                                                    key="vertical_section_color_contour_labels")
                with label_line_col:
                    show_line_labels = st.checkbox("Show values on Line plot", **widget_default("vertical_section_line_contour_labels", True),
                                                   key="vertical_section_line_contour_labels")
                span = z_max - z_min
                spacing_digits = min(12, max(2, int(max(0, -np.floor(np.log10(span)))) + 3))
                spacing_step = float(f"{span / 100:.{spacing_digits}f}") or 10.0 ** -spacing_digits
                contour_spacing = st.number_input(
                    "Contour interval", min_value=0.0, **widget_default(f"vertical_section_contour_spacing::{target_col}", 0.0), step=spacing_step,
                    format=f"%.{spacing_digits}f", key=f"vertical_section_contour_spacing::{target_col}",
                    help="0 = automatic. Set a larger interval for fewer contour lines and labels.",
                )
                if contour_spacing > 0 and span / contour_spacing > 300:
                    st.warning("Contour interval is too small (more than 300 levels); using automatic spacing.")
                    contour_spacing = 0.0
                colormap_options = envgeo_utils.get_plotly_colormap_options(
                    target_col
                )
                colormap_labels = list(colormap_options)
                recommended_colormap = (
                    envgeo_utils.recommended_plotly_colormap_label(target_col)
                )
                selected_colormap_label = st.selectbox(
                    "Colormap",
                    colormap_labels,
                    **select_default(f"vertical_section_colormap::{target_col}", colormap_labels.index(recommended_colormap), colormap_labels),
                    key=f"vertical_section_colormap::{target_col}",
                    help=(
                        "Choose the palette used for the section contour and "
                        "its matching uploaded-data markers."
                    ),
                )
                reverse_colormap = st.checkbox("Reverse colormap", **widget_default("vertical_section_reverse_colormap", False), key="vertical_section_reverse_colormap")
                section_colorscale = envgeo_utils.get_plotly_colormap(
                    target_col,
                    selected_colormap_label,
                    reverse=reverse_colormap,
                )
                # Place numeric colorbar dimensions side by side.
                # カラーバーの長さと太さを数値入力で横に並べる。
                colorbar_col1, colorbar_col2 = st.columns(2)
                with colorbar_col1:
                    colorbar_thickness = st.number_input(
                        "Colorbar thickness",
                        min_value=10,
                        max_value=40,
                        **widget_default("vertical_section_colorbar_thickness", 20),
                        step=2,
                        key="vertical_section_colorbar_thickness",
                        help="Adjust the thickness of the horizontal colorbar.",
                    )
                    colorbar_font_size = st.number_input(
                        "Colorbar font size",
                        min_value=8,
                        max_value=20,
                        **widget_default("vertical_section_colorbar_font_size", 11),
                        step=1,
                        key="vertical_section_colorbar_font_size",
                    )
                with colorbar_col2:
                    colorbar_length = st.number_input(
                        "Colorbar length",
                        min_value=40,
                        max_value=100,
                        **widget_default("vertical_section_colorbar_length", 70),
                        step=5,
                        key="vertical_section_colorbar_length",
                        help=(
                            "Adjust the displayed width of the horizontal "
                            "colorbar. 100 uses the full available width."
                        ),
                    )
                    colorbar_tick_count = st.select_slider(
                        "Colorbar tick count",
                        options=[3, 4, 5, 6, 7, 8],
                        **widget_default("vertical_section_colorbar_tick_count", 5),
                        key="vertical_section_colorbar_tick_count",
                        help=(
                            "Choose an approximate number of horizontal, "
                            "easy-to-read numeric tick labels."
                        ),
                    )
                section_colorbar_settings = build_section_colorbar(
                    target_col,
                    z_min,
                    z_max,
                    colorbar_length,
                    colorbar_thickness,
                    colorbar_font_size,
                    colorbar_tick_count,
                )
                # Format only the colorbar label / カラーバーの表記だけを変更する。
                section_colorbar_settings["title"]["text"] = envgeo_utils.isotope_figure_label(target_col, isotope_style, plotly=True)

            # Missing bottom data can also represent land; do not identify the cause.
            # 欠損は陸地を含みうるため原因を断定しない。
            bottom_unavailable = show_seafloor and (bottom_profile is None or not np.isfinite(bottom_profile).all())
            if show_seafloor and bottom_is_observed and bottom_profile is not None and np.isfinite(bottom_profile).any():
                if section_mode == "Axis-based" and bathy_source != BATHY_SOURCE_OBSERVED:
                    st.markdown(":blue[Axis-based sections use observed deepest samples; the selected bathymetry source is not used. This approximate line is not the actual seafloor.]")
                else:
                    st.markdown(":blue[The line connects observed deepest samples as an approximation; it is not the actual seafloor.]")
            if bottom_unavailable:
                st.markdown(":blue[Shaded bands indicate where seafloor is unavailable. Values remain visible, but may be below the actual seafloor; interpret with care.]")
            if not np.isfinite(z_grid).any():
                st.info("No grid cells support linear interpolation in the displayed area. "
                        "Only the sample points are shown.")
            initial_plot_bounds = section_plot_bounds(
                xi, yi, df_section, uploaded_overlay_section, uploaded_style, plot_depth_max
            )
            range_notice = st.empty()
            envgeo_utils.render_card_tab_style()
            tab_color, tab_line = st.tabs(["🎨 Color", "📈 Line"])
            with tab_color:
                color_figure = create_section_plot(
                        z_grid,
                        xi,
                        yi,
                        df_section,
                        target_col,
                        z_min,
                        z_max,
                        "color",
                        bottom_profile,
                        plot_depth_max,
                        xaxis_title,
                        hover_mode,
                        uploaded_overlay_section,
                        uploaded_style,
                        colorscale=section_colorscale,
                        colorbar_settings=section_colorbar_settings,
                        legend_position=legend_position,
                        figure_height=figure_height,
                        show_contour_labels=show_color_labels,
                        contour_spacing=contour_spacing,
                        mark_unavailable_bottom=show_seafloor and bottom_profile is None,
                        bottom_label="Observed deepest samples" if bottom_is_observed else "Seafloor",
                    )
                st.plotly_chart(
                    color_figure,
                    config={"modeBarButtonsToRemove": ["toImage"]},
                    **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
                )
                envgeo_utils.render_prepared_plotly_image(color_figure, key="vertical_section_color")
            with tab_line:
                line_figure = create_section_plot(
                        z_grid,
                        xi,
                        yi,
                        df_section,
                        target_col,
                        z_min,
                        z_max,
                        "line",
                        bottom_profile,
                        plot_depth_max,
                        xaxis_title,
                        hover_mode,
                        uploaded_overlay_section,
                        uploaded_style,
                        colorscale=section_colorscale,
                        colorbar_settings=section_colorbar_settings,
                        legend_position=legend_position,
                        figure_height=figure_height,
                        show_contour_labels=show_line_labels,
                        contour_spacing=contour_spacing,
                        mark_unavailable_bottom=show_seafloor and bottom_profile is None,
                        bottom_label="Observed deepest samples" if bottom_is_observed else "Seafloor",
                    )
                st.plotly_chart(
                    line_figure,
                    config={"modeBarButtonsToRemove": ["toImage"]},
                    **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
                )
                envgeo_utils.render_prepared_plotly_image(line_figure, key="vertical_section_line")
            section_rendered = True
            if not uploaded_overlay_section.empty and uploaded_style:
                classified = add_section_range_columns(
                    uploaded_overlay_section, uploaded_overlay_section, initial_plot_bounds
                )
                outside_count = int(classified["Within plot range"].eq(False).sum())
                if outside_count:
                    range_notice.markdown(
                        f":blue[Uploaded points: {len(classified):,} added to the plot; "
                        f"{outside_count:,} outside the initial axis range.]",
                        help="Point centres are compared with the initial horizontal and depth axis limits. Zoom and legend changes are not reflected.",
                    )
            if uploaded_plot_status is not None:
                uploaded_plot_status.caption(
                    f"Uploaded section overlay: {len(uploaded_overlay_section):,} / {len(uploaded_df):,} "
                    "filtered uploaded rows included in the section plot trace."
                )
        except Exception as exc:
            if uploaded_plot_status is not None:
                uploaded_plot_status.info("Uploaded points are not plotted because section interpolation failed.")
            st.error(f"Interpolation error: {exc}")
    else:
        if uploaded_plot_status is not None:
            uploaded_plot_status.info("Uploaded points are not plotted because the section has insufficient data for interpolation.")
        if section_mode == "A-B section":
            st.warning(
                f"Insufficient points inside the A-B corridor for interpolation. "
                f"Current corridor half-width: {corridor_km:.0f} km. "
                f"Please widen the corridor, redraw the section, or use Axis-based mode."
            )
        else:
            st.warning("Insufficient points for the selected filters.")

    if bathy_message:
        st.info(bathy_message)

    st.markdown("---")
    st.subheader("Section Overview Map")
    # Explain this map's role and distinguish uploaded overlay from section inputs.
    # 断面候補と全アップロード地点の違いを明示する。
    map_note = "Review the section line and candidate locations."
    if not uploaded_df.empty:
        map_note += " All filtered uploaded locations with valid coordinates are shown, including those outside the section."
    st.caption(map_note)
    # Map style is governed by the shared Map controls above; no duplicate widget here.
    # 地図スタイルは上部の共通 Map controls で設定済み。ここに同キーの widget は置かない。
    df_map_background = reference_df_f.dropna(
        subset=["Longitude_degE", "Latitude_degN"]
    ).copy()
    # Uploaded samples remain in the section calculation but are drawn once
    # by the overlay rather than also as reference section points.
    # アップロード試料は断面計算に残し、地図上では重ね描きにまとめる。
    reference_section_map = df_section.loc[
        df_section['Dataset'].ne(envgeo_utils.UPLOADED_DATA_LABEL)
    ].copy()
    if section_mode == "A-B section":
        map_fig = create_station_map(
            reference_section_map,
            section_vertices,
            sample_name="Samples used for section",
            line_name="A-B Section",
            df_background=df_map_background,
            background_name="Filtered stations",
            max_background_points=None,
            max_foreground_points=None,
            map_mode=_eff_53,
            show_corridor=show_section_corridor,
            corridor_km=corridor_km,
        )
    elif not df_section.empty:
        line_data = df_section.sort_values("SectionDistance_km")
        start_pt = line_data.iloc[0]
        end_pt = line_data.iloc[-1]
        map_fig = create_station_map(
            reference_section_map,
            section_vertices_from_ab(
                float(start_pt["Latitude_degN"]),
                float(start_pt["Longitude_degE"]),
                float(end_pt["Latitude_degN"]),
                float(end_pt["Longitude_degE"]),
            ),
            sample_name="Samples used for section",
            line_name="Transect Line",
            df_background=df_map_background,
            background_name="Filtered stations",
            max_background_points=None,
            max_foreground_points=None,
            map_mode=_eff_53,
        )

    else:
        # A blank section can still show the filtered station background.
        # 断面対象が空でもフィルター済み観測点の背景地図を表示する。
        map_fig = go.Figure()
        if not df_map_background.empty:
            map_fig.add_trace(go.Scattermapbox(
                lat=df_map_background["Latitude_degN"], lon=df_map_background["Longitude_degE"],
                mode="markers", marker=dict(size=6, color="lightgray", opacity=0.35),
                name="Filtered stations",
            ))
        map_fig = envgeo_utils.apply_standard_map_layout(map_fig, height=480)
        map_fig = envgeo_utils.apply_map_style(map_fig, _eff_53)
        envgeo_utils.add_coastline_overlay(map_fig)

    map_color_range = None
    if "z_min" in locals() and "z_max" in locals() and z_min < z_max:
        map_color_range = (z_min, z_max)
    map_fig, uploaded_map_count = envgeo_user_data.add_uploaded_map_overlay(
        map_fig,
        uploaded_df,
        uploaded_style,
        color_column=target_col,
        colorscale=section_colorscale,
        color_range=map_color_range,
        show_nodata=True,
        colorbar_title=envgeo_utils.isotope_figure_label(target_col, isotope_style, plotly=True),
    )

    map_fig = envgeo_user_data.standardize_sampling_map_legend(map_fig)
    st.plotly_chart(
        map_fig,
        config={"scrollZoom": True, "modeBarButtonsToRemove": ["toImage"]},
        **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
    )
    envgeo_utils.render_prepared_plotly_image(map_fig, key="vertical_section_map")
    envgeo_utils.download_map_html_with_help(
        "Download map as HTML",
        envgeo_utils.figure_to_self_contained_html(map_fig),
        envgeo_utils.build_figure_filename("vertical_section_map", extension="html"),
        key="vertical_section_map_html", prepared=True,
    )
    if not uploaded_df.empty:
        uploaded_map_excluded = len(uploaded_df) - uploaded_map_count
        st.caption(
            f"Uploaded map overlay: {uploaded_map_count:,} / "
            f"{len(uploaded_df):,} rows with valid coordinates"
            + (
                f" ({uploaded_map_excluded:,} excluded due to missing or "
                "invalid longitude/latitude)."
                if uploaded_map_excluded
                else "."
            )
        )

    # Match the downloadable filtered-data heading used on other pages.
    # 他ページと同じ見出しでフィルター済みCSVを案内する。
    st.subheader("Filtered Datasets (CSV Download)")
    envgeo_utils.render_csv_download_guidance()
    st.caption(
        "Filtered datasets contain all rows after filtering, including rows not used in the section. "
        "Section plot data contains interpolation inputs and uploaded overlay points."
    )
    def build_filtered_section_table(frame, plotted_frame):
        table = frame.copy()
        plotted_ids = plotted_frame.get('_section_export_row_id', pd.Series(dtype=int))
        table['Plotted'] = table['_section_export_row_id'].isin(plotted_ids) & section_rendered
        table['Plot exclusion reason'] = ''
        reasons = pd.Series('', index=table.index, dtype=object)
        for column in required_section_columns:
            values = table[column] if column in table else pd.Series(float('nan'), index=table.index)
            missing = ~np.isfinite(pd.to_numeric(values, errors='coerce'))
            reasons.loc[missing] = reasons.loc[missing].apply(
                lambda text: (text + '; ' if text else '') + f'Missing or invalid {column}'
            )
        latitude = pd.to_numeric(table.get('Latitude_degN', pd.Series(np.nan, index=table.index)), errors='coerce')
        bad_latitude = np.isfinite(latitude) & ~latitude.between(-90, 90)
        reasons.loc[bad_latitude] = reasons.loc[bad_latitude].apply(
            lambda text: (text + '; ' if text else '') + 'Latitude outside valid range'
        )
        not_plotted = ~table['Plotted']
        if not include_unknown_month:
            missing_month = section_month_mask(table)
            reasons.loc[not_plotted & missing_month] = reasons.loc[not_plotted & missing_month].apply(
                lambda text: (text + '; ' if text else '') + 'Unknown month excluded by section setting'
            )
        reasons.loc[not_plotted & reasons.eq('')] = (
            'Section plot unavailable' if not section_rendered else
            'Outside section corridor or unavailable for section plotting'
        )
        table['Plot exclusion reason'] = reasons.where(not_plotted, '')
        table = add_section_range_columns(table, plotted_frame, initial_plot_bounds, section_rendered)
        return table

    for label, frame, plotted_frame, suffix in (
        ('Filtered reference dataset (CSV)', reference_df_f, df_section, 'reference'),
        ('Filtered uploaded dataset (CSV)', uploaded_df, uploaded_overlay_section, 'uploaded'),
    ):
        if suffix == 'uploaded' and frame.empty:
            continue
        table = build_filtered_section_table(frame, plotted_frame)
        table = table.drop(columns=['_section_export_row_id'])
        with st.expander(label, expanded=False):
            st.caption('Plotted means added to the section plot, not necessarily visible. Within plot range compares point centres with the initial axis limits; zoom and legend changes are not included. Blank means no point was added.')
            st.dataframe(table.astype(str).replace(['<NA>', 'nan', 'NaT', 'None'], ''))
            envgeo_utils.render_prepared_export(f'Download filtered {suffix} data (CSV)', table.to_csv(index=False).encode('utf-8-sig'),
                               file_name=f'vertical_section_{suffix}.csv', mime='text/csv',
                               key=f'vertical_section_filtered_{suffix}_csv')

    # Separate actual interpolation inputs from uploaded overlay-only rows.
    # 補間に使った行とアップロード点のみを表示した行を区別する。
    with st.expander("Section plot data (CSV)", expanded=False):
        st.caption(
            "Rows used for interpolation and uploaded points drawn on the section. "
            "Columns identify each role; rows beyond the displayed depth may still be used in interpolation. "
            "This list reflects the original plot, not interactive legend visibility."
        )
        if section_rendered:
            section_export = build_section_plot_export(df_section, uploaded_overlay_section, initial_plot_bounds)
            st.caption(f"Section plot data: {len(section_export):,} unique rows.")
            st.dataframe(section_export.astype(str).replace(['<NA>', 'nan', 'NaT', 'None'], ''))
            envgeo_utils.render_prepared_export(
                'Download section plot data (CSV)', section_export.to_csv(index=False).encode('utf-8-sig'),
                file_name='vertical_section_plot_data.csv', mime='text/csv',
                key='vertical_section_plot_data_csv',
            )
        else:
            st.caption("No section plot was created, so there are no plotted rows to export.")

    # Save only a fully specified, currently rendered section.
    # 現在描画できている断面の設定だけを保存する。
    if not embedded_in_integrated:
        st.subheader("Save vertical section settings")
        st.write("Save the current filters, section, figure and bathymetry settings as JSON. Original data are **not included**.")
        st.caption("Keep the original uploaded observation and bathymetry files and load them before restoring these settings.")
        try:
            if not section_rendered:
                raise ValueError("Create a section plot before saving settings.")
            if invalid_color_range:
                raise ValueError("Color minimum must be less than the maximum.")
            geometry = ({'mode': 'Axis-based', 'axis': x_axis_option} if section_mode == 'Axis-based'
                        else {'mode': 'A-B section', 'input': 'Manual' if endpoint_mode == 'Manual' else 'Draw on map',
                              'vertices': [[float(lat), float(lon)] for lat, lon in section_vertices]})
            bathymetry = {'show': bool(show_seafloor)}
            if show_seafloor:
    # Keep the key for older readers. / 旧版で読めるようキーを残す。
                bathymetry.update(source=bathy_source, bottom_fill_limit=0.0,
                                  fingerprint=None, file_type=None, dataset_id=None)
                if section_mode == 'A-B section' and bathy_source == BATHY_SOURCE_GEBCO:
                    if DEFAULT_GEBCO_PATH is None:
                        raise ValueError("The built-in GEBCO file is unavailable.")
                    bathymetry['dataset_id'] = DEFAULT_GEBCO_PATH.name
                elif section_mode == 'A-B section' and bathy_source == BATHY_SOURCE_UPLOAD:
                    if uploaded_bathy is None:
                        raise ValueError("Select the original bathymetry file before saving.")
                    bathymetry['fingerprint'] = envgeo_vertical_section_settings.bathymetry_fingerprint(uploaded_bathy.getvalue())
                    bathymetry['file_type'] = uploaded_bathy.name.rsplit('.', 1)[-1].lower()
            display = {'target': target_col, 'corridor_km': float(corridor_km),
                       'show_corridor': bool(show_section_corridor), 'include_unknown_month': bool(include_unknown_month),
                       'include_uploaded_interpolation': bool(include_uploaded_in_section),
                       'max_rows': int(max_rows_for_section_plot), 'resolution': int(grid_res),
                       'smoothing': float(smoothness), 'max_depth': float(plot_depth_max),
                       'color_range': [float(z_min), float(z_max)], 'colormap': selected_colormap_label,
                       'reverse_colormap': bool(reverse_colormap), 'show_color_labels': bool(show_color_labels),
                       'show_line_labels': bool(show_line_labels), 'contour_interval': float(contour_spacing),
                       'figure_height': int(figure_height), 'legend_position': legend_position,
                       'isotope_style': isotope_style, 'map_style': map_mode,
                       'colorbar_thickness': int(colorbar_thickness), 'colorbar_length': int(colorbar_length),
                       'colorbar_font_size': int(colorbar_font_size), 'colorbar_tick_count': int(colorbar_tick_count)}
            snapshot = envgeo_vertical_section_settings.make_snapshot(
                ref_data_source, df_raw, uploaded_original,
                st.session_state.get(envgeo_utils._uploaded_filter_state_key('vertical_section'), {}),
                geometry, bathymetry, display, st.session_state, version)
            reason = envgeo_vertical_section_settings.check_inputs(
                snapshot, df_raw, uploaded_original, source=ref_data_source,
                bathymetry_file=uploaded_bathy, gebco_path=DEFAULT_GEBCO_PATH)
            if reason:
                raise ValueError(reason)
            prepared = datetime.now(timezone.utc)
            snapshot['settings_prepared_at_utc'] = prepared.isoformat(timespec='microseconds')
            envgeo_settings_compat.record_uploaded_filename(snapshot, envgeo_utils.get_uploaded_filename())
            data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2,
                              default=lambda value: value.item()).encode('utf-8')
            envgeo_vertical_section_settings.validate(json.loads(data))
        except (ValueError, TypeError, OverflowError, OSError) as exc:
            st.warning(f"Settings cannot be saved yet: {exc}")
        else:
            filename = f"vertical_section_settings_{prepared.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
            envgeo_settings_compat.render_settings_download('Download vertical section settings (JSON)', data, filename,
                                                            key='vertical_section_settings_json')

            if np.isfinite(z_grid).any():
                show_contour_package_guide("53_vertical_section.md")
                chart_kind = st.radio("Section package figure", ["Color", "Line"], horizontal=True,
                                      key="vertical_section_package_figure")
                fixed_figure = color_figure if chart_kind == "Color" else line_figure

                def make_package(png):
                    key = "_section_export_row_id"
                    source_id = [envgeo_utils.OVERLAP_SOURCE_COLUMN, envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN]
                    columns = [key, "Dataset", *source_id, "Source_row", "Cruise", "Transect", "Station",
                               "Year", "Month", "Day", "Longitude_degE", "Latitude_degN", "Depth_m", target_col]
                    columns = list(dict.fromkeys(columns))
                    x_column = (x_axis_option if x_axis_option in ("Longitude_degE", "Latitude_degN")
                                else "section_distance_km")
                    observations = build_filtered_section_table(reference_df_f.reindex(columns=columns), df_section)
                    if not uploaded_df.empty:
                        uploaded = build_filtered_section_table(uploaded_df.reindex(columns=columns),
                                                               uploaded_overlay_section)
                        observations = pd.concat([observations, uploaded], ignore_index=True)
                    observations["Used in interpolation"] = observations[key].isin(df_section[key])
                    observations["Interpolation exclusion reason"] = observations["Plot exclusion reason"].mask(
                        observations["Plotted"] & ~observations["Used in interpolation"],
                        "Displayed as overlay only",
                    ).mask(observations["Used in interpolation"], "")
                    observations = observations.rename(columns={key: "Section row ID"})
                    inputs = df_section.reindex(columns=[key, *source_id, "SectionDistance_km", "Depth_m", target_col])
                    inputs = inputs.rename(columns={key: "Section row ID", "SectionDistance_km": x_column})
                    if not show_seafloor:
                        used_bottom = "not_applied"
                    elif bottom_is_observed:
                        used_bottom = "observed_proxy"
                    else:
                        used_bottom = bathy_source
                    return build_section_package(
                        fixed_figure, png, raw=raw_contour_grid, bottom=bottom_profile,
                        bottom_source=used_bottom, inputs=inputs, observations=observations,
                        settings=data, chart_kind=chart_kind, x_column=x_column,
                        variable=target_col, unit=SECTION_UNITS[target_col],
                    )

                envgeo_utils.render_prepared_plotly_image(
                    fixed_figure, key="vertical_section_zip",
                    package_factory=make_package,
                    is_current=lambda: st.session_state.get(SECTION_EXPORT_REVISION) == export_revision,
                )



if __name__ == "__main__":
    main()
