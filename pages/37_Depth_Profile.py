#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Depth-profile visualizer for EnvGeo-Seawater data.

EnvGeo-Seawater データの深度プロファイルを表示するページです。

Author: Toyoho Ishimura, Kyoto University
Last reviewed: 2026-09-30
"""

import io
import hashlib
import json
import math
import platform
import textwrap
from datetime import datetime, timezone
import types
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib.ticker import FormatStrFormatter
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_hex
from matplotlib.cm import ScalarMappable
from matplotlib.transforms import Bbox

import envgeo_user_data
import envgeo_utils
import envgeo_settings_compat
from envgeo_settings_compat import app_version_status

# =============================================================================
# Page configuration / ページ設定
# =============================================================================
version = envgeo_utils.APP_VERSION
fig_title = "envgeo-seawater-database"


# Internal upload metadata is kept out of downloaded tables.
# アップロードの内部識別情報はCSVには出力しない。
UPLOAD_GROUP_COLUMN = "_envgeo_depth_profile_group"
UPLOAD_METHOD_COLUMN = "_envgeo_depth_profile_method"
UPLOAD_ROW_COLUMN = "_envgeo_depth_profile_row"
HORIZONTAL_REFERENCE = "Munksgaard et al. (2012)"


# =============================================================================
# Profile grouping and row visibility / プロファイルの分類と行の表示判定
# =============================================================================
def build_inferred_profile_lookup(frame, x_column=None, distance_m=100.0, uploaded=False):
    """Build independent groups from original rows before any filtering.

    同梱・アップロードを個別に元行から判定し、絞り込み後も境界を保つ。
    """
    source_col = envgeo_utils.OVERLAP_SOURCE_COLUMN
    row_col = envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    sources = {"EnvGeo Dataset [ECS–Japan Sea]", "Around Japan", "NASA GISS global",
               "CoralHydro2k global", "Global other reports"}
    if frame.empty or source_col not in frame or row_col not in frame:
        return {}
    rows = frame.reset_index(drop=True)
    def col(name):
        return rows[name] if name in rows else pd.Series(None, index=rows.index, dtype=object)
    def clean(value):
        if pd.isna(value):
            return ""
        text = str(value).strip()
        return "" if text.lower() in {"", "nan", "none", "<na>", "unknown", "**"} else text
    dates = pd.to_datetime(col("Date"), errors="coerce", format="mixed")
    parts = pd.DataFrame({k.lower(): pd.to_numeric(col(k), errors="coerce").astype("float64")
                          for k in ("Year", "Month", "Day")})
    dates = dates.fillna(pd.to_datetime(parts, errors="coerce"))
    identity_cols = [x for x in ("Profile_ID", "ProfileID", "Profile ID", "profile_id",
                                 "Cast_ID", "CastID", "Cast ID", "cast_id") if x in rows]
    records = rows.to_dict("records")
    lookup, anchor, last_key, run = {}, None, None, 0
    for i, row in enumerate(records):
        source = clean(row.get(source_col))
        number = row.get(row_col)
        if not uploaded and source not in sources or pd.isna(number):
            anchor, last_key = None, None
            continue
        reference, cruise, station = (clean(row.get(k)) for k in ("reference", "Cruise", "Station"))
        identity = next((clean(row.get(k)) for k in identity_cols if clean(row.get(k))), "")
        lat = pd.to_numeric(row.get("Latitude_degN"), errors="coerce")
        lon = pd.to_numeric(row.get("Longitude_degE"), errors="coerce")
        coords = pd.notna(lat) and pd.notna(lon) and np.isfinite(lat) and np.isfinite(lon) and -90 <= lat <= 90
        date = dates.iloc[i].strftime("%Y-%m-%d") if pd.notna(dates.iloc[i]) else ""
        # Known continuous surface sampling is not a vertical cast.
        # 既知の連続表層観測を鉛直プロファイルとして結ばない。
        if not uploaded and source == "CoralHydro2k global" and reference == HORIZONTAL_REFERENCE:
            lookup[(source, int(number))] = (None, "horizontal observation")
            anchor, last_key = None, None
            continue
        # Uploads require an explicit ID or a complete site, cruise and date.
        # アップロードは明示ID、または地点・航海・日付がある場合に推定する。
        site_ok = bool(station or coords)
        eligible = bool(identity or (site_ok and cruise and date)) if uploaded else bool(coords)
        if not eligible:
            lookup[(source, int(number))] = (None, "insufficient observation identifiers")
            anchor, last_key = None, None
            continue
        key = (source, reference, cruise, station, clean(row.get("Year")),
               clean(row.get("Month")), date, identity)
        same = key == last_key
        if same and coords and anchor is not None and not identity:
            # Compare with the first point to prevent chained distance expansion.
            # 隣接点を次々結んで範囲が広がらないよう最初の地点と比較する。
            lat1, lat2 = np.radians([anchor[0], float(lat)])
            delta = np.radians(float(lon) - anchor[1])
            hav = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(delta/2)**2
            same = 2 * 6371000 * np.arcsin(np.sqrt(np.clip(hav, 0, 1))) <= float(distance_m)
        elif same and not coords and not identity:
            same = False
        if not same:
            run += 1
            anchor = (float(lat), float(lon)) if coords else None
        last_key = key
        method = "profile ID" if identity else ("uploaded inferred" if uploaded else "source inferred")
        lookup[(source, int(number))] = (("upload" if uploaded else "source_inferred", source, run), method)
    return lookup


PROFILE_METADATA_MARKER = "EnvGeo profile metadata schema"
PROFILE_METADATA_FIELDS = (
    "EnvGeo profile export ID", "EnvGeo source", "EnvGeo source row (0-based)",
    "EnvGeo profile group ID", "EnvGeo profile grouping method", "EnvGeo profile display state",
)


def saved_profile_metadata(frame):
    """Return a validated CSV schema and its column mapping, or None. / CSVの列対応を検証し、無効な場合はNoneを返す。"""
    for marker in frame.columns:
        if marker != PROFILE_METADATA_MARKER and not marker.startswith(PROFILE_METADATA_MARKER + " ("):
            continue
        values = frame[marker].dropna().astype(str).unique()
        if len(values) != 1 or len(frame[marker].dropna()) != len(frame):
            continue
        try:
            schema = json.loads(values[0])
            mapping = schema["columns"]
            if (schema.get("schema") == "envgeo-depth-profile-csv/1"
                    and set(mapping) == set(PROFILE_METADATA_FIELDS)
                    and len(set(mapping.values())) == len(mapping)
                    and marker not in mapping.values()
                    and all(isinstance(x, str) and x in frame.columns for x in mapping.values())):
                return marker, mapping
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    return None


def assign_uploaded_profile_groups(frame, distance_m=100.0, restore_saved=False):
    """Attach temporary source-scoped groups to the complete upload.

    全アップロード行に、フィルター前の一時的なグループを付与する。
    """
    result = frame.copy()
    if result.empty:
        return result
    source_col, row_col = envgeo_utils.OVERLAP_SOURCE_COLUMN, envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN
    work = result.copy()
    work[source_col] = "__depth_upload__"
    work[row_col] = np.arange(len(work))
    lookup = build_inferred_profile_lookup(work, distance_m=distance_m, uploaded=True)
    pairs = [lookup.get(("__depth_upload__", i), (None, "insufficient observation identifiers")) for i in range(len(work))]
    result[UPLOAD_GROUP_COLUMN] = [str(group[2]) if group is not None else "" for group, _ in pairs]
    result[UPLOAD_METHOD_COLUMN] = [method for _, method in pairs]
    metadata = saved_profile_metadata(result)
    saved_columns = metadata[1] if metadata else {name: name for name in PROFILE_METADATA_FIELDS}
    if restore_saved and saved_columns["EnvGeo profile group ID"] in result.columns:
        def saved_text(value):
            return "" if pd.isna(value) else str(value).strip()
        ids = result[saved_columns["EnvGeo profile group ID"]].map(saved_text)
        batches = result.get(saved_columns["EnvGeo profile export ID"], pd.Series("legacy", index=result.index)).map(saved_text)
        sources = result.get(saved_columns["EnvGeo source"], pd.Series("", index=result.index)).map(saved_text)
        for pos, (group_id, batch, source) in enumerate(zip(ids, batches, sources)):
            if group_id and batch:
                result.iloc[pos, result.columns.get_loc(UPLOAD_GROUP_COLUMN)] = json.dumps(
                    [batch, source, group_id], ensure_ascii=False, separators=(",", ":"))
                result.iloc[pos, result.columns.get_loc(UPLOAD_METHOD_COLUMN)] = "saved profile group"
    # Store the prepared input row before filtering, not its later table index.
    # フィルター後の行番号ではなく、整形後の元行位置を保持する。
    result[UPLOAD_ROW_COLUMN] = np.arange(len(result))
    return result


def classify_profile_rows(frame, inferred_lookup=None, inferred_sources=None):
    """Identify safe line groups / 線で結べる観測と識別不足の点を区別する。"""
    result = frame.copy()
    def column(name):
        return result[name] if name in result else pd.Series(None, index=result.index, dtype=object)
    # Complete calendar dates, not a sample's time-of-day, delimit fallback groups.
    # 日付は使用するが、各水深で異なりうる採水時刻は使わない。
    dates = pd.to_datetime(column("Date"), errors="coerce", format="mixed")
    # Use floats so nullable integer NA values are accepted by date assembly.
    # nullable整数の欠損値も日付組立で扱えるよう浮動小数にする。
    parts = pd.DataFrame({name.lower(): pd.to_numeric(column(name), errors="coerce").astype("float64")
                          for name in ("Year", "Month", "Day")})
    dates = dates.fillna(pd.to_datetime(parts, errors="coerce"))
    profile_columns = [name for name in ("Profile_ID", "ProfileID", "Profile ID", "profile_id", "Cast_ID", "CastID", "Cast ID", "cast_id") if name in result]
    def clean(value):
        if pd.isna(value):
            return ""
        value = str(value).strip()
        return "" if value.lower() in {"", "nan", "none", "<na>", "unknown", "**"} else value
    groups, methods = [], []
    for i, row in enumerate(result.to_dict("records")):
        identity = next((clean(row.get(col)) for col in profile_columns if clean(row.get(col))), "")
        cruise, reference = clean(row.get("Cruise")), clean(row.get("reference"))
        station = clean(row.get("Station"))
        lat, lon = pd.to_numeric(row.get("Latitude_degN"), errors="coerce"), pd.to_numeric(row.get("Longitude_degE"), errors="coerce")
        site = ("station", station) if station else (("coordinates", float(lat), float(lon)) if pd.notna(lat) and pd.notna(lon) and np.isfinite(lat) and np.isfinite(lon) else None)
        if clean(row.get(UPLOAD_METHOD_COLUMN)):
            # The upload's pre-filter assignment remains valid after filtering.
            # アップロードの絞り込み前の区切りをそのまま使う。
            uploaded_group = clean(row.get(UPLOAD_GROUP_COLUMN))
            groups.append(("upload", uploaded_group) if uploaded_group else None)
            methods.append(clean(row.get(UPLOAD_METHOD_COLUMN)))
        elif (clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN)) == "CoralHydro2k global"
              and reference == HORIZONTAL_REFERENCE):
            groups.append(None)
            methods.append("horizontal observation")
        elif (inferred_sources and inferred_lookup is not None
              and clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN)) in inferred_sources
              and pd.notna(row.get(envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN))
              and (clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN)), int(row[envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN])) in inferred_lookup):
            source_key = clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN))
            group, method = inferred_lookup[(source_key, int(row[envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN]))]
            groups.append(group)
            methods.append(method)
        elif (inferred_lookup is not None
              and pd.notna(row.get(envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN))
              and (clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN)), int(row[envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN])) in inferred_lookup):
            # Turning inference off must not regroup the filtered reference rows.
            # 推定をオフにしても、絞り込み後に別グループを再結合しない。
            key = (clean(row.get(envgeo_utils.OVERLAP_SOURCE_COLUMN)), int(row[envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN]))
            group, method = inferred_lookup[key]
            groups.append(group if method == "profile ID" else None)
            methods.append(method if method == "profile ID" else "insufficient observation identifiers")
        elif identity:
            # Distinct known dates never share a line, even if an ID is reused.
            # 同じIDが再利用されても、日付が異なる場合は結ばない。
            day = dates.iloc[i].date().isoformat() if pd.notna(dates.iloc[i]) else ""
            groups.append(("id", reference, cruise, site, identity, day))
            methods.append("profile ID")
        elif site is not None and cruise and pd.notna(dates.iloc[i]):
            groups.append(("assumed", reference, cruise, site, dates.iloc[i].date().isoformat()))
            methods.append("site, cruise and date")
        else:
            groups.append(None)
            methods.append("insufficient observation identifiers")
    result["_profile_group"] = pd.Series(groups, index=result.index, dtype=object)
    result["_profile_method"] = methods
    # Repeated depths can signal multiple casts on the same day; do not guess.
    # 同一水深の重複は同日複数キャストの可能性があるため接続しない。
    fallback = result.loc[result["_profile_method"].eq("site, cruise and date")]
    if "Depth_m" in fallback and not fallback.empty:
        duplicates = fallback.duplicated(["_profile_group", "Depth_m"], keep=False)
        ambiguous = set(fallback.loc[duplicates, "_profile_group"])
        if ambiguous:
            affected = result["_profile_group"].isin(ambiguous)
            result.loc[affected, "_profile_group"] = None
            result.loc[affected, "_profile_method"] = "ambiguous repeated depths"
    return result



def profile_visibility(frame, x_column, show_unconnected, allow_missing_month=True, inferred_lookup=None, inferred_sources=None):
    """Return rows shown in the profile / 図に表示する行の真偽値を返す。"""
    data = frame.reset_index(drop=True).copy()
    mask = pd.Series(False, index=data.index)
    if x_column not in data or "Depth_m" not in data:
        return pd.Series(mask.to_numpy(), index=frame.index)
    x = pd.to_numeric(data[x_column], errors="coerce")
    depth = pd.to_numeric(data["Depth_m"], errors="coerce")
    data["Depth_m"] = depth
    valid = pd.Series(np.isfinite(x) & np.isfinite(depth), index=data.index).fillna(False)
    month = pd.to_numeric(data.get("Month", pd.Series(np.nan, index=data.index)), errors="coerce")
    intervals = [month.between(1, 3), month.between(4, 6), month.between(7, 9), month.between(10, 12)]
    if allow_missing_month:
        intervals.append(~month.between(1, 12).fillna(False))
    for interval in intervals:
        rows = data.loc[valid & interval.fillna(False)]
        if rows.empty:
            continue
        if show_unconnected:
            mask.loc[rows.index] = True
        else:
            grouped = classify_profile_rows(rows, inferred_lookup, inferred_sources)
            group_sizes = grouped.groupby("_profile_group", sort=False)["_profile_group"].transform("size")
            depth_counts = grouped.groupby("_profile_group", sort=False)["Depth_m"].transform("nunique")
            mask.loc[rows.index] = grouped["_profile_group"].notna() & group_sizes.ge(2) & depth_counts.ge(2)
    return pd.Series(mask.to_numpy(), index=frame.index)


def finite_profile_rows(frame, x_column):
    """Select finite numeric plot inputs / 描画に使える有限な軸値の行を選ぶ。"""
    if x_column not in frame or "Depth_m" not in frame:
        return frame.iloc[0:0].copy()
    values = frame.copy()
    for col in (x_column, "Depth_m"):
        values[col] = pd.to_numeric(values[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return values.dropna(subset=[x_column, "Depth_m"])


def profile_export_rows(frame, x_column, show_unconnected, allow_missing_month=True,
                        inferred_lookup=None, inferred_sources=None):
    """Annotate filtered rows without overwriting any user-supplied columns.

    元列を上書きせず、フィルター後の行に判定・描画状態を付ける。
    """
    result = frame.copy()
    data = result.reset_index(drop=True)
    classified = classify_profile_rows(data, inferred_lookup, inferred_sources)
    groups = classified["_profile_group"]
    visible = profile_visibility(data, x_column, show_unconnected, allow_missing_month,
                                 inferred_lookup, inferred_sources).to_numpy()
    state = np.where(visible, "unconnected point", "not plotted").astype(object)
    # A line exists only within the same month band and with two depths.
    # 同じ月区分内に異なる水深が２つ以上ある場合だけ線になる。
    x = pd.to_numeric(data.get(x_column, pd.Series(np.nan, index=data.index)), errors="coerce")
    depth = pd.to_numeric(data.get("Depth_m", pd.Series(np.nan, index=data.index)), errors="coerce")
    month = pd.to_numeric(data.get("Month", pd.Series(np.nan, index=data.index)), errors="coerce")
    finite = np.isfinite(x) & np.isfinite(depth)
    bands = [month.between(a, b).fillna(False) for a, b in ((1, 3), (4, 6), (7, 9), (10, 12))]
    if allow_missing_month:
        bands.append(~month.between(1, 12).fillna(False))
    for band in bands:
        selected = classified.loc[finite & band].copy()
        if selected.empty:
            continue
        selected["_depth_numeric"] = depth.loc[selected.index]
        sizes = selected.groupby("_profile_group", sort=False)["_depth_numeric"].transform("size")
        depths = selected.groupby("_profile_group", sort=False)["_depth_numeric"].transform("nunique")
        line_indices = selected.index[selected["_profile_group"].notna() & sizes.ge(2) & depths.ge(2)]
        state[line_indices] = "profile line"
    # Compact IDs avoid nesting previous IDs on each round trip.  The export
    # UUID scopes these IDs when independently saved CSVs are combined.
    group_numbers = {}
    ids = []
    for group in groups:
        if isinstance(group, tuple):
            if group not in group_numbers:
                group_numbers[group] = str(len(group_numbers) + 1)
            ids.append(group_numbers[group])
        else:
            ids.append("")
    source = data.get(envgeo_utils.OVERLAP_SOURCE_COLUMN, pd.Series("", index=data.index)).fillna("").astype(str)
    is_upload = data.get(UPLOAD_METHOD_COLUMN, pd.Series("", index=data.index)).fillna("").astype(str).ne("")
    source.loc[is_upload] = "Uploaded data"
    source_row = data.get(envgeo_utils.OVERLAP_SOURCE_ROW_COLUMN, pd.Series(pd.NA, index=data.index)).copy()
    if UPLOAD_ROW_COLUMN in data:
        source_row.loc[is_upload] = data.loc[is_upload, UPLOAD_ROW_COLUMN]
    metadata = saved_profile_metadata(data)
    if metadata:
        # Preserve the original provenance while updating current grouping.
        previous = metadata[1]
        source.loc[is_upload] = data.loc[is_upload, previous["EnvGeo source"]].fillna("").astype(str)
        source_row.loc[is_upload] = data.loc[is_upload, previous["EnvGeo source row (0-based)"]]
    elif "EnvGeo source" in data.columns:
        # Legacy metadata is reused only after the user explicitly restored it.
        restored = data.get(UPLOAD_METHOD_COLUMN, pd.Series("", index=data.index)).eq("saved profile group")
        source.loc[restored] = data.loc[restored, "EnvGeo source"].fillna("").astype(str)
        if "EnvGeo source row (0-based)" in data.columns:
            source_row.loc[restored] = data.loc[restored, "EnvGeo source row (0-based)"]
    export_id = str(uuid.uuid4())
    fields = {
        "EnvGeo profile export ID": [export_id] * len(data),
        "EnvGeo source": source.tolist(),
        "EnvGeo source row (0-based)": source_row.tolist(),
        "EnvGeo profile group ID": ids,
        "EnvGeo profile grouping method": classified["_profile_method"].tolist(),
        "EnvGeo profile display state": state.tolist(),
    }
    if metadata:
        marker, actual = metadata
    else:
        # Unidentified and legacy columns are user data: never overwrite them.
        used = set(result.columns)
        def available(label):
            name, suffix = label, 2
            while name in used:
                name = f"{label} ({suffix})"
                suffix += 1
            used.add(name)
            return name
        actual = {label: available(label) for label in fields}
        marker = available(PROFILE_METADATA_MARKER)
    for label, values in fields.items():
        result[actual[label]] = values
    result[marker] = json.dumps({"schema": "envgeo-depth-profile-csv/1", "columns": actual},
                                ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return result, actual


# =============================================================================
# Input and code fingerprints / 入力データとコードの照合
# =============================================================================
def profile_input_fingerprint(frame):
    """Fingerprint the prepared ordered input without including its content.

    整形後の全行と列順を照合するハッシュを作り、内容は設定に入れない。
    """
    if frame is None or frame.empty:
        return None
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def profile_code_fingerprints():
    """Fingerprint code files on disk, including uncommitted local changes.

    未コミット変更を含むディスク上のコードをハッシュで識別する。
    """
    files = (Path(__file__), Path(envgeo_utils.__file__), Path(envgeo_user_data.__file__))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def profile_loaded_function_fingerprints():
    """Identify selected loaded functions when modules may be cached.

    モジュールがキャッシュされた場合も、主要な実行関数を識別する。
    """
    functions = {
        'build_inferred_profile_lookup': build_inferred_profile_lookup,
        'classify_profile_rows': classify_profile_rows,
        'profile_visibility': profile_visibility,
        'sidebar_filter_and_display': envgeo_utils.sidebar_filter_and_display,
        'prepare_uploaded_data': envgeo_utils.prepare_uploaded_data,
        'render_column_controls': envgeo_user_data.render_column_controls,
    }
    # Hash stable code attributes, avoiding marshal's object-reference encoding.
    # marshalの参照エンコードに依存せず、安定したコード属性を照合する。
    def code_payload(value):
        if isinstance(value, types.CodeType):
            return {"bytecode": value.co_code.hex(), "constants": [code_payload(c) for c in value.co_consts],
                    "names": list(value.co_names), "variables": list(value.co_varnames),
                    "freevars": list(value.co_freevars), "cellvars": list(value.co_cellvars),
                    "arguments": [value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount],
                    "flags": value.co_flags, "exceptions": getattr(value, "co_exceptiontable", b"").hex()}
        if isinstance(value, (tuple, frozenset)):
            items = [code_payload(item) for item in value]
            return {"type": type(value).__name__, "items": sorted(items, key=repr) if isinstance(value, frozenset) else items}
        return {"type": type(value).__name__, "value": repr(value)}
    return {name: hashlib.sha256(json.dumps(code_payload(function.__code__), ensure_ascii=True, sort_keys=True).encode("utf-8")).hexdigest()
            for name, function in functions.items()}


# =============================================================================
# Profile statistics, map points, and colors / プロファイルの統計・地点・色
# =============================================================================
def count_profile_time_spans(frame, x_column, inferred_lookup=None, inferred_sources=None):
    """Count candidate profiles spanning over an hour without splitting them.

    １時間超の時刻差を持つ候補を数えるが、自動的に分割しない。
    """
    data = finite_profile_rows(frame, x_column).reset_index(drop=True)
    if data.empty:
        return 0
    grouped = classify_profile_rows(data, inferred_lookup, inferred_sources)
    dates = pd.to_datetime(grouped.get("Date", pd.Series(None, index=grouped.index)), errors="coerce", format="mixed")
    # A separate Time field can contain Python time objects or strings.
    # Time列はPython時刻型または文字列の場合がある。
    raw = grouped.get("Time", pd.Series(None, index=grouped.index))
    def seconds(value):
        if pd.isna(value):
            return np.nan
        if hasattr(value, "hour") and hasattr(value, "minute"):
            return value.hour * 3600 + value.minute * 60 + value.second
        text = str(value).strip()
        if ":" not in text:
            return np.nan
        parsed = pd.to_datetime(text, errors="coerce", format="mixed")
        return parsed.hour * 3600 + parsed.minute * 60 + parsed.second if pd.notna(parsed) else np.nan
    time_seconds = raw.map(seconds)
    date_seconds = dates.dt.hour * 3600 + dates.dt.minute * 60 + dates.dt.second
    grouped["_profile_time_seconds"] = time_seconds.fillna(date_seconds)
    spans = grouped[grouped["_profile_group"].notna()].groupby("_profile_group", sort=False)["_profile_time_seconds"].agg(["min", "max", "count"])
    return int(((spans["count"] >= 2) & ((spans["max"] - spans["min"]) > 3600)).sum())


def profile_map_points(frame, x_column, show_unconnected, allow_missing_month=True,
                       inferred_lookup=None, inferred_sources=None, color_column=None, color_categorical=False):
    """Map one shallowest valid-coordinate row per displayed profile or point.

    描画対象の線・単独点ごとに、座標が有効な最浅の１行を選ぶ。
    """
    data = finite_profile_rows(frame, x_column).reset_index(drop=True)
    selected = []
    color_values = []
    stats = {"profiles": 0, "points": 0, "missing_coordinates": 0, "fallback": 0}
    if data.empty:
        return data, stats
    lat = pd.to_numeric(data.get("Latitude_degN", pd.Series(np.nan, index=data.index)), errors="coerce")
    lon = pd.to_numeric(data.get("Longitude_degE", pd.Series(np.nan, index=data.index)), errors="coerce")
    valid_coords = (np.isfinite(lat) & np.isfinite(lon) & lat.between(-90, 90) & lon.between(-180, 180)).fillna(False)
    month = pd.to_numeric(data.get("Month", pd.Series(np.nan, index=data.index)), errors="coerce")
    masks = [month.between(a, b).fillna(False) for a, b in ((1, 3), (4, 6), (7, 9), (10, 12))]
    if allow_missing_month:
        masks.append(~month.between(1, 12).fillna(False))
    for mask in masks:
        subset = data.loc[mask]
        if subset.empty:
            continue
        classified = classify_profile_rows(subset, inferred_lookup, inferred_sources)
        singles = []
        for _, group in classified[classified["_profile_group"].notna()].groupby("_profile_group", sort=False):
            if len(group) < 2 or group["Depth_m"].nunique() < 2:
                singles.extend(group.index.tolist())
                continue
            stats["profiles"] += 1
            candidates = group.loc[valid_coords.reindex(group.index).fillna(False)]
            if candidates.empty:
                stats["missing_coordinates"] += 1
                continue
            representative = candidates.sort_values("Depth_m", kind="stable").iloc[0]
            if float(representative["Depth_m"]) > float(group["Depth_m"].min()):
                stats["fallback"] += 1
            selected.append(representative.name)
            color_values.append(profile_color_value(group, color_column, color_categorical) if color_column else None)
        if show_unconnected:
            point_ids = classified.index[classified["_profile_group"].isna()].tolist() + singles
            stats["points"] += len(point_ids)
            for idx in point_ids:
                if valid_coords.loc[idx]:
                    selected.append(idx)
                    color_values.append(profile_color_value(classified.loc[[idx]], color_column, color_categorical) if color_column else None)
                else:
                    stats["missing_coordinates"] += 1
    result = data.loc[selected].copy()
    if not result.empty:
        result["_profile_map_color"] = color_values
        result["Latitude_degN"] = lat.loc[selected].to_numpy()
        result["Longitude_degE"] = lon.loc[selected].to_numpy()
    return result, stats


def profile_mean(frame, column):
    """Calculate a finite mean; longitude uses a circular mean.

    有効値の平均を求め、経度は日付変更線を考慮した円平均を使用する。
    """
    if column not in frame:
        return np.nan
    values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if not len(values):
        return np.nan
    if column in ("Longitude_degE", "Longitude_original_degE"):
        radians = np.deg2rad(values)
        vector = np.exp(1j * radians).mean()
        if abs(vector) < 1e-10:
            return np.nan
        return float((np.rad2deg(np.angle(vector)) + 180) % 360 - 180)
    return float(values.mean())


def mean_color_options(*frames):
    """Offer finite numeric measurements without internal metadata.

    内部情報を除いた有限な数値列を色分けの候補にする。
    """
    result = set()
    for frame in frames:
        if frame is None or frame.empty:
            continue
        for col in frame.columns:
            if not isinstance(col, str) or col.startswith('_') or col in (envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN):
                continue
            if pd.api.types.is_datetime64_any_dtype(frame[col]) or pd.api.types.is_bool_dtype(frame[col]):
                continue
            values = pd.to_numeric(frame[col], errors="coerce")
            if np.isfinite(values).fillna(False).any():
                result.add(col)
    known = [c for c in ("Month", "Year", "Latitude_degN", "Longitude_degE", "Depth_m", "Salinity", "Temperature_degC", "d18O", "dD", "d-excess") if c in result]
    return known + sorted(result.difference(known))


def category_color_options(*frames):
    """Offer text-valued fields without internal metadata.

    内部情報を除いた文字列項目を分類色の候補にする。
    """
    result = set()
    for frame in frames:
        if frame is None or frame.empty:
            continue
        for col in frame.columns:
            if not isinstance(col, str) or col.startswith('_') or col in (envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN):
                continue
            values = frame[col].dropna().astype(str).str.strip()
            values = values.loc[~values.str.lower().isin(["", "nan", "none", "<na>", "unknown", "**"])]
            if not values.empty and pd.to_numeric(values, errors="coerce").isna().any():
                result.add(col)
    known = [col for col in ("Dataset", "reference", "Cruise", "Station", "Transect", "PI") if col in result]
    return known + sorted(result.difference(known))


def profile_color_value(frame, column, categorical=False):
    """Return a mean or an unambiguous category / 平均値または一意の分類値を返す。"""
    if not categorical:
        return profile_mean(frame, column)
    if column not in frame:
        return None
    values = frame[column].dropna().astype(str).str.strip()
    values = values.loc[~values.str.lower().isin(["", "nan", "none", "<na>", "unknown", "**"])]
    unique = values.unique()
    return unique[0] if len(unique) == 1 else None


def profile_means(frame, x_column, color_column, show_unconnected, inferred_lookup=None, inferred_sources=None, allow_missing_month=True, categorical=False):
    """Means of drawable groups, using the same month partition as the plot.

    図と同じ月区分・描画対象でプロファイル平均を求める。
    """
    data = finite_profile_rows(frame, x_column)
    month = pd.to_numeric(data.get("Month", pd.Series(np.nan, index=data.index)), errors="coerce")
    masks = [month.between(a,b).fillna(False) for a,b in ((1,3),(4,6),(7,9),(10,12))]
    if allow_missing_month:
        masks.append(~month.between(1,12).fillna(False))
    result = []
    for mask in masks:
        subset = data.loc[mask]
        if subset.empty:
            continue
        groups = classify_profile_rows(subset, inferred_lookup, inferred_sources)
        for _, group in groups[groups["_profile_group"].notna()].groupby("_profile_group", sort=False):
            if len(group) >= 2 and group["Depth_m"].nunique() >= 2:
                result.append(profile_color_value(group, color_column, categorical))
            elif show_unconnected:
                for _, row in group.iterrows():
                    result.append(profile_color_value(row.to_frame().T, color_column, categorical))
        if show_unconnected:
            for _, row in groups.loc[groups["_profile_group"].isna()].iterrows():
                result.append(profile_color_value(row.to_frame().T, color_column, categorical))
    return result


def draw_profile_groups(ax, frame, x_column, *, color, linewidth, linestyle, alpha,
                        label, marker="", markersize=3, markeredgecolor=None,
                        markeredgewidth=0.0, zorder=2, show_unconnected=True, inferred_lookup=None, inferred_sources=None,
                        show_line_markers=None, unconnected_markersize=None, color_mapper=None, color_column=None, color_categorical=False):
    """Draw groups separately, retaining unidentifiable observations as points.

    観測単位ごとに線を分け、識別できない行は点として表示する。
    """
    frame = finite_profile_rows(frame, x_column)
    if frame.empty:
        return 0, 0, 0
    data = classify_profile_rows(frame, inferred_lookup, inferred_sources)
    grouped = data[data["_profile_group"].notna()]
    x_values, depths, singles = [], [], []
    colored_segments, segment_colors, marker_x, marker_y, marker_colors = [], [], [], [], []
    for group_key, group in grouped.groupby("_profile_group", sort=False):
        # Sort inside the original group; retain the source order for ties.
        # 元グループ内を水深順に並べ、同水深は元の順序を保つ。
        group = group.sort_values("Depth_m", kind="stable")
        if len(group) == 1 or group["Depth_m"].nunique() < 2:
            singles.extend(group.index.tolist())
        else:
            if color_mapper is None:
                x_values.extend(group[x_column].tolist() + [np.nan])
                depths.extend(group["Depth_m"].tolist() + [np.nan])
            else:
                group_color = color_mapper(profile_color_value(group, color_column, color_categorical))
                colored_segments.append(np.column_stack((group[x_column].to_numpy(dtype=float), group["Depth_m"].to_numpy(dtype=float))))
                segment_colors.append(group_color)
                marker_x.extend(group[x_column].tolist())
                marker_y.extend(group["Depth_m"].tolist())
                marker_colors.extend([group_color] * len(group))
    marker = marker if marker not in (None, "", " ", "None", "none") else "o"
    # Preserve existing uploaded-marker behavior unless explicitly configured.
    # 明示指定がなければ従来のアップロード点の表示方法を維持する。
    draw_line_markers = markersize > 3 if show_line_markers is None else show_line_markers
    if x_values:
        ax.plot(x_values, depths, color=color, linewidth=linewidth, linestyle=linestyle,
                alpha=alpha, label=label, zorder=zorder,
                marker=marker if draw_line_markers else None,
                markersize=markersize, markeredgecolor=markeredgecolor, markeredgewidth=markeredgewidth)
    if colored_segments:
        ax.add_collection(LineCollection(colored_segments, colors=segment_colors, linewidths=linewidth,
                                         linestyles=linestyle, alpha=alpha, label=label, zorder=zorder))
        if draw_line_markers:
            ax.scatter(marker_x, marker_y, c=marker_colors, marker=marker, s=markersize ** 2,
                       alpha=alpha, edgecolors=markeredgecolor, linewidths=markeredgewidth, zorder=zorder)
    point_rows = data.loc[data["_profile_group"].isna() | data.index.isin(singles)]
    if show_unconnected and not point_rows.empty:
        point_size = max(3, markersize) if unconnected_markersize is None else unconnected_markersize
        if color_mapper is None:
            ax.plot(point_rows[x_column], point_rows["Depth_m"], color=color, linestyle="None",
                    marker=marker, markersize=point_size, alpha=alpha,
                    markeredgecolor=markeredgecolor, markeredgewidth=markeredgewidth,
                    label=label if not x_values else "_nolegend_", zorder=zorder)
        else:
            colors = [color_mapper(profile_color_value(row.to_frame().T, color_column, color_categorical)) for _, row in point_rows.iterrows()]
            ax.scatter(point_rows[x_column], point_rows["Depth_m"], c=colors, marker=marker, s=point_size ** 2,
                       alpha=alpha, edgecolors=markeredgecolor, linewidths=markeredgewidth,
                       label=label if not colored_segments else "_nolegend_", zorder=zorder)
    return (int(data["_profile_method"].eq("insufficient observation identifiers").sum()),
            int(data["_profile_method"].eq("ambiguous repeated depths").sum()),
            int(data["_profile_method"].eq("site, cruise and date").sum()))


# =============================================================================
# Settings validation and restoration / 設定の検証と復元
# =============================================================================
def validate_profile_filters(filters):
    """Reject malformed saved filters before they reach Streamlit widgets. / 不正な保存フィルターが入力部品に渡る前に拒否する。"""
    envgeo_utils.validate_missing_filter_settings(filters)

    def finite_number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    for key in ("show", "apply_reference_filters", "uploaded_dataset_mode",
                "include_uploaded_dataset", "apply_upload_geography"):
        if key in filters and not isinstance(filters[key], bool):
            raise ValueError(f"Invalid filter {key}.")
    for key in ("selected_dataset", "selected_references", "selected_cruise"):
        if key in filters and (not isinstance(filters[key], list) or any(
            not isinstance(value, str) and not finite_number(value) for value in filters[key]
        )):
            raise ValueError(f"Invalid filter {key}.")
    months = filters.get("selected_months")
    if "selected_months" in filters and (not isinstance(months, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 12
        for value in months
    )):
        raise ValueError("Invalid filter selected_months.")
    for key in ("year_range", "longitude_range", "latitude_range", "depth_range",
                "salinity_range", "d18o_range", "temperature_range"):
        if key in filters:
            values = filters[key]
            if (not isinstance(values, list) or len(values) != 2
                    or not all(finite_number(value) for value in values)
                    or values[0] > values[1]):
                raise ValueError(f"Invalid filter {key}.")
    options = {
        "overlap_display_mode": (envgeo_utils.OVERLAP_DISPLAY_ALL,
                                 envgeo_utils.OVERLAP_DISPLAY_ONE_TO_ONE,
                                 envgeo_utils.OVERLAP_DISPLAY_STRONG),
        "area_filter_preset": (envgeo_utils.AREA_FILTER_MANUAL, *envgeo_utils.MAP_REGION_PRESETS),
    }
    for key, allowed in options.items():
        if key in filters and filters[key] not in allowed:
            raise ValueError(f"Invalid filter {key}.")


def unavailable_profile_datasets(reference, filters):
    """Find saved datasets that the current bundled input cannot provide. / 現在の同梱データに存在しない保存済みデータセットを探す。"""
    available = []
    if "Dataset" in reference:
        available = reference["Dataset"].fillna("no_name").replace(
            {"nan": "no_name", "None": "no_name", "": "no_name"}
        ).unique().tolist()
    available.append(envgeo_utils.UPLOADED_DATA_LABEL)
    return [value for value in filters.get("selected_dataset", []) if value not in available]


def render_profile_restore(loaded_code_fingerprints):
    """Validate and apply each compatible settings file once."""
    def explain_previous_filters():
        if st.session_state.get("depth_profile_restored_filters") is not None:
            st.info("The selected JSON was not applied. Filters from a previous restoration remain in effect; "
                    "they may have been changed since then. Review the current filters or use Clear restored filters.")

    generation = st.session_state.get("depth_profile_restore_file_generation", 0)
    file_key = f"depth_profile_restore_file_{generation}"
    with st.expander("Restore depth settings (JSON)", expanded=st.session_state.get(file_key) is not None):
        st.caption("Load the original uploaded data first. Compatible settings are applied automatically once.")
        file = st.file_uploader("Saved profile settings", type=["json"], key=file_key)
        if file is None:
            st.session_state.pop("depth_profile_auto_applied_file", None)
            st.session_state.pop("depth_profile_seen_settings_file", None)
            return
        if file.size > 1024 * 1024:
            st.error("Settings file is too large (maximum 1 MB).")
            explain_previous_filters()
            return
        # A fresh selection of identical content has a new Streamlit file ID.
        # Keep the ID alongside the hash so it can be applied again after clear.
        file_token = (str(getattr(file, "file_id", "")), hashlib.sha256(file.getvalue()).hexdigest())
        if st.session_state.get("depth_profile_seen_settings_file") != file_token:
            st.session_state["depth_profile_seen_settings_file"] = file_token
            st.session_state.pop("depth_profile_auto_applied_file", None)
        try:
            manifest = json.loads(file.getvalue().decode("utf-8-sig"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError("non-finite value")))
            if not isinstance(manifest, dict) or manifest.get("schema") not in ("envgeo-depth-profile-settings/1", "envgeo-depth-profile-settings/2"):
                raise ValueError("Unsupported Depth Profile settings format.")
            for section in ("inputs", "grouping", "filters", "display"):
                if not isinstance(manifest.get(section), dict):
                    raise ValueError(f"Missing or invalid {section} section.")
            envgeo_settings_compat.validate_uploaded_filename(manifest)
            saved_version_status = app_version_status(manifest.get("displayed_app_version"), version)
            validate_profile_filters(manifest["filters"])
            missing = manifest.get("missing_filter_fields", [])
            if not isinstance(missing, list) or any(not isinstance(value, str) for value in missing):
                raise ValueError("Invalid missing filter fields.")
            inp, group, display = manifest["inputs"], manifest["grouping"], manifest["display"]
            source = inp.get("reference_source_selection")
            if source not in (envgeo_utils.data_source_ENVGEO, envgeo_utils.data_source_AROUND_JAPAN, envgeo_utils.data_source_GLOBAL):
                raise ValueError("The saved data source is not available.")
            labels = {"d18O(VSMOW)": "d18O", "dD(VSMOW)": "dD", "d-excess": "d-excess", "Temperature (°C)": "Temperature_degC", "Salinity": "Salinity"}
            if labels.get(display.get("parameter_label")) != display.get("parameter_column"):
                raise ValueError("The saved profile parameter is invalid.")
            distance = group.get("distance_m")
            if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance) or not 1 <= distance <= 100000:
                raise ValueError("The saved profile distance is invalid.")
            for field in ("depth_limits_m", "x_limits", "figure_size_inches", "tick_counts"):
                values = display.get(field)
                if not isinstance(values, list) or len(values) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                    raise ValueError(f"Invalid {field}.")
            if display["depth_limits_m"][0] >= display["depth_limits_m"][1] or display["x_limits"][0] >= display["x_limits"][1]:
                raise ValueError("Axis minimum must be less than maximum.")
            if any(not 1 <= v <= 40 for v in display["figure_size_inches"]) or any(not isinstance(v, int) or not 4 <= v <= 40 for v in display["tick_counts"]):
                raise ValueError("Figure size or tick count is outside the supported range.")
            for field, low, high in (("line_width", .1, 10), ("point_size", 1, 30), ("opacity", 0, 1), ("tick_font_size", 4, 40), ("axis_label_font_size", 4, 40), ("legend_font_size", 4, 40)):
                value = display.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"Invalid {field}.")
            if display.get("line_style") not in ("Solid", "Dashed", "Dotted", "Dash-dot") or display.get("legend_position") not in ("Automatic", "Upper left", "Upper right", "Lower left", "Lower right", "Outside below") or display.get("isotope_label_style") not in envgeo_utils.ISOTOPE_LABEL_STYLES or display.get("map_style") not in envgeo_utils.MAP_MODE_OPTIONS:
                raise ValueError("A saved display option is not supported by this version.")
            for field in ("show_unconnected", "show_upload_without_month", "show_background", "show_title", "show_legend", "show_profile_markers"):
                if not isinstance(display.get(field), bool):
                    raise ValueError(f"Invalid {field}.")
            if not isinstance(group.get("bundled_inference_enabled"), bool):
                raise ValueError("Invalid inferred profiles setting.")
            if not isinstance(display.get("reverse_colormap", False), bool):
                raise ValueError("Invalid reverse colormap setting.")
            if not isinstance(display.get("profile_color"), str):
                raise ValueError("Invalid color parameter.")
            if manifest["schema"] == "envgeo-depth-profile-settings/2" and "color_range" not in display:
                raise ValueError("Missing color range setting.")
            color_range = display.get("color_range") if manifest["schema"].endswith("/2") else None
            if color_range is not None:
                if (not isinstance(color_range, list) or len(color_range) != 2
                        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e100 for v in color_range)
                        or color_range[0] >= color_range[1]):
                    raise ValueError("Invalid color range: the minimum must be less than the maximum.")
                if display["profile_color"] in ("3-month groups", "Single color") or display["profile_color"].startswith("Category: "):
                    raise ValueError("A color range requires a numeric color parameter.")
            if display.get("colormap") is not None and display.get("colormap") not in envgeo_utils.get_plotly_colormap_options():
                raise ValueError("The saved colormap is unavailable.")
            style = display.get("upload_marker_style")
            if not isinstance(style, dict) or not isinstance(style.get("match_reference"), bool) or style.get("color_mode") not in ("Use current colorbar when possible", "Fixed marker color"):
                raise ValueError("Invalid uploaded marker style.")
            if style.get("marker") not in envgeo_user_data.MARKER_OPTIONS.values() or style.get("line_style") not in envgeo_user_data.LINE_STYLE_OPTIONS.values():
                raise ValueError("Unsupported uploaded marker or line style.")
            for field, low, high in (("size", 1, 600), ("alpha", .1, 1), ("outline_width", 0, 5), ("line_width", .1, 10)):
                value = style.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"Invalid uploaded marker {field}.")
            for field in ("color", "outline_color"):
                value = style.get(field)
                if not isinstance(value, str) or len(value) != 7 or not value.startswith("#") or any(c not in "0123456789abcdefABCDEF" for c in value[1:]):
                    raise ValueError(f"Invalid uploaded marker {field}.")
            if not isinstance(inp.get("upload_column_mapping"), dict) or any(not isinstance(k, str) or (v is not None and not isinstance(v, str)) for k, v in inp.get("upload_column_mapping", {}).items()):
                raise ValueError("Missing or invalid uploaded-column mapping.")
            single = display.get("single_color")
            if single is not None and (not isinstance(single, str) or len(single) != 7 or not single.startswith("#") or any(c not in "0123456789abcdefABCDEF" for c in single[1:])):
                raise ValueError("Invalid single line color.")
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            st.error(f"Cannot read settings: {exc}")
            explain_previous_filters()
            return
        st.json({"source": source, "grouping": group, "filters": manifest["filters"], "display": display, "upload_column_mapping": inp["upload_column_mapping"]}, expanded=False)
        blocked = False
        reference = envgeo_utils.load_isotope_data(source)
        if profile_input_fingerprint(reference) != inp.get("reference_prepared_sha256_csv_utf8"):
            st.warning(f"Saved bundled data ({source}) differs from the current version. Settings cannot be applied automatically.")
            blocked = True
        else:
            current_source = st.session_state.get("depth_profile_data_source")
            if current_source != source:
                if st.session_state.get("depth_profile_auto_applied_file") == file_token:
                    st.warning(f"Current bundled data ({current_source}) differs from the saved selection ({source}). "
                               "Select the JSON again to restore the saved selection.")
                else:
                    st.info(f"Saved bundled data: {source}. Current selection: {current_source}. "
                            "If the inputs match, restoring will switch to the saved data.")
            else:
                st.success(f"Current bundled data ({source}) matches the saved data. "
                           "This does not compare the current filters or plot settings.")
        missing_datasets = unavailable_profile_datasets(reference, manifest["filters"])
        if missing_datasets:
            st.warning(f"Saved datasets are unavailable: {missing_datasets}. Settings cannot be applied automatically.")
            blocked = True
        upload = envgeo_utils.get_uploaded_data()
        mapping = inp["upload_column_mapping"]
        if not upload.empty and inp.get("upload_prepared_rows") == 0:
            st.warning("No uploaded data was used when these settings were saved. "
                       "In Uploaded data overlay, click Clear shared uploaded data, then select this settings JSON again to restore it.")
            blocked = True
        elif not upload.empty:
            missing = [v for v in mapping.values() if v and v != envgeo_user_data.COLUMN_NOT_ASSIGNED and v not in upload.columns]
            if missing:
                st.error(f"Saved uploaded columns are unavailable: {missing}. Load the original file first.")
                blocked = True
            else:
                mapped = envgeo_utils.apply_uploaded_column_mapping(upload, {k:v for k,v in mapping.items() if v and v != envgeo_user_data.COLUMN_NOT_ASSIGNED})
                if profile_input_fingerprint(mapped) != inp.get("upload_prepared_sha256_csv_utf8"):
                    st.warning("Uploaded input differs from the saved data; load the original data to automatically apply these settings.")
                    blocked = True
                else:
                    st.success("Uploaded input and column mapping match the saved fingerprint.")
        elif inp.get("upload_prepared_rows", 0):
            st.error("The original uploaded data is not loaded. Upload it before applying these settings.")
            blocked = True
        current_files = profile_code_fingerprints()
        if saved_version_status == "different":
            st.warning("The app version differs from the saved settings, so the resulting figure may differ.")
        elif saved_version_status == "missing":
            st.info("The saved settings do not record the app version, so version compatibility cannot be checked.")
        saved_files = manifest.get("code_sha256", {})
        saved_loaded = manifest.get("loaded_function_code_sha256", {})
        file_differences = [key for key in current_files if not isinstance(saved_files, dict) or current_files[key] != saved_files.get(key)]
        # Older files used a variable marshal encoding; compare file hashes instead.
        # 旧形式のmarshal指紋は変動するため、ファイルの指紋で確認する。
        stable_loaded_hashes = manifest.get("loaded_function_hash_method") == "code-attributes-v1"
        loaded_differences = [key for key in loaded_code_fingerprints if stable_loaded_hashes and (not isinstance(saved_loaded, dict) or loaded_code_fingerprints[key] != saved_loaded.get(key))]
        if not stable_loaded_hashes:
            st.caption("This older JSON uses a legacy function fingerprint; code files are compared instead.")
        if file_differences or loaded_differences:
            st.warning("Code differs from the saved run, so results may differ. Restart after code updates.")
            if file_differences:
                st.caption("Changed files: " + ", ".join(file_differences))
            if loaded_differences:
                st.caption("Changed loaded functions: " + ", ".join(loaded_differences))
        if group.get("algorithm") != "depth-profile-source-order-first-anchor-v1":
            st.warning("The saved grouping algorithm differs from this version; the grouping cannot be guaranteed identical.")
        runtime = manifest.get("runtime", {})
        if isinstance(runtime, dict) and any(runtime.get(k) != v for k, v in {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "streamlit": st.__version__}.items()):
            st.warning("Python or library versions differ from the saved run; results may differ.")
        if display.get("profile_color") == "Single color" and "single_color" not in display:
            st.warning("This older JSON does not record the single line color; the current color will be used.")
        if manifest.get("missing_filter_fields"):
            st.warning("The saved file lacks some filter settings: " + ", ".join(map(str, manifest["missing_filter_fields"])) + ". Those filters use their defaults.")
        st.caption("Settings do not contain the original data. Identical inputs, code and dependencies are needed for reproducibility.")
        if not blocked and st.session_state.get("depth_profile_auto_applied_file") != file_token:
            st.session_state["depth_profile_auto_applied_file"] = file_token
            st.session_state["depth_profile_pending_restore"] = manifest
            st.rerun()
        elif blocked:
            st.info("Automatic application requires matching data and the required columns.")
            if st.session_state.get("depth_profile_auto_applied_file") != file_token:
                explain_previous_filters()


def clear_restored_profile_filters():
    """Clear restored filters and detach the selected JSON before widgets render. / 部品の表示前に復元フィルターと選択JSONを解除する。"""
    for key in list(st.session_state):
        if key.startswith("depth_profile_restore::"):
            st.session_state.pop(key, None)
    for key in ("depth_profile_restored_filters", "depth_profile_restore_generation",
                "depth_profile_auto_applied_file", "depth_profile_seen_settings_file",
                "depth_profile_pending_restore", "depth_profile_restore_applied",
                "depth_profile_restored_source", "depth_profile_source_filters_reset"):
        st.session_state.pop(key, None)
    st.session_state["depth_profile_restore_file_generation"] = st.session_state.get("depth_profile_restore_file_generation", 0) + 1
    st.session_state["depth_profile_restore_cleared"] = True


def _widget_default(key, value):
    """Keep the current value synchronized when an interrupted run remounts a widget. / 中断後に部品が再表示されても現在の値を同期する。"""
    # Reassign even existing state before registering the widget: Streamlit then
    # sends the value to a newly mounted frontend instead of its implicit default.
    st.session_state[key] = st.session_state.get(key, value)
    return {}


def show_points_when_inference_disabled():
    """Show unconnected points when the user disables inferred lines. / 推定線をオフにしたとき線につながらない点を表示する。"""
    if not st.session_state.get("depth_profile_infer_global", True):
        st.session_state["depth_profile_show_unconnected"] = True


def apply_pending_profile_restore():
    """Apply before widgets exist / ウィジェット生成前に保存設定を適用する。"""
    manifest = st.session_state.pop("depth_profile_pending_restore", None)
    if not manifest:
        return
    inp, group, d = manifest["inputs"], manifest["grouping"], manifest["display"]
    source, param = inp["reference_source_selection"], d["parameter_label"]
    settings = {
        "depth_profile_data_source": source, "depth_profile_plot_parameter": param,
        "depth_profile_distance_m": float(group["distance_m"]), "depth_profile_infer_global": group["bundled_inference_enabled"],
        "depth_profile_color_parameter": d["profile_color"], "depth_profile_show_unconnected": d["show_unconnected"],
        "depth_profile_reverse_colormap": d.get("reverse_colormap", False),
        f"depth_profile_show_nodata_uploaded::{param}": d["show_upload_without_month"],
        "depth_profile_show_background": d["show_background"], "depth_profile_show_title": d["show_title"],
        "depth_profile_show_legend": d["show_legend"], "depth_profile_legend_position": d["legend_position"],
        "depth_profile_isotope_label_style": d["isotope_label_style"], "map_style_depth_profile": d["map_style"],
        "depth_profile_reference_line_width": float(d["line_width"]), "depth_profile_reference_line_style": d["line_style"],
        "depth_profile_reference_point_size": float(d["point_size"]), "depth_profile_reference_transparency": float(d["opacity"]),
        "depth_profile_show_line_markers": d["show_profile_markers"],
        f"depth_profile_range::{source}::depth_min": float(d["depth_limits_m"][0]),
        f"depth_profile_range::{source}::depth_max": float(d["depth_limits_m"][1]),
        f"depth_profile_range::{source}::{param}::x_min": float(d["x_limits"][0]),
        f"depth_profile_range::{source}::{param}::x_max": float(d["x_limits"][1]),
        f"depth_profile_figure_width::{param}": float(d["figure_size_inches"][0]),
        f"depth_profile_figure_height::{param}": float(d["figure_size_inches"][1]),
        f"depth_profile_tick_font_size::{param}": int(d["tick_font_size"]),
        f"depth_profile_label_font_size::{param}": int(d["axis_label_font_size"]),
        "depth_profile_legend_font_size": int(d["legend_font_size"]),
        f"depth_profile_x_tick_count::{param}": int(d["tick_counts"][0]),
        f"depth_profile_y_tick_count::{param}": int(d["tick_counts"][1]),
    }
    if d.get("single_color") and isinstance(d["single_color"], str):
        settings["depth_profile_single_color"] = d["single_color"]
    if d.get("colormap"):
        settings[f"depth_profile_cmap::{d['profile_color']}"] = d["colormap"]
    color_range = d.get("color_range") if manifest.get("schema") == "envgeo-depth-profile-settings/2" else None
    for index, suffix in enumerate(("min", "max")):
        key = f"depth_profile_color_{suffix}::{source}::{d['profile_color']}"
        if color_range is None:
            st.session_state.pop(key, None)
        else:
            settings[key] = float(color_range[index])
    for target, column in inp["upload_column_mapping"].items():
        if target in (d["parameter_column"], "Depth_m", "Month", "Latitude_degN", "Longitude_degE") and isinstance(column, str):
            settings[f"depth_profile_uploaded_column_{target}"] = column
    # Saved marker codes are converted back to the labels used by the controls.
    # 保存したマーカー記号を入力欄の表示名に戻す。
    style = d.get("upload_marker_style", {})
    for field, suffix in (("match_reference", "match_reference"), ("color_mode", "color_mode"), ("color", "marker_color"), ("size", "marker_size"), ("alpha", "marker_opacity"), ("outline_color", "outline_color"), ("outline_width", "outline_width"), ("line_width", "line_width")):
        if field in style:
            settings[f"depth_profile_uploaded_{suffix}"] = style[field]
    for field, choices, suffix in (("marker", envgeo_user_data.MARKER_OPTIONS, "marker_shape"), ("line_style", envgeo_user_data.LINE_STYLE_OPTIONS, "line_style")):
        value = next((label for label, code in choices.items() if code == style.get(field)), None)
        if value is not None:
            settings[f"depth_profile_uploaded_{suffix}"] = value
    st.session_state.update(settings)
    st.session_state["depth_profile_restored_filters"] = manifest["filters"]
    st.session_state["depth_profile_restored_source"] = source
    st.session_state.pop("depth_profile_source_filters_reset", None)
    st.session_state["depth_profile_restore_generation"] = st.session_state.get("depth_profile_restore_generation", 0) + 1
    st.session_state["depth_profile_restore_applied"] = {
        "source": source, "datasets": manifest["filters"].get("selected_dataset")
    }


@envgeo_utils.synchronized_matplotlib_page
def main():
    # =============================================================================
    # Page header / ページ見出し
    # =============================================================================
    envgeo_utils.page_heading('Depth Profile', version)

    st.button('Reload')
    # Snapshot loaded code at the same point for both export and import.
    # 読込済みコードの指紋は保存時と復元時に同じ実行位置で取得する。
    loaded_code_fingerprints = profile_loaded_function_fingerprints()
    apply_pending_profile_restore()
    restore_slot = st.sidebar.empty()
    restore_filter_notice_slot = st.sidebar.empty()
    restored_summary = st.session_state.pop('depth_profile_restore_applied', None)
    if restored_summary:
        datasets = restored_summary.get("datasets")
        dataset_message = f" Selected datasets: {', '.join(map(str, datasets)) or '(none)'}." if datasets is not None else ""
        st.success(f"Saved settings applied. Bundled data: {restored_summary['source']}.{dataset_message} Check the resulting figure and filters.")

    # =============================================================================
    # Data-source selection / データソースの選択
    # =============================================================================
    data_source_ENVGEO = envgeo_utils.data_source_ENVGEO
    data_source_AROUND_JAPAN = envgeo_utils.data_source_AROUND_JAPAN
    data_source_GLOBAL = envgeo_utils.data_source_GLOBAL
    ref_data = st.radio("Data source (see Home > About):", (data_source_ENVGEO, data_source_AROUND_JAPAN, data_source_GLOBAL), horizontal=True, key="depth_profile_data_source")
    saved_source = st.session_state.get("depth_profile_restored_source")
    if saved_source is not None and ref_data != saved_source:
        for key in list(st.session_state):
            if key.startswith("depth_profile_restore::"):
                st.session_state.pop(key, None)
        for key in ("depth_profile_restored_filters", "depth_profile_restore_generation", "depth_profile_restored_source"):
            st.session_state.pop(key, None)
        st.session_state["depth_profile_source_filters_reset"] = True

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

    # Read the current parameter before loading/filtering; the widget is rendered below.
    # 読込・絞り込み前に選択値を読み、ウィジェットは図の直上に表示する。
    plot_element = st.session_state.get("depth_profile_plot_parameter", "d18O(VSMOW)")

    if plot_element == "d18O(VSMOW)":
        X_data = "d18O"
        Y_data = "Depth_m"


        X_label = r"$\delta^{18}$O"
        Y_label = "water depth (m)"


        iso_scale_X = "(VSMOW)"
        iso_scale_Y = ""

        # Dataset-specific initial axis range / データセット別の初期軸範囲
        if ref_data == data_source_GLOBAL:
            fig_x_min, fig_x_max = -20.0, 4.0
        elif ref_data == data_source_ENVGEO:
            fig_x_min, fig_x_max = -1.4, 0.6
        else:
            fig_x_min, fig_x_max = -1.4, 0.6


    elif plot_element == "dD(VSMOW)":
        X_data = "dD"
        Y_data = "Depth_m"

        X_label = r"$\delta$D"
        Y_label = "water depth (m)"

        iso_scale_X = "(VSMOW)"
        iso_scale_Y = ""

        if ref_data == data_source_GLOBAL:
            fig_x_min, fig_x_max = -150.0, 50.0
        elif ref_data == data_source_ENVGEO:
            fig_x_min, fig_x_max = -20.0, 10.0
        else:
            fig_x_min, fig_x_max = -30.0, 20.0

    elif plot_element == "d-excess":
        X_data = "d-excess"
        Y_data = "Depth_m"

        X_label = "d-excess"
        Y_label = "water depth (m)"

        iso_scale_X = ""
        iso_scale_Y = ""

        if ref_data == data_source_GLOBAL:
            fig_x_min, fig_x_max = -30.0, 40.0
        elif ref_data == data_source_ENVGEO:
            fig_x_min, fig_x_max = -5.0, 25.0
        else:
            fig_x_min, fig_x_max = -10.0, 30.0

    elif plot_element == "Temperature (°C)":
        X_data = "Temperature_degC"
        Y_data = "Depth_m"

        X_label = "Temperature(°C)"
        Y_label = "water depth (m)"

        iso_scale_X = ""
        iso_scale_Y = ""

        if ref_data == data_source_GLOBAL:
            fig_x_min, fig_x_max = -3, 35
        elif ref_data == data_source_ENVGEO:
            fig_x_min, fig_x_max = -2, 30
        else:
            fig_x_min, fig_x_max = -2, 30


    elif plot_element == "Salinity":
        X_data = "Salinity"
        Y_data = "Depth_m"

        X_label = "Salinity"
        Y_label = "water depth (m)"

        iso_scale_X = ""
        iso_scale_Y = ""

        if ref_data == data_source_GLOBAL:
            fig_x_min, fig_x_max = 0, 40
        elif ref_data == data_source_ENVGEO:
            fig_x_min, fig_x_max = 28, 36
        else:
            fig_x_min, fig_x_max = 28, 36

    else:
        pass

    # =============================================================================
    # Data loading and uploaded overlay / データ読込とアップロード重ね表示
    # =============================================================================
    df_original = envgeo_utils.load_isotope_data(ref_data)
    # Widget state is read before filtering so changing it rebuilds both sources.
    # 設定変更時は絞り込み前に両方の境界を作り直す。
    profile_distance = float(st.session_state.get("depth_profile_distance_m", 100.0))
    inferred_lookup = build_inferred_profile_lookup(df_original, distance_m=profile_distance)
    df1 = df_original

    if df_original.empty:
        st.warning("No data available for the selected conditions.")
        return
    embedded_in_integrated = (
        st.session_state.get(envgeo_utils.INTEGRATED_EMBEDDED_PAGE_KEY)
        == "37_Depth_Profile.py"
    )
    upload_controls = envgeo_user_data.sidebar_uploaded_data("depth_profile", embedded=embedded_in_integrated)
    if embedded_in_integrated:
        uploaded_df = envgeo_utils.get_uploaded_data()
    else:
        uploaded_df = envgeo_user_data.render_upload_panel(
            "depth_profile",
            f"Requires {X_data} and Depth_m for the depth profile; "
            "latitude and longitude are optional and used for the location map.",
            container=upload_controls,
        )
    uploaded_df = envgeo_user_data.render_column_controls(
        uploaded_df,
        {
            f"X parameter ({X_data})": X_data,
            "Depth (Depth_m)": "Depth_m",
        },
        "depth_profile",
        optional_roles={
            "Month (optional)": "Month",
            "Latitude (Latitude_degN)": "Latitude_degN",
            "Longitude (Longitude_degE)": "Longitude_degE",
        },
        container=upload_controls,
    )
    # Validate after the upload widget has updated shared session data, while
    # retaining the restore panel's original position in the sidebar.
    with envgeo_settings_compat.sidebar_load_settings(restore_slot, key="depth_profile_load_settings"):
        render_profile_restore(loaded_code_fingerprints)
    with restore_filter_notice_slot.container():
        if st.session_state.get("depth_profile_source_filters_reset"):
            st.info("The data source changed, so restored filters were cleared. Remove the selected JSON if present, then select it again to restore its saved settings.")
        if st.session_state.pop("depth_profile_restore_cleared", False):
            st.success("Restored filters and the selected settings file were cleared.")
        if st.session_state.get("depth_profile_restored_filters") is not None:
            st.info("Filters were previously restored from a settings file. You can change them; current filters remain in effect when uploaded data changes. If uploaded rows are missing, check that Uploaded data is selected under Select sub-dataset, and review Reference and other filters.")
            st.button("Clear restored filters", key="depth_profile_clear_restored_filters", on_click=clear_restored_profile_filters)
    # Keep the mapped, unfiltered input for the reproducibility fingerprint.
    # 列対応後・フィルター前の入力を照合用に保持する。
    uploaded_full_input = uploaded_df.copy()
    restore_saved = False
    saved_metadata = saved_profile_metadata(uploaded_df)
    if saved_metadata or "EnvGeo profile group ID" in uploaded_df.columns:
        restore_saved = st.checkbox(
            "Use saved profile groups from uploaded CSV",
            value=False,
            help="Restore the groups recorded by Depth Profile. Filter and display settings can still change the visible lines.",
            key="depth_profile_restore_saved_groups",
        )
        if restore_saved and not saved_metadata and "EnvGeo profile export ID" not in uploaded_df.columns:
            st.warning("This older CSV has no export ID. Do not combine rows from different exports: matching group IDs could connect unrelated profiles.")
    uploaded_df = assign_uploaded_profile_groups(uploaded_df, profile_distance, restore_saved=restore_saved)
    uploaded_style = envgeo_user_data.render_marker_style_controls(
        uploaded_df,
        "depth_profile",
        include_line=True,
        marker_size_default=10,
        marker_size_min=1,
        marker_size_step=1,
        enable_reference_match=True,
        container=upload_controls,
    )
    upload_profile_style = dict(uploaded_style)
    # =============================================================================
    # Keep the upload control visible even when filters select no uploaded rows.
    # フィルター後にアップロード行が0件でも設定を表示する。
    has_uploaded_data = not uploaded_df.empty
    # Shared sidebar filtering / 共通サイドバーによるデータ絞り込み
    # =============================================================================
    # Remember upload-only columns before combining: they must not become
    # apparent reference columns after the combined table is split again.
    upload_only_columns = uploaded_df.columns.difference(df1.columns)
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
         uploaded_df=uploaded_df, uploaded_filter_key="depth_profile",
         uploaded_dataset_label=envgeo_utils.UPLOADED_DATA_LABEL,
         allow_upload_geographic_bypass=True,
         restored_filters=st.session_state.get("depth_profile_restored_filters"),
         restore_prefix=(f"depth_profile_restore::{st.session_state['depth_profile_restore_generation']}" if "depth_profile_restore_generation" in st.session_state else None),
     )
    filtered_profile_df = df1.copy()
    df1, uploaded_df = envgeo_utils.split_uploaded_rows(
        filtered_profile_df, envgeo_utils.UPLOADED_DATA_LABEL
    )
    df1 = df1.drop(columns=upload_only_columns, errors="ignore")

    # Count rows with both the selected parameter and depth; dD/d-excess can be sparse.
    # アップロード行だけの選択にも対応するため、絞り込み後の統合テーブルで数える。
    data_found = len(finite_profile_rows(filtered_profile_df, X_data))
    if data_found == 1:
        # Keep controls and tables available for a single observation.
        # 1点だけでも表示設定と表を利用できるようにする。
        st.info('Only one data point is available; enable unconnected points to display it.')
    if data_found == 0:
        st.warning(f"No valid {plot_element} depth-profile data are available for the selected conditions.")
        # Keep the controls available so a different parameter can be selected.
        # 別の項目を選べるよう、設定を表示するまで停止しない。

    # =============================================================================
    # Gap rows and coordinate aliases / 区切り空白行と座標列の別名
    # =============================================================================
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

    # Figure controls above the plot / 図の直上に表示設定を配置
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
    </style>""", unsafe_allow_html=True)
    with st.popover(":blue-background[**Figure controls (click to open)**]",
                    **envgeo_utils.stretch_width_kwargs(st.popover)):
        control_body = st.container(height=240, border=False, key="depth_profile_figure_controls")
        with control_body:
            st.markdown(envgeo_utils.AUTO_APPLY_SCROLL_NOTE)
            st.markdown("**Display**")
            # Display controls / 図の表示設定
            display_left, display_right = st.columns(2)
            with display_left:
                plot_all_data = st.checkbox(
                    "Show background data", **_widget_default("depth_profile_show_background", True),
                    help=getattr(envgeo_utils, "BACKGROUND_DATA_HELP_TEXT", "Show the unfiltered dataset behind the currently filtered data for context."),
                    key="depth_profile_show_background",
                )
                show_legend = st.checkbox("Show legend", **_widget_default("depth_profile_show_legend", True), key="depth_profile_show_legend",
                                          help="Show or hide the legend in the figure and downloaded image.")
            with display_right:
                show_figure_title = st.checkbox("Show figure title", **_widget_default("depth_profile_show_title", True), key="depth_profile_show_title",
                                                help="Show or hide the title and filter conditions in the figure and downloaded image.")
                # Unconnected points are hidden initially / 線のない点は初期状態で非表示。
                show_unconnected = st.checkbox(
                    "Show points without connecting lines", **_widget_default("depth_profile_show_unconnected", False),
                    help="Show single observations and points that cannot be grouped into a reliable profile. Turning off inferred bundled profiles enables this option; you can turn it off again.",
                    key="depth_profile_show_unconnected",
                )
            st.number_input(
                "Profile distance limit (m)", min_value=1.0, max_value=100000.0,
                **_widget_default("depth_profile_distance_m", 100.0), step=100.0, key="depth_profile_distance_m",
                help="Maximum distance from the first sample when inferring a profile without an ID. "
                     "For example, enter 500 or 1000 m. Same-day samples can still be different casts; "
                     "time differences do not automatically split a profile.",
            )
            display_options = st.container()
            st.markdown("**Plot parameter**")
            plot_element = st.radio(
                "Profile parameter",
                ("d18O(VSMOW)", "dD(VSMOW)", "d-excess", "Temperature (°C)", "Salinity"),
                horizontal=True,
                help="Choose the seawater parameter plotted on the horizontal axis against water depth.",
                key="depth_profile_plot_parameter",
            )
            # Color whole profiles by the mean of their drawable measurements.
            # 描画対象の観測値の平均でプロファイル全体を色分けする。
            st.markdown("**Colors**")
            color_columns = mean_color_options(df1, uploaded_df)
            category_columns = category_color_options(df1, uploaded_df)
            color_options = ["3-month groups", "Single color"] + color_columns + [f"Category: {col}" for col in category_columns]
            # If the input changed, avoid selecting a column that no longer exists.
            # 入力変更で選択列がなくなった場合は、安全な表示に戻す。
            current_color = st.session_state.get("depth_profile_color_parameter")
            if current_color is not None and current_color not in color_options:
                st.warning(f"Saved color parameter is unavailable: {current_color}. Using 3-month groups.")
                st.session_state["depth_profile_color_parameter"] = "3-month groups"
            color_col, cmap_col = st.columns(2)
            with color_col:
                profile_color = st.selectbox(
                    "Color parameter", color_options, key="depth_profile_color_parameter",
                    help="Numeric parameters color each profile by the mean of its drawable values; longitude uses a circular mean.",
                )
            profile_single_color = "#2864c7"
            profile_cmap_label = None
            profile_reverse_colormap = False
            color_categorical = profile_color.startswith("Category: ")
            color_column = profile_color.removeprefix("Category: ") if color_categorical else profile_color
            if profile_color == "Single color":
                with cmap_col:
                    profile_single_color = st.color_picker("Line color", **_widget_default("depth_profile_single_color", "#2864c7"), key="depth_profile_single_color")
            elif color_categorical:
                st.caption("Profiles with no valid category or conflicting values use gray.")
            elif profile_color != "3-month groups":
                with cmap_col:
                    cmap_options = envgeo_utils.get_plotly_colormap_options(profile_color)
                    profile_cmap_label = st.selectbox("Colormap", list(cmap_options), key=f"depth_profile_cmap::{profile_color}")
                    profile_reverse_colormap = st.checkbox("Reverse colormap", value=False, key="depth_profile_reverse_colormap")
                st.caption("Lines use the profile mean; profiles without valid color values use gray.")

            # Fill after drawable profile means are computed below.
            # 描画対象プロファイルの平均を計算した後に色範囲を表示する。
            color_range_slot = st.empty()

            st.markdown("**Lines and markers**")
            line_col, style_col = st.columns(2)
            with line_col:
                profile_line_width = st.number_input(
                    "Line width", min_value=0.1, max_value=10.0, **_widget_default("depth_profile_reference_line_width", 0.6), step=0.1,
                    key="depth_profile_reference_line_width",
                    help="Line width for filtered reference profiles.",
                )
                profile_point_size = st.number_input(
                    "Point size", min_value=1.0, max_value=30.0, **_widget_default("depth_profile_reference_point_size", 3.0), step=1.0,
                    key="depth_profile_reference_point_size",
                    help="Size of unconnected points and optional markers on profile lines.",
                )
            with style_col:
                profile_line_label = st.selectbox(
                    "Line style", ["Solid", "Dashed", "Dotted", "Dash-dot"],
                    key="depth_profile_reference_line_style",
                    help="Line style for filtered reference profiles.",
                )
                show_profile_markers = st.checkbox(
                    "Show markers on profile lines", value=False,
                    key="depth_profile_show_line_markers",
                    help="Show a marker at each measurement on connected profiles.",
                )
            profile_line_style = envgeo_user_data.LINE_STYLE_OPTIONS[profile_line_label]
            alpha_selected = st.slider(
                "Transparency (Filtered Plot)", min_value=0.0, max_value=1.0,
                **_widget_default("depth_profile_reference_transparency", 1.0), step=0.05, key="depth_profile_reference_transparency",
            )

    # Reuse source boundaries after filtering. / 絞り込み後も元の区切りを使う。
    filtered_inferred_lookup = inferred_lookup

    # Continue populating the same panel after filtering.
    # 絞り込み後に同じパネルへ残りの設定を追加する。
    with display_options:
            # Inferred lines are not confirmed casts / 推定線は同一観測の確定ではない。
            inferred_sources = set()
            if inferred_lookup and st.checkbox(
                "Show inferred bundled profiles", **_widget_default("depth_profile_infer_global", True),
                help=("Group adjacent rows in each original bundled workbook using reference, coordinates, year, month, available day, cruise, station and profile/cast ID before filtering. "
                      "Missing values can match; profiles may combine separate observations or repeated depths. "
                      "Uploads use their own observation identifiers."),
                key="depth_profile_infer_global",
                on_change=show_points_when_inference_disabled,
            ):
                inferred_sources = {source for source, _ in inferred_lookup}

            # Only show upload-specific controls when uploaded rows are present.
            # アップロード行がある場合のみ専用設定を表示する。
            show_nodata_uploaded = True
            if has_uploaded_data:
                # Uploaded rows without month information / 月情報がないアップロード行
                show_nodata_uploaded = st.checkbox(
                    "Show uploaded data without Month information",
                    **_widget_default(f"depth_profile_show_nodata_uploaded::{plot_element}", True),
                    key=f"depth_profile_show_nodata_uploaded::{plot_element}",
                    help=(
                        "Include uploaded rows with a missing or invalid month in the profile "
                        "and its location map. This applies for every color parameter, including "
                        "fixed colors. In 3-month groups, month-missing rows use the fixed marker "
                        "color; other modes use the selected color and upload style. A missing "
                        "color value is a separate condition. Hidden rows are marked as not "
                        "plotted in the CSV."
                    ),
                )


    with control_body:
            st.markdown("**Axis ranges**")
            # Keep existing source defaults while allowing precise axis limits.
            # 既存のデータソース別初期値を保ち、軸範囲を数値指定する。
            depth_default_max = 500 if ref_data == data_source_ENVGEO else 2000
            range_key = f"depth_profile_range::{ref_data}"
            min_col, max_col = st.columns(2)
            with min_col:
                fig_depth_min = st.number_input(
                    "Depth minimum (m)", min_value=0, **_widget_default(f"{range_key}::depth_min", 0), step=1,
                    key=f"{range_key}::depth_min",
                )
                lim_min_X = st.number_input(
                    "X-axis minimum", **_widget_default(f"{range_key}::{plot_element}::x_min", float(fig_x_min)), step=0.1, format="%.2f",
                    key=f"{range_key}::{plot_element}::x_min",
                )
            with max_col:
                fig_depth_max = st.number_input(
                    "Depth maximum (m)", min_value=0, **_widget_default(f"{range_key}::depth_max", depth_default_max), step=1,
                    key=f"{range_key}::depth_max",
                )
                lim_max_X = st.number_input(
                    "X-axis maximum", **_widget_default(f"{range_key}::{plot_element}::x_max", float(fig_x_max)), step=0.1, format="%.2f",
                    key=f"{range_key}::{plot_element}::x_max",
                )
            invalid_axis_ranges = fig_depth_min >= fig_depth_max or lim_min_X >= lim_max_X
            if invalid_axis_ranges:
                st.warning("For each axis, the minimum must be less than the maximum.")

            st.markdown("**Figure formatting**")
            # Isotope notation / 同位体の表記
            isotope_style = st.selectbox(
                "Isotope label style", envgeo_utils.ISOTOPE_LABEL_STYLES,
                key="depth_profile_isotope_label_style",
            )

            # Figure size / 図の寸法
            fig_size_col1, fig_size_col2 = st.columns(2)
            with fig_size_col1:
                sld_fig_size_min_X = st.number_input(
                    "Figure width",
                    min_value=1.0,
                    max_value=40.0,
                    **_widget_default(f"depth_profile_figure_width::{plot_element}", 8.0),
                    step=0.5,
                    key=f"depth_profile_figure_width::{plot_element}",
                    help="Set the figure width in inches.",
                )
            with fig_size_col2:
                sld_fig_size_max_Y = st.number_input(
                    "Figure height",
                    min_value=1.0,
                    max_value=40.0,
                    **_widget_default(f"depth_profile_figure_height::{plot_element}", 12.0),
                    step=0.5,
                    key=f"depth_profile_figure_height::{plot_element}",
                    help="Set the figure height in inches.",
                )



            # Font sizes / フォントサイズ
            font_col1, font_col2 = st.columns(2)
            with font_col1:
                sld_font_size_min_S = st.number_input(
                    "Tick font size",
                    min_value=4,
                    max_value=40,
                    **_widget_default(f"depth_profile_tick_font_size::{plot_element}", 16),
                    step=1,
                    key=f"depth_profile_tick_font_size::{plot_element}",
                )
            with font_col2:
                sld_font_size_max_L = st.number_input(
                    "Label font size",
                    min_value=4,
                    max_value=40,
                    **_widget_default(f"depth_profile_label_font_size::{plot_element}", 20),
                    step=1,
                    key=f"depth_profile_label_font_size::{plot_element}",
                )

            # Legend font and position / 凡例の文字サイズと位置
            legend_size_col, legend_position_col = st.columns(2)
            with legend_size_col:
                legend_font_size = st.number_input(
                    "Legend font size", min_value=4, max_value=40,
                    **_widget_default("depth_profile_legend_font_size", int(sld_font_size_min_S)), step=1,
                    key="depth_profile_legend_font_size",
                    help="Adjust the legend text independently of tick labels.",
                )
            with legend_position_col:
                legend_position = st.selectbox(
                    "Legend position",
                    ["Automatic", "Upper left", "Upper right", "Lower left", "Lower right", "Outside below"],
                    key="depth_profile_legend_position",
                    help="Choose automatic placement, a corner, or below the figure.",
                )


            # Tick counts / 目盛り数
            tick_col1, tick_col2 = st.columns(2)
            with tick_col1:
                tick_interval_min_X = st.number_input(
                    "X tick count",
                    min_value=4,
                    max_value=40,
                    **_widget_default(f"depth_profile_x_tick_count::{plot_element}", 11),
                    step=1,
                    key=f"depth_profile_x_tick_count::{plot_element}",
                )
            with tick_col2:
                tick_interval_max_Y = st.number_input(
                    "Y tick count",
                    min_value=4,
                    max_value=40,
                    **_widget_default(f"depth_profile_y_tick_count::{plot_element}", 11),
                    step=1,
                    key=f"depth_profile_y_tick_count::{plot_element}",
                )


    if inferred_lookup and not inferred_sources and not show_unconnected:
        st.info("Inferred bundled profiles and unconnected points are off. To see unconnected observations, enable Show points without connecting lines in Figure controls.")

    if invalid_axis_ranges:
        st.warning("The profile figure cannot be drawn because an axis minimum is not less than its maximum. Open Figure controls and correct the axis ranges. The map and CSV downloads remain available.")

    # Derive one common scale from the means of drawable reference/upload profiles.
    # 描画対象の同梱・アップロードの平均値から共通の色範囲を作る。
    mean_color_mapper = None
    mean_color_scale = None
    profile_color_range = None
    invalid_color_range = False
    if profile_color not in ("3-month groups", "Single color"):
        use_upload_colormap = (uploaded_style.get("match_reference", False) or
                               uploaded_style.get("color_mode") == "Use current colorbar when possible")
        color_means = [profile_means(df1, X_data, color_column, show_unconnected,
                                     filtered_inferred_lookup, inferred_sources, categorical=color_categorical)]
        if not uploaded_df.empty and use_upload_colormap:
            color_means.append(profile_means(uploaded_df, X_data, color_column, show_unconnected,
                                             allow_missing_month=show_nodata_uploaded, categorical=color_categorical))
        mean_values = [value for values in color_means for value in values]
        category_names = []
        if color_categorical:
            from matplotlib.colors import ListedColormap
            category_names = sorted({str(value) for value in mean_values if value is not None})
            palette = plt.get_cmap("tab20" if len(category_names) <= 20 else "turbo")
            profile_cmap = ListedColormap([palette(i / max(1, len(category_names)-1)) for i in range(max(1, len(category_names)))])
            category_index = {value: i for i, value in enumerate(category_names)}
            if category_names:
                mean_color_scale = Normalize(vmin=-0.5, vmax=len(category_names)-0.5)
            def mean_color_mapper(value):
                return profile_cmap(mean_color_scale(category_index[str(value)])) if value is not None and str(value) in category_index else "#999999"
        else:
            mean_values = np.asarray(mean_values, dtype=float)
            mean_values = mean_values[np.isfinite(mean_values)]
            profile_cmap = envgeo_utils.get_matplotlib_colormap(profile_color, profile_cmap_label)
            if profile_reverse_colormap:
                profile_cmap = profile_cmap.reversed()
            if len(mean_values):
                default_low, default_high = envgeo_utils.readable_color_range(pd.Series(mean_values))
                step, number_format = envgeo_utils.upload_color_input_format((default_low, default_high))
                min_key = f"depth_profile_color_min::{ref_data}::{profile_color}"
                max_key = f"depth_profile_color_max::{ref_data}::{profile_color}"
                with color_range_slot.container():
                    st.markdown("Colorbar range")
                    st.caption("The range applies to profile means and the location map. Values outside it use the end colors.")
                    lower_col, upper_col = st.columns(2)
                    with lower_col:
                        lower = st.number_input("Color minimum", **_widget_default(min_key, default_low), step=step, format=number_format, key=min_key)
                    with upper_col:
                        upper = st.number_input("Color maximum", **_widget_default(max_key, default_high), step=step, format=number_format, key=max_key)
                    invalid_color_range = not (math.isfinite(lower) and math.isfinite(upper) and -1e100 <= lower < upper <= 1e100)
                    if invalid_color_range:
                        st.warning("Color minimum must be less than color maximum. The automatic range is used until corrected; settings cannot be saved yet.")
                if invalid_color_range:
                    lower, upper = default_low, default_high
                else:
                    profile_color_range = [float(lower), float(upper)]
                mean_color_scale = Normalize(vmin=lower, vmax=upper)
            else:
                color_range_slot.caption("No drawable profiles have valid values for the colorbar.")
            def mean_color_mapper(value):
                return profile_cmap(mean_color_scale(value)) if mean_color_scale is not None and np.isfinite(value) else "#999999"

    if not invalid_axis_ranges:
        # Keep the summary visible and group optional details in one place.
        # 件数を表示し、詳細な説明はひとつにまとめる。
        profile_summary = st.empty()
        profile_details = st.expander("Profile details", expanded=False)

        # -----------------------------------------------------------------------------
        # Figure and title / 図と図題
        # -----------------------------------------------------------------------------
        fig = envgeo_utils.new_matplotlib_figure(figsize=(sld_fig_size_min_X, sld_fig_size_max_Y), dpi=150)

        fig.subplots_adjust(wspace=0.3, hspace=0.3)

        plt.rcParams["font.size"] = 16




        # Figure title and file name / 図題とファイル名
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

        # Wrap long filter conditions so saved figures remain readable.
        # 保存図では長いフィルター条件を折り返し、図幅内に収める。
        wrapped_sub_title = "\n".join(textwrap.wrap(f"Filter: {sub_title}", width=62))
        title_head = f"{main_title}\n{wrapped_sub_title}"
        title_head2 = title_head.replace('_', ' ')

        if show_figure_title:
            fig.suptitle(title_head2, fontsize=max(12, sld_font_size_max_L - 5), y=0.97)
        fig.subplots_adjust(top=0.89 if show_figure_title else 0.95)










        # -----------------------------------------------------------------------------
        # Profile drawing constants / プロファイル描画の共通設定
        # -----------------------------------------------------------------------------
        ax_length = 5

        # -----------------------------------------------------------------------------
        # Depth profile / 深度プロファイル
        # -----------------------------------------------------------------------------
        X_Y = 1

        X_Y_C = "gray"
        X_Y_M = " "


        X_Y_add = 1



        alpha_all = 0.4
        X_Y_C_add_each = 1

        # Invert the vertical axis so increasing depth is downward.
        # 深くなる方向が下になるよう、鉛直軸を反転する。
        lim_min_Y = fig_depth_max
        lim_max_Y = fig_depth_min




        # """ここからdepth"""
        if X_Y == 1:

            grid = plt.GridSpec(1,1, )
            ax = fig.add_subplot(grid[0, 0])

            profile_axis_label = (envgeo_utils.isotope_figure_label(X_data, isotope_style, reference="VSMOW" if X_data in ("d18O", "dD") else None)
                                  if X_data in ("d18O", "dD", "d-excess") else X_label + iso_scale_X)
            ax.set_xlabel(profile_axis_label, fontsize=sld_font_size_max_L)
            ax.set_ylabel(Y_label + iso_scale_Y, fontsize=sld_font_size_max_L)



            # 対象列と水深があるデータだけをプロットする。
            # dD / d-excessは欠損が多いため、除外数を表示してから空白行を挿入する。
            df_all_no_gap = df_original.dropna(how='all')
            df_all_valid = finite_profile_rows(df_all_no_gap, X_data).reset_index(drop=True)
            excluded_all = len(df_all_no_gap) - len(df_all_valid)
            if excluded_all > 0:
                profile_details.caption(
                    f":gray[Background profile: {len(df_all_valid):,} samples with valid values "
                    f"and {excluded_all:,} excluded due to missing or invalid {plot_element} or depth values.]"
                )

            if plot_all_data:
                background_missing, background_ambiguous, background_assumed = draw_profile_groups(
                    ax, df_all_valid, X_data, color=X_Y_C, linewidth=0.5,
                    linestyle="-", alpha=alpha_all, label="ALL", show_unconnected=show_unconnected, inferred_lookup=inferred_lookup, inferred_sources=inferred_sources)
                if background_missing or background_ambiguous:
                    profile_details.caption(f":gray[Background points without connecting lines (shown if enabled): {background_missing:,} with incomplete identifiers; {background_ambiguous:,} with repeated depths and ambiguous grouping.]")

            ax.set_xlim(lim_min_X, lim_max_X)
            ax.set_ylim(lim_min_Y, lim_max_Y)

            ax.tick_params(labelsize=sld_font_size_min_S)

            ax.set_xticks(np.linspace(lim_min_X, lim_max_X,tick_interval_min_X))
            ax.set_yticks(np.linspace(lim_min_Y, lim_max_Y, tick_interval_max_Y))





            if plot_element == "d18O(VSMOW)":
                ax.xaxis.set_major_formatter(FormatStrFormatter("%+.1f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.f"))

            elif plot_element in ["dD(VSMOW)", "d-excess"]:
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.f"))


            elif plot_element == "Temperature (°C)":
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.f"))

                lim_max_X = 30


            elif plot_element == "Salinity":
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.f"))


            else:
                pass



            ax.tick_params(length=ax_length)


            #追加で強調プロットをする場合
            if X_Y_add == 1:

                if X_Y_C_add_each == 1:


                    df_add_no_gap = df1.dropna(how='all')
                    df_add_valid = finite_profile_rows(df_add_no_gap, X_data).reset_index(drop=True)
                    excluded_add = len(df_add_no_gap) - len(df_add_valid)
                    visible_ref = profile_visibility(df_add_no_gap, X_data, show_unconnected, inferred_lookup=filtered_inferred_lookup, inferred_sources=inferred_sources)
                    profile_summary.markdown(
                        f":blue[Selected profile: {int(visible_ref.sum()):,} / {len(df_add_no_gap):,} plotted "
                        "(others lack valid values or are hidden by display settings).]"
                    )

                    # Group lines by observation, with month bands used only for color.
                    # 月帯は色だけに使い、観測単位ごとに線を分ける。
                    df_fig_add = df_add_valid
                    month_bands = [((1, 3), "blue", "1-3"), ((4, 6), "green", "4-6"),
                                   ((7, 9), "orange", "7-9"), ((10, 12), "purple", "10-12")]
                    reference_month = pd.to_numeric(df_fig_add.get("Month", pd.Series(np.nan, index=df_fig_add.index)), errors="coerce")
                    ref_missing = ref_ambiguous = ref_assumed = 0
                    for (month_min, month_max), color, label in month_bands:
                        subset = df_fig_add.loc[reference_month.between(month_min, month_max)]
                        if profile_color != "3-month groups":
                            color, label = profile_single_color, "Reference data"
                        missing, ambiguous, assumed = draw_profile_groups(ax, subset, X_data, color=color,
                            linewidth=profile_line_width, linestyle=profile_line_style, alpha=alpha_selected, label=label, markersize=profile_point_size, show_line_markers=show_profile_markers, unconnected_markersize=profile_point_size, show_unconnected=show_unconnected, inferred_lookup=filtered_inferred_lookup, inferred_sources=inferred_sources, color_mapper=mean_color_mapper, color_column=color_column, color_categorical=color_categorical)
                        ref_missing += missing
                        ref_ambiguous += ambiguous
                        ref_assumed += assumed
                    # Missing months use a neutral color instead of disappearing.
                    # 月が不明な同梱点も中立色で表示する。
                    subset = df_fig_add.loc[~reference_month.between(1, 12).fillna(False)]
                    missing, ambiguous, assumed = draw_profile_groups(ax, subset, X_data, color=profile_single_color if profile_color == "Single color" else "gray",
                        linewidth=profile_line_width, linestyle=profile_line_style, alpha=alpha_selected, label="Reference (no month)" if profile_color == "3-month groups" else "Reference data", markersize=profile_point_size, show_line_markers=show_profile_markers, unconnected_markersize=profile_point_size, show_unconnected=show_unconnected, inferred_lookup=filtered_inferred_lookup, inferred_sources=inferred_sources, color_mapper=mean_color_mapper, color_column=color_column, color_categorical=color_categorical)
                    ref_missing += missing
                    ref_ambiguous += ambiguous
                    ref_assumed += assumed

            uploaded_depth_plot_count = 0
            upload_missing = upload_ambiguous = upload_assumed = 0
            if not uploaded_df.empty and {X_data, "Depth_m"}.issubset(uploaded_df.columns):
                uploaded_depth = uploaded_df.copy()
                for column in (X_data, "Depth_m"):
                    uploaded_depth[column] = pd.to_numeric(uploaded_depth[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
                uploaded_depth = uploaded_depth.dropna(subset=[X_data, "Depth_m"])
                profile_uploaded_style = envgeo_user_data.reference_marker_style(uploaded_style, size=profile_point_size ** 2, marker="o", alpha=alpha_selected, color="gray", outline_color="black", outline_width=0.0, line_width=profile_line_width, line_style=profile_line_style)
                use_upload_color = (profile_uploaded_style.get("match_reference", False) or
                                    profile_uploaded_style.get("color_mode") == "Use current colorbar when possible")
                month_values = pd.to_numeric(uploaded_depth.get("Month", pd.Series(np.nan, index=uploaded_depth.index)), errors="coerce")
                for (month_min, month_max), color, label in month_bands:
                    subset = uploaded_depth.loc[month_values.between(month_min, month_max)]
                    if profile_color != "3-month groups":
                        color = profile_single_color if use_upload_color else profile_uploaded_style["color"]
                        label = "data"
                    elif not use_upload_color:
                        color = profile_uploaded_style["color"]
                    missing, ambiguous, assumed = draw_profile_groups(ax, subset, X_data, color=color,
                        linewidth=float(profile_uploaded_style["line_width"]), linestyle=profile_uploaded_style["line_style"],
                        alpha=float(profile_uploaded_style["alpha"]), label=f"Uploaded {label}",
                        marker=profile_uploaded_style["marker"], markersize=max(1.0, math.sqrt(float(profile_uploaded_style["size"]))),
                        markeredgecolor=profile_uploaded_style["outline_color"], markeredgewidth=profile_uploaded_style["outline_width"], zorder=10, show_unconnected=show_unconnected,
                        show_line_markers=show_profile_markers if profile_uploaded_style["match_reference"] else None,
                        unconnected_markersize=profile_point_size if profile_uploaded_style["match_reference"] else None,
                        color_mapper=mean_color_mapper if use_upload_color else None, color_column=color_column, color_categorical=color_categorical)
                    uploaded_depth_plot_count += int(profile_visibility(subset, X_data, show_unconnected).sum())
                    upload_missing += missing
                    upload_ambiguous += ambiguous
                    upload_assumed += assumed
                if show_nodata_uploaded:
                    subset = uploaded_depth.loc[~month_values.between(1, 12).fillna(False)]
                    missing, ambiguous, assumed = draw_profile_groups(ax, subset, X_data, color=profile_single_color if profile_color == "Single color" and use_upload_color else profile_uploaded_style["color"],
                        linewidth=float(profile_uploaded_style["line_width"]), linestyle=profile_uploaded_style["line_style"],
                        alpha=float(profile_uploaded_style["alpha"]), label="Uploaded (no month)",
                        marker=profile_uploaded_style["marker"], markersize=max(1.0, math.sqrt(float(profile_uploaded_style["size"]))),
                        markeredgecolor=profile_uploaded_style["outline_color"], markeredgewidth=profile_uploaded_style["outline_width"], zorder=10, show_unconnected=show_unconnected,
                        show_line_markers=show_profile_markers if profile_uploaded_style["match_reference"] else None,
                        unconnected_markersize=profile_point_size if profile_uploaded_style["match_reference"] else None,
                        color_mapper=mean_color_mapper if use_upload_color else None, color_column=color_column, color_categorical=color_categorical)
                    uploaded_depth_plot_count += int(profile_visibility(subset, X_data, show_unconnected).sum())
                    upload_missing += missing
                    upload_ambiguous += ambiguous
                    upload_assumed += assumed
                # Keep the map's existing marker settings separate from profile lines.
                # 地点地図の既存スタイルとプロファイル線の設定を分ける。
                uploaded_style = envgeo_user_data.reference_marker_style(
                    uploaded_style, size=1, marker=X_Y_M, alpha=1, color="gray",
                    outline_color="black", outline_width=0.0, line_width=0.6, line_style="-",
                )
            if inferred_sources:
                profile_details.markdown(":blue[Profiles are grouped before filtering. Dates or IDs may be incomplete; time differences and repeated depths can indicate separate observations. Continuous surface observations are not connected.]")
            # Time gaps are informational; the data do not establish a cast cutoff.
            # 時刻差は注意表示のみとし、未検証の閾値でキャストを分けない。
            time_spans = (count_profile_time_spans(df1, X_data, filtered_inferred_lookup, inferred_sources)
                          + count_profile_time_spans(uploaded_df, X_data))
            if time_spans:
                profile_details.markdown(f":blue[{time_spans:,} filtered profile candidate(s) span over one hour in recorded clock times. Check whether these are separate observations.]")
            point_state = "shown" if show_unconnected else "hidden"
            if ref_missing or upload_missing:
                profile_details.markdown(f":blue[Points {point_state} without connecting lines due to incomplete observation identifiers: {ref_missing:,} reference; {upload_missing:,} uploaded.]")
            if ref_ambiguous or upload_ambiguous:
                profile_details.markdown(f":blue[Points {point_state} without connecting lines because repeated depths make grouping ambiguous: {ref_ambiguous:,} reference; {upload_ambiguous:,} uploaded.]")
            if ref_assumed or upload_assumed or (plot_all_data and background_assumed):
                profile_details.caption(":gray[Without a profile ID, matching site, cruise and date are assumed to describe one profile. Repeated casts on the same day may require a profile ID.]")

            if mean_color_mapper is not None:
                if mean_color_scale is not None:
                    scalar = ScalarMappable(norm=mean_color_scale, cmap=profile_cmap)
                    colorbar = fig.colorbar(scalar, ax=ax, pad=0.02, fraction=0.035, shrink=0.82, aspect=36) if not color_categorical else fig.colorbar(scalar, ax=ax, pad=0.02)
                    color_label = envgeo_utils.isotope_figure_label(color_column, isotope_style) if color_column in ("d18O", "dD", "d-excess") else color_column
                    colorbar.set_label(color_label if color_categorical else f"Mean {color_label}", fontsize=sld_font_size_max_L)
                    if color_categorical:
                        if len(category_names) <= 20:
                            colorbar.set_ticks(range(len(category_names)))
                            colorbar.set_ticklabels(category_names)
                        else:
                            colorbar.set_ticks([])
                            profile_details.caption("Many categories are present; use the list below to identify colors.")
                            profile_details.dataframe(pd.DataFrame({"Category": category_names,
                                "Color": [f"#{int(c[0]*255):02x}{int(c[1]*255):02x}{int(c[2]*255):02x}" for c in (mean_color_mapper(v) for v in category_names)]}),
                                **envgeo_utils.stretch_width_kwargs(st.dataframe))
                    colorbar.ax.tick_params(labelsize=sld_font_size_min_S)
                else:
                    profile_details.caption("No drawable profiles have valid values for the selected color parameter; gray is used.")

            # Do not create an empty legend when neither the background nor an
            # overlay has drawable profile data.
            handles, _ = ax.get_legend_handles_labels()
            if show_legend and handles:
                # A legend entry is needed only once even when several month groups contribute.
                # 複数の月区分があっても同じ凡例は一度だけ表示する。
                unique = {}
                for handle in handles:
                    unique.setdefault(handle.get_label(), handle)
                handles = list(unique.values())
                if legend_position == "Outside below":
                    # Measure the legend and add space without shrinking the axes.
                    # 凡例を実測して下側に余白を追加し、描画領域を縮めない。
                    legend = ax.legend(handles=handles, fontsize=legend_font_size, loc="upper center", ncol=2,
                                       bbox_to_anchor=(0.5, 0), bbox_transform=fig.transFigure)
                    legend.set_in_layout(False)
                    envgeo_utils.apply_japanese_font_fallback(fig)
                    renderer = envgeo_utils.ensure_figure_renderer(fig)
                    extra_height = legend.get_window_extent(renderer).height / fig.dpi + 0.25
                    width, height = fig.get_size_inches()
                    old_bottom, old_top = fig.subplotpars.bottom, fig.subplotpars.top
                    new_height = height + extra_height
                    fig.set_size_inches(width, new_height, forward=True)
                    fig.subplots_adjust(bottom=(old_bottom * height + extra_height) / new_height,
                                        top=(old_top * height + extra_height) / new_height)
                    if fig._suptitle is not None:
                        fig._suptitle.set_y((0.97 * height + extra_height) / new_height)
                    legend.set_bbox_to_anchor((0.5, (extra_height - 0.05) / new_height), transform=fig.transFigure)
                    legend.set_in_layout(True)
                else:
                    location = "best" if legend_position == "Automatic" else legend_position.lower()
                    ax.legend(handles=handles, fontsize=legend_font_size, loc=location)
        else:
            pass





        # =============================================================================
        # Image download / 図のダウンロード
        # =============================================================================
        # Keep the PNG in memory; no local file is written. / PNGはメモリ上だけで生成する。
        # Apply Japanese font fallback before display and export / 表示と保存前に日本語フォントを補完する。
        if not envgeo_utils.apply_japanese_font_fallback(fig):
            st.warning("A Japanese font is needed to display Japanese labels in the figure.")
        # Add title space only when a compact figure would overlap its plot.
        # 小さい図で図題が描画領域と重なる場合だけ、上側に余白を足す。
        renderer = envgeo_utils.ensure_figure_renderer(fig)
        if (fig._suptitle is not None and fig._suptitle.get_visible()
                and fig._suptitle.get_window_extent(renderer).y0 < ax.get_window_extent(renderer).y1 + 0.08 * fig.dpi):
            legend = ax.get_legend()
            old_height = fig.get_figheight()
            legend_anchor = (legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).bounds
                             if legend is not None and legend_position == 'Outside below' else None)
            added_height = envgeo_utils.add_title_space_preserving_axes(fig)
            if legend_anchor is not None and added_height:
                legend.set_bbox_to_anchor((legend_anchor[0], legend_anchor[1] * old_height / fig.get_figheight()),
                                          transform=fig.transFigure)
        safe_parameter_name = envgeo_utils.safe_filename_text(X_data)
        fn = envgeo_utils.build_figure_filename(f"Fig_depth_{safe_parameter_name}", sub_title)
        img = io.BytesIO()
        # Retain the requested canvas and add space only where labels extend beyond it.
        # 指定した図の大きさを保ち、ラベルがはみ出す部分だけ余白を追加する。
        renderer = envgeo_utils.ensure_figure_renderer(fig)
        content_bbox = fig.get_tightbbox(renderer).padded(0.08)
        export_bbox = Bbox.union([fig.bbox_inches, content_bbox])
        fig.savefig(img, format='png', bbox_inches=export_bbox)
        img.seek(0)

        st.pyplot(fig)

        if not uploaded_df.empty and {X_data, "Depth_m"}.issubset(uploaded_df.columns):
            _ud_excluded = len(uploaded_df) - uploaded_depth_plot_count
            st.markdown(
                f":blue[Uploaded overlay: {uploaded_depth_plot_count:,} / "
                f"{len(uploaded_df):,} plotted"
                + (f" ({_ud_excluded:,} excluded due to missing values or display settings)." if _ud_excluded else ".")
                + "]"
            )

        btn = st.download_button(
           label="Download image",
           data=img,
           file_name=fn,
           mime="image/png"
           )






    # =============================================================================
    # Sampling-location map / 採取地点の地図
    # =============================================================================
    st.subheader('Sampling Location Map')

    # Keep map controls compact so the map remains visible after Streamlit reruns.
    # Streamlitの再実行後も地図が見つけやすいよう、地図設定をポップオーバーに集約する。
    with st.popover(
        "Map controls", **envgeo_utils.stretch_width_kwargs(st.popover)
    ):
        if "map_style_depth_profile" not in st.session_state:
            st.session_state["map_style_depth_profile"] = envgeo_utils.MAP_MODE_OPTIONS[envgeo_utils.MAP_MODE_DEFAULT_INDEX]
        map_mode = st.radio(
            "Map style",
            envgeo_utils.MAP_MODE_OPTIONS,
            horizontal=True,
            key="map_style_depth_profile",
            help=getattr(envgeo_utils, "MAP_STYLE_HELP_TEXT", "Choose the background map style for the sampling-location map."),
        )
    _eff_37 = envgeo_utils.display_effective_map_style(map_mode)

    # Select map representatives using the same line grouping as the plot.
    # 図と同じ線の区切りを使い、地図の代表点を選ぶ。
    _valid_coords_df, reference_map_stats = profile_map_points(
        df1, X_data, show_unconnected, inferred_lookup=filtered_inferred_lookup,
        inferred_sources=inferred_sources, color_column=color_column if mean_color_mapper else None,
        color_categorical=color_categorical,
    )
    uploaded_map_df, uploaded_map_stats = profile_map_points(
        uploaded_df, X_data, show_unconnected, allow_missing_month=show_nodata_uploaded,
        color_column=color_column if mean_color_mapper else None, color_categorical=color_categorical,
    )
    _has_valid_map_coords = not _valid_coords_df.empty or not uploaded_map_df.empty
    map_items_total = sum(reference_map_stats[k] + uploaded_map_stats[k] for k in ("profiles", "points"))
    map_items_shown = len(_valid_coords_df) + len(uploaded_map_df)
    missing_map_coords = reference_map_stats["missing_coordinates"] + uploaded_map_stats["missing_coordinates"]
    fallback_map_coords = reference_map_stats["fallback"] + uploaded_map_stats["fallback"]
    st.caption("The map shows one shallowest valid-coordinate sample per filtered profile; unconnected points are included when enabled. Background profiles are not included.")
    st.markdown(f":blue[Map profiles and points: {map_items_shown:,} / {map_items_total:,} "
               f"({len(_valid_coords_df):,} reference; {len(uploaded_map_df):,} uploaded).]")
    if missing_map_coords:
        st.caption(f":gray[{missing_map_coords:,} profile(s) or point(s) have no valid coordinates and are omitted.]")
    if fallback_map_coords:
        st.caption(f":gray[{fallback_map_coords:,} profile(s) use a deeper sample because the shallowest sample has no valid coordinates.]")
    st.caption("Map colors match the displayed profile lines; unconnected points use their own values.")

    # Fit reference and upload representatives together, including the dateline.
    # 同梱・アップロードの代表点を合わせ、日付変更線も考慮する。
    _map_ext_df = pd.concat(
        [frame[["Longitude_degE", "Latitude_degN"]]
         for frame in (_valid_coords_df, uploaded_map_df) if not frame.empty],
        ignore_index=True,
    ) if _has_valid_map_coords else pd.DataFrame(columns=["Longitude_degE", "Latitude_degN"])
    filter_area = st.session_state.get(envgeo_utils._uploaded_filter_state_key('depth_profile'), {}).get('area_filter_preset')
    center_lat, center_lon, auto_zoom = envgeo_utils.sampling_map_view(_map_ext_df, filter_area)
    if not _map_ext_df.empty:
        # Match Mapping: leave room for Mapbox tiles and narrow viewports.
        auto_zoom = max(0.0, auto_zoom - 1.0)

    # -------------------------------------------------------------------------
    # Sampling-location map / 採取地点地図
    # -------------------------------------------------------------------------
    if not _has_valid_map_coords:
        if map_items_total == 0:
            st.info("No profiles or points are available for the map. Enable unconnected points to include them.")
        else:
            st.info("No profile representatives or points have valid latitude/longitude coordinates for the map.")
    else:
        # Reuse the exact profile colors and group means for the map.
        # プロファイル線と同じ色とグループ平均を地点地図に使う。
        fig_map = go.Figure()
        map_uses_upload_color = (uploaded_style.get("match_reference", False) or
            uploaded_style.get("color_mode") == "Use current colorbar when possible")

        def map_colors(frame, uploaded=False):
            colors = []
            for _, row in frame.iterrows():
                month = pd.to_numeric(pd.Series([row.get("Month")]), errors="coerce").iloc[0]
                if mean_color_mapper is not None:
                    value = mean_color_mapper(row.get("_profile_map_color")) if not uploaded or map_uses_upload_color else uploaded_style["color"]
                elif profile_color == "Single color":
                    value = profile_single_color if not uploaded or map_uses_upload_color else uploaded_style["color"]
                elif uploaded and not map_uses_upload_color:
                    value = uploaded_style["color"]
                elif pd.notna(month) and 1 <= month <= 12:
                    value = ("blue", "green", "orange", "purple")[min(3, int((month - 1) // 3))]
                else:
                    value = uploaded_style["color"] if uploaded else "gray"
                colors.append(to_hex(value))
            return colors

        def missing_map_color(frame, uploaded=False):
            if (uploaded and not map_uses_upload_color) or profile_color == 'Single color':
                return pd.Series(False, index=frame.index)
            if profile_color == '3-month groups':
                month = pd.to_numeric(frame.get('Month', pd.Series(np.nan, index=frame.index)), errors='coerce')
                return ~month.between(1, 12).fillna(False)
            values = frame.get('_profile_map_color', pd.Series(None, index=frame.index))
            if color_categorical:
                return values.isna()
            return ~np.isfinite(pd.to_numeric(values, errors='coerce'))

        if not _valid_coords_df.empty:
            missing = missing_map_color(_valid_coords_df)
            for is_missing in (False, True):
                subset = _valid_coords_df.loc[missing == is_missing]
                if subset.empty:
                    continue
                fig_map.add_trace(go.Scattermapbox(
                    lat=subset["Latitude_degN"], lon=subset["Longitude_degE"],
                    mode="markers", marker=dict(size=8, color=map_colors(subset), opacity=0.6),
                    name="Reference data (no color value)" if is_missing else "Reference data",
                    text=envgeo_user_data.uploaded_map_hover_text(subset), hovertemplate="%{text}<extra></extra>"))
        if not uploaded_map_df.empty:
            marker_size = 8 if uploaded_style.get("match_reference") else max(6., math.sqrt(float(uploaded_style["size"])))
            if not uploaded_style.get("match_reference") and float(uploaded_style["outline_width"]) > 0:
                fig_map.add_trace(go.Scattermapbox(
                    lat=uploaded_map_df["Latitude_degN"], lon=uploaded_map_df["Longitude_degE"], mode="markers",
                    marker=dict(size=marker_size + 2 * float(uploaded_style["outline_width"]),
                                color=uploaded_style["outline_color"], opacity=uploaded_style["alpha"]),
                    hoverinfo="skip", showlegend=False, name="Uploaded data outline"))
            missing = missing_map_color(uploaded_map_df, uploaded=True)
            for is_missing in (False, True):
                subset = uploaded_map_df.loc[missing == is_missing]
                if subset.empty:
                    continue
                fig_map.add_trace(go.Scattermapbox(
                    lat=subset["Latitude_degN"], lon=subset["Longitude_degE"], mode="markers",
                    marker=dict(size=marker_size, color=map_colors(subset, uploaded=True),
                                opacity=0.6 if uploaded_style.get("match_reference") else uploaded_style["alpha"]),
                    name="Uploaded data (no color value)" if is_missing else "Uploaded data",
                    text=envgeo_user_data.uploaded_map_hover_text(subset), hovertemplate="%{text}<extra></extra>"))

        # Explain the month colors separately from the data-source legend.
        # データ種別の凡例とは別に、月区分の色を示す。
        if profile_color == "3-month groups":
            for label, color in (("1–3", "blue"), ("4–6", "green"),
                                 ("7–9", "orange"), ("10–12", "purple")):
                fig_map.add_trace(go.Scattermapbox(
                    lat=[None], lon=[None], mode="markers", marker=dict(size=8, color=color),
                    name=f"Month {label}", showlegend=True, hoverinfo="skip"))

        # A separate invisible trace displays the shared scale without changing colors.
        # 色そのものを変えず、共通のカラーバーを表示する。
        if mean_color_mapper is not None and mean_color_scale is not None:
            if color_categorical:
                n = len(category_names)
                scale = []
                for i, name in enumerate(category_names):
                    scale.extend([[i/n, to_hex(mean_color_mapper(name))], [(i+1)/n, to_hex(mean_color_mapper(name))]])
                ticks = dict(tickvals=list(range(n)), ticktext=category_names) if n <= 20 else dict(tickvals=[])
                bar_title = color_column
            else:
                scale = [[i/255, to_hex(profile_cmap(i/255))] for i in range(256)]
                ticks = {}
                label = envgeo_utils.isotope_figure_label(color_column, isotope_style, plotly=True) if color_column in ("d18O", "dD", "d-excess") else color_column
                bar_title = f"Mean {label}"
            fig_map.add_trace(go.Scattermapbox(
                lat=[None], lon=[None], mode="markers", showlegend=False, hoverinfo="skip",
                marker=dict(color=[mean_color_scale.vmin], cmin=mean_color_scale.vmin, cmax=mean_color_scale.vmax,
                            colorscale=scale, showscale=True, colorbar=dict(title=bar_title, x=0.98, xanchor="right",
                            y=0.5, len=0.7, bgcolor="rgba(255,255,255,0.75)", **ticks))))
        fig_map = envgeo_utils.apply_map_style(fig_map, _eff_37)
        envgeo_utils.add_coastline_overlay(fig_map)
        if _eff_37 == "Coastline (offline)":
            envgeo_utils.add_graticule_overlay(fig_map)

        # Figure layout / 図のレイアウト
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
                title=envgeo_utils.isotope_figure_label(X_data, isotope_style, reference="VSMOW" if X_data in ("d18O", "dD") else None, plotly=True) if X_data in ("d18O", "dD", "d-excess") else plot_element,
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

        # Render an explicitly keyed chart with mouse-wheel zoom enabled.
        # 一意のキーを指定し、マウスホイールによるズームを有効にして表示する。
        fig_map = envgeo_user_data.standardize_sampling_map_legend(fig_map)
        fig_map = envgeo_utils.standardize_map_colorbars(fig_map)
        st.plotly_chart(
            fig_map,
            key="depth_profile",
            config=envgeo_utils.plotly_image_config("p37_depth_map", fig_map, {'scrollZoom': True, 'displayModeBar': True}),
            **envgeo_utils.stretch_width_kwargs(st.plotly_chart),
        )

    # =============================================================================
    # Filtered-data table / 絞り込みデータ表
    # =============================================================================
    def has_month(frame):
        values = frame['Month'] if 'Month' in frame else pd.Series(float('nan'), index=frame.index)
        return pd.to_numeric(values, errors='coerce').between(1, 12)

    def csv_profile_condition(frame, allow_missing_month):
        # Invalid input columns already have their own precise CSV reason.
        # 無効な軸値にはCSV側で別途理由が付くため、重複理由を避ける。
        visible = profile_visibility(frame, X_data, show_unconnected, allow_missing_month, inferred_lookup=filtered_inferred_lookup, inferred_sources=inferred_sources)
        numeric_x = pd.to_numeric(frame.get(X_data, pd.Series(np.nan, index=frame.index)), errors="coerce")
        numeric_depth = pd.to_numeric(frame.get("Depth_m", pd.Series(np.nan, index=frame.index)), errors="coerce")
        invalid = ~(np.isfinite(numeric_x) & np.isfinite(numeric_depth))
        return visible | pd.Series(invalid, index=frame.index).fillna(True)

    def upload_exclusion_reason(frame):
        """Explain the setting responsible / 非表示の原因となる設定を示す。"""
        reasons = pd.Series("Unconnected point hidden by display settings", index=frame.index)
        if not show_nodata_uploaded:
            reasons.loc[~has_month(frame).fillna(False)] = "Month unavailable or outside 1–12; hidden by display settings"
        return reasons

    def reference_exclusion_reason(frame):
        """Explain known horizontal records / 既知の水平連続観測の理由を明示する。"""
        reasons = pd.Series("Unconnected point hidden by display settings", index=frame.index)
        source = frame.get(envgeo_utils.OVERLAP_SOURCE_COLUMN, pd.Series(None, index=frame.index))
        reference = frame.get("reference", pd.Series(None, index=frame.index))
        horizontal = source.eq("CoralHydro2k global") & reference.eq(HORIZONTAL_REFERENCE)
        reasons.loc[horizontal.fillna(False)] = "Continuous surface observation; unconnected point hidden by display settings"
        return reasons

    # Export the same classifications used by plot, map and visibility.
    # 図・地図・表示判定に使ったものと同じグループ情報を出力する。
    reference_export, reference_columns = profile_export_rows(
        df1.dropna(how='all'), X_data, show_unconnected, True,
        filtered_inferred_lookup, inferred_sources,
    )
    uploaded_export, uploaded_columns = profile_export_rows(
        uploaded_df.dropna(how='all'), X_data, show_unconnected, show_nodata_uploaded,
    )
    filter_settings = dict(st.session_state.get(envgeo_utils._uploaded_filter_state_key('depth_profile'), {}))
    missing_filter_fields = [name for name in ('selected_references', 'overlap_display_mode')
                             if name not in filter_settings]
    mapping = {target: st.session_state.get(f'depth_profile_uploaded_column_{target}')
               for target in (X_data, 'Depth_m', 'Month', 'Latitude_degN', 'Longitude_degE')}
    # Timestamp the prepared settings in UTC / 設定を用意した時刻をUTCで記録する。
    settings_prepared_at = datetime.now(timezone.utc)
    settings_filename = f"depth_profile_settings_{settings_prepared_at.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
    manifest = {
        'schema': 'envgeo-depth-profile-settings/2',
        'settings_prepared_at_utc': settings_prepared_at.isoformat(timespec='microseconds'),
        'purpose': 'Record settings and prepared-input fingerprints; original ordered inputs and matching code are needed for regeneration.',
        'displayed_app_version': version,
        'code_sha256': profile_code_fingerprints(),
        'code_hash_scope': 'Files on disk, which can differ from already-loaded modules until the app restarts.',
        'loaded_function_code_sha256': loaded_code_fingerprints,
        'loaded_function_hash_method': 'code-attributes-v1',
        'runtime': {'python': platform.python_version(), 'pandas': pd.__version__,
                    'numpy': np.__version__, 'streamlit': st.__version__},
        'inputs': {
            'reference_source_selection': ref_data,
            'reference_prepared_rows': len(df_original),
            'reference_prepared_sha256_csv_utf8': profile_input_fingerprint(df_original),
            'upload_prepared_rows': len(uploaded_full_input),
            'upload_prepared_sha256_csv_utf8': profile_input_fingerprint(uploaded_full_input),
            'fingerprint_method': 'SHA-256 of pandas DataFrame.to_csv(index=False, lineterminator=\\n) encoded as UTF-8; after preparation and column mapping, before filtering and grouping.',
            'upload_column_mapping': mapping,
        },
        'grouping': {
            'algorithm': 'depth-profile-source-order-first-anchor-v1',
            'distance_m': profile_distance,
            'distance_model': 'haversine, Earth radius 6371000 m, first point anchor',
            'explicit_profile_id_ignores_distance': True,
            'date_precedence': 'Date then Year/Month/Day',
            'time_differences_split_group': False,
            'known_horizontal_reference_excluded': HORIZONTAL_REFERENCE,
            'same_depth_only': 'unconnected points',
            'bundled_inference_enabled': bool(inferred_sources),
            'id_scope': 'source and this run; generated group IDs are not permanent cast identifiers',
            'row_scope': 'zero-based position in prepared full source before filtering; not necessarily the provider workbook row',
        },
        'filters': filter_settings,
        'missing_filter_fields': missing_filter_fields,
        'display': {
            'parameter_column': X_data, 'parameter_label': plot_element,
            'show_unconnected': bool(show_unconnected),
            'show_upload_without_month': bool(show_nodata_uploaded),
            'month_partition': ['1-3', '4-6', '7-9', '10-12', 'unknown'],
            'profile_color': profile_color, 'colormap': profile_cmap_label, 'single_color': profile_single_color,
            'color_range': profile_color_range,
            'reverse_colormap': bool(profile_reverse_colormap),
            'show_background': bool(plot_all_data), 'show_title': bool(show_figure_title),
            'show_legend': bool(show_legend), 'legend_position': legend_position,
            'isotope_label_style': isotope_style,
            'depth_limits_m': [fig_depth_min, fig_depth_max] if fig_depth_min < fig_depth_max else [0, depth_default_max],
            'x_limits': [lim_min_X, lim_max_X] if lim_min_X < lim_max_X else [float(fig_x_min), float(fig_x_max)],
            'map_style': map_mode,
            'line_width': profile_line_width, 'line_style': profile_line_label,
            'point_size': profile_point_size, 'opacity': alpha_selected,
            'show_profile_markers': bool(show_profile_markers),
            'upload_marker_style': upload_profile_style,
            'figure_size_inches': [sld_fig_size_min_X, sld_fig_size_max_Y],
            'tick_font_size': sld_font_size_min_S, 'axis_label_font_size': sld_font_size_max_L,
            'legend_font_size': legend_font_size,
            'tick_counts': [tick_interval_min_X, tick_interval_max_Y],
        },
        'csv_columns': {'reference': reference_columns, 'uploaded': uploaded_columns},
        'limitations': [
            'Group IDs are inferred and may change when input order, source selection, settings or code change.',
            'Filtered CSVs do not contain all original rows; keep the original ordered inputs to recompute group boundaries.',
            'The settings can be restored after review; original inputs and matching code are still needed.',
            'Metadata, selected references and fingerprints may be sensitive; share only when appropriate.',
            'File hashes identify on-disk files, not necessarily cached modules; selected loaded function hashes do not cover all dependencies.',
        ],
    }
    envgeo_settings_compat.record_uploaded_filename(
        manifest, envgeo_utils.get_uploaded_filename(), has_upload=not uploaded_full_input.empty,
    )
    st.subheader('Filtered Datasets (CSV Download)')
    if invalid_axis_ranges:
        st.caption('The figure is not shown. CSV Plotted values indicate which rows are eligible for the figure once the axis ranges are corrected.')
    envgeo_utils.display_separate_filtered_tables(
        reference_export, uploaded_export, [X_data, 'Depth_m'],
        'depth_profile',
        reference_condition=lambda frame: csv_profile_condition(frame, True),
        uploaded_condition=lambda frame: csv_profile_condition(frame, show_nodata_uploaded),
        condition_reason=reference_exclusion_reason,
        uploaded_condition_reason=upload_exclusion_reason,
        require_finite=True,
    )
    # -----------------------------------------------------------------------------
    # Settings export / 設定の保存
    # -----------------------------------------------------------------------------
    st.subheader('Save profile settings')
    if invalid_axis_ranges:
        st.warning('The JSON will use the default range for each invalid axis; all valid axis ranges and other settings are retained. Correct the axis ranges above to save your chosen values.')
    st.write('Save the current dataset selection, filters, display ranges, colors, and other plot settings as a JSON file. To restore them, use **Restore depth settings (JSON)** in the sidebar. The original data are **not included** in the JSON.')
    st.caption('If you used uploaded data, keep the **original CSV or Excel file** and upload it again before restoring the settings.')
    if missing_filter_fields:
        st.caption('Restart the app to record all reference and overlap filter settings in the JSON.')
    st.caption('Profile IDs are run-specific inferred groups. Keep the original ordered data and settings JSON to reproduce the grouping. The filename uses the settings preparation time in UTC.')
    if invalid_color_range:
        st.warning('Correct the color range above before saving settings.')
    else:
        envgeo_settings_compat.render_settings_download(
            'Download profile settings (JSON)',
            json.dumps(manifest, ensure_ascii=False, indent=2,
                       default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
                       allow_nan=False).encode('utf-8'),
            settings_filename, key='depth_profile_settings_json',
        )

if __name__ == '__main__':
    main()

