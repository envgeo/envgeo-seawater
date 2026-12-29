#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Streamlit controls for memory-only uploaded user data.

Browser uploads remain in the current Streamlit session and are not written by
this module to local or server storage.

ブラウザからのアップロードは現在のStreamlit session内だけで扱い、この
モジュールはローカルまたはserver storageへ保存しません。
"""

import math
import copy
import hashlib
import csv
from io import BytesIO
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import envgeo_utils


# =============================================================================
# Upload-control constants / アップロード操作の定数
# =============================================================================
COLUMN_NOT_ASSIGNED = "Not assigned"
MARKER_OPTIONS = {
    "Diamond": "D",
    "Circle": "o",
    "Square": "s",
    "Triangle up": "^",
    "Star": "*",
    "X": "X",
}


def interactive_fixed_upload_color(style):
    """Whether uploads use a fixed color independent of the color parameter. / アップロード点が色分け項目と独立した固定色を使うか判定する。"""
    return not style.get('match_reference', False) and style.get('color_mode') == 'Fixed marker color'


def interactive_color_validity(frame, axis_columns, color_column, style, show_reference_missing=False, show_uploaded_missing=False):
    """Require a color value only for points actually colored by that value. / 値による色分けを行う点にだけ有効な色の値を要求する。"""
    def finite(columns):
        valid = pd.Series(True, index=frame.index)
        for column in dict.fromkeys(columns):
            values = pd.to_numeric(frame[column], errors='coerce') if column in frame else pd.Series(np.nan, index=frame.index)
            valid &= np.isfinite(values)
        return valid

    axes_valid = finite(axis_columns)
    if color_column is None:
        return axes_valid
    color_valid = finite([color_column])
    uploaded = frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).fillna(False) if 'Dataset' in frame else pd.Series(False, index=frame.index)
    if interactive_fixed_upload_color(style) or show_uploaded_missing or style.get('show_uploaded_missing_color', False):
        color_valid |= uploaded
    if show_reference_missing or style.get('show_reference_missing_color', False):
        color_valid |= ~uploaded
    return axes_valid & color_valid


def split_missing_color_traces(fig, frame, color_column, curve_positions, style):
    """Move missing-color points to grey traces and retain original row positions. / 色が欠損した点を灰色の系列に分け、元の行位置を保持する。"""
    if color_column is None or frame.empty:
        return curve_positions
    numeric = pd.to_numeric(frame.get(color_column, pd.Series(np.nan, index=frame.index)), errors='coerce')
    missing = ~np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    uploaded = frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).fillna(False).to_numpy() if 'Dataset' in frame else np.zeros(len(frame), dtype=bool)
    result = dict(curve_positions)

    def subset(trace, positions, total):
        for name in ('x', 'y', 'z', 'lat', 'lon', 'customdata', 'text', 'hovertext', 'ids'):
            values = getattr(trace, name, None)
            if values is not None and not isinstance(values, str) and len(values) == total:
                chosen = np.asarray(values)[positions]
                if name == 'customdata':
                    chosen = np.where(pd.isna(chosen), None, chosen)
                    trace.customdata = None
                setattr(trace, name, chosen.tolist())
        for name in ('color', 'size', 'symbol', 'opacity'):
            values = getattr(trace.marker, name, None)
            if values is not None and not isinstance(values, str) and hasattr(values, '__len__') and len(values) == total:
                setattr(trace.marker, name, np.asarray(values)[positions].tolist())

    for curve, positions in list(curve_positions.items()):
        positions = np.asarray(positions, dtype=int)
        for is_upload in (False, True):
            if is_upload and interactive_fixed_upload_color(style):
                continue
            chosen = missing[positions] & (uploaded[positions] == is_upload)
            if not chosen.any():
                continue
            trace = fig.data[curve]
            grey = copy.deepcopy(trace)
            subset(grey, np.flatnonzero(chosen), len(positions))
            subset(trace, np.flatnonzero(~chosen), len(positions))
            grey.marker.coloraxis = None
            grey.marker.color = '#999999'
            grey.marker.showscale = False
            grey.name = ('Uploaded data' if is_upload else 'Reference data') + ' (no color value)'
            grey.showlegend = True
            fig.add_trace(grey)
            result[len(fig.data) - 1] = positions[chosen].tolist()
            positions = positions[~chosen]
            result[curve] = positions.tolist()
    return result


def standardize_reference_missing_map_markers(fig):
    """Unify reference missing-color markers in both Mapbox and coordinate maps. / 地図上の参照データの色欠損マーカーを統一する。"""
    for trace in fig.data:
        name = (trace.name or '').lower()
        if name.startswith('reference data') and '(no ' in name:
            trace.marker.color = '#888888'
            trace.marker.opacity = 0.85
            if trace.opacity is not None:
                trace.opacity = 1.0
    return fig


def standardize_sampling_map_legend(fig):
    """Keep source and missing-value map entries independently clickable.

    Upload outlines are recreated for each marker trace so a legend click
    hides precisely the matching fill and outline, including duplicate sites.
    データ元と欠損値の凡例をそれぞれ操作できるようにする。
    """
    standardize_reference_missing_map_markers(fig)
    outlines = [t for t in fig.data if t.type == 'scattermapbox' and (t.name or '') == 'Uploaded data outline']
    outline_template = copy.deepcopy(outlines[0]) if outlines else None
    traces = []
    for trace in fig.data:
        if trace.type != 'scattermapbox' or (trace.name or '') == 'Uploaded data outline':
            if (trace.name or '') != 'Uploaded data outline':
                traces.append(trace)
            continue
        name = trace.name or ''
        if name.startswith('Reference data'):
            source, key = 'Reference data', 'reference'
        elif name.startswith('Uploaded data'):
            source, key = 'Uploaded data', 'uploaded'
        else:
            traces.append(trace)
            continue
        missing = '(no ' in name.lower()
        group = f'{key}_missing_color' if missing else f'{key}_data'
        trace.name = source + (' (no color value)' if missing else '')
        trace.legendgroup = group
        trace.showlegend = bool(trace.lat is not None and len(trace.lat))
        if key == 'uploaded' and outline_template is not None and trace.showlegend:
            outline = copy.deepcopy(outline_template)
            outline.lat, outline.lon = trace.lat, trace.lon
            outline.legendgroup = group
            outline.showlegend = False
            traces.append(outline)
        traces.append(trace)
    fig.data = ()
    fig.add_traces(traces)
    fig.update_layout(showlegend=True, legend=dict(x=0.01, y=0.01, xanchor='left', yanchor='bottom',
                      bgcolor='rgba(255,255,255,0.85)', bordercolor='rgba(150,150,150,0.5)',
                      borderwidth=1, groupclick='togglegroup',
                      # Dark text on the white legend box (also dark theme) / 白枠なので濃色文字
                      font=dict(color='#262730')))
    return fig


def split_interactive_map_sources(fig, points, curve_positions):
    """Separate the combined Plotly Express marker trace by source. / 地図の点系列をデータ元ごとに分ける。"""
    if not curve_positions or 'Dataset' not in points:
        return fig
    uploaded = points['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).fillna(False).to_numpy()
    for curve, positions in list(curve_positions.items()):
        positions = np.asarray(positions, dtype=int)
        if not len(positions):
            continue
        trace = fig.data[curve]
        if '(no color value)' in (trace.name or ''):
            continue
        is_upload = uploaded[positions]
        if not is_upload.any():
            trace.name, trace.showlegend = 'Reference data', True
            continue
        if is_upload.all():
            trace.name, trace.showlegend = 'Uploaded data', True
            continue
        upload = copy.deepcopy(trace)
        for name in ('lon', 'lat', 'customdata', 'text', 'hovertext', 'ids'):
            values = getattr(trace, name, None)
            if values is not None and not isinstance(values, str) and len(values) == len(positions):
                arr = np.asarray(values)
                if name == 'customdata':
                    arr = np.where(pd.isna(arr), None, arr)
                    trace.customdata = None
                    upload.customdata = None
                setattr(upload, name, arr[is_upload].tolist())
                setattr(trace, name, arr[~is_upload].tolist())
        values = trace.marker.color
        if values is not None and not isinstance(values, str) and hasattr(values, '__len__') and len(values) == len(positions):
            arr = np.asarray(values)
            upload.marker.color = arr[is_upload].tolist()
            trace.marker.color = arr[~is_upload].tolist()
        trace.name, trace.showlegend = 'Reference data', True
        upload.name, upload.showlegend = 'Uploaded data', True
        fig.add_trace(upload)
    return fig
LINE_STYLE_OPTIONS = {
    "Dotted": ":",
    "Dashed": "--",
    "Solid": "-",
    "Dash-dot": "-.",
}
MAX_MAP_HOVER_COLUMNS = 30
MAX_MAP_HOVER_VALUE_LENGTH = 120
UPLOAD_COORDINATE_NOTE = (
    "Coordinates: enter latitude and longitude as decimal degrees "
    "(e.g., Latitude 35.6812, Longitude 139.7671), not degrees–minutes–seconds "
    "(e.g., 35°40′52″). Latitude: −90 to +90; longitude: −180 to +180 or 0 to 360. "
    "Alternative longitudes are converted to −180 to <180; original values are retained in Longitude_original_degE."
)
BROWSER_UPLOAD_NOTE = (
    "Browser uploads are used only in the current Streamlit session and are not "
    "saved to local or server storage.  \n"
    "See Home → Show README → User Data Integration for details."
)
CSV_FORMAT_NOTE = "CSV format: UTF-8 (with or without BOM), comma-separated, with a period as the decimal separator."


def possibly_semicolon_delimited(file_bytes):
    """Detect a semicolon-separated header without interpreting quoted text. / 引用符内を除いてセミコロン区切りのヘッダーを検出する。"""
    try:
        first_line = next((line.decode("utf-8-sig") for line in BytesIO(file_bytes) if line.strip()), "")
        comma_fields = next(csv.reader([first_line], delimiter=","), [])
        semicolon_fields = next(csv.reader([first_line], delimiter=";"), [])
        return len(comma_fields) == 1 and len(semicolon_fields) > 1
    except (UnicodeDecodeError, csv.Error):
        return False


# =============================================================================
# Upload and column controls / アップロードと列対応の操作
# =============================================================================
def sidebar_uploaded_data(page_key, *, embedded=False):
    """Group standalone upload controls. / 単独ページのアップロード欄をまとめる。"""
    if embedded:
        return st.sidebar
    container = st.sidebar.container(border=True, key=f"{page_key}_uploaded_data")
    container.subheader("Uploaded data")
    return container


def render_upload_panel(page_key, requirement_text, *, clear_with_callback=False, container=None):
    """Load or reuse shared session data without changing reference filters.

    参照データの絞り込みを変えず、session内のアップロードデータを扱う。
    """
    uploaded_df = envgeo_utils.get_uploaded_data()

    sidebar = st.sidebar if container is None else container
    with sidebar.expander("Uploaded data overlay", expanded=False):
        st.markdown(envgeo_utils.AUTO_APPLY_NOTE)
        st.caption(BROWSER_UPLOAD_NOTE)
        st.download_button(
            "Download CSV template",
            data=envgeo_utils.build_upload_template_csv(),
            file_name="envgeo_seawater_upload_template.csv",
            mime="text/csv",
            key=f"{page_key}_upload_template",
        )

        shared_status = st.empty()
        if not uploaded_df.empty:
            filename = envgeo_utils.get_uploaded_filename() or "current session"
            shared_status.success(
                f"Browser upload: using {len(uploaded_df):,} shared rows from {filename}."
            )

        # Reserve a location above the file widget, but decide visibility after
        # the widget has returned so the button appears on the first upload.
        clear_slot = st.empty()
        generation_key = f"{page_key}_upload_generation"
        upload_generation = st.session_state.get(generation_key, 0)
        uploaded_file = st.file_uploader(
            "Upload user data",
            type=["xlsx", "xls", "csv"],
            key=f"{page_key}_uploaded_file_{upload_generation}",
            help=(
                requirement_text
                + " Common English and unambiguous Japanese column names are recognized."
            ),
        )
        current_upload_key = f"{page_key}_uploaded_file_{upload_generation}"

        def discard_shared_upload():
            envgeo_utils.clear_uploaded_data()
            # Prevent an older upload widget on another page from restoring
            # stale shared data when the user changes pages.
            for key in list(st.session_state):
                if "_uploaded_file_" in key and key != current_upload_key:
                    st.session_state.pop(key, None)

        def clear_shared_upload():
            discard_shared_upload()
            for key in list(st.session_state):
                if key.startswith(f"{page_key}_uploaded_column_"):
                    st.session_state.pop(key, None)
            st.session_state[generation_key] = upload_generation + 1
            st.session_state.pop(f"{page_key}_upload_issue", None)

        if uploaded_file is not None or not uploaded_df.empty:
            if clear_with_callback:
                # Clear before the next run so later widgets retain their values.
                # 次の実行前に解除し、後続ウィジェットの値を保持する。
                clear_slot.button("Clear shared uploaded data", key=f"{page_key}_clear_uploaded_data", on_click=clear_shared_upload)
            elif clear_slot.button("Clear shared uploaded data", key=f"{page_key}_clear_uploaded_data"):
                clear_shared_upload()
                st.rerun()

        st.caption(CSV_FORMAT_NOTE)
        st.caption("Date values are not automatically split into Year, Month, and Day. Provide separate columns to filter by year or month.")
        st.caption(UPLOAD_COORDINATE_NOTE)
        issue_key = f"{page_key}_upload_issue"
        if uploaded_file is None:
            st.session_state.pop(issue_key, None)
        else:
            try:
                file_bytes = uploaded_file.getvalue()
                if not file_bytes:
                    raise pd.errors.EmptyDataError("Empty file")
                suffix = Path(uploaded_file.name).suffix.lower()
                if suffix == ".csv" and possibly_semicolon_delimited(file_bytes):
                    st.warning(
                        "This CSV may use semicolons as delimiters and may not be read correctly. "
                        "Check the columns and save it as a comma-separated UTF-8 CSV with decimal points."
                    )
                sheet_name = 0
                if suffix in {".xlsx", ".xls"}:
                    with pd.ExcelFile(BytesIO(file_bytes)) as workbook:
                        sheet_names = workbook.sheet_names
                    fingerprint = hashlib.sha256(file_bytes).hexdigest()[:16]
                    if len(sheet_names) > 1:
                        sheet_name = st.selectbox(
                            "Excel sheet", sheet_names,
                            key=f"{page_key}_upload_sheet_{fingerprint}",
                            help="Select the sheet containing your data. The first sheet is selected initially.",
                        )
                    else:
                        sheet_name = sheet_names[0]
                        st.caption(f"Excel sheet: {sheet_name}")
                table = BytesIO(file_bytes)
                table.name = uploaded_file.name
                prepared = envgeo_utils.prepare_uploaded_data(
                    envgeo_utils.read_uploaded_table(table, sheet_name=sheet_name)
                )
                if prepared.empty:
                    st.session_state[issue_key] = "no_rows"
                    st.warning("The selected file or sheet has no data rows. Check the sheet and add data below the column headers.")
                    discard_shared_upload()
                    shared_status.empty()
                    st.caption("No uploaded data are currently in use.")
                    return pd.DataFrame()
                uploaded_df = prepared
                envgeo_utils.store_uploaded_data(uploaded_df, uploaded_file.name)
                shared_status.empty()
                st.session_state.pop(issue_key, None)
            except Exception as exc:
                st.session_state[issue_key] = "read_error"
                if isinstance(exc, pd.errors.EmptyDataError):
                    st.error("The uploaded file is empty or has no readable columns. Choose a file containing column headers and data.")
                else:
                    st.error(f"Could not read uploaded file: {exc}")
                discard_shared_upload()
                shared_status.empty()
                st.caption("No uploaded data are currently in use.")
                return pd.DataFrame()

            sheet_note = f" from sheet ‘{sheet_name}’" if suffix in {".xlsx", ".xls"} else ""
            st.success(f"Loaded {len(uploaded_df):,} uploaded rows{sheet_note}.")

        renamed_columns = uploaded_df.attrs.get("standardized_column_renames", {})
        if renamed_columns:
            rename_text = ", ".join(
                f"{source} -> {target}" for source, target in renamed_columns.items()
            )
            st.caption(f"Standardized column names: {rename_text}")
        for target, ambiguity in uploaded_df.attrs.get("uploaded_column_ambiguities", {}).items():
            sources = ", ".join(str(column) for column in ambiguity["columns"])
            kind = "Conflicting values" if ambiguity["values_differ"] else "Multiple matching columns"
            if target in uploaded_df.columns:
                resolution = f"Automatic assignment uses the standard column {target}."
            else:
                resolution = "Automatic assignment is on hold. Select a source in Uploaded data columns where available."
            st.warning(f"{target}: {kind} in {sources}. {resolution}")

    return uploaded_df


def render_column_controls(
    uploaded_df,
    required_roles,
    page_key,
    optional_roles=None,
    color_column_key=None,
    color_controls_label="Figure controls",
    numeric_columns_hint=False,
    *,
    container=None,
    on_demand_quality=False,
):
    """Render editable assignments for required and optional plot roles.

    必須・任意の図示列について、編集可能な対応付けを表示する。
    """
    optional_roles = optional_roles or {}
    missing_roles = [
        target for target in required_roles.values() if target not in uploaded_df.columns
    ]
    sidebar = st.sidebar if container is None else container
    with sidebar.expander(
        "Uploaded data columns",
        expanded=bool(not uploaded_df.empty and (missing_roles or uploaded_df.attrs.get("uploaded_column_ambiguities"))),
    ):
        st.markdown(envgeo_utils.AUTO_APPLY_NOTE)
        st.caption(
            "A standard column or a single recognized alias is selected automatically. "
            "Choose a source column to override the assignment or resolve a conflict."
        )
        if numeric_columns_hint:
            # Custom plots expose numeric upload columns directly in figure controls.
            # 任意パラメーター図では数値列を図の設定から直接選択できる。
            st.caption("Uploaded numeric columns can be selected directly for X axis, Y axis, Color by, and Size by in Figure controls.")
        if uploaded_df.empty:
            st.caption("Upload or reuse session data to enable column selection.")
            return uploaded_df

        excluded_columns = {
            envgeo_utils.QUALITY_FLAG_COLUMN,
            envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
        }
        source_columns = [
            column for column in uploaded_df.columns if column not in excluded_columns
        ]
        options = [COLUMN_NOT_ASSIGNED] + source_columns
        selected_mapping = {}
        original_names = {
            target: source for source, target in uploaded_df.attrs.get("standardized_column_renames", {}).items()
        }

        role_items = [
            (label, target_column, True)
            for label, target_column in required_roles.items()
        ] + [
            (label, target_column, False)
            for label, target_column in optional_roles.items()
        ]
        for label, target_column, is_required in role_items:
            state_key = f"{page_key}_uploaded_column_{target_column}"
            default_value = (
                target_column
                if target_column in source_columns
                else COLUMN_NOT_ASSIGNED
            )
            if st.session_state.get(state_key) not in options:
                st.session_state[state_key] = default_value
            selected_source = st.selectbox(
                label,
                options,
                key=state_key,
                help=(
                    f"Select the uploaded column that represents {target_column}. "
                    "Automatic recognition remains editable."
                ),
            )
            if selected_source == COLUMN_NOT_ASSIGNED:
                requirement = "required" if is_required else "optional"
                st.caption(f"{target_column}: not assigned ({requirement})")
            else:
                selected_mapping[target_column] = selected_source
                original_source = original_names.get(selected_source, selected_source)
                status = (
                    "Automatically detected"
                    if selected_source == target_column
                    else "Manually selected"
                )
                st.caption(f"{target_column}: {status}. Source column: {original_source}.")

        if color_column_key is not None:
            # This is a separate upload-only color choice, not a mapped role.
            # 色分け専用の選択であり、標準列の対応付けや同梱値は変更しない。
            numeric_columns = [
                column for column in source_columns
                if not str(column).startswith("__")
                and pd.to_numeric(uploaded_df[column], errors="coerce").notna().any()
            ]
            color_options = [COLUMN_NOT_ASSIGNED] + numeric_columns
            if st.session_state.get(color_column_key) not in color_options:
                st.session_state[color_column_key] = COLUMN_NOT_ASSIGNED
            st.selectbox("Uploaded column for color mapping", color_options, key=color_column_key,
                         help="Choose an uploaded numeric column for upload-only color mapping.")
            # Explain where the selected column is applied / 列の使用場所を案内する。
            st.caption(f"Select a column from your uploaded data, then choose it in {color_controls_label} to color the points.")

        selected_sources = list(selected_mapping.values())
        assigned_required = {
            target for target in required_roles.values() if target in selected_mapping
        }
        if len(selected_sources) != len(set(selected_sources)):
            st.error("Each assigned role must use a different source column.")
            mapped = _without_required_roles(uploaded_df, required_roles.values())
        elif len(assigned_required) != len(required_roles):
            st.warning("Assign all required columns to enable the uploaded overlay.")
            mapped = _without_required_roles(uploaded_df, required_roles.values())
        else:
            mapped = envgeo_utils.apply_uploaded_column_mapping(uploaded_df, selected_mapping)

    # Report quality after column assignment, before data filtering.
    # 列割り当て後、絞り込み前の品質判定を表示する。
    quality = envgeo_utils.get_quality_rows(mapped.reset_index(drop=True))
    quality_label = f"Uploaded data quality (before filtering) — {len(quality):,} flagged"
    def render_quality_contents(quality):
        st.caption(f"Quality-flagged rows: {len(quality):,} / {len(mapped):,}.")
        if not quality.empty:
            row_label = "Upload data row"
            while row_label in quality.columns:
                row_label += " (quality report)"
            quality.insert(0, row_label, quality.index + 1)
            details = [row_label, envgeo_utils.QUALITY_FLAG_COLUMN, envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN]
            quality = quality[details + [column for column in quality if column not in details]]
            st.caption("Upload data row counts from the first row after the header.")
            st.dataframe(envgeo_utils.arrow_display_dataframe(quality), **envgeo_utils.stretch_width_kwargs(st.dataframe))
            st.download_button(
                "Download upload quality report (CSV)",
                (lambda: quality.to_csv(index=False).encode("utf-8-sig")) if on_demand_quality
                else quality.to_csv(index=False).encode("utf-8-sig"),
                file_name="envgeo_upload_quality_before_filtering.csv",
                mime="text/csv",
                key=f"{page_key}_upload_quality_csv",
                **({"on_click": "ignore"} if on_demand_quality else {}),
            )
    if on_demand_quality:
        @st.fragment
        def render_quality_panel():
            panel = st.expander(quality_label, key=f"{page_key}_upload_quality_panel", on_change="rerun")
            if panel.open:
                with panel:
                    render_quality_contents(quality)

        with sidebar:
            render_quality_panel()
    else:
        with sidebar.expander(quality_label, expanded=False):
            render_quality_contents(quality)
    return mapped


def _without_required_roles(uploaded_df, required_columns):
    """Return uploaded data without incomplete required plotting roles.

    必須の図示列が不足する場合に、その列を除いたデータを返す。
    """
    return uploaded_df.drop(
        columns=[column for column in required_columns if column in uploaded_df],
        errors="ignore",
    )


# =============================================================================
# Uploaded-data map overlays / アップロードデータの地図オーバーレイ
# =============================================================================
def uploaded_map_hover_text(uploaded_df):
    """Build bounded hover text while retaining arbitrary uploaded fields.

    任意のアップロード列を保ちつつ、長さを制限したhover表示を作る。
    """
    excluded_columns = {
        envgeo_utils.QUALITY_FLAG_COLUMN,
        envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN,
        "reference_full",
        "Dataset citation",
        "__sal_d18o_upload_color",
    }
    coordinate_columns = {"Longitude_degE", "Latitude_degN"}
    hover_columns = [
        column
        for column in uploaded_df.columns
        if column not in excluded_columns and column not in coordinate_columns
    ]
    shown_columns = hover_columns[:MAX_MAP_HOVER_COLUMNS]
    omitted_count = len(hover_columns) - len(shown_columns)
    hover_text = []

    for _, row in uploaded_df.iterrows():
        lines = [
            "Uploaded data",
            f"Longitude: {row['Longitude_degE']:g}",
            f"Latitude: {row['Latitude_degN']:g}",
        ]
        for column in shown_columns:
            value = row[column]
            if pd.isna(value):
                continue
            value_text = str(value)
            if len(value_text) > MAX_MAP_HOVER_VALUE_LENGTH:
                value_text = value_text[: MAX_MAP_HOVER_VALUE_LENGTH - 3] + "..."
            lines.append(f"{column}: {value_text}")
        if omitted_count:
            lines.append(f"({omitted_count} additional columns not shown)")
        hover_text.append("<br>".join(lines))
    return hover_text


def render_marker_style_controls(
    uploaded_df,
    page_key,
    include_line=False,
    marker_size_default=140,
    marker_size_min=10,
    marker_size_step=10,
    marker_options=None,
    enable_reference_match=False,
    outline_width_default=1.2,
    outline_width_step=0.1,
    marker_shape_default=None,
    marker_opacity_default=0.95,
    *,
    container=None,
):
    """Render common uploaded-marker controls and optional line controls.

    アップロード点の共通marker設定と、必要時のline設定を表示する。
    """
    controls_disabled = uploaded_df.empty
    available_markers = marker_options or list(MARKER_OPTIONS)
    defaults = {
        "marker_color": "#D4D4D4",
        "marker_shape": marker_shape_default if marker_shape_default in available_markers else available_markers[0],
        "marker_size": marker_size_default,
        "outline_width": outline_width_default,
        "marker_opacity": marker_opacity_default,
        "outline_color": "#111111",
    }
    if include_line:
        defaults["line_width"] = 2.0
    for suffix, default in defaults.items():
        key = f"{page_key}_uploaded_{suffix}"
        if key not in st.session_state:
            st.session_state[key] = default
    sidebar = st.sidebar if container is None else container
    with sidebar.expander("Uploaded marker style", expanded=False):
        st.markdown(envgeo_utils.AUTO_APPLY_NOTE)
        if controls_disabled:
            st.caption("Upload or reuse session data to enable these controls.")

        # The interactive plots can use their original trace unchanged.
        # 対話型グラフでは元の描画をそのまま使い、参照点と同じ表示にする。
        match_reference = False
        if enable_reference_match:
            match_reference = st.checkbox(
                "Match reference data appearance",
                key=f"{page_key}_uploaded_match_reference",
                disabled=controls_disabled,
                help="Show uploaded points using the same marker style as reference data.",
            )

        color_mode = st.selectbox(
            "Marker color mode",
            ["Use current colorbar when possible", "Fixed marker color"],
            key=f"{page_key}_uploaded_color_mode",
            disabled=controls_disabled or match_reference,
            help=(
                "The current colorbar is used only when the selected color "
                "parameter also exists in the uploaded data."
            ),
        )
        marker_color = st.color_picker(
            "Fixed marker color",
            key=f"{page_key}_uploaded_marker_color",
            disabled=controls_disabled or match_reference,
            help="Also used when a shared color value is missing.",
        )
        marker_label = st.selectbox(
            "Marker shape",
            available_markers,
            key=f"{page_key}_uploaded_marker_shape",
            disabled=controls_disabled or match_reference,
        )
        marker_col1, marker_col2 = st.columns(2)
        with marker_col1:
            marker_size = st.number_input(
                "Marker size",
                min_value=marker_size_min,
                max_value=600,
                step=marker_size_step,
                key=f"{page_key}_uploaded_marker_size",
                disabled=controls_disabled or match_reference,
            )
            outline_width = st.number_input(
                "Outline width",
                min_value=0.0,
                max_value=5.0,
                step=outline_width_step,
                key=f"{page_key}_uploaded_outline_width",
                disabled=controls_disabled or match_reference,
            )
        with marker_col2:
            marker_alpha = st.slider(
                "Opacity",
                min_value=0.1,
                max_value=1.0,
                step=0.05,
                key=f"{page_key}_uploaded_marker_opacity",
                disabled=controls_disabled or match_reference,
            )
            outline_color = st.color_picker(
                "Outline color",
                key=f"{page_key}_uploaded_outline_color",
                disabled=controls_disabled or match_reference,
            )

        line_width = 2.0
        line_style = ":"
        if include_line:
            line_col1, line_col2 = st.columns(2)
            with line_col1:
                line_width = st.number_input(
                    "Line width",
                    min_value=0.1,
                    max_value=10.0,
                    step=0.1,
                    key=f"{page_key}_uploaded_line_width",
                    disabled=controls_disabled or match_reference,
                    help="Line width used to connect uploaded profile samples.",
                )
            with line_col2:
                line_style_label = st.selectbox(
                    "Line style",
                    list(LINE_STYLE_OPTIONS),
                    key=f"{page_key}_uploaded_line_style",
                    disabled=controls_disabled or match_reference,
                    help="Line style used to connect uploaded profile samples.",
                )
                line_style = LINE_STYLE_OPTIONS[line_style_label]

    return {
        "match_reference": match_reference,
        "color_mode": color_mode,
        "color": marker_color,
        "marker": MARKER_OPTIONS[marker_label],
        "size": marker_size,
        "alpha": marker_alpha,
        "outline_color": outline_color,
        "outline_width": outline_width,
        "line_width": line_width,
        "line_style": line_style,
    }


def reference_marker_style(style, *, size, marker, alpha, color, outline_color, outline_width, line_width=None, line_style=None):
    """Use a plot's reference settings in match mode / 同梱点の設定を一致モードに反映する。"""
    if not style.get("match_reference", False):
        return style
    result = dict(style, size=size, marker=marker, alpha=alpha, color=color,
                  outline_color=outline_color, outline_width=outline_width,
                  color_mode="Use current colorbar when possible")
    if line_width is not None:
        result["line_width"] = line_width
    if line_style is not None:
        result["line_style"] = line_style
    return result


def add_interactive_uploaded_overlay(fig, frame, style, scatter_index=0):
    """Highlight uploads in a separate trace, or keep the shared reference style.

    アップロード点を別の描画で強調、または参照点と同じ表示にする。
    """
    if style.get('match_reference', False):
        return None, []
    positions = np.flatnonzero(frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).to_numpy())
    if not len(positions):
        return None, []
    base = fig.data[scatter_index]
    overlay = copy.deepcopy(base)
    total = len(frame)
    reference_positions = np.flatnonzero(~frame['Dataset'].eq(envgeo_utils.UPLOADED_DATA_LABEL).to_numpy())
    # Split the traces without changing reference marker styling or scalar sizes.
    # 点を分割し、同梱データのマーカー設定と単一サイズを保持する。
    def subset_trace(trace, row_positions):
        for name in ('x', 'y', 'z', 'customdata', 'text', 'hovertext', 'ids'):
            values = getattr(trace, name, None)
            if values is not None and not isinstance(values, str) and len(values) == total:
                selected = np.asarray(values)[row_positions]
                if name == 'customdata':
                    # Plotly compares old and new values; pd.NA has no truth value.
                    # Plotlyの比較で欠損値がエラーにならないようNoneに変換する。
                    selected = np.where(pd.isna(selected), None, selected)
                    trace.customdata = None
                setattr(trace, name, selected.tolist())
        for name in ('color', 'size', 'symbol', 'opacity'):
            values = getattr(trace.marker, name, None)
            if values is not None and not isinstance(values, str) and hasattr(values, '__len__') and len(values) == total:
                setattr(trace.marker, name, np.asarray(values)[row_positions].tolist())

    subset_trace(overlay, positions)
    subset_trace(base, reference_positions)
    if style['color_mode'] == 'Fixed marker color':
        overlay.marker.coloraxis = None
        overlay.marker.color = style['color']
        overlay.marker.showscale = False
    symbols = {'D': 'diamond', 'o': 'circle', 's': 'square', '^': 'triangle-up', '*': 'star', 'X': 'x'}
    # Scatter3d supports a smaller symbol vocabulary than 2D scatter.
    symbol = symbols.get(style['marker'], 'diamond')
    if base.type == 'scatter3d' and symbol not in {'circle', 'square', 'diamond', 'cross', 'x'}:
        symbol = 'diamond'
    overlay.marker.symbol = symbol
    overlay.marker.size = max(2.0, math.sqrt(float(style['size'])))
    overlay.marker.opacity = float(style['alpha'])
    overlay.marker.line.width = float(style['outline_width'])
    overlay.marker.line.color = style['outline_color']
    overlay.name = 'Uploaded data'
    overlay.showlegend = True
    fig.add_trace(overlay)
    return len(fig.data) - 1, positions.tolist()


def add_uploaded_map_overlay(
    fig,
    uploaded_df,
    style,
    color_column=None,
    colorscale=None,
    color_range=None,
    show_nodata=True,
    show_colorbar=False,
    colorbar_title=None,
    match_missing_fixed=False,
):
    """Add uploaded locations as frontmost outlined Scattermapbox traces.

    アップロード位置を前面の縁取り付きScattermapbox traceとして追加する。
    """
    required = {"Longitude_degE", "Latitude_degN"}
    if uploaded_df.empty or not required.issubset(uploaded_df.columns):
        return fig, 0

    map_df = uploaded_df.copy()
    map_df["Longitude_degE"] = pd.to_numeric(
        map_df["Longitude_degE"], errors="coerce"
    )
    map_df["Latitude_degN"] = pd.to_numeric(
        map_df["Latitude_degN"], errors="coerce"
    )
    map_df = map_df.dropna(subset=["Longitude_degE", "Latitude_degN"])
    # Do not draw invalid coordinates / 無効な座標は地図に描画しない。
    map_df = map_df.loc[
        map_df["Latitude_degN"].between(-90, 90)
        & map_df["Longitude_degE"].between(-180, 180)
    ].copy()
    if map_df.empty:
        return fig, 0

    # Copy the map's reference marker, including its active color scale.
    # 地図の同梱地点のマーカーと色尺度を、アップロード地点にも使う。
    if style.get("match_reference", False):
        references = [trace for trace in fig.data
                      if trace.type == "scattermapbox" and trace.mode == "markers"
                      and not (trace.name or "").startswith("Uploaded")]
        if references:
            # A missing-color reference layer may be last. Match the normal
            # layer when available so uploads keep its color scale.
            reference = next((trace for trace in references
                              if '(no ' not in (trace.name or '').lower()), references[-1])
            marker = copy.deepcopy(reference.marker)
            values = marker.color
            # Keep missing map values visible when requested by the page.
            # 要求された場合、色分け値が欠損した地点も固定色で表示する。
            if (match_missing_fixed and values is not None and not isinstance(values, str)
                    and hasattr(values, "__len__") and color_column in map_df):
                map_values = pd.to_numeric(map_df[color_column], errors="coerce")
                for valid in (True, False):
                    subset = map_df.loc[map_values.notna() == valid]
                    if subset.empty:
                        continue
                    subset_marker = copy.deepcopy(marker)
                    subset_marker.showscale = False
                    if valid:
                        subset_marker.color = map_values.loc[subset.index]
                    else:
                        subset_marker.color = style.get("color", "#8C8C8C")
                        subset_marker.coloraxis = None
                    fig.add_trace(go.Scattermapbox(
                        lon=subset["Longitude_degE"], lat=subset["Latitude_degN"],
                        mode="markers", marker=subset_marker, name="Uploaded data" if valid else "Uploaded data (no color value)",
                        text=uploaded_map_hover_text(subset), hovertemplate="%{text}<extra></extra>",
                    ))
                return fig, len(map_df)
            if values is not None and not isinstance(values, str) and hasattr(values, "__len__"):
                if color_column and color_column in map_df:
                    marker.color = pd.to_numeric(map_df[color_column], errors="coerce")
                else:
                    marker.color = "#8C8C8C"
                    marker.coloraxis = None
            marker.showscale = False
            fig.add_trace(go.Scattermapbox(
                lon=map_df["Longitude_degE"], lat=map_df["Latitude_degN"],
                mode="markers", marker=marker, name="Uploaded data",
                text=uploaded_map_hover_text(map_df), hovertemplate="%{text}<extra></extra>",
            ))
            return fig, len(map_df)

    marker_size = max(6.0, math.sqrt(float(style["size"])))
    outline_size = marker_size + 2.0 * float(style["outline_width"])
    hover_text = uploaded_map_hover_text(map_df)

    # -------------------------------------------------------------------------
    # Shared-color eligibility / 既存カラーバーの共有可否
    # Determine this before creating the outline trace. /
    # outline traceを作る前に共有可否を確定する。
    # -------------------------------------------------------------------------
    use_shared_color = (
        style["color_mode"] == "Use current colorbar when possible"
        and color_column
        and color_column in map_df.columns
        and colorscale is not None
        and color_range is not None
    )
    fixed_color_rows = pd.Series(True, index=map_df.index)
    valid_color = pd.Series(False, index=map_df.index)
    color_values = None
    if use_shared_color:
        color_values = pd.to_numeric(map_df[color_column], errors="coerce")
        valid_color = color_values.notna()
        if valid_color.any():
            fixed_color_rows = ~valid_color

    show_fixed = fixed_color_rows.any() and (not use_shared_color or show_nodata)

    # -------------------------------------------------------------------------
    # Outline rows / 縁取りを描画する行
    # Include only rows that will be rendered. / 実際に描画される行だけを含める。
    # -------------------------------------------------------------------------
    if use_shared_color:
        outline_rows = valid_color | (fixed_color_rows & show_fixed)
    else:
        outline_rows = pd.Series(True, index=map_df.index)

    if outline_rows.any():
        fig.add_trace(
            go.Scattermapbox(
                lon=map_df.loc[outline_rows, "Longitude_degE"],
                lat=map_df.loc[outline_rows, "Latitude_degN"],
                mode="markers",
                marker={
                    "size": outline_size,
                    "color": style["outline_color"],
                    "opacity": style["alpha"],
                },
                hoverinfo="skip",
                showlegend=False,
                name="Uploaded data outline",
            )
        )

    # -------------------------------------------------------------------------
    # Shared-color trace / カラーバー共有trace
    # -------------------------------------------------------------------------
    if use_shared_color and valid_color.any():
        fig.add_trace(
            go.Scattermapbox(
                lon=map_df.loc[valid_color, "Longitude_degE"],
                lat=map_df.loc[valid_color, "Latitude_degN"],
                mode="markers",
                marker={
                    "size": marker_size,
                    "color": color_values[valid_color],
                    "colorscale": colorscale,
                    "cmin": color_range[0],
                    "cmax": color_range[1],
                    # A reference trace normally owns the colorbar. When the
                    # map contains uploaded rows only, this foreground trace
                    # becomes its sole visible owner. / 通常は参照traceが
                    # カラーバーを表示するが、アップロードのみの地図ではこの
                    # 前景traceが唯一の表示担当となる。
                    "showscale": bool(show_colorbar),
                    "colorbar": {"title": colorbar_title}
                    if show_colorbar and colorbar_title
                    else None,
                    "opacity": style["alpha"],
                },
                text=[
                    text for text, is_valid in zip(hover_text, valid_color) if is_valid
                ],
                hovertemplate="%{text}<extra></extra>",
                name="Uploaded data",
            )
        )

    # -------------------------------------------------------------------------
    # Fixed-color trace / 固定色trace
    # Hide no-data rows when requested. / 指定時はno-data行を表示しない。
    # -------------------------------------------------------------------------
    if show_fixed:
        fill_color = style["color"]
        fig.add_trace(
            go.Scattermapbox(
                lon=map_df.loc[fixed_color_rows, "Longitude_degE"],
                lat=map_df.loc[fixed_color_rows, "Latitude_degN"],
                mode="markers",
                marker={
                    "size": marker_size,
                    "color": fill_color,
                    "opacity": style["alpha"],
                },
                text=[
                    text
                    for text, is_fixed in zip(hover_text, fixed_color_rows)
                    if is_fixed
                ],
                hovertemplate="%{text}<extra></extra>",
                name=(
                    f"Uploaded data (no {color_column})"
                    if use_shared_color
                    else "Uploaded data"
                ),
            )
        )
    return fig, int(outline_rows.sum())
