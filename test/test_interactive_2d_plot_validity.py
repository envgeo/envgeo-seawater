"""The interactive plot and its exported CSV must use the same row rules."""
import contextlib
import importlib.util
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

import envgeo_utils
import envgeo_user_data


@pytest.fixture(autouse=True)
def capture_prepared_exports_for_data_tests(monkeypatch):
    """Exercise CSV contents independently of the export dialog UI."""
    monkeypatch.setattr(
        envgeo_utils, "render_prepared_export",
        lambda label, data, file_name, mime, *, key, help=None: envgeo_utils.st.download_button(
            label, data, file_name=file_name, mime=mime, key=key
        ),
    )
import plotly.express as px


@pytest.mark.parametrize('original_dragmode', [None, 'select'])
def test_selection_figure_starts_in_zoom_mode(original_dragmode):
    """Start in zoom mode without changing the plotted data / 初期操作をズームにする。"""
    path = Path(__file__).resolve().parents[1] / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('interactive_2d_selection_display', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    original = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    if original_dragmode:
        original.update_layout(dragmode=original_dragmode)
    display = page.start_in_zoom_mode(original)
    assert display is original
    assert display.layout.dragmode == 'zoom'
    assert list(display.data[0].x) == [1, 2]
    assert original.layout.clickmode is None


@pytest.mark.parametrize('axes', [['x', 'y'], ['x', 'y', 'z']])
def test_fixed_upload_color_requires_axes_but_not_color(axes):
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL,
                                      envgeo_utils.UPLOADED_DATA_LABEL],
                          'x': [1., 2., np.nan], 'y': [1., 2., 3.],
                          'z': [1., 2., 3.], 'color': [np.nan, np.nan, 4.]})
    fixed = {'match_reference': False, 'color_mode': 'Fixed marker color'}
    assert envgeo_user_data.interactive_color_validity(frame, axes, 'color', fixed).tolist() == [False, True, False]
    assert envgeo_user_data.interactive_color_validity(frame, axes + ['color'], 'color', fixed).tolist() == [False, False, False]
    assert not envgeo_user_data.interactive_color_validity(frame, axes, 'color', {'match_reference': True}).any()


def test_fixed_color_overlay_keeps_upload_with_missing_color():
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL],
                          'x': [1., 2.], 'y': [2., 3.], 'color': [1., np.nan]})
    fig = px.scatter(frame, x='x', y='y', color='color')
    style = {'match_reference': False, 'color_mode': 'Fixed marker color', 'color': '#ff0000',
             'marker': 'D', 'size': 50, 'alpha': 0.95, 'outline_width': 1, 'outline_color': '#000000'}
    curve, positions = envgeo_user_data.add_interactive_uploaded_overlay(fig, frame, style)
    assert positions == [1] and list(fig.data[curve].x) == [2.]
    assert fig.data[curve].marker.color == '#ff0000'


def test_fixed_upload_csv_matches_plot_validity(monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('interactive_2d_fixed_csv', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL,
                                      envgeo_utils.UPLOADED_DATA_LABEL],
                          'x': [1., 2., np.nan], 'y': [1., 2., 3.],
                          'color': [np.nan, np.nan, 4.]})
    exports = []
    monkeypatch.setattr(page, 'show_filtered_csv_heading', lambda locations=False: None)
    monkeypatch.setattr(envgeo_utils.st, 'expander', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(envgeo_utils.st, 'caption', lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, 'dataframe', lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, 'download_button', lambda label, content, **kwargs: exports.append(pd.read_csv(io.BytesIO(content))))
    page.show_filtered_plot_tables(frame, ['x', 'y', 'color'], 'fixed_test', uploaded_required=['x', 'y'])
    assert exports[0]['Plotted'].tolist() == [False]
    assert exports[1]['Plotted'].tolist() == [True, False]
    assert 'Missing or invalid x' in exports[1].loc[1, 'Plot exclusion reason']


def test_missing_color_options_and_trace_selection():
    path = Path(__file__).resolve().parents[1] / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('interactive_2d_missing_selection', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    frame = pd.DataFrame({'Dataset': ['Reference', 'Reference', envgeo_utils.UPLOADED_DATA_LABEL, envgeo_utils.UPLOADED_DATA_LABEL],
                          'x': [1., 2., 3., 4.], 'y': [1., 2., 3., 4.],
                          'color': [1., np.nan, 3., np.nan]})
    style = {'match_reference': False, 'color_mode': 'Use current colorbar when possible', 'color': '#ff0000',
             'marker': 'D', 'size': 50, 'alpha': 0.95, 'outline_width': 1, 'outline_color': '#000000'}
    assert envgeo_user_data.interactive_color_validity(frame, ['x', 'y'], 'color', style).tolist() == [True, False, True, False]
    assert envgeo_user_data.interactive_color_validity(frame, ['x', 'y'], 'color', style, True, False).tolist() == [True, True, True, False]
    assert envgeo_user_data.interactive_color_validity(frame, ['x', 'y'], 'color', style, False, True).tolist() == [True, False, True, True]
    fig = px.scatter(frame, x='x', y='y', color='color')
    upload_curve, upload_positions = envgeo_user_data.add_interactive_uploaded_overlay(fig, frame, style)
    curves = page.color_trace_positions(frame, 0, upload_curve, upload_positions)
    curves = envgeo_user_data.split_missing_color_traces(fig, frame, 'color', curves, style)
    assert sorted(curves.values()) == [[0], [1], [2], [3]]
    missing_curves = [i for i, trace in enumerate(fig.data) if 'no color value' in trace.name]
    assert len(missing_curves) == 2
    assert all(fig.data[i].marker.color == '#999999' for i in missing_curves)
    chosen = page.selected_point_indices([{'curveNumber': i, 'pointIndex': 0} for i in missing_curves], len(frame), curve_positions=curves)
    assert set(chosen) == {1, 3}


def test_missing_color_map_traces_preserve_coordinates_and_sources():
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL],
                          'lat': [35., 40.], 'lon': [130., 140.], 'color': [np.nan, np.nan]})
    fig = px.scatter_mapbox(frame, lat='lat', lon='lon', color='color')
    style = {'match_reference': True, 'color_mode': 'Use current colorbar when possible'}
    curves = envgeo_user_data.split_missing_color_traces(fig, frame, 'color', {0: [0, 1]}, style)
    assert sorted(curves.values()) == [[], [0], [1]]
    grey = [trace for trace in fig.data if 'no color value' in trace.name]
    assert len(grey) == 2 and [list(trace.lon)[0] for trace in grey] == [130., 140.]
    assert all(trace.marker.color == '#999999' for trace in grey)


def test_map_legend_groups_separate_missing_points_and_outlines():
    fig = go.Figure([
        go.Scattermapbox(lat=[35], lon=[130], mode='markers', name='Reference data'),
        go.Scattermapbox(lat=[36], lon=[131], mode='markers', name='Reference data (no Depth_m)', marker={'color':'#999999', 'opacity':0.4}),
        go.Scattermapbox(lat=[37, 38], lon=[132, 133], mode='markers', name='Uploaded data outline', showlegend=False),
        go.Scattermapbox(lat=[37], lon=[132], mode='markers', name='Uploaded data'),
        go.Scattermapbox(lat=[38], lon=[133], mode='markers', name='Uploaded data (no Depth_m)', marker={'color':'#123456', 'opacity':0.35}),
    ])
    envgeo_user_data.standardize_sampling_map_legend(fig)
    named = {t.name: t for t in fig.data if t.showlegend}
    assert set(named) == {'Reference data', 'Reference data (no color value)',
                          'Uploaded data', 'Uploaded data (no color value)'}
    assert len({t.legendgroup for t in named.values()}) == 4
    assert named['Reference data (no color value)'].marker.color == '#888888'
    assert named['Reference data (no color value)'].marker.opacity == 0.85
    assert named['Uploaded data (no color value)'].marker.color == '#123456'
    assert named['Uploaded data (no color value)'].marker.opacity == 0.35
    outlines = [t for t in fig.data if t.name == 'Uploaded data outline']
    assert len(outlines) == 2
    for t in outlines:
        corresponding = next(p for p in named.values() if p.legendgroup == t.legendgroup)
        assert list(t.lat) == list(corresponding.lat) and list(t.lon) == list(corresponding.lon)
    assert fig.layout.legend.groupclick == 'togglegroup'


def test_map_legend_keeps_duplicate_sites_and_hides_empty_entries():
    """Legend normalization keeps coincident samples and matching outlines."""
    fig = go.Figure([
        go.Scattermapbox(lat=[35., 35.], lon=[135., 135.], name='Uploaded data outline'),
        go.Scattermapbox(lat=[35., 35.], lon=[135., 135.], name='Uploaded data'),
        go.Scattermapbox(lat=[], lon=[], name='Uploaded data (no Depth_m)'),
        go.Scattermapbox(lat=[], lon=[], name='Reference data (no Depth_m)'),
    ])
    envgeo_user_data.standardize_sampling_map_legend(fig)
    upload = next(t for t in fig.data if t.name == 'Uploaded data')
    outline = next(t for t in fig.data if t.name == 'Uploaded data outline')
    assert list(upload.lat) == list(outline.lat) == [35., 35.]
    assert list(upload.lon) == list(outline.lon) == [135., 135.]
    assert upload.legendgroup == outline.legendgroup
    assert upload.showlegend and not outline.showlegend
    assert all(not t.showlegend for t in fig.data if '(no color value)' in (t.name or ''))


def test_coordinate_map_reference_missing_style_preserves_upload_color():
    fig = go.Figure([
        go.Scatter(x=[1], y=[1], name='Reference data (no color value)', marker={'color':'#999999', 'opacity':0.4}),
        go.Scatter(x=[2], y=[2], name='Uploaded data (no color value)', marker={'color':'#123456', 'opacity':0.35}),
    ])
    envgeo_user_data.standardize_reference_missing_map_markers(fig)
    assert fig.data[0].marker.color == '#888888' and fig.data[0].marker.opacity == 0.85
    assert fig.data[1].marker.color == '#123456' and fig.data[1].marker.opacity == 0.35


def test_interactive_map_splits_combined_reference_and_upload():
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL],
                          'lat': [35., 40.], 'lon': [130., 140.], 'color': [1., 2.]})
    fig = px.scatter_mapbox(frame, lat='lat', lon='lon', color='color')
    envgeo_user_data.split_interactive_map_sources(fig, frame, {0: [0, 1]})
    envgeo_user_data.standardize_sampling_map_legend(fig)
    assert [(t.name, list(t.lat)) for t in fig.data] == [('Reference data', [35.]), ('Uploaded data', [40.])]


@pytest.mark.parametrize('show_ref,show_upload', [(False, False), (True, False), (False, True), (True, True)])
def test_missing_color_csv_matches_independent_visibility(monkeypatch, show_ref, show_upload):
    path = Path(__file__).resolve().parents[1] / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('interactive_2d_missing_csv', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    frame = pd.DataFrame({'Dataset': ['Reference', envgeo_utils.UPLOADED_DATA_LABEL],
                          'x': [1., 2.], 'y': [1., 2.], 'color': [np.nan, np.nan]})
    style = {'match_reference': False, 'color_mode': 'Use current colorbar when possible',
             'show_reference_missing_color': show_ref, 'show_uploaded_missing_color': show_upload}
    exports = []
    monkeypatch.setattr(page, 'show_filtered_csv_heading', lambda locations=False: None)
    monkeypatch.setattr(envgeo_utils.st, 'expander', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(envgeo_utils.st, 'caption', lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, 'dataframe', lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, 'download_button', lambda label, content, **kwargs: exports.append(pd.read_csv(io.BytesIO(content))))
    axes, all_columns = ['x', 'y'], ['x', 'y', 'color']
    page.show_filtered_plot_tables(frame, all_columns, 'missing_test',
                                   reference_required=axes if show_ref else all_columns,
                                   uploaded_required=axes if show_upload else all_columns)
    plotted = [bool(table['Plotted'].iloc[0]) for table in exports]
    assert plotted == envgeo_user_data.interactive_color_validity(frame, axes, 'color', style).tolist()


@pytest.mark.parametrize("kind,columns", [
    ("salinity", ["Salinity", "d18O", "Depth_m"]),
    ("isotope", ["d18O", "dD", "Depth_m"]),
    ("ts", ["Salinity", "Temperature_degC", "Depth_m"]),
    ("custom", ["Custom", "d18O", "Depth_m"]),
    ("locations", ["Longitude_degE", "Latitude_degN", "Depth_m"]),
])
def test_plot_and_csv_agree_on_invalid_values(monkeypatch, kind, columns):
    path = Path(__file__).resolve().parents[1] / "pages" / "03_[Interactive]_2Dplus_Visualizer.py"
    spec = importlib.util.spec_from_file_location("interactive_2d_validity", path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    data = pd.DataFrame({column: [1.0] * 5 for column in columns}, dtype=object)
    data.loc[1, columns[0]] = np.nan
    data.loc[2, columns[0]] = np.inf
    data.loc[3, columns[0]] = "invalid"
    if kind == "locations":
        data.loc[4, "Latitude_degN"] = 95
    exports = []
    monkeypatch.setattr(page, "show_filtered_csv_heading", lambda locations=False: None)
    monkeypatch.setattr(envgeo_utils, "split_uploaded_rows", lambda frame, label: (frame, frame.iloc[:0]))
    monkeypatch.setattr(envgeo_utils.st, "expander", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(envgeo_utils.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, "dataframe", lambda *a, **k: None)
    monkeypatch.setattr(envgeo_utils.st, "download_button", lambda label, content, **kwargs: exports.append(pd.read_csv(io.BytesIO(content))))
    page.show_filtered_plot_tables(data, columns, "validity_test", locations=kind == "locations")
    csv = exports[0]
    valid = page.plot_validity(data, columns, locations=kind == "locations")
    assert csv["Plotted"].tolist() == valid.tolist()
    assert csv.loc[~valid, "Plot exclusion reason"].notna().all()
    assert csv.loc[valid, "Plot exclusion reason"].isna().all()
    if kind == "locations":
        assert "Latitude outside valid range" in csv.loc[4, "Plot exclusion reason"]


def test_linked_map_ignores_invalid_coordinates_without_dropping_scatter_rows():
    path = Path(__file__).resolve().parents[1] / "pages" / "03_[Interactive]_2Dplus_Visualizer.py"
    spec = importlib.util.spec_from_file_location("interactive_2d_map_validity", path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    frame = pd.DataFrame({"Longitude_degE": [135, 136, np.nan, 138],
                          "Latitude_degN": [35, np.inf, 35, 95]})
    points, lat, lon, zoom = page.linked_map_data(frame, False)
    assert len(frame) == 4 and len(points) == 1
    assert (lat, lon) == (35, 135) and np.isfinite(zoom)
    points, lat, lon, zoom = page.linked_map_data(frame.iloc[1:], True)
    assert points.empty and (lat, lon, zoom) == (0, 0, 1)


def test_main_figure_controls_preserve_defaults_and_only_change_scatter():
    path = Path(__file__).resolve().parents[1] / "pages" / "03_[Interactive]_2Dplus_Visualizer.py"
    spec = importlib.util.spec_from_file_location("interactive_2d_controls", path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    fig = go.Figure([go.Contour(z=[[1, 2], [3, 4]]), go.Scatter(x=[1], y=[2], mode="markers")])
    page.apply_interactive_figure_controls(fig, 600, 6, 12, 14, scatter_curve=1)
    assert fig.layout.height == 600
    assert fig.data[1].marker.size is None
    assert fig.layout.xaxis.tickfont.size is None
    assert fig.layout.xaxis.title.font.size is None
    page.apply_interactive_figure_controls(fig, 800, 15, 18, 20, scatter_curve=1)
    assert fig.layout.height == 800
    assert fig.data[1].marker.size == 15
    assert fig.layout.xaxis.tickfont.size == fig.layout.yaxis.tickfont.size == 18
    assert fig.layout.xaxis.title.font.size == fig.layout.yaxis.title.font.size == 20
    assert fig.layout.coloraxis.colorbar.title.font.size == 20
    assert fig.data[0].type == "contour"
