"""Regression coverage for non-finite observations on plot and map pages."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def load_page(filename):
    path = Path(__file__).resolve().parents[1] / "pages" / filename
    spec = importlib.util.spec_from_file_location("nonfinite_page_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_salinity_export_excludes_nonfinite_axes_and_hidden_colors():
    page = load_page("31_Salinity-d18O_Relationship.py")
    rows = pd.DataFrame({"Salinity": [34, np.inf, 34, 34],
                         "d18O": [-0.3, -0.3, -np.inf, -0.3],
                         "Depth_m": [10, 10, 10, np.inf]})
    result = page.prepare_export_table(rows, "Depth_m")
    assert result.Plotted.tolist() == [True, False, False, False]
    assert "Salinity" in result.loc[1, "Plot exclusion reason"]
    assert "d18O" in result.loc[2, "Plot exclusion reason"]
    assert "Depth_m" in result.loc[3, "Plot exclusion reason"]


def test_salinity_export_excludes_nullable_missing_values():
    page = load_page("31_Salinity-d18O_Relationship.py")
    rows = pd.DataFrame({"Salinity": pd.Series([34, pd.NA, 35], dtype="Float64"),
                         "d18O": pd.Series([-0.3, -0.4, -0.2], dtype="Float64"),
                         "Depth_m": pd.Series([10, 20, pd.NA], dtype="Float64")})
    result = page.prepare_export_table(rows, "Depth_m")
    assert result.Plotted.tolist() == [True, False, False]
    assert "Salinity" in result.loc[1, "Plot exclusion reason"]
    assert "Depth_m" in result.loc[2, "Plot exclusion reason"]


def test_section_map_keeps_only_finite_valid_coordinates():
    page = load_page("53_Vertical_Section_Visualizer.py")
    points = pd.DataFrame({"Latitude_degN": [35, np.inf, 95, 35],
                           "Longitude_degE": [135, 135, 135, np.inf]})
    assert page.valid_map_coordinates(points).index.tolist() == [0]


def test_3d_default_color_range_preserves_usual_and_handles_narrow_data():
    page = load_page('04_[Interactive]_3D_4D_Visualizer.py')
    assert page.default_3d_color_range(0.3, 29.4, (5., 28.)) == (5., 28.)
    assert page.default_3d_color_range(15.001, 15.003, (5., 28.)) == (15.001, 15.003)
    assert page.default_3d_color_range(15., 15., (5., 28.)) == (15., 15.)


def test_section_selector_map_omits_nullable_missing_coordinates_without_changing_upload(monkeypatch):
    import streamlit_folium
    page = load_page('53_Vertical_Section_Visualizer.py')
    points = pd.DataFrame({
        'Latitude_degN': pd.Series([35., 35., pd.NA, 35., 35.], dtype='Float64'),
        'Longitude_degE': pd.Series([135., pd.NA, 135., np.inf, 136.], dtype='Float64'),
        'sample': ['valid A', 'missing lon', 'missing lat', 'infinite lon', 'valid B'],
    })
    original = points.copy(deep=True)
    captured = {}
    def record_map(fmap, **kwargs):
        captured['map'] = fmap
        return {'all_drawings': []}
    monkeypatch.setattr(streamlit_folium, 'st_folium', record_map)
    valid = page.valid_map_coordinates(points)
    assert valid['sample'].tolist() == ['valid A', 'valid B']
    result = page.render_ab_selector_map(points, 'Coastline (offline)', uploaded_df=points)
    assert result == {'all_drawings': []}
    from folium.vector_layers import CircleMarker
    markers = [v for v in captured['map']._children.values() if isinstance(v, CircleMarker)]
    assert len(markers) == 4
    assert all(marker.location in ([35., 135.], [35., 136.]) for marker in markers)
    pd.testing.assert_frame_equal(points, original)
    csv = pd.read_csv(__import__('io').StringIO(points.to_csv(index=False)))
    assert csv['sample'].tolist() == original['sample'].tolist()
    assert pd.isna(csv.loc[1, 'Longitude_degE']) and pd.isna(csv.loc[2, 'Latitude_degN'])
