"""Salinity–δ18O plot, map and CSV checks for the development checkout."""
from pathlib import Path
import sys
import importlib.util
import json
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import envgeo_utils
import envgeo_user_data

@pytest.fixture(autouse=True)
def _force_online_map_mode(monkeypatch):
    """Keep generic overlay tests independent of the host network state.

    The dedicated vertical-section tests cover offline fallback separately.
    汎用overlayテストは実行ホストのネットワーク状態に依存させない。
    オフライン縮退はVertical Section専用テストで別途確認する。
    """
    monkeypatch.setattr(
        envgeo_utils,
        "check_online_connectivity",
        lambda mode="Standard": True,
    )


def _app_test():
    return pytest.importorskip("streamlit.testing.v1").AppTest


def _run_page(page_name, data):
    app = _app_test().from_file(str(ROOT / "pages" / page_name))
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = (
        envgeo_utils.prepare_uploaded_data(pd.DataFrame(data))
    )
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = "apptest.csv"
    app.run(timeout=45)
    return app


def _visible_text(app):
    values = []
    for element_type in (
        "markdown",
        "text",
        "caption",
        "success",
        "warning",
        "info",
        "error",
    ):
        values.extend(str(item.value) for item in getattr(app, element_type))
    return values


def test_salinity_upload_settings_hint_only_when_uploaded():
    """Hint follows uploaded data / アップロード時だけ設定場所を案内する。"""
    hint = 'Uploaded data columns and marker styles can be adjusted in the sidebar.'
    app = _app_test().from_file(str(ROOT / 'pages' / '31_Salinity-d18O_Relationship.py'))
    app.run(timeout=60)
    assert not app.exception
    assert not any(hint in item.value for item in app.caption)
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0], 'Latitude_degN': [35.0],
        'Salinity': [34.0], 'd18O': [-0.2], 'Year': [2020], 'Month': [6],
    })
    assert not app.exception
    assert any(hint in item.value for item in app.caption)
    datasets = next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets')
    datasets.set_value([value for value in datasets.value if value != 'Uploaded data'])
    app.run(timeout=60)
    assert not app.exception
    assert any(hint in item.value for item in app.caption)


def test_salinity_map_view_fits_dateline_and_regular_ranges():
    """Fit both dateline and ordinary extents / 日付変更線と通常の範囲を収める。"""
    spec = importlib.util.spec_from_file_location(
        'salinity_map_view_test', ROOT / 'pages' / '31_Salinity-d18O_Relationship.py'
    )
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    center_lat, center_lon, zoom = page.sampling_map_view(pd.DataFrame({
        'Longitude_degE': [175.0, -175.0, 999.0],
        'Latitude_degN': [52.0, 60.0, 30.0],
    }))
    assert abs(abs(center_lon) - 180.0) < 0.01
    assert 52 < center_lat < 60
    assert zoom > 2
    lat, lon, _ = page.sampling_map_view(pd.DataFrame({
        'Longitude_degE': [130.0, 145.0], 'Latitude_degN': [30.0, 40.0],
    }))
    assert lon == pytest.approx(137.5)
    assert 30 < lat < 40
    assert page.sampling_map_view(pd.DataFrame({
        'Longitude_degE': [999.0], 'Latitude_degN': [40.0],
    })) == (36.0, 138.0, 4.0)


def test_salinity_figure_controls_accept_numeric_axis_limits():
    """Allow exact axis limits and reject reversed ranges / 軸範囲の入力と逆転を確認。"""
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0], 'Latitude_degN': [35.0], 'Depth_m': [10.0],
        'Salinity': [34.0], 'Temperature_degC': [15.0], 'd18O': [-0.3],
        'Year': [2020], 'Month': [6],
    })
    assert not app.exception
    assert len(app.get('popover')) >= 2  # Figure and map controls / 図と地図の設定。
    assert next(item.value for item in app.checkbox if item.label == 'Show unfiltered reference data') is False
    assert next(item.value for item in app.checkbox if item.label == 'Regression line') is True
    next(item for item in app.checkbox if item.label == 'Show unfiltered reference data').set_value(True)
    next(item for item in app.checkbox if item.label == 'Regression line').set_value(False)
    marker = next(item for item in app.number_input if item.label == 'Scatter marker size')
    assert marker.value == 100
    marker.set_value(50)
    outline = next(item for item in app.number_input if item.label == 'Scatter outline width')
    assert outline.value == pytest.approx(0.5)
    outline.set_value(0.0)
    axis_min = next(item for item in app.number_input if item.label == 'Salinity minimum')
    axis_max = next(item for item in app.number_input if item.label == 'Salinity maximum')
    axis_min.set_value(24.5)
    axis_max.set_value(35.0)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.checkbox if item.label == 'Show unfiltered reference data') is True
    assert next(item.value for item in app.checkbox if item.label == 'Regression line') is False
    assert next(item.value for item in app.number_input if item.label == 'Scatter marker size') == 50
    assert next(item.value for item in app.number_input if item.label == 'Scatter outline width') == 0.0
    assert next(item.value for item in app.number_input if item.label == 'Salinity minimum') == 24.5
    next(item for item in app.number_input if item.label == 'Salinity minimum').set_value(35.0)
    app.run(timeout=60)
    assert any('minimum must be less' in item.value for item in app.warning)


def test_salinity_axis_narrow_range_has_distinct_decimal_labels(monkeypatch):
    """Narrow salinity ticks remain distinct / 狭い塩分範囲でも目盛りが重複しない。"""
    import io
    from matplotlib.figure import Figure

    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0], 'Latitude_degN': [35.0], 'Depth_m': [10.0],
        'Salinity': [34.5], 'Temperature_degC': [15.0], 'd18O': [-0.3],
        'Year': [2020], 'Month': [6],
    })
    next(item for item in app.number_input if item.label == 'Salinity minimum').set_value(34.2)
    next(item for item in app.number_input if item.label == 'Salinity maximum').set_value(35.0)
    captured = []
    original_savefig = Figure.savefig

    def capture_labels(fig, destination, *args, **kwargs):
        result = original_savefig(fig, destination, *args, **kwargs)
        if isinstance(destination, io.BytesIO) and fig.axes and fig.axes[0].get_xlabel() == 'salinity':
            captured.append([label.get_text() for label in fig.axes[0].get_xticklabels()])
        return result

    monkeypatch.setattr(Figure, 'savefig', capture_labels)
    app.run(timeout=60)
    assert not app.exception
    assert captured
    labels = captured[0]
    assert len(labels) == 9 and len(set(labels)) == 9
    assert float(labels[0]) == pytest.approx(34.2)
    assert float(labels[-1]) == pytest.approx(35.0)


def test_salinity_map_follows_figure_color_and_bounds(monkeypatch):
    """Map follows figure settings / 地図は図の色分け設定に連動する。"""
    import streamlit as st

    captured = []
    original = st.plotly_chart
    def capture(figure, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18O_plot':
            captured.append(figure)
        return original(figure, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture)
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0, 136.0, 137.0], 'Latitude_degN': [35.0, 36.0, 37.0],
        'Depth_m': [10.0, 20.0, None], 'Salinity': [33.0, 34.0, 34.5],
        'd18O': [-0.5, -0.2, -0.1], 'Year': [2020, 2021, 2021], 'Month': [6, 7, 7],
    })
    assert not app.exception and captured
    assert captured[-1].layout.showlegend is True
    assert any(t.name == 'Reference data' and t.showlegend for t in captured[-1].data)
    assert all(getattr(t.marker, 'coloraxis', None) is None for t in captured[-1].data)
    assert captured[-1].data[0].marker.color == 'blue'
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Depth_m')
    app.run(timeout=60)
    next(item for item in app.number_input if item.label == 'Color minimum').set_value(5.0)
    next(item for item in app.number_input if item.label == 'Color maximum').set_value(50.0)
    app.run(timeout=60)
    assert not app.exception
    coloraxis = captured[-1].layout.coloraxis
    assert coloraxis.cmin == 5.0 and coloraxis.cmax == 50.0
    assert coloraxis.colorbar.title.text == 'Depth_m'
    uploaded = [t for t in captured[-1].data if t.name == 'Uploaded data']
    assert uploaded and uploaded[0].marker.cmin == 5.0 and uploaded[0].marker.cmax == 50.0
    next(item for item in app.selectbox if item.label == 'Colormap').set_value('Viridis')
    app.run(timeout=60)
    import matplotlib.colors as colors
    expected = colors.to_hex(envgeo_utils.get_matplotlib_colormap('Depth_m', 'Viridis')(0.0))
    assert captured[-1].layout.coloraxis.colorscale[0][1] == expected
    uploaded = [t for t in captured[-1].data if t.name == 'Uploaded data']
    assert uploaded[0].marker.colorscale[0][1] == expected
    assert any(t.name == 'Uploaded data (no color value)' for t in captured[-1].data)
    reverse = next(item for item in app.checkbox if item.label == 'Reverse colormap')
    assert reverse.value is False
    reverse.set_value(True)
    app.run(timeout=60)
    assert not app.exception
    reversed_end = colors.to_hex(envgeo_utils.get_matplotlib_colormap('Depth_m', 'Viridis')(1.0))
    assert captured[-1].layout.coloraxis.colorscale[0][1] == reversed_end
    uploaded = [t for t in captured[-1].data if t.name == 'Uploaded data']
    assert uploaded[0].marker.colorscale[0][1] == reversed_end
    next(item for item in app.checkbox if item.label == 'Match reference data appearance').set_value(True)
    app.run(timeout=60)
    assert any(t.name == 'Uploaded data (no color value)' for t in captured[-1].data)
    next(item for item in app.checkbox if item.label.startswith('Show uploaded points without')).set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert any(t.name == 'Uploaded data (no color value)' for t in captured[-1].data)


def test_salinity_maps_uploaded_depth_column_to_shared_colorbar(monkeypatch):
    """Use a mapped depth in both figure and map / 対応付けた水深を図と地図の両方で使う。"""
    import streamlit as st
    maps, plots = [], []
    chart, pyplot = st.plotly_chart, st.pyplot
    def capture_chart(fig, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18O_plot': maps.append(fig)
        return chart(fig, *args, **kwargs)
    def capture_pyplot(fig, *args, **kwargs):
        plots.append([(c.get_label(), c.get_array()) for c in fig.axes[0].collections])
        return pyplot(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture_chart)
    monkeypatch.setattr(st, 'pyplot', capture_pyplot)
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'れあ': [10., 20.], 'Salinity': [33., 34.], 'd18O': [-0.5, -0.2],
    })
    next(w for w in app.sidebar.selectbox if w.label == 'Depth column (optional)').set_value('れあ')
    app.run(timeout=60)
    next(w for w in app.selectbox if w.label == 'Color parameter').set_value('Depth_m')
    app.run(timeout=60)
    assert not app.exception
    upload = next(t for t in maps[-1].data if t.name == 'Uploaded data')
    assert list(upload.marker.color) == [10., 20.]
    assert upload.marker.cmin == maps[-1].layout.coloraxis.cmin
    assert upload.marker.cmax == maps[-1].layout.coloraxis.cmax
    assert any(label == 'Uploaded data' and list(values) == [10., 20.]
               for label, values in plots[-1] if values is not None)


def test_salinity_axis_defaults_follow_data_source():
    """Switch data sources and retain manual edits within a source.

    データソース切替時の既定値と、同一ソース内の手動調整を検証する。
    """
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Salinity': [33., 34.], 'd18O': [-0.5, -0.2],
    })
    def values():
        return tuple(next(item.value for item in app.number_input if item.label == label) for label in
                     ('Salinity minimum', 'Salinity maximum', 'δ¹⁸O minimum (‰)', 'δ¹⁸O maximum (‰)'))
    assert values() == (20., 36., -5., 1.)
    next(item for item in app.number_input if item.label == 'Salinity minimum').set_value(24.5)
    app.run(timeout=60)
    assert values()[0] == 24.5
    next(item for item in app.radio if item.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_GLOBAL)
    app.run(timeout=90)
    assert not app.exception
    assert values() == (0., 42., -22., 8.)
    next(item for item in app.radio if item.label == 'Data source (see Home > About)').set_value(envgeo_utils.data_source_AROUND_JAPAN)
    app.run(timeout=90)
    assert not app.exception
    assert values() == (20., 36., -5., 1.)


def test_salinity_isotope_label_styles_preserve_values(monkeypatch):
    """Switch figure labels without changing data / 表記変更時も数値と回帰を維持する。"""
    import io
    import numpy as np
    import streamlit as st
    axes, maps, exports, fits = [], [], {}, []
    original_pyplot, original_chart = st.pyplot, st.plotly_chart
    original_download, original_fit = st.download_button, np.polyfit
    def capture_pyplot(fig, *args, **kwargs):
        axes.append((fig.axes[0].get_ylabel(), fig.axes[0].get_ylim(),
                     fig.axes[-1].get_ylabel()))
        return original_pyplot(fig, *args, **kwargs)
    def capture_chart(fig, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18O_plot':
            maps.append(fig.layout.coloraxis.colorbar.title.text)
        return original_chart(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key.startswith('sal_d18o_download_'):
            exports[key] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    def capture_fit(x, y, *args, **kwargs):
        result = original_fit(x, y, *args, **kwargs)
        fits.append((len(x), result.copy()))
        return result
    monkeypatch.setattr(st, 'pyplot', capture_pyplot)
    monkeypatch.setattr(st, 'plotly_chart', capture_chart)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(np, 'polyfit', capture_fit)
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Salinity': [33., 34., 34.5], 'd18O': [-0.5, -0.2, -0.1],
        'Year': [2020] * 3, 'Month': [6] * 3,
    })
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('d18O')
    app.run(timeout=60)
    assert not app.exception
    label = next(item for item in app.selectbox if item.label == 'Isotope label style')
    assert label.value == '(‰)'
    base_limits = axes[-1][1]
    base_fit = fits[-1]
    base_upload = exports['sal_d18o_download_uploaded'].copy()
    for style, axis_text, color_text in [
        ('(‰)', r'δ¹⁸O$_{\mathrm{VSMOW}}$ (‰)', 'δ¹⁸O (‰)'),
        ('/ ‰', r'δ¹⁸O$_{\mathrm{VSMOW}}$ / ‰', 'δ¹⁸O / ‰'),
        ('×1000', r'10³ × δ¹⁸O$_{\mathrm{VSMOW}}$', '10³ × δ¹⁸O'),
    ]:
        next(item for item in app.selectbox if item.label == 'Isotope label style').set_value(style)
        app.run(timeout=60)
        assert not app.exception
        assert axes[-1][0] == axis_text and axes[-1][2] == axis_text
        assert maps[-1] == color_text and axes[-1][1] == base_limits
        assert fits[-1][0] == base_fit[0] and np.allclose(fits[-1][1], base_fit[1])
        pd.testing.assert_frame_equal(exports['sal_d18o_download_uploaded'], base_upload)


def test_salinity_upload_only_color_keeps_reference_and_matches_csv(monkeypatch):
    """Upload-only color retains reference and fitted rows / 独自列でも参照点と回帰対象を保つ。"""
    import io
    import numpy as np
    import streamlit as st
    figures, exports, fits = [], {}, []
    original_chart, original_download, original_fit = st.plotly_chart, st.download_button, np.polyfit
    def capture_chart(fig, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18O_plot': figures.append(fig)
        return original_chart(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key', '').startswith('sal_d18o_download_'):
            exports[kwargs['key']] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    def capture_fit(x, y, *args, **kwargs):
        fits.append(len(x))
        return original_fit(x, y, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture_chart)
    monkeypatch.setattr(st, 'download_button', capture_download)
    monkeypatch.setattr(np, 'polyfit', capture_fit)
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Salinity': [33., 34., 34.5], 'd18O': [-0.5, -0.2, -0.1],
        'Year': [2020] * 3, 'Month': [6] * 3, 'Chlorophyll': [0.2, 1.3, None],
        'Label': ['a', 'b', 'c'],
    })
    selector = next(item for item in app.sidebar.selectbox if item.label == 'Uploaded column for color mapping')
    assert any('Select a column from your uploaded data, then choose it in Figure controls to color the points.' in item.value for item in app.sidebar.caption)
    assert 'Chlorophyll' in selector.options and 'Label' not in selector.options
    selector.set_value('Chlorophyll')
    app.run(timeout=60)
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Uploaded: Chlorophyll')
    fits.clear()
    app.run(timeout=60)
    assert not app.exception
    assert figures[-1].layout.coloraxis.colorbar.title.text == 'Chlorophyll'
    assert any(trace.name == 'Reference data' and isinstance(trace.marker.color, str) and trace.marker.color == 'blue' for trace in figures[-1].data)
    upload_bar = next(trace.marker.colorbar for trace in figures[-1].data
                      if trace.name == 'Uploaded data' and trace.marker.showscale)
    assert upload_bar.title.text == 'Chlorophyll'
    assert upload_bar.x == 0.98 and upload_bar.xanchor == 'right'
    # The reference trace must not repeat upload coordinates.
    # 参照地点の描画にアップロード地点が混ざらないことを確認する。
    assert not any(not trace.name and len(trace.lat) for trace in figures[-1].data if trace.type == 'scattermapbox')
    reference = exports['sal_d18o_download_reference']
    uploaded = exports['sal_d18o_download_uploaded']
    assert reference.Plotted.all() and uploaded.Plotted.all()
    assert 'Chlorophyll' in uploaded and '__sal_d18o_upload_color' not in uploaded
    assert fits[-1] == len(reference) + len(uploaded)
    assert any('Only uploaded data are color-coded' in x.value for x in app.caption)
    next(item for item in app.selectbox if item.label == 'Colormap').set_value('EnvGeo shallow depth')
    app.run(timeout=60)
    import matplotlib.colors as colors
    expected = colors.to_hex(envgeo_utils.get_matplotlib_colormap('Depth_m', 'EnvGeo variable default')(26 / 255))
    actual_scale = figures[-1].layout.coloraxis.colorscale
    assert actual_scale[26][1] == expected
    next(item for item in app.checkbox if item.label.startswith('Show uploaded points without')).set_value(False)
    fits.clear()
    app.run(timeout=60)
    assert not app.exception
    uploaded = exports['sal_d18o_download_uploaded']
    assert uploaded.Plotted.tolist() == [True, True, False]
    assert fits[-1] == len(reference) + 2
    assert any(trace.name == 'Reference data' for trace in figures[-1].data)


def test_salinity_color_range_numeric_inputs():
    """Color bounds are precise and validated / 色範囲を正確に入力し検証する。"""
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0, 136.0], 'Latitude_degN': [35.0, 36.0],
        'Depth_m': [10.0, 20.0], 'Salinity': [33.0, 34.0],
        'd18O': [-0.5, -0.2], 'Year': [2020, 2021], 'Month': [6, 7],
    })
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('d18O')
    app.run(timeout=60)
    assert next(item for item in app.number_input if item.label == 'Color minimum').proto.format == '%.2f'
    next(item for item in app.number_input if item.label == 'Color minimum').set_value(-0.47)
    next(item for item in app.number_input if item.label == 'Color maximum').set_value(0.12)
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Color minimum') == pytest.approx(-0.47)
    assert next(item.value for item in app.number_input if item.label == 'Color maximum') == pytest.approx(0.12)
    next(item for item in app.number_input if item.label == 'Color minimum').set_value(0.5)
    app.run(timeout=60)
    assert any('Color minimum must be less' in item.value for item in app.warning)
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Year')
    app.run(timeout=60)
    assert not app.exception
    assert next(item.value for item in app.number_input if item.label == 'Color maximum') >= 2021
    assert next(item for item in app.number_input if item.label == 'Color minimum').proto.format == '%d'
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Depth_m')
    app.run(timeout=60)
    assert not app.exception
    assert next(item for item in app.number_input if item.label == 'Color minimum').proto.format == '%.1f'


def test_salinity_regression_failure_keeps_figure_and_csv_available(monkeypatch):
    import numpy as np
    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Year': [2020, 2020], 'Month': [6, 6], 'Depth_m': [10., 20.],
        'Salinity': [33., 34.], 'd18O': [-0.5, -0.2],
    })
    next(x for x in app.checkbox if x.label == 'Show unfiltered reference data').set_value(True)
    def failed_fit(*args, **kwargs):
        raise np.linalg.LinAlgError('SVD did not converge in Linear Least Squares')
    monkeypatch.setattr(np, 'polyfit', failed_fit)
    app.run(timeout=60)
    assert not app.exception
    assert any('Reference regression could not be calculated' in x.value for x in app.warning)
    assert any('Selected-data regression could not be calculated' in x.value for x in app.warning)
    assert any(x.label == 'Download filtered reference data (CSV)' for x in app.get('download_button'))
    assert any('Download' in x.label and 'CSV' not in x.label for x in app.get('download_button'))


def test_salinity_regression_n_matches_fitted_rows(monkeypatch):
    """N follows fitted pairs with missing values / Nは欠損除外後の回帰対象行数。"""
    import re
    import numpy as np
    from matplotlib.figure import Figure

    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135.0, 135.0, 135.0], 'Latitude_degN': [35.0] * 3,
        'Year': [2020] * 3, 'Month': [6] * 3,
        'Depth_m': [10.0, None, 20.0], 'Salinity': [33.0, 34.0, None],
        'd18O': [-0.5, -0.2, -0.1], 'Transect': [None, None, None],
    })
    assert not any(item.label.startswith('Show uploaded points without') for item in app.checkbox)
    assert not any('Hidden points are excluded from the regression' in item.value for item in app.caption)
    next(item for item in app.checkbox if item.label == 'Show unfiltered reference data').set_value(True)
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Depth_m')
    fitted_counts, annotations, statistics, note_colors = [], [], [], []
    original_fit, original_text = np.polyfit, Figure.text

    def capture_fit(x, y, *args, **kwargs):
        fitted_counts.append(len(x))
        return original_fit(x, y, *args, **kwargs)

    def capture_text(self, x, y, text, *args, **kwargs):
        if 'N=' in str(text):
            annotations.append(str(text))
            note_colors.append(kwargs.get('color'))
        if 'RMSE=' in str(text):
            statistics.append(str(text))
            note_colors.append(kwargs.get('color'))
        return original_text(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(np, 'polyfit', capture_fit)
    monkeypatch.setattr(Figure, 'text', capture_text)
    app.run(timeout=60)
    assert not app.exception
    assert any(item.label.startswith('Show uploaded points without') for item in app.checkbox)
    assert any('Hidden points are excluded from the regression' in item.value for item in app.caption)
    displayed_counts = [int(re.search(r'N=(\d+)', text).group(1)) for text in annotations]
    assert len(fitted_counts) == len(displayed_counts) == 2
    assert displayed_counts == fitted_counts
    assert annotations[0].startswith('Reference (unfiltered):')
    assert annotations[1].startswith('Filtered data + uploads:')
    assert statistics[0].startswith('RMSE=')
    assert statistics[1].startswith('RMSE=')
    assert all('R$^{2}$=' in item for item in statistics)
    from matplotlib.colors import to_rgba
    assert [to_rgba(color) for color in note_colors] == [to_rgba(color) for color in ['red', 'red', 'blue', 'blue']]
    # Hidden uploads without a color value are excluded from the fit.
    # 色分け値のないアップロード行を非表示にした場合は回帰から除外する。
    fitted_counts.clear()
    annotations.clear()
    statistics.clear()
    next(item for item in app.selectbox if item.label == 'Color parameter').set_value('Temperature_degC')
    next(item for item in app.checkbox if item.label.startswith('Show uploaded points without')).set_value(False)
    app.run(timeout=60)
    assert not app.exception
    assert annotations[1].startswith('Filtered data:')
    assert statistics[1].startswith('RMSE=')
    hidden_count = fitted_counts[1]
    fitted_counts.clear()
    annotations.clear()
    next(item for item in app.checkbox if item.label.startswith('Show uploaded points without')).set_value(True)
    app.run(timeout=60)
    assert not app.exception
    assert fitted_counts[1] == hidden_count + 2
    assert annotations[1].startswith('Filtered data + uploads:')
    assert int(re.search(r'N=(\d+)', annotations[1]).group(1)) == fitted_counts[1]


def _run_page_uploaded_only(page_name, data, timeout=60):
    """Run a page with uploaded data only (EnvGeo reference data excluded)."""
    app = _run_page(page_name, data)
    try:
        next(
            item for item in app.sidebar.multiselect
            if item.label == "Choose datasets"
        ).set_value(["Uploaded data"])
    except StopIteration:
        pass  # page may not have this widget; proceed as-is
    app.run(timeout=timeout)
    return app



def test_upload_only_map_and_scatter_csv_with_invalid_locations(monkeypatch):
    """The map needs valid coordinates; CSV Plotted describes the scatter."""
    import io
    import streamlit as st
    figures, exports, plots = [], {}, []
    original_chart, original_download, original_plot = st.plotly_chart, st.download_button, st.pyplot

    def capture_chart(fig, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18O_plot': figures.append(fig)
        return original_chart(fig, *args, **kwargs)
    def capture_csv(label, data, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18o_download_uploaded':
            exports['upload'] = pd.read_csv(io.BytesIO(data))
        return original_download(label, data, *args, **kwargs)
    def capture_plot(fig, *args, **kwargs):
        plots.append(fig)
        return original_plot(fig, *args, **kwargs)
    monkeypatch.setattr(st, 'plotly_chart', capture_chart)
    monkeypatch.setattr(st, 'download_button', capture_csv)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    app = _run_page_uploaded_only('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., None, 999.], 'Latitude_degN': [35., None, 999.],
        'Salinity': [34., 33., 32.], 'd18O': [-.3, -.5, -.7],
        'Depth_m': [10., 20., 30.], 'Year': [2020] * 3, 'Month': [6] * 3,
    })
    assert not app.exception and plots and figures
    upload = next(t for t in figures[-1].data if t.name == 'Uploaded data')
    assert list(upload.lon) == [135.] and list(upload.lat) == [35.]
    assert any('Uploaded locations: 1 / 3 plotted on the map' in t for t in _visible_text(app))
    assert exports['upload']['Plotted'].tolist() == [True, True, True]
    assert exports['upload']['Plot exclusion reason'].isna().all()


def test_salinity_regression_upload_toggle_keeps_plot_legend_and_csv(monkeypatch):
    import io
    import numpy as np
    import streamlit as st
    from PIL import Image
    from matplotlib.figure import Figure

    app = _run_page('31_Salinity-d18O_Relationship.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Year': [2020, 2020], 'Month': [6, 6], 'Salinity': [33., 34.],
        'd18O': [-.5, -.2], 'Depth_m': [10., 20.],
    })
    toggle = next(x for x in app.checkbox if x.label == 'Include uploaded data in regression')
    assert toggle.value is True
    fits, figures, exports, images, annotations = [], [], {}, [], []
    real_fit, real_plot, real_download = np.polyfit, st.pyplot, st.download_button
    real_text = Figure.text
    def capture_text(self, x, y, text, *args, **kwargs):
        if 'N=' in str(text):
            annotations.append(str(text))
        return real_text(self, x, y, text, *args, **kwargs)
    monkeypatch.setattr(Figure, 'text', capture_text)
    def capture_fit(x, y, *args, **kwargs):
        fits.append(len(x))
        return real_fit(x, y, *args, **kwargs)
    def capture_plot(fig, *args, **kwargs):
        figures.append(fig)
        return real_plot(fig, *args, **kwargs)
    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key') == 'sal_d18o_download_uploaded':
            exports['upload'] = pd.read_csv(io.BytesIO(data))
        content = data.getvalue() if hasattr(data, 'getvalue') else data
        if isinstance(content, bytes) and content.startswith(b'\x89PNG'):
            images.append(content)
        return real_download(label, data, *args, **kwargs)
    monkeypatch.setattr(np, 'polyfit', capture_fit)
    monkeypatch.setattr(st, 'pyplot', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app.run(timeout=60)
    assert not app.exception and fits and figures and images
    included_n = fits[-1]
    assert any('Filtered data + uploads:' in t and f'N={included_n}' in t for t in annotations)
    included_csv = exports['upload'].copy()
    legend = figures[-1].axes[0].get_legend()
    assert legend is not None
    assert [x.get_text() for x in legend.get_texts()] == ['Reference data (filtered)', 'Uploaded data']
    assert Image.open(io.BytesIO(images[-1])).format == 'PNG'
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    canvas_agg = FigureCanvasAgg(figures[-1])
    canvas_agg.draw()
    bounds = legend.get_window_extent(canvas_agg.get_renderer())
    canvas = figures[-1].bbox
    assert bounds.x0 >= canvas.x0 and bounds.y0 >= canvas.y0
    assert bounds.x1 <= canvas.x1 and bounds.y1 <= canvas.y1
    fits.clear(); figures.clear(); images.clear(); annotations.clear()
    next(x for x in app.checkbox if x.label == 'Include uploaded data in regression').set_value(False)
    app.run(timeout=60)
    assert not app.exception and fits and figures and images
    assert fits[-1] == included_n - 2
    assert any('Filtered data:' in t and f'N={fits[-1]}' in t for t in annotations)
    assert not any('Filtered data + uploads:' in t for t in annotations)
    pd.testing.assert_frame_equal(exports['upload'], included_csv)
    legend = figures[-1].axes[0].get_legend()
    assert [x.get_text() for x in legend.get_texts()] == ['Reference data (filtered)', 'Uploaded data']
    assert any('Uploaded data' == x.get_label() for x in figures[-1].axes[0].collections)
    assert Image.open(io.BytesIO(images[-1])).format == 'PNG'
    next(x for x in app.color_picker if x.label == 'Regression color').set_value('#228844')
    next(x for x in app.selectbox if x.label == 'Regression line style').set_value('Dashed')
    app.run(timeout=60)
    assert not app.exception
    line = next(line for line in figures[-1].axes[0].lines if line.get_label().startswith('Regression:'))
    assert line.get_color() == '#228844' and line.get_linestyle() == '--'
    assert any('Filtered data:' in text.get_text() and text.get_color() == '#228844' for text in figures[-1].texts)
    next(x for x in app.checkbox if x.label == 'Show unfiltered reference data').set_value(True)
    app.run(timeout=60)
    next(x for x in app.selectbox if x.label == 'Unfiltered reference regression line style').set_value('Dotted')
    next(x for x in app.selectbox if x.label == 'Legend position').set_value('Lower left')
    app.run(timeout=60)
    assert not app.exception
    lines = {line.get_label(): line for line in figures[-1].axes[0].lines}
    assert lines['Regression: reference (unfiltered)'].get_linestyle() == ':'
    assert lines['Regression: Filtered data'].get_linestyle() == '--'
    for line in lines.values():
        if line.get_label().startswith('Regression:'):
            x = line.get_xdata()
            assert len(x) == 2 and x[0] < x[1]
    assert figures[-1].axes[0].get_legend()._loc == 3
