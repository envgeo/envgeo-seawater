"""Interactive 2D/3D upload, display and CSV checks."""
from pathlib import Path
import sys
import json
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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


@pytest.mark.parametrize('plot_type', [
    'd18O-Salinity relationship',
    'dD-δ18O relationship',
    'Temperature–Salinity (T–S) diagram',
    'Custom 2D/2.5D plot',
    'Extract sampling data from map',
])
def test_2d_selection_and_download_html_start_in_zoom(monkeypatch, plot_type):
    """The display and export both start in zoom mode / 画面とHTMLの初期操作を確認する。"""
    import streamlit as st
    displayed, exported = [], []
    original_plot = st.plotly_chart

    def capture_plot(fig, **kwargs):
        if kwargs.get('on_select') == 'rerun':
            displayed.append(fig)
        return original_plot(fig, **kwargs)

    def capture_html(fig):
        exported.append(fig)
        return b'<html></html>'

    monkeypatch.setattr(st, 'plotly_chart', capture_plot)
    monkeypatch.setattr(envgeo_utils, 'figure_to_self_contained_html', capture_html)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5], 'dD': [-2., -4.],
    })
    displayed.clear()
    exported.clear()
    next(item for item in app.radio if item.label == 'Plot type').set_value(plot_type)
    app.run(timeout=90)
    assert not app.exception
    assert displayed and exported
    assert displayed[0].layout.clickmode is None
    assert displayed[0].layout.dragmode == 'zoom'
    assert exported[0].layout.clickmode is None
    assert exported[0].layout.dragmode == 'zoom'


@pytest.mark.parametrize(('figure', 'default_color'), [
    ('Salinity-δ18O-depth-temperature (Fig.1)', 'Temperature_degC'),
    ('Salinity-temperature-depth-δ18O (Fig.2)', 'd18O'),
    ('Map-depth-δ18O (Fig.3)', 'd18O'),
    ('Map-depth-temperature (Fig.4)', 'Temperature_degC'),
    ('Map-depth-salinity (Fig.5)', 'Salinity'),
    ('Map-depth-d-excess (Fig.6)', 'd-excess'),
])
def test_3d_standard_upload_color_matches_plot_map_csv(figure, default_color, monkeypatch):
    import io
    import streamlit as st
    exports = {}
    download = st.download_button
    def capture_csv(label, data, *args, **kwargs):
        if kwargs.get('key') == 'interactive_3d_filtered_uploaded_csv':
            exports['uploaded'] = pd.read_csv(io.BytesIO(data))
        return download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture_csv)
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [10., 20., 30.], 'Salinity': [34., 33., 32.],
        'Temperature_degC': [15., 12., 10.], 'd18O': [-0.3, -0.5, -0.7],
        'dD': [-2., -4., -6.], 'Unique_color': ['1', None, '3'],
    })
    next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').set_value(['Uploaded data'])
    next(item for item in app.radio if item.label == 'Plot type').set_value(figure)
    app.run(timeout=60)
    assert next(item for item in app.sidebar.multiselect if item.label == 'Choose datasets').value == ['Uploaded data']
    assert next(item for item in app.radio if item.label == 'Plot type').value == figure
    color = next(item for item in app.selectbox if item.label == 'Color parameter')
    assert color.value == default_color
    assert 'Unique_color' in color.options
    color.set_value('Unique_color')
    app.run(timeout=60)
    assert not app.exception
    def check_display(show_missing):
        expected = 3 if show_missing else 2
        assert any(f'Filtered plot: {expected} / 3 plotted' in text for text in _visible_text(app))
        assert any(f'Map locations: {expected} / {expected}' in text for text in _visible_text(app))
        uploaded = next(item.value for item in app.dataframe
                        if 'Plotted' in item.value.columns and 'Unique_color' in item.value.columns
                        and len(item.value) == 3)
        assert uploaded['Plotted'].astype(str).tolist() == ['True', str(show_missing), 'True']
        assert exports['uploaded']['Plotted'].tolist() == [True, show_missing, True]
        if not show_missing:
            assert 'Unique_color' in uploaded['Plot exclusion reason'].iloc[1]
            assert 'Unique_color' in exports['uploaded']['Plot exclusion reason'].iloc[1]
        for chart_index in (0, -1):
            fig = json.loads(app.get('plotly_chart')[chart_index].proto.spec)
            normal = next(trace for trace in fig['data'] if trace.get('name') == 'Uploaded data')
            assert normal['marker']['color'] == [1.0, 3.0]
            missing = [trace for trace in fig['data'] if trace.get('name') == 'Uploaded data (no color value)']
            assert bool(missing) == show_missing
            if show_missing:
                assert len(missing[0].get('x', missing[0].get('lat', []))) == 1

    missing_toggle = next(item for item in app.checkbox if item.label == 'Show uploaded points without color values')
    assert missing_toggle.value is True
    check_display(True)
    missing_toggle.set_value(False)
    app.run(timeout=60)
    assert not app.exception
    check_display(False)


def test_interactive_3d_custom_upload_columns_axes_color_map_and_csv(monkeypatch):
    import io
    import streamlit as st
    exports = {}
    original_download = st.download_button

    def capture(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key.startswith('interactive_3d_filtered_'):
            exports[key] = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('04_[Interactive]_3D_4D_Visualizer.py', {
        'Station': ['a', 'b', 'missing', 'invalid'],
        'Longitude_degE': [134., 135., 136., 137.], 'Latitude_degN': [35., 36., 37., 38.],
        'Depth_m': [10., 20., 30., 40.], 'Salinity': [33., 34., 34., 35.],
        'Temperature_degC': [10., 12., 14., 16.], 'd18O': [-.8, -.6, -.4, -.2],
        'dD': [-6., -5., -4., -3.], 'Year': [2020]*4, 'Month': [6]*4,
        'synthetic_value': ['0.0010', '0.0020', None, 'bad'],
        'synthetic_constant': [2., 2., 2., 2.],
        'synthetic_text': ['east', 'west', 'north', 'south'],
    })
    next(x for x in app.radio if x.label == 'Plot type').set_value('Custom 4D view beta')
    app.run(timeout=60)
    next(x for x in app.radio if x.label == 'Custom view type').set_value('Full custom X-Y-Z-color')
    app.run(timeout=60)
    for label in ('X axis', 'Y axis', 'Z axis', 'Color parameter'):
        options = next(x for x in app.selectbox if x.label == label).options
        assert 'synthetic_value' in options
        assert 'synthetic_text' not in options
    next(x for x in app.selectbox if x.label == 'X axis').set_value('synthetic_value')
    app.run(timeout=60)
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('synthetic_value')
    app.run(timeout=60)
    assert not app.exception
    assert any('Uploaded data: 2 / 4 plotted in the 3D figure.' in t for t in _visible_text(app))
    assert any('Uploaded locations: 2 / 2' in t for t in _visible_text(app))
    table = exports['interactive_3d_filtered_uploaded_csv'].set_index('Station')
    assert table['Plotted'].to_dict() == {'a': 'True', 'b': 'True', 'missing': 'False', 'invalid': 'False'}
    assert table.loc['a', 'synthetic_value'] == '0.0010'
    assert 'synthetic_value' in table.loc['missing', 'Plot exclusion reason']
    assert 'synthetic_value' in table.loc['invalid', 'Plot exclusion reason']
    map_spec = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert map_spec['layout']['coloraxis']['cmin'] == pytest.approx(.001)
    assert map_spec['layout']['coloraxis']['cmax'] == pytest.approx(.002)
    scatter = next(t for t in map_spec['data'] if t.get('type') == 'scattermapbox' and t.get('name') == 'Uploaded data')
    assert list(scatter['marker']['color']) == pytest.approx([.001, .002])
    next(x for x in app.selectbox if x.label == 'Color parameter').set_value('synthetic_constant')
    app.run(timeout=60)
    assert not app.exception
    map_spec = json.loads(app.get('plotly_chart')[-1].proto.spec)
    assert map_spec['layout']['coloraxis']['cmin'] < 2 < map_spec['layout']['coloraxis']['cmax']


@pytest.mark.parametrize('page_name', [
    '03_[Interactive]_2Dplus_Visualizer.py',
    '04_[Interactive]_3D_4D_Visualizer.py',
])
def test_interactive_pages_include_uploaded_rows_and_separate_export(page_name):
    app = _run_page(page_name, {
        'Longitude_degE': [135.0, 136.0], 'Latitude_degN': [35.0, 36.0],
        'Depth_m': [10.0, 20.0], 'Salinity': [34.0, 33.0],
        'Temperature_degC': [15.0, 12.0], 'd18O': [-0.3, None],
    })
    assert not app.exception
    assert any('Uploaded data: 2' in value for value in _visible_text(app))
    # Check the requested upload-marker defaults / アップロード点の初期値を検証する。
    marker_size = next(item.value for item in app.sidebar.number_input if item.label == 'Marker size')
    outline_width = next(item.value for item in app.sidebar.number_input if item.label == 'Outline width')
    assert marker_size == (50 if page_name.startswith('03_') else 10)
    assert outline_width == pytest.approx(1.0 if page_name.startswith('03_') else 0.01)
    assert any(item.label == 'Filtered uploaded dataset (CSV)' for item in app.expander)
    uploaded_table = next(
        item.value for item in app.dataframe
        if 'Plotted' in item.value.columns and len(item.value) == 2
    )
    assert uploaded_table['Plotted'].tolist() == ['True', 'False']
    assert envgeo_utils.QUALITY_FLAG_COLUMN in uploaded_table.columns
    assert envgeo_utils.QUALITY_ORIGINAL_VALUE_COLUMN in uploaded_table.columns


def test_2d_explains_when_filters_exclude_uploaded_data():
    """Show guidance only while the uploaded rows are filtered out.

    アップロード行が絞り込まれた間だけ案内し、条件を戻すと消える。
    """
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135.], 'Latitude_degN': [35.],
        'Depth_m': [900.], 'Salinity': [34.], 'd18O': [-0.3],
    })
    message = 'No uploaded data match the current selection and filters.'
    assert not app.exception
    assert not any(message in item.value for item in app.info)
    depth = next(item for item in app.slider if item.label == 'Water Depth (m)')
    original_range = depth.value
    depth.set_value((original_range[0], min(100, original_range[1])))
    next(item for item in app.button if item.label == 'Apply settings!').click()
    app.run(timeout=60)
    assert not app.exception
    assert any(message in item.value for item in app.info)
    next(item for item in app.slider if item.label == 'Water Depth (m)').set_value(original_range)
    next(item for item in app.button if item.label == 'Apply settings!').click()
    app.run(timeout=60)
    assert not app.exception
    assert not any(message in item.value for item in app.info)


def test_2d_custom_uploaded_numeric_column_is_available_as_axis(monkeypatch):
    import io
    import streamlit as st
    from types import SimpleNamespace

    figures, exports = [], []
    original_download = st.download_button
    original_plot = st.plotly_chart

    def capture_plot(fig, **kwargs):
        result = original_plot(fig, **kwargs)
        if kwargs.get('key', '').startswith('fig_custom_xy_') and kwargs.get('on_select') == 'rerun':
            figures.append(fig)
            return SimpleNamespace(selection=SimpleNamespace(points=[
                {'curve_number': 1, 'point_index': 1},
            ]))
        return result

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key', '').endswith('_selected_csv'):
            exports.append(pd.read_csv(io.BytesIO(data), dtype=str))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'plotly_chart', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.], 'd18O': [-0.3, -0.5],
        'dD': [-2., -4.], '独自値': ['001', '002'], '文字列': ['a', 'b'],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value('Custom 2D/2.5D plot')
    app.run(timeout=60)
    x_axis = next(item for item in app.selectbox if item.label == 'X axis')
    assert '独自値' in x_axis.options and '文字列' not in x_axis.options
    x_axis.set_value('独自値')
    app.run(timeout=60)
    assert not app.exception
    assert list(figures[-1].data[1].x) == [1.0, 2.0]
    assert figures[-1].layout.title.text == 'X: 独自値 · Y: δD (‰) · Color: Depth (m)'
    assert exports[-1]['独自値'].tolist() == ['002']


@pytest.mark.parametrize('plot_type', [
    'd18O-Salinity relationship', 'dD-δ18O relationship',
    'Temperature–Salinity (T–S) diagram',
])
def test_2d_standard_upload_color_matches_plot_map_and_csv(monkeypatch, plot_type):
    import io
    import streamlit as st

    exports = {}
    original_download = st.download_button

    def capture_download(label, data, *args, **kwargs):
        if kwargs.get('key', '').endswith('_selected_csv'):
            exports['eligible'] = pd.read_csv(io.BytesIO(data), dtype=str)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [10., 20., 30.], 'Salinity': [34., 33., 32.],
        'Temperature_degC': [15., 12., 10.], 'd18O': [-0.3, -0.5, -0.7],
        'dD': [-2., -4., -6.], '独自値': ['001', None, '003'],
        '文字列': ['a', 'b', 'c'],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value(plot_type)
    app.run(timeout=60)
    color = next(item for item in app.selectbox if item.label == 'Color parameter')
    assert '独自値' in color.options and '文字列' not in color.options
    next(item for item in app.checkbox if item.label == 'Show reference points without color values').set_value(False)
    next(item for item in app.checkbox if item.label == 'Show uploaded points without color values').set_value(False)
    color.set_value('独自値')
    app.run(timeout=60)
    assert not app.exception
    assert any('Filtered plot: 2 /' in text for text in _visible_text(app))
    assert any('Map locations: 2 / 2' in text for text in _visible_text(app))
    uploaded = next(item.value for item in app.dataframe
                    if 'Plotted' in item.value.columns and '独自値' in item.value.columns
                    and len(item.value) == 3)
    assert uploaded['Plotted'].astype(str).tolist() == ['True', 'False', 'True']
    assert '独自値' in uploaded['Plot exclusion reason'].iloc[1]
    assert exports['eligible']['独自値'].tolist() == ['001', '003']
    map_fig = json.loads(app.get('plotly_chart')[-1].proto.spec)
    upload_map = next(t for t in map_fig['data'] if t.get('name') == 'Uploaded data')
    assert list(upload_map['marker']['color']) == [1.0, 3.0]


def test_2d_custom_upload_color_matches_plot_map_and_csv(monkeypatch):
    import io
    import streamlit as st
    from types import SimpleNamespace

    figures, exports = {}, {}
    select_point = {'enabled': False}
    original_plot, original_download = st.plotly_chart, st.download_button

    def capture_plot(fig, **kwargs):
        if kwargs.get('key', '').startswith('fig_custom_xy_'):
            figures[kwargs['key']] = fig
        result = original_plot(fig, **kwargs)
        if select_point['enabled'] and kwargs.get('on_select') == 'rerun' and kwargs.get('key', '').startswith('fig_custom_xy_'):
            return SimpleNamespace(selection=SimpleNamespace(points=[{'curve_number': 1, 'point_index': 1}]))
        return result

    def capture_download(label, data, *args, **kwargs):
        key = kwargs.get('key', '')
        if key.endswith('_selected_csv'):
            exports['selected'] = pd.read_csv(io.BytesIO(data), dtype=str)
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'plotly_chart', capture_plot)
    monkeypatch.setattr(st, 'download_button', capture_download)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136., 137.], 'Latitude_degN': [35., 36., 37.],
        'Depth_m': [10., 20., 30.], 'Salinity': [34., 33., 32.],
        'd18O': [-0.3, -0.5, -0.7], 'dD': [-2., -4., -6.],
        '独自値': ['001', None, '003'], '文字列': ['a', 'b', 'c'],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value('Custom 2D/2.5D plot')
    app.run(timeout=60)
    color = next(item for item in app.selectbox if item.label == 'Color parameter')
    assert '独自値' in color.options and '文字列' not in color.options
    next(item for item in app.checkbox if item.label == 'Show reference points without color values').set_value(False)
    next(item for item in app.checkbox if item.label == 'Show uploaded points without color values').set_value(False)
    color.set_value('独自値')
    app.run(timeout=60)
    assert not app.exception
    assert any('Filtered plot: 2 /' in text for text in _visible_text(app))
    assert any('Map locations: 2 / 2' in text for text in _visible_text(app))
    uploaded = next(item.value for item in app.dataframe
                    if 'Plotted' in item.value.columns and '独自値' in item.value.columns
                    and len(item.value) == 3)
    assert uploaded['Plotted'].astype(str).tolist() == ['True', 'False', 'True']
    assert '独自値' in uploaded['Plot exclusion reason'].iloc[1]
    assert exports['selected']['独自値'].tolist() == ['001', '003']
    scatter = next(fig for key, fig in figures.items() if key.endswith('_native_selection'))
    assert scatter.layout.title.text == 'X: δ¹⁸O (‰) · Y: δD (‰) · Color: 独自値'
    assert scatter.layout.margin.r == 112
    assert scatter.layout.margin.autoexpand
    map_fig = next(fig for key, fig in figures.items() if key.endswith('_map'))
    assert list(map_fig.data[0].marker.color) == [1.0, 3.0]
    select_point['enabled'] = True
    app.run(timeout=60)
    assert not app.exception
    assert any('Selected points: 1' in text for text in _visible_text(app))
    assert any('Map locations: 1 / 1' in text for text in _visible_text(app))
    assert exports['selected']['独自値'].tolist() == ['003']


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


@pytest.mark.parametrize('workflow, csv_key', [
    ('Interactive 2D/2.5D Visualizer', 'interactive_2d_salinity_d18o_filtered_uploaded_csv'),
    ('Interactive 3D/4D Visualizer', 'interactive_3d_filtered_uploaded_csv'),
])
@pytest.mark.skipif(
    not (ROOT / 'pages' / '90_Integrated_Visualizer_beta.py').is_file(),
    reason='The source distribution excludes development Page 90.',
)
def test_integrated_handoff_uses_native_upload_for_interactive_views(workflow, csv_key, monkeypatch):
    """Integrated mode passes uploaded rows once to each page, figure, map and CSV."""
    import io
    import streamlit as st
    exports = {}
    download = st.download_button

    def capture(label, data, *args, **kwargs):
        if kwargs.get('key') == csv_key:
            exports['upload'] = pd.read_csv(io.BytesIO(data))
        return download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'download_button', capture)
    app = _app_test().from_file(str(ROOT / 'pages' / '90_Integrated_Visualizer_beta.py'))
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(pd.DataFrame({
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-.3, -.5], 'dD': [-2., -4.],
    }))
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.csv'
    app.session_state['integrated_full_page_workflow'] = workflow
    app.run(timeout=120)
    next(x for x in app.sidebar.multiselect if x.label == 'Choose datasets').set_value(['Uploaded data'])
    app.run(timeout=120)
    assert not app.exception and not app.error
    assert any("selected page's native workflow" in x.value for x in app.caption)
    assert exports['upload']['Plotted'].tolist() == [True, True]
    plots = [json.loads(chart.proto.spec) for chart in app.get('plotly_chart')]
    assert len(plots) >= 2
    figure = next(t for t in plots[0]['data'] if t.get('name') == 'Uploaded data')
    location = next(t for t in plots[-1]['data'] if t.get('name') == 'Uploaded data')
    assert list(figure['x']) == [34., 33.]
    assert list(figure['y']) == [-.3, -.5]
    assert list(location['lon']) == [135., 136.]
    assert list(location['lat']) == [35., 36.]


@pytest.mark.parametrize(('plot_type', 'selection_key'), [
    ('d18O-Salinity relationship', 'd18o_native_selection'),
    ('dD-δ18O relationship', 'fig_dD_d18O_native_selection'),
    ('Temperature–Salinity (T–S) diagram', 'ts_native_selection'),
])
def test_standard_2d_selection_csv_retains_uploaded_columns(monkeypatch, plot_type, selection_key):
    import io
    import streamlit as st
    from types import SimpleNamespace

    exports = []
    original_plot, original_download = st.plotly_chart, st.download_button

    def select_uploaded_point(fig, **kwargs):
        result = original_plot(fig, **kwargs)
        if kwargs.get('key') == selection_key:
            uploaded_curve = next(i for i, trace in enumerate(fig.data) if trace.name == 'Uploaded data')
            return SimpleNamespace(selection=SimpleNamespace(points=[{'curve_number': uploaded_curve, 'point_index': 1}]))
        return result

    def capture(label, data, *args, **kwargs):
        if kwargs.get('key', '').endswith('_selected_csv'):
            exports.append((label, data))
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, 'plotly_chart', select_uploaded_point)
    monkeypatch.setattr(st, 'download_button', capture)
    app = _run_page('03_[Interactive]_2Dplus_Visualizer.py', {
        'Longitude_degE': [135., 136.], 'Latitude_degN': [35., 36.],
        'Depth_m': [10., 20.], 'Salinity': [34., 33.],
        'Temperature_degC': [15., 12.], 'd18O': [-0.3, -0.5],
        'dD': [-2., -4.], '独自メモ': ['東京', '京都'], 'custom_value': [123., 456.],
    })
    next(item for item in app.radio if item.label == 'Plot type').set_value(plot_type)
    app.run(timeout=90)
    assert not app.exception
    # The page heading supplies the title. / 図の題名はページの見出しに表示する。
    scatter_spec = json.loads(app.get('plotly_chart')[0].proto.spec)
    assert scatter_spec['layout']['title']['text'] == ''
    label, data = exports[-1]
    assert label == 'Download selected data (CSV)'
    assert data.startswith(b'\xef\xbb\xbf')
    result = pd.read_csv(io.BytesIO(data))
    assert len(result) == 1
    assert result['独自メモ'].tolist() == ['京都']
    assert result['custom_value'].tolist() == [456.]
    assert result['Longitude_degE'].tolist() == [136.]
