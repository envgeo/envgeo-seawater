"""Reject invalid salinity settings before restoration / 復元前の不正設定検証。"""

from copy import deepcopy

import pandas as pd
import pytest

import envgeo_salinity_settings as settings
import envgeo_user_data
import envgeo_utils


@pytest.fixture
def valid_snapshot():
    source = envgeo_utils.data_source_ENVGEO
    frame = pd.DataFrame({'Dataset': ['Example'], 'Salinity': [33.0], 'd18O': [-0.5]})
    upload = pd.DataFrame({'salt': [33.0], 'isotope': [-0.5]})
    filters = {key: [0, 1] for key in ('year_range', 'longitude_range', 'latitude_range', 'depth_range', 'salinity_range', 'd18o_range', 'temperature_range')}
    filters.update(selected_dataset=['Example'], selected_references=[], selected_cruise=[], selected_months=[1, 2])
    state = {
        'sal_d18o_color_parameter': 'Single color', 'sal_d18o_show_background': False,
        'sal_d18o_show_figure_title': True, 'sal_d18o_show_regression': True,
        'sal_d18o_show_regression_statistics': True, 'sal_d18o_include_uploaded_regression': True,
        'sal_d18o_regression_color': '#0000ff', 'sal_d18o_regression_line_style': 'Solid',
        'sal_d18o_legend_position': 'Automatic', 'sal_d18o_isotope_label_style': envgeo_utils.ISOTOPE_LABEL_STYLES[0],
        'map_style_31_auto': envgeo_utils.MAP_MODE_OPTIONS[0],
        'sal_d18o_scatter_marker_size': 100, 'sal_d18o_scatter_outline_width': 0.5,
        'sal_d18o_transparency': 0.9, 'sal_d18o_fig_width_x': 12, 'sal_d18o_fig_height_y': 9,
        'sal_d18o_tick_font_size': 15, 'sal_d18o_label_font_size': 16,
        'sal_d18o_x_tick_count': 9, 'sal_d18o_y_tick_count': 9,
        'sal_d18o_uploaded_column_Salinity': 'salt', 'sal_d18o_uploaded_column_d18O': 'isotope',
        'sal_d18o_uploaded_column_Depth_m': envgeo_user_data.COLUMN_NOT_ASSIGNED,
        'sal_d18o_upload_color_source': envgeo_user_data.COLUMN_NOT_ASSIGNED,
        'sal_d18o_uploaded_match_reference': False, 'sal_d18o_uploaded_color_mode': 'Fixed marker color',
        'sal_d18o_uploaded_marker_shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
        'sal_d18o_uploaded_marker_color': '#D4D4D4', 'sal_d18o_uploaded_outline_color': '#111111',
        'sal_d18o_uploaded_marker_size': 140, 'sal_d18o_uploaded_outline_width': 1.2,
        'sal_d18o_uploaded_marker_opacity': 0.95,
    }
    for field, value in [('sal_min', 20.0), ('sal_max', 36.0), ('d18o_min', -5.0), ('d18o_max', 1.0)]:
        state[f'sal_d18o_axis_{field}::{source}'] = value
    return settings.make_snapshot(source, frame, upload, filters, state, '1.3.6.dev0')


def test_valid_snapshot_and_bundled_only(valid_snapshot):
    assert settings.validate(valid_snapshot) == valid_snapshot
    valid_snapshot['upload'] = None
    assert settings.validate(valid_snapshot) == valid_snapshot


def test_valid_uploaded_color_and_range(valid_snapshot):
    upload = valid_snapshot['upload']['settings']
    upload['sal_d18o_upload_color_source'] = 'tracer'
    display = valid_snapshot['display']
    display.update({'sal_d18o_color_parameter': 'Uploaded: tracer',
                    'sal_d18o_colormap::Uploaded: tracer': next(iter(envgeo_utils.get_plotly_colormap_options('tracer'))),
                    'sal_d18o_reverse_colormap': False, 'sal_d18o_show_nodata_uploaded': True,
                    'sal_d18o_color_min::__sal_d18o_upload_color': 0.0,
                    'sal_d18o_color_max::__sal_d18o_upload_color': 2.0})
    assert settings.validate(valid_snapshot) == valid_snapshot
    display['sal_d18o_color_max::__sal_d18o_upload_color'] = 0.0
    with pytest.raises(ValueError, match='color range'):
        settings.validate(valid_snapshot)


def test_input_compatibility_and_explanations(valid_snapshot):
    bundled = pd.DataFrame({'Dataset': ['Example'], 'Salinity': [33.0], 'd18O': [-0.5]})
    uploaded = pd.DataFrame({'salt': [33.0], 'isotope': [-0.5]})
    original = deepcopy(valid_snapshot)
    assert settings.check_inputs(valid_snapshot, bundled, uploaded) is None
    assert 'Load the original uploaded data' in settings.check_inputs(valid_snapshot, bundled, None)
    assert 'isotope' in settings.check_inputs(valid_snapshot, bundled, uploaded.drop(columns='isotope'))
    changed_upload = uploaded.copy()
    changed_upload.loc[0, 'salt'] = 34.0
    assert 'Uploaded data differ' in settings.check_inputs(valid_snapshot, bundled, changed_upload)
    changed_bundled = bundled.copy()
    changed_bundled.loc[0, 'Salinity'] = 34.0
    assert 'bundled data differ' in settings.check_inputs(valid_snapshot, changed_bundled, uploaded)
    valid_snapshot['filters']['selected_dataset'] = ['Missing']
    assert 'Missing' in settings.check_inputs(valid_snapshot, bundled, uploaded)
    valid_snapshot['filters']['selected_dataset'] = ['Example']
    assert valid_snapshot == original
    without_upload = deepcopy(valid_snapshot)
    without_upload['upload'] = None
    assert settings.check_inputs(without_upload, bundled, None) is None
    assert 'Clear shared uploaded data' in settings.check_inputs(without_upload, bundled, uploaded)


def test_input_order_changes_are_rejected(valid_snapshot):
    bundled = pd.DataFrame({'Dataset': ['Example', 'Example'], 'Salinity': [33., 34.], 'd18O': [-0.5, 0.]})
    uploaded = pd.DataFrame({'salt': [33., 34.], 'isotope': [-0.5, 0.]})
    valid_snapshot['fingerprint'] = settings.fingerprint(bundled)
    valid_snapshot['upload']['fingerprint'] = settings.fingerprint(uploaded)
    assert settings.check_inputs(valid_snapshot, bundled, uploaded) is None
    assert 'Uploaded data differ' in settings.check_inputs(valid_snapshot, bundled, uploaded.iloc[::-1])
    assert 'bundled data differ' in settings.check_inputs(valid_snapshot, bundled.iloc[::-1], uploaded)


def test_missing_optional_mapped_columns_and_no_numeric_color(valid_snapshot):
    bundled = pd.DataFrame({'Dataset': ['Example'], 'Salinity': [33.0], 'd18O': [-0.5]})
    uploaded = pd.DataFrame({'salt': [33.0], 'isotope': [-0.5]})
    saved = valid_snapshot['upload']['settings']
    saved['sal_d18o_uploaded_column_Depth_m'] = 'depth'
    assert 'depth' in settings.check_inputs(valid_snapshot, bundled, uploaded)
    saved['sal_d18o_uploaded_column_Depth_m'] = envgeo_user_data.COLUMN_NOT_ASSIGNED
    saved['sal_d18o_upload_color_source'] = 'tracer'
    assert 'tracer' in settings.check_inputs(valid_snapshot, bundled, uploaded)
    uploaded['tracer'] = ['not numeric']
    valid_snapshot['upload']['fingerprint'] = settings.fingerprint(uploaded)
    assert 'no valid numeric values' in settings.check_inputs(valid_snapshot, bundled, uploaded)


@pytest.mark.parametrize('mutation', [
    lambda s: s.pop('filters'),
    lambda s: s.update(version=2),
    lambda s: s.update(fingerprint='a' * 63),
    lambda s: s.update(unexpected=True),
    lambda s: s['filters'].pop('depth_range'),
    lambda s: s['filters'].update(selected_months=[13]),
    lambda s: s['filters'].update(depth_range=[5, 1]),
    lambda s: s['filters'].update(depth_range=[0, float('nan')]),
    lambda s: s['filters'].update(unknown=True),
    lambda s: s['upload'].update(fingerprint='z' * 64),
    lambda s: s['upload']['settings'].pop('sal_d18o_uploaded_column_Salinity'),
    lambda s: s['upload']['settings'].update(sal_d18o_uploaded_column_d18O='salt'),
    lambda s: s['upload']['settings'].update(sal_d18o_uploaded_marker_size=999),
    lambda s: s['display'].pop('sal_d18o_show_regression'),
    lambda s: s['display'].update(sal_d18o_include_uploaded_regression='yes'),
    lambda s: s['display'].update(sal_d18o_transparency=float('inf')),
    lambda s: s['display'].update(sal_d18o_color_parameter='unknown'),
    lambda s: s['display'].update(sal_d18o_regression_color='not a color'),
    lambda s: s['display'].pop('sal_d18o_regression_line_style'),
    lambda s: s['upload']['settings'].update(sal_d18o_uploaded_marker_shape=[]),
    lambda s: s['display'].update(sal_d18o_unknown=True),
    lambda s: s['display'].update({f"sal_d18o_axis_sal_min::{s['source']}": 40.0}),
])
def test_invalid_snapshot_is_rejected_without_mutation(valid_snapshot, mutation):
    mutation(valid_snapshot)
    before = deepcopy(valid_snapshot)
    with pytest.raises(ValueError):
        settings.validate(valid_snapshot)
    assert repr(valid_snapshot) == repr(before)
