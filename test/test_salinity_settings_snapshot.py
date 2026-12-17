"""Tests for salinity–δ¹⁸O settings snapshots / 設定記録のテスト。"""

import json

import pandas as pd

import envgeo_salinity_settings as settings


def test_snapshot_captures_active_settings_and_input_identity():
    bundled = pd.DataFrame({'Salinity': [32.0, 34.0], 'd18O': [-1.0, 0.0]})
    uploaded = pd.DataFrame({'salt': [33.0], 'isotope': [-0.5], 'tracer': [7.0]})
    filters = {'selected_dataset': ['Example'], 'depth_range': [0, 100]}
    state = {
        'sal_d18o_color_parameter': 'Uploaded: tracer',
        'sal_d18o_colormap::Uploaded: tracer': 'Viridis',
        'sal_d18o_color_min::__sal_d18o_upload_color': 1.0,
        'sal_d18o_color_max::__sal_d18o_upload_color': 9.0,
        'sal_d18o_axis_sal_min::Example': 20.0,
        'sal_d18o_show_regression': True,
        'sal_d18o_include_uploaded_regression': False,
        'sal_d18o_uploaded_column_Salinity': 'salt',
        'sal_d18o_uploaded_column_d18O': 'isotope',
        'sal_d18o_upload_color_source': 'tracer',
        'sal_d18o_uploaded_marker_size': 75,
        'unrelated_key': 'not saved',
    }
    snapshot = settings.make_snapshot('Example', bundled, uploaded, filters, state, '1.3.6.dev0')
    assert json.loads(json.dumps(snapshot)) == snapshot
    assert snapshot['fingerprint'] == settings.fingerprint(bundled)
    assert snapshot['upload']['fingerprint'] == settings.fingerprint(uploaded)
    assert snapshot['display']['sal_d18o_include_uploaded_regression'] is False
    assert snapshot['display']['sal_d18o_color_min::__sal_d18o_upload_color'] == 1.0
    assert snapshot['upload']['settings']['sal_d18o_uploaded_column_d18O'] == 'isotope'
    assert 'unrelated_key' not in snapshot['display']
    assert 'salt' not in snapshot and 'isotope' not in snapshot
    filters['selected_dataset'].append('Changed')
    assert snapshot['filters']['selected_dataset'] == ['Example']
    assert settings.fingerprint(bundled.iloc[::-1]) != snapshot['fingerprint']


def test_snapshot_without_uploaded_data():
    bundled = pd.DataFrame({'Salinity': [33.0], 'd18O': [0.0]})
    snapshot = settings.make_snapshot('Example', bundled, pd.DataFrame(), {}, {}, '1')
    assert snapshot['upload'] is None
    assert snapshot['format'] == 'envgeo-salinity-d18o-settings'
