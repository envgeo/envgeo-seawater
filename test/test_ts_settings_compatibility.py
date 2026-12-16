"""Document compatibility and current validation of T–S settings JSON.

T–S設定JSONの互換性と現在の検証動作を記録する。
"""
import copy
import json

import pytest

import envgeo_ts_settings as settings
import envgeo_user_data


@pytest.fixture
def bundled_settings():
    source = settings.envgeo_utils.data_source_ENVGEO
    filters = {name: [] for name in ('selected_dataset', 'selected_references', 'selected_cruise', 'selected_months')}
    filters.update({name: [0, 1] for name in ('year_range', 'longitude_range', 'latitude_range', 'depth_range', 'salinity_range', 'd18o_range', 'temperature_range')})
    display = {'ts_color_parameter': 'Single color', 'ts_diagram_contour_interval': 1.0, 'ts_transparency': 0.9}
    display.update({f'ts_axis::{source}::{name}': value for name, value in [('sal_min', 20), ('sal_max', 36), ('temp_min', -1), ('temp_max', 30)]})
    return {'format': 'envgeo-ts-settings', 'version': 1, 'source': source,
            'fingerprint': 'a' * 64, 'filters': filters, 'display': display,
            'app_version': '1.3.6.dev0', 'code_sha256': {'envgeo_utils.py': 'b' * 64}}


@pytest.fixture
def uploaded_settings(bundled_settings):
    saved = copy.deepcopy(bundled_settings)
    saved['version'] = 2
    saved['upload'] = {'fingerprint': 'c' * 64, 'settings': {
        'ts_uploaded_match_reference': False,
        'ts_uploaded_color_mode': 'Fixed marker color',
        'ts_uploaded_marker_color': '#123456',
        'ts_uploaded_marker_shape': next(iter(envgeo_user_data.MARKER_OPTIONS)),
        'ts_uploaded_marker_size': 100,
        'ts_uploaded_outline_width': 0.5,
        'ts_uploaded_marker_opacity': 0.9,
        'ts_uploaded_outline_color': '#000000',
        'ts_upload_color_source': envgeo_user_data.COLUMN_NOT_ASSIGNED,
        'ts_uploaded_column_Temperature_degC': 'Temp',
        'ts_uploaded_column_Salinity': 'Salt',
    }}
    return saved


@pytest.mark.parametrize('fixture_name', ['bundled_settings', 'uploaded_settings'])
def test_existing_versions_and_missing_optional_metadata(request, fixture_name):
    saved = request.getfixturevalue(fixture_name)
    # JSON serialization matches the file boundary. / 実ファイルと同じJSON変換を通す。
    saved = json.loads(json.dumps(saved))
    assert settings.validate(saved) == saved
    for key in ('app_version', 'code_sha256'):
        saved.pop(key)
    assert settings.validate(saved) == saved


def test_versions_must_match_upload_presence_and_unknown_version_is_rejected(bundled_settings, uploaded_settings):
    for saved in (dict(bundled_settings, version=2), dict(uploaded_settings, version=1),
                  dict(bundled_settings, version=3)):
        with pytest.raises(ValueError):
            settings.validate(saved)


@pytest.mark.parametrize('location', ['bundled', 'code'])
@pytest.mark.parametrize('value', ['z' * 64, 'A' * 64, 'a' * 63, 'a' * 65])
def test_bundled_and_code_hash_reject_invalid_sha256(bundled_settings, location, value):
    saved = copy.deepcopy(bundled_settings)
    if location == 'bundled':
        saved['fingerprint'] = value
    else:
        saved['code_sha256']['envgeo_utils.py'] = value
    with pytest.raises(ValueError, match='fingerprint'):
        settings.validate(saved)


def test_upload_hash_rejects_non_hex_or_uppercase(uploaded_settings):
    for value in ('z' * 64, 'A' * 64, 'a' * 63):
        saved = copy.deepcopy(uploaded_settings)
        saved['upload']['fingerprint'] = value
        with pytest.raises(ValueError, match='uploaded-data fingerprint'):
            settings.validate(saved)


@pytest.mark.parametrize('location', ['top', 'filters', 'display', 'upload_outer', 'upload_settings'])
def test_unknown_fields_are_rejected_before_restoration(bundled_settings, uploaded_settings, location):
    saved = copy.deepcopy(uploaded_settings if location.startswith('upload') else bundled_settings)
    if location == 'top':
        saved['future_field'] = 'unknown'
    elif location == 'filters':
        saved['filters']['future_field'] = 'unknown'
    elif location == 'display':
        saved['display']['future_field'] = 'unknown'
    elif location == 'upload_outer':
        saved['upload']['future_field'] = 'unknown'
    else:
        saved['upload']['settings']['future_field'] = 'unknown'
    with pytest.raises(ValueError, match='fields not supported by this app version'):
        settings.validate(saved)


def test_missing_upload_setting_is_distinguished_from_unknown(uploaded_settings):
    uploaded_settings['upload']['settings'].pop('ts_uploaded_marker_size')
    with pytest.raises(ValueError, match='uploaded-data settings are incomplete'):
        settings.validate(uploaded_settings)


def test_existing_preparation_timestamp_is_allowed(bundled_settings):
    bundled_settings['settings_prepared_at_utc'] = '2026-12-16T00:00:00+00:00'
    assert settings.validate(bundled_settings) == bundled_settings
