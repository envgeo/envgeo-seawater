"""Check mixed station identifiers and missing coordinates on plotting pages.

描画ページで観測点IDの型混在と座標欠損を確認する。
"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import envgeo_utils


@pytest.mark.parametrize('page_name', [
    '31_Salinity-d18O_Relationship.py',
    '32_Isotope_Hydrographic_Mapping.py',
    '34_T-S_diagram.py',
    '35_Custom_Parameter_Plot.py',
    '37_Depth_Profile.py',
    '53_Vertical_Section_Visualizer.py',
])
def test_geographic_bypass_with_mixed_station_and_missing_coordinates(monkeypatch, page_name):
    """Display flagged rows without losing the plot, map or exported data.

    品質フラグ行を表示し、図・地図・出力データを利用できることを確認する。
    """
    arrow_errors = []
    displayed_stations = []
    checked_originals = []
    original_dataframe = st.dataframe
    original_display_copy = envgeo_utils.arrow_display_dataframe

    def check_display_copy(frame):
        # Check the data and CSV bytes remain unchanged after making a display copy.
        # 表示用コピーの作成後も元データとCSVの内容が変わらないことを確認する。
        before = frame.copy(deep=True)
        before_csv = frame.to_csv(index=False).encode('utf-8-sig')
        displayed = original_display_copy(frame)
        pd.testing.assert_frame_equal(frame, before)
        assert frame.to_csv(index=False).encode('utf-8-sig') == before_csv
        checked_originals.append(frame)
        return displayed

    monkeypatch.setattr(envgeo_utils, 'arrow_display_dataframe', check_display_copy)

    def capture(frame, *args, **kwargs):
        if isinstance(frame, pd.DataFrame):
            if 'Station' in frame:
                displayed_stations.extend(frame['Station'].tolist())
            try:
                pa.Table.from_pandas(frame, preserve_index=False)
            except (pa.ArrowException, TypeError, ValueError) as exc:
                arrow_errors.append(str(exc))
        return original_dataframe(frame, *args, **kwargs)

    monkeypatch.setattr(st, 'dataframe', capture)
    page = Path(__file__).resolve().parents[1] / 'pages' / page_name
    app = AppTest.from_file(str(page), default_timeout=120)
    frame = pd.DataFrame({'Station': [14, '14_5'], 'Longitude_degE': [135., None],
        'Latitude_degN': [35., None], 'Depth_m': [-1., -2.], 'Salinity': [33., 34.],
        'd18O': [-1., -.5], 'dD': [-7., -3.], 'Year': [2020, 2020], 'Month': [6, 6]})
    app.session_state[envgeo_utils.UPLOAD_SESSION_DATA_KEY] = envgeo_utils.prepare_uploaded_data(frame)
    app.session_state[envgeo_utils.UPLOAD_SESSION_FILENAME_KEY] = 'synthetic.xlsx'
    if page_name.startswith('32_'):
        # Open both deferred panels. / 遅延生成する品質欄と観測表を開く。
        app.session_state['iso_map_upload_quality_panel'] = True
        app.session_state['isotope_hydrographic_map_filtered_uploaded_panel'] = True
    app.run(timeout=120)
    assert not app.exception
    geographic = [w for w in app.checkbox if w.label == 'Apply geographic filters to uploaded data']
    if geographic:
        geographic[0].set_value(False)
        next(w for w in app.button if w.label == 'Apply settings').click()
        app.run(timeout=120)
    assert not app.exception
    if page_name.startswith('32_'):
        quality = next(panel for panel in app.expander if panel.label.startswith('Uploaded data quality (before filtering)'))
        observations = next(panel for panel in app.expander if panel.label == 'Filtered uploaded dataset (CSV)')
        for panel in (quality, observations):
            assert '14_5' in panel.dataframe[0].value['Station'].astype(str).tolist()
    assert not arrow_errors, arrow_errors
    assert '14_5' in displayed_stations
    assert checked_originals
    assert any('Uploaded data' in x.value for x in app.markdown)
