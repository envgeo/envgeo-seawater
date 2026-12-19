"""Check settings panel labels / 設定の復元欄の見出しを確認する。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(('page', 'label'), [
    ('03_[Interactive]_2Dplus_Visualizer.py', 'Restore 2D+ settings (JSON)'),
    ('04_[Interactive]_3D_4D_Visualizer.py', 'Restore 3D/4D settings (JSON)'),
    ('31_Salinity-d18O_Relationship.py', 'Restore Sal–δ¹⁸O settings (JSON)'),
    ('37_Depth_Profile.py', 'Restore depth settings (JSON)'),
])
def test_restore_panel_label(page, label):
    """Display the matching restore label / 復元欄に対応する名称を表示する。"""
    app = AppTest.from_file(str(ROOT / 'pages' / page), default_timeout=120).run(timeout=120)
    assert not app.exception
    assert any(panel.label == label for panel in app.get('expander'))
