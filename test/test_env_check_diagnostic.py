"""Verify the public diagnostic matches the standard installation and font fallback."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from packaging.requirements import Requirement

import envgeo_utils

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('envgeo_diagnostic_check', ROOT / 'tools' / 'env_check_streamlit.py')
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_direct_script_can_load_shared_font_helper_without_root_on_pythonpath():
    script = ROOT / 'tools' / 'env_check_streamlit.py'
    check = (
        'import importlib, runpy, sys; '
        f'root = {str(ROOT)!r}; '
        'sys.path = [p for p in sys.path if p not in ("", root)]; '
        f'runpy.run_path({str(script)!r}, run_name="diagnostic_test"); '
        'module = importlib.import_module("envgeo_utils"); '
        'assert module.__file__.startswith(root)'
    )
    subprocess.run([sys.executable, '-I', '-c', check], cwd=script.parent, check=True, timeout=60)


def test_diagnostic_required_packages_match_requirements():
    lines = (ROOT / 'requirements.txt').read_text().splitlines()
    declared = {Requirement(line).name.lower().replace('_', '-') for line in lines if line.strip() and not line.lstrip().startswith('#')}
    required = {p['package_name'].lower().replace('_', '-') for p in diagnostic.PACKAGES if p['required']}
    optional = {p['package_name'].lower().replace('_', '-') for p in diagnostic.PACKAGES if not p['required']}
    assert required == declared
    assert 'statsmodels' in optional and 'statsmodels' not in declared


@pytest.mark.parametrize(('font_available', 'other_required_missing', 'expected_error'), [
    (True, False, False), (False, False, True), (True, True, True),
])
def test_missing_japanese_font_reports_actual_fallback(monkeypatch, font_available, other_required_missing, expected_error):
    rows = [{'Package': 'japanize-matplotlib', 'Required': 'Yes', 'Status': 'Not available'}]
    if other_required_missing:
        rows.append({'Package': 'SciPy', 'Required': 'Yes', 'Status': 'Not available'})
    rows.append({'Package': 'statsmodels', 'Required': 'Optional', 'Status': 'Not available'})
    monkeypatch.setattr(diagnostic, 'get_package_check_df', lambda: pd.DataFrame(rows))
    monkeypatch.setattr(envgeo_utils, 'apply_japanese_font_fallback', lambda figure: font_available)
    messages = {'warning': [], 'error': [], 'caption': []}
    for kind in messages:
        monkeypatch.setattr(diagnostic.st, kind, lambda message, _kind=kind, **kw: messages[_kind].append(message))
    monkeypatch.setattr(diagnostic.st, 'header', lambda *a, **k: None)
    monkeypatch.setattr(diagnostic.st, 'dataframe', lambda *a, **k: None)
    diagnostic.render_package_table()
    assert bool(messages['error']) is expected_error
    assert any('local' in msg.lower() and 'font' in msg.lower() for msg in messages['caption'])
    if font_available and not other_required_missing:
        assert any('supported local Japanese font' in msg for msg in messages['warning'])
    if not font_available:
        assert any('may not display correctly' in msg for msg in messages['warning'])
