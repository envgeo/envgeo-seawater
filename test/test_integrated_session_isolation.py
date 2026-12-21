"""Integrated's archived workflow must never replace a shared data loader."""
import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import envgeo_utils

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (ROOT / 'pages' / '90_Integrated_Visualizer_beta.py').is_file(),
    reason='The source distribution excludes development Page 90.',
)
def test_correlation_upload_does_not_leak_to_concurrent_session(monkeypatch):
    path = ROOT / 'pages' / '90_Integrated_Visualizer_beta.py'
    spec = importlib.util.spec_from_file_location('integrated_isolation_test', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    started, finish = threading.Event(), threading.Event()
    messages, result = [], []
    reference = pd.DataFrame({'marker': ['reference']})
    upload = pd.DataFrame({'marker': ['SYNTHETIC_PRIVATE']})
    def loader(*args, **kwargs):
        return reference.copy()
    monkeypatch.setattr(envgeo_utils, 'load_isotope_data', loader)
    class StreamlitStub:
        def subheader(self, *args): pass
        def selectbox(self, *args, **kwargs): return 'Correlation Overview'
        def caption(self, message): messages.append(message)
        def divider(self): pass
    monkeypatch.setattr(page, 'st', StreamlitStub())
    class FakeLoader:
        def exec_module(self, module):
            def main():
                started.set()
                if not finish.wait(10):
                    raise TimeoutError('Concurrent session did not complete')
            module.main = main
    monkeypatch.setattr(page.importlib.util, 'spec_from_file_location', lambda *args: SimpleNamespace(loader=FakeLoader()))
    monkeypatch.setattr(page.importlib.util, 'module_from_spec', lambda spec: SimpleNamespace())
    errors = []
    def first_session():
        try:
            page.render_full_existing_page(upload)
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=first_session)
    thread.start()
    try:
        assert started.wait(10)
        assert envgeo_utils.load_isotope_data is loader
        result.extend(envgeo_utils.load_isotope_data('synthetic')['marker'])
    finally:
        finish.set()
        thread.join(10)
    assert not thread.is_alive()
    assert not errors
    assert result == ['reference']
    assert any('Uploaded data are not included' in message for message in messages)
    assert envgeo_utils.load_isotope_data is loader
