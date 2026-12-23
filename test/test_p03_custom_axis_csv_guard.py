"""Keep plot exports matched to the active view and custom axes."""

import contextlib
import importlib.util
import io
from pathlib import Path

import pandas as pd


def load_page():
    path = Path(__file__).resolve().parents[1] / 'pages' / '03_[Interactive]_2Dplus_Visualizer.py'
    spec = importlib.util.spec_from_file_location('p03_custom_axis_csv_guard', path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    return page


def test_custom_axis_csv_uses_distinct_widget_keys_and_keeps_file_data(monkeypatch):
    page = load_page()
    exports = []
    monkeypatch.setattr(page.st, 'expander', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(page.st, 'container', lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(page.st, 'dataframe', lambda *a, **k: None)
    monkeypatch.setattr(page.envgeo_utils, 'render_quality_flag_criteria_note', lambda: None)
    monkeypatch.setattr(page.envgeo_utils, 'render_prepared_export',
                        lambda label, data, **kwargs: exports.append((data, kwargs)))

    # Concatenating axis names with an underscore would collide for these pairs.
    pairs = [('a_b', 'c'), ('a', 'b_c')]
    frame = pd.DataFrame({'Dataset': ['Reference'], 'a_b': [1], 'c': [2]})
    for x_axis, y_axis in pairs:
        page.render_custom_selected_table(
            frame, frame, f'fig_custom_xy_{x_axis}_{y_axis}',
            widget_key_prefix=page.custom_export_key(x_axis, y_axis),
        )

    assert exports[0][1]['key'] != exports[1][1]['key']
    for data, kwargs in exports:
        assert kwargs['file_name'].endswith('.csv')
        assert pd.read_csv(io.BytesIO(data))['a_b'].tolist() == [1]


def test_custom_axis_css_escapes_uploaded_column_names():
    page = load_page()
    escaped = page.css_attribute_value('測定 μ"値</style>')
    assert escaped.startswith('"') and escaped.endswith('"')
    assert '</style>' not in escaped
    assert '"' not in escaped[1:-1]


def test_export_guard_matches_html_to_view_and_custom_axes(monkeypatch):
    page = load_page()
    styles = []
    monkeypatch.setattr(page.st, 'markdown', lambda text, **kwargs: styles.append(text))
    page.render_plot_export_visibility_guard('Salinity', 'dD')

    rules = styles[0].removeprefix('<style>').removesuffix('</style>').splitlines()
    assert len(rules) == 6
    assert all(selector.endswith(':not([role="dialog"] *)')
               for selector in rules[0].split(" {")[0].split(", "))
    expected_keys = [
        ('p03_d18O_html_dl', 'p03_d18O_map_html_dl'),
        ('fig_dD_d18O_xy_html_dl', 'fig_dD_d18O_map_html_dl'),
        ('p03_TS_html_dl', 'p03_TS_map_html_dl'),
        (f'{page.custom_export_key("Salinity", "dD")}_xy_html_dl',
         f'{page.custom_export_key("Salinity", "dD")}_map_html_dl'),
        ('coordinate_map_html',),
    ]
    for index, keys in enumerate(expected_keys):
        assert f'input[value="{index}"]:checked' in rules[index + 1]
        for key in keys:
            matching_views = [i for i, rule in enumerate(rules[1:])
                              if f'.st-key-{key}' in rule]
            assert matching_views == [index]

    stale_key = page.custom_export_key('d18O', 'dD')
    assert stale_key not in rules[4]
    assert page.css_attribute_value('Salinity') in rules[4]
    assert page.css_attribute_value('dD') in rules[4]


def test_2d_and_3d_route_csv_through_prepare(monkeypatch):
    import ast

    page = load_page()
    root = Path(page.__file__).parent
    for pattern in ("03_*.py", "04_*.py"):
        tree = ast.parse(next(root.glob(pattern)).read_text())
        assert not any(isinstance(node, ast.Attribute) and node.attr == "download_button"
                       and isinstance(node.value, ast.Name) and node.value.id == "st"
                       for node in ast.walk(tree))
    styles = []
    monkeypatch.setattr(page.st, 'markdown', lambda text, **kwargs: styles.append(text))
    page.envgeo_utils.hide_direct_table_csv_downloads()
    assert styles == ['<style>[data-testid="stElementToolbar"] button[aria-label="Download as CSV"] '
                      '{ display: none !important; }</style>']
