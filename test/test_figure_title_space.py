"""Title margins retain axes dimensions and accommodate long text."""
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import pytest
import envgeo_utils


def test_title_space_preserves_axes_and_wraps_long_title():
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    ax.set_xlabel('X axis label')
    ax.set_ylabel('Y axis label')
    ax.set_title('Plot subtitle')
    ax.set_title('')
    fig.tight_layout()
    ax.set_title('Plot subtitle')
    fig.canvas.draw()
    before = ax.get_window_extent().frozen()
    title = fig.suptitle('Long_title_' * 18 + '\nA long subtitle with several words', fontsize=30)
    envgeo_utils.add_title_space_preserving_axes(fig)
    assert title.get_in_layout()
    fig.canvas.draw()
    after = ax.get_window_extent().frozen()
    renderer = fig.canvas.get_renderer()
    bbox = title.get_window_extent(renderer)
    assert after.width == pytest.approx(before.width)
    assert after.height == pytest.approx(before.height)
    assert bbox.x0 >= 0 and bbox.x1 <= fig.bbox.width
    assert bbox.y1 <= fig.bbox.height
    assert bbox.y0 > ax.title.get_window_extent(renderer).y1
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    assert Image.open(buf).format == 'PNG'
    plt.close(fig)


def test_title_space_with_base_canvas_preserves_axes_and_exports_png():
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 6), dpi=100)
    ax = fig.subplots()
    ax.plot([1, 2], [2, 3])
    before = ax.get_position().bounds
    fig.suptitle('Title with a base canvas')
    assert not hasattr(fig.canvas, 'get_renderer')
    envgeo_utils.add_title_space_preserving_axes(fig)
    assert callable(getattr(fig.canvas, 'get_renderer', None))
    width, height = fig.get_size_inches()
    after = ax.get_position().bounds
    assert after[2] * width == pytest.approx(before[2] * 8)
    assert after[3] * height == pytest.approx(before[3] * 6)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    assert Image.open(buf).format == 'PNG'
