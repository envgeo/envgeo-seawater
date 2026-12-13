"""Ensure separate static figures keep their own data across concurrent sessions."""
import io
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

import envgeo_utils


def test_concurrent_figures_keep_data_and_png_when_pyplot_is_cleared():
    @envgeo_utils.synchronized_matplotlib_page
    def draw(color, font_size):
        matplotlib.rcParams['font.size'] = font_size
        fig = envgeo_utils.new_matplotlib_figure(figsize=(3, 2), dpi=80)
        ax = fig.subplots()
        ax.plot([0, 1], [0, 1], color=color)
        ax.set_title(r'$\delta^{18}O$')
        # Streamlit may clear pyplot figures while another session is running.
        plt.close('all')
        fig.canvas.draw()
        output = io.BytesIO()
        fig.savefig(output, format='png')
        output.seek(0)
        return Image.open(output).convert('RGB'), len(ax.lines)

    settings = [('red', 9), ('blue', 17)]
    originals = [draw(*item) for item in settings]
    barrier = Barrier(2)
    def concurrent(item):
        barrier.wait()
        return draw(*item)
    with ThreadPoolExecutor(max_workers=2) as executor:
        outputs = list(executor.map(concurrent, settings))
    for (expected, expected_lines), (actual, lines) in zip(originals, outputs):
        assert lines == expected_lines == 1
        assert ImageChops.difference(expected, actual).getbbox() is None
