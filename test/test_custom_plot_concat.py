"""Verify Custom Parameter Plot combines plot inputs without changing rows."""
import importlib.util
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

PAGE = Path(__file__).resolve().parents[1] / "pages" / "35_Custom_Parameter_Plot.py"

@pytest.fixture(scope="module")
def custom():
    spec = importlib.util.spec_from_file_location("custom_plot_concat_test", PAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.mark.parametrize("which", ["reference", "upload", "both", "neither"])
def test_combined_plot_columns_preserve_values_and_order(custom, which):
    reference = pd.DataFrame({"x": [1., 2.], "y": [3., 5.], "size": [2., 4.], "extra": [None, None]})
    upload = pd.DataFrame({"x": [3.], "y": [7.], "size": [8.], "extra": [42.]})
    if which not in ("reference", "both"):
        reference = reference.iloc[0:0]
    if which not in ("upload", "both"):
        upload = upload.iloc[0:0]
    frames = [reference, upload]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        result = custom.combine_plot_columns(frames, ["x", "y", "x"])
        sizes = custom.combine_plot_columns(frames, ["size"])
    expected = [frame for frame in frames if not frame.empty]
    assert list(result.columns) == ["x", "y"]
    assert result.to_dict("records") == [row for f in expected for row in f[["x", "y"]].to_dict("records")]
    assert sizes["size"].tolist() == [v for f in expected for v in f["size"].tolist()]
    if which == "both":
        np.testing.assert_allclose(custom.scaled_marker_sizes(sizes, "size", 10, 2), [10, 13.333333333333, 20])
        np.testing.assert_allclose(np.polyfit(result["x"], result["y"], 1), [2, 1])
        assert len(result) == 3
