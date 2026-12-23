# Testing Guide

[日本語版](testing_Japanese.md)

This guide describes the automated checks in the development source tree and their limits. Tests support, but do not replace, scientific review and browser-based visual inspection.

## Running the tests

Run from the repository root:

```bash
python -m pytest -q test
```

For a focused check, specify the relevant file, for example `python -m pytest -q test/test_depth_profile_grouping.py`. `test/conftest.py` makes the app root available to tests. An individual test can produce multiple cases through parameterization; the number of cases therefore differs from the number of functions.

The development CI matrix pairs Python 3.10 with Streamlit 1.55.0 and Python 3.12 with Streamlit 1.63.0. Each job runs the suite, builds a wheel and checks an isolated installation with the same Streamlit version. The development source tree has 13 tracked pages, including the development Integrated Visualizer and the earthquake information page. The wheel includes 11 supported pages and the separate diagnostic tool; pages 90, 91 and the local diagnostic page 99 are excluded. Local generated caches are not release files.

The current workflow runs this full check for every push and pull request, and can also be started manually. It builds a wheel but does not build a source distribution. The action versions and exact steps are defined in `.github/workflows/ci.yml`; changing how often the full suite runs or adding source-distribution checks remains a separate decision.

CI uses two pytest-xdist workers for the full suite. To reproduce this locally, install `requirements-dev.txt` and run `python -m pytest -q -n 2 --durations=20 test`. For a serial comparison, run `python -m pytest -q -n 0 --durations=20 test`. When starting the CI workflow manually, select `0` for the `workers` input to run serially; pushes and pull requests use `2`. Both modes retain the wheel checks. Review failures, warnings and test durations when assessing parallel execution; results and runtime can vary between environments.

## Test files

| File in `test/` | Main scope |
| --- | --- |
| `test_basic.py` | Imports and version metadata. |
| `test_coordinate_filter_ranges.py` | Invalid coordinates, shared filters, plots, maps and CSV. |
| `test_custom_japanese_labels.py` | Japanese custom labels, figure layout and PNG output. |
| `test_data_integrity.py` | Bundled data loading, columns, quality and broad value ranges. |
| `test_depth_profile_grouping.py` | Observation grouping, identifiers and profile boundaries. |
| `test_env_check_diagnostic.py` | Diagnostic dependencies, Japanese font fallback and direct launch. |
| `test_envgeo_assets.py` | Bundled asset resolution and reference images. |
| `test_envgeo_user_data.py` | Shared uploaded-point map overlays and hover information. |
| `test_envgeo_utils.py` | Shared filters, quality, statistics, maps and other utilities. |
| `test_interactive_2d3d_upload_views.py` | Interactive 2D/3D upload, plot, location map and CSV. |
| `test_interactive_2d_plot_validity.py` | 2D plot validity, missing colors, selections and CSV. |
| `test_integrated_session_isolation.py` | Synthetic concurrent check that the Integrated archived workflow does not replace the shared loader. |
| `test_mapping_publication.py` | Static and location maps, contours, invalid inputs and CSV. |
| `test_matplotlib_concurrency.py` | Concurrent isolated Matplotlib figures and PNGs under the shared page lock. |
| `test_natural_earth_land.py` | Bundled Natural Earth land data and masking. |
| `test_nonfinite_page_inputs.py` | Non-finite values in representative plot and map inputs. |
| `test_offline_map.py` | Offline map mode and shared map controls. |
| `test_p03_ts_density_contour.py` | Source-level checks of Interactive 2D T–S density contours. |
| `test_packaging_proof.py` | Package configuration, launchers and internal-file exclusions. |
| `test_public_surface.py` | Public pages, documentation and source-tree checks. |
| `test_quick_visualizer.py` | Quick Visualizer controls, plots and data handling. |
| `test_repository_health.py` | Python syntax, source structure, links and shared workflows. |
| `test_salinity_plot_map_csv.py` | Salinity–δ¹⁸O figure, location map and CSV. |
| `test_self_contained_html.py` | Saved interactive HTML, layout and filename behavior. |
| `test_ts_density_contour.py` | T–S page density calculation and contour source checks. |
| `test_uploaded_page_overlays.py` | Cross-page upload, display, map, CSV and regression behavior not covered by the dedicated files. |
| `test_custom_plot_concat.py` | Custom plot column combination, data values and row order. |
| `test_figure_title_space.py` | Axes dimensions, title spacing and long-title layout. |
| `test_reverse_color_pages.py` | Colormap reversal in figures and location maps. |
| `test_upload_sheet_selection.py` | Excel sheet selection, CSV format warnings and upload clearing. |
| `test_uploaded_d_excess.py` | Uploaded and recalculated d-excess values and CSV reimport. |
| `test_vertical_section_visualizer.py` | Section geometry, interpolation, seafloor, display and CSV. |

## Interpreting results

Tests use a mixture of shared-function checks, source-level assertions and Streamlit `AppTest` page runs. Some page tests capture generated figures or CSV bytes inside the app; this is useful for checking their contents but is not the same as saving a file in a real browser. A source-level assertion can also depend on implementation wording and cannot alone prove that a feature works.

Tests that require optional resources may skip when those resources are unavailable. Review skips and warnings, not just the pass count. Some Cartopy/Shapely operations can emit warnings; investigate new or changed warnings and assess their effect before release.

Manual checks remain necessary for actual browser interactions, Box/Lasso behavior, downloaded files, visual layout, online maps, representative scientific cases and large-data performance. Use synthetic data for checks shared publicly, and keep identifiable unpublished data and internal review notes out of public artifacts.

The concurrency tests exercise shared helpers and a controlled synthetic session interaction; they do not replace a multi-session server test with distinct synthetic uploads or establish a maximum supported user count.

## Further work

Maintain representative tests when controls or algorithms change, reduce repeated page launches without losing coverage, and review source-based tests for opportunities to verify behavior directly. Keep the version expectations aligned with an intentional version change; the current version tests expect version 1.3.6.
