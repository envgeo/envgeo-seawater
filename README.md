# EnvGeo-Seawater 🌊

EnvGeo-Seawater is an interactive platform for exploring seawater isotope and hydrographic data.

[日本語版 README](https://github.com/envgeo/seawater_map/blob/main/README_Japanese.md)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://envgeo-seawater-map.streamlit.app/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20CI-blue.svg)](https://www.python.org/)
![Next release source requires Streamlit 1.55.0–1.63.0](https://img.shields.io/badge/Streamlit%20%28next%20release%29-1.55.0%20to%201.63.0-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/envgeo/seawater_map/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23117783.svg)](https://doi.org/10.5281/zenodo.23117783)

**Published version:** 1.3.6. Version-specific DOI: <https://doi.org/10.5281/zenodo.25512099>.

**Previous archived release:** 1.3.5 (2026-10-17) — GitHub Release and archived
Zenodo record: <https://doi.org/10.5281/zenodo.23428743>.

**An interactive platform for exploring seawater isotope and hydrographic data.**

---

## Overview

EnvGeo-Seawater is a Streamlit-based interactive web application for exploring, visualizing, and comparing seawater isotope and hydrographic data for marine geochemistry research.

It supports marine geochemical and hydrographic datasets, including stable water isotopes (δ¹⁸O, δD), salinity, temperature, and depth.

The core collection is the **EnvGeo Dataset [ECS–Japan Sea]** (primary reference: **Kodama et al. (2024)**). It is complemented by observations from individual studies of waters around Japan and the North Pacific. Global includes the **NASA GISS Global Seawater Oxygen-18 Database**, **PAGES CoralHydro2k**, and **CISE-LOCEAN V6**.

Before filtering, the cumulative selections contain **2,222** records in EnvGeo, **4,245** in EnvGeo + Around Japan, and **63,931** in EnvGeo + Global.

**New in version 1.3.7.** Around Japan and Global add **1,604** Tsugaru Strait ship-based records from **Wakita et al. (2023)**. Global also adds **15,566** records from **CISE-LOCEAN V6**.

The EnvGeo Dataset is centered on seawater stable-isotope measurements made by Toyoho Ishimura of the EnvGeo Laboratory, Kyoto University, using consistent analytical procedures. The analyses were performed using a Picarro L2130-i at the National Institute of Technology, Ibaraki College and Kyoto University. Hydrographic variables and other reference datasets have their own sources; see the individual source records.

The platform is designed to support both **exploratory data analysis** and **reproducible research workflows** in marine geochemistry and oceanography.

---

## Try a T–S diagram

No data preparation or installation is needed to try the
[public app](https://envgeo-seawater-map.streamlit.app/).

1. Open **T-S diagram** from the sidebar. A figure using the bundled EnvGeo Dataset appears.
2. To include other reference data, choose a **Data source** above the figure. Optionally adjust **Data filtering** in the sidebar and select **Apply settings**.
3. Use **Download image** to save the figure. For CSV, open **Filtered Datasets (CSV Download)** → **Filtered reference dataset (CSV)** and select **Download filtered reference data (CSV)**. The CSV includes all filtered rows, even those not plotted; check `Plotted` for their status. Dataset and citation information are also included.

To add your own data, open **Uploaded data overlay** in the T–S sidebar and upload a CSV or Excel file. Under **Uploaded data columns**, assign salinity and temperature if they are not recognized. Check that **Uploaded data** is included under **Select sub-dataset**, then apply the filters. Rows without valid salinity or temperature cannot be plotted. A CSV template is available in the upload panel.

The density contours are approximate σ₀ reference lines, not individual sample densities. Browser uploads are used for the current session; the original bundled files are not changed. For local installation, see [Installation & Requirements](#installation--requirements); the PyPI release may differ from the current Cloud app.

Questions and feedback are welcome through [GitHub Issues](https://github.com/envgeo/seawater_map/issues). No coding or Git knowledge is required; a GitHub account is needed to post. Please do not post unpublished or restricted data.

---

## Key Features

- 🌍 Interactive map visualization with adaptive zoom  
- 📊 Depth profiles with gap-aware plotting  
- 📈 Temperature–Salinity (T–S) diagrams with approximate σ0 reference contours
- 📉 Regression analysis (e.g., salinity–δ¹⁸O relationships)  
- 🧭 3D / 4D visualization of spatial–temporal structures  
- 🗂️ Cross-dataset comparison of the EnvGeo Dataset with regional and global reference collections
- 📚 Dataset-name and Reference / Citation filtering for provenance-aware selection
- 📂 Session-only browser uploads and optional persistent local `User Excel data` for comparison with reference datasets
- 🧾 Transparent data handling (filtered / excluded samples clearly reported)  
- 🔎 Duplicate-candidate review and filtering between bundled reference datasets or uploaded data
- 🖼️ Export of publication-quality figures  

## Why EnvGeo-Seawater?

EnvGeo-Seawater complements general-purpose oceanographic visualization tools
with a seawater-isotope workflow that keeps heterogeneous datasets and their
provenance together. Users can compare the EnvGeo Dataset with regional and
global reference collections, filter by dataset and citation, inspect potential
cross-dataset overlaps, and generate figures without silently altering the
source workbooks.

After local installation, bundled-data loading, filtering, analysis, and figure
generation do not depend on a hosted web service. Online basemap tiles and
external links remain dependent on network availability.

---

## Main Pages

The following is the page inventory for the development source. The Streamlit
app uses `home.py` for the about, data-source, manual, update-log, and Japanese
information tabs. The `pages/` directory contains the main visualization tools,
along with selected beta and local-development pages:

- `pages/03_[Interactive]_2Dplus_Visualizer.py`
  Interactive 2D/2.5D plots for isotope-hydrographic relationships and selected sample locations.

- `pages/04_[Interactive]_3D_4D_Visualizer.py`
  Interactive 3D/4D seawater visualizer for longitude, latitude, depth, and selected variables.

- `pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py`
  User Data Check & Quick Visualizer for CSV/XLSX uploads. It combines shared filtering, missing-value and quality review, 2D Map, Salinity-d18O, Temperature-Salinity, arbitrary 2D/3D/4D, geographic 3D, and filtered CSV export.

- `pages/06_[Utils]_Data_Overlap_Check.py`
  Read-only cross-dataset overlap screening for bundled reference datasets and one session-only uploaded table. It separates Strong and Review candidates, exports matching evidence, and supports optional reversible display screening while preserving all source records.

- `pages/31_Salinity-d18O_Relationship.py`  
  Salinity-δ18O relationship plots with optional regression lines.

- `pages/32_Isotope_Hydrographic_Mapping.py`  
  Isotope and hydrographic maps for d18O, dD, d-excess, salinity, and temperature distributions.

- `pages/34_T-S_diagram.py`  
  Temperature-salinity diagrams with density contours.

- `pages/37_Depth_Profile.py`
  Depth profiles for δ18O, δD, d-excess, temperature, and salinity.

- `pages/35_Custom_Parameter_Plot.py`
  Flexible custom 2D parameter plots with selectable X axis, Y axis, color, and marker size.

- `pages/53_Vertical_Section_Visualizer.py`
  Vertical Section Visualizer for section-line selection, interpolation,
  bathymetry handling, and vertical-section plotting.

- `pages/80_Correlation_Overview.py`
Archive display of the original hand-written exploratory workflow used during development. It is retained as a development record; no new features are planned.

- `pages/90_Integrated_Visualizer_beta.py`
  Experimental integrated visualizer. It can run original visualization workflows inside one beta page and test a shared-filter tab workflow with ocean-region map presets. Uploaded data are available in workflows with native upload support; Correlation Overview does not include uploads. The standalone uploader page remains separate because it uses its own upload-first workflow.

- `pages/99_Environment_Check.py`
  Local-development wrapper for the environment checker. It is useful for local diagnostics but is not intended for the public Streamlit deployment sidebar.

### Public pages in the stable release

Version 1.3.6 includes Pages 03, 04, 05, 06, 31, 32, 34, 35, 37,
53, and 80.
Pages 90, 91, and 99 are for development or local diagnostics and are excluded
from the stable distribution package and public Streamlit sidebar.

The former standalone about page was merged into `home.py`.

---

## Local Diagnostic Tool

The installed package includes a local Streamlit-based environment checker. It
is intended for local use when confirming Python paths and installed dependency
versions. The diagnostic results can be exported as CSV or PDF reports:

```bash
envgeo-seawater-check
```

In a source checkout, the equivalent command is
`streamlit run tools/env_check_streamlit.py`. The development-only
`pages/99_Environment_Check.py` wrapper is not included in the installed
package or public deployment, so the normal application navigation contains
only public visualization pages.

---

## User Data Integration

Use the browser upload controls in the visualization pages to load CSV or XLSX
measurements for the current Streamlit session. The `Data Check & Quick
Visualizer` is the upload-first entry point for quality review and simple
2D–4D exploration; supported specialist pages also expose `Uploaded data` in
their shared Data filtering controls.

The repository bundles `local_data/user_data.xlsx` as a zero-value public
sample for the always-loaded `User Excel data` workflow. It is assigned the
dataset name `User Excel data` and combined with each selected reference source,
so it appears in Data filtering from app startup without a browser upload. For
researcher-owned measurements, either edit `local_data/user_data.xlsx` for
local use or set `ENVGEO_LOCAL_USER_DATA_PATH` to a CSV, XLSX, or XLS file.
Before committing or synchronizing a public copy, restore the zero-value sample
and never commit research data. Restart Streamlit or clear its data cache after
changing either table.

The always-loaded `User Excel data` and browser `Uploaded data` are independent.
A browser upload does not overwrite the local workbook; when both categories
are selected, both are combined with the selected reference data.

Browser-uploaded files are handled in memory during the current Streamlit
session only. The app does not save uploads or merged user/reference datasets.

Spreadsheet numbers copied from web pages, PDFs, or other workbooks may contain
invisible Unicode spaces. EnvGeo removes common regular, non-breaking, narrow
non-breaking, and full-width spaces before numeric conversion and normalizes a
Unicode minus sign. Values that still cannot be interpreted as numbers remain
missing rather than being guessed. The same normalization is used for the
always-loaded local table and browser uploads.

---

## Why this tool?

EnvGeo-Seawater enables integrated exploration of isotope and hydrographic data, which are typically analyzed separately.

Unlike conventional tools that treat datasets and visualization separately, EnvGeo-Seawater provides an integrated, interactive framework for exploring isotope–hydrographic relationships and enables direct comparison with user-provided data.

- Integrated multi-parameter visualization  
- Consistent filtering across datasets  
- Direct comparison between user data and curated datasets  
- A unified analytical framework across regional and global datasets  

EnvGeo-Seawater lets users select observations by source, area, and depth and draw horizontal contour maps or vertical sections. Within the same area, users can compare isotope distributions and sampling coverage across years or months. Viewing sampling locations alongside the contours shows where observations cluster and where values are interpolated between them.

**A saved figure can be traced back to the observations and settings used to produce it.** The contour ZIP includes the figure, its settings, grid values, reasons for blank cells, and the observations used in interpolation.

**[LeGrande and Schmidt (2006)](https://data.giss.nasa.gov/o18data/grid.html)** brought together decades of observations and used regional δ¹⁸O–salinity relationships to estimate values in sparsely sampled areas, providing a global annual-mean seawater δ¹⁸O field. Quantitative comparison with grids produced by EnvGeo-Seawater remains future work.

**LeGrande, A. N., & Schmidt, G. A. (2006). Global gridded data set of the oxygen isotopic composition in seawater. *Geophysical Research Letters*, 33, L12604.** [DOI 10.1029/2006GL026011](https://doi.org/10.1029/2006GL026011)

---

## Data Characteristics

The EnvGeo Dataset's stable-isotope measurements use consistent analytical procedures, supporting comparison across sampling campaigns. The separate regional and global reference datasets have their own methods and provenance.

The EnvGeo Dataset offers:

- Consistent analytical methods  
- Harmonized data structure  
- High comparability across sampling campaigns  

Consistent methods support comparison but do not by themselves rule out methodological or sampling differences.

---

## Data Availability

The bundled datasets are public source records or project-derived workbooks
included under the project's documented scholarly-use distribution decision.
This does not make third-party records project-owned or assert a general
redistribution licence beyond the source-specific records. See
[`docs/dataset_redistribution_audit.md`](https://github.com/envgeo/seawater_map/blob/main/docs/dataset_redistribution_audit.md) and
[`docs/THIRD_PARTY_NOTICES.md`](https://github.com/envgeo/seawater_map/blob/main/docs/THIRD_PARTY_NOTICES.md).

- Provided in a standardized format for immediate use

Unpublished or restricted data originating from the EnvGeo project are not
bundled. Third-party databases may include data made publicly accessible by
their providers with the originators' permission, including records described
as unpublished when supplied. Check the citation and terms for each source.

### Cross-dataset overlap screening

Integrated datasets, including NASA GISS and PAGES CoralHydro2k, can contain
records derived from the same original observation. **Data Overlap Check**
supports candidate review and filtering between bundled reference datasets, or
between one session-only uploaded table and a selected bundled reference
dataset. Candidates are reported as **Strong** or **Review**; they do not
confirm a duplicate, and source workbooks are never modified.

The Global selection gives V6 priority in 27 reviewed correspondences with older CISE-LOCEAN records in CoralHydro2k. Data Overlap Check retains access to the records from both sources. The original sample IDs remain unconfirmed.

See the [Data Overlap Check manual](https://github.com/envgeo/seawater_map/blob/main/docs/manual/06_data_overlap_check.md) for
the matching criteria, candidate classes, audit table, and filtering workflow.

---

## Installation & Requirements

The standard installation includes `japanize-matplotlib` to provide a Japanese
font for Matplotlib figure labels, including in cloud environments. When
running from a source checkout, the app can also use a supported Japanese font
already installed locally if this package is absent. The app can run without
either, but Japanese text in static figures may not display correctly.

Continuous integration validates the final wheel on **Python 3.10 and 3.12**.
The development source requires **Streamlit 1.55.0 through 1.63.0** with Plotly 5.24.
Development CI pairs Python 3.10 with the minimum Streamlit version and Python
3.12 with Streamlit 1.63.0.
**Python 3.12 is recommended** for local installation.
Python 3.13 is conditionally supported on every platform
because some dependencies may require a local native build. See
the [testing guide](docs/testing.md) for the development CI matrix and the
[Streamlit migration log](docs/streamlit_migration.md) for earlier test records.

### Install the published package

Install the published app with pip, then launch it:

```bash
python -m pip install envgeo-seawater
envgeo-seawater
```

We recommend first creating and activating a separate Python environment. For
example, in a folder of your choice:

```bash
# macOS / Linux
python3 -m venv envgeo-venv
source envgeo-venv/bin/activate
```

```powershell
# Windows PowerShell
py -m venv envgeo-venv
.\envgeo-venv\Scripts\Activate.ps1
```

After activating it, run the installation and launch commands above.
Here `envgeo-venv` is an example environment folder name. You can choose another
name; use the same name in both the creation and activation commands.

Open the local URL shown in the terminal if the browser does not open. For later
sessions, activate the same environment before running `envgeo-seawater`; use
`deactivate` when finished. The install command obtains the published PyPI
release, which may differ from the version described here.

**Anaconda Navigator:** Create a separate environment with Python 3.12, select
it under **Environments**, and use its arrow menu to open **Open Terminal**.
Run the installation and launch commands above in that terminal; a separate
`venv` environment is not needed. You can also activate a conda environment in a terminal.

To update an existing installation to the newest release, run:

```bash
python -m pip install --upgrade envgeo-seawater
```

For reproducible research, pin the release used for an analysis (for example,
the archived v1.3.5 release):

```bash
python -m pip install envgeo-seawater==1.3.5
```

### 💡 Python 3.13 and macOS setup

Use the standard pip command above first; **Python 3.12 is recommended**.
Python normally installs ready-made package files (wheels), which do not need a
compiler. For Python 3.13, however, a compatible wheel for the pinned NumPy or
PyProj version is not always available. Pip then tries to build that package
from source. This can take several minutes and requires a working native build
toolchain, so a standard `pip install` is not guaranteed to work on every
computer. This condition is not specific to an M1 Mac or to Cartopy.

If you intentionally use Python 3.13 on macOS, install Apple's Command Line
Tools first and then retry the standard command:

```bash
xcode-select --install
python -m pip install --upgrade pip
python -m pip install envgeo-seawater
```

If installation specifically fails while installing `pyproj` or `cartopy`, use
the following Conda fallback (Python 3.12 is recommended for this route):

```bash
# 1. Create and activate a fallback environment
conda create -n envgeo python=3.12
conda activate envgeo

# 2. Install the geospatial prerequisites
conda install -c conda-forge proj pyproj=3.6.1 cartopy=0.25.0 -y

# 3. Install and launch EnvGeo-Seawater
python -m pip install envgeo-seawater
envgeo-seawater
```

Python 3.14 is not supported by the fixed dependencies in v1.3.5 or v1.3.6. Use Python 3.12.

---

## Source checkout (development)

```bash
git clone https://github.com/envgeo/seawater_map.git
cd seawater_map
python -m pip install -r requirements.txt
streamlit run home.py
```
Use this route only when developing, inspecting, or testing the source. Then
open the local URL shown in the terminal (typically http://localhost:8501).

---

## Offline and Shipboard Use

Offline operation is an important design goal for EnvGeo-Seawater. A key use
case is checking newly collected seawater data aboard a research vessel, where
satellite connectivity may be limited, unstable, or unavailable. Local analysis
can help researchers identify outliers, coordinate errors, missing values, and
unexpected depth profiles while there is still time to repeat measurements,
collect additional samples, or adjust the cruise plan.

The bundled datasets and most non-map analysis workflows can be run locally
after the Python environment has been installed. Plotly map pages include a
local coastline layer: selecting **Coastline (offline)** uses a tile-free white
background, and an unavailable online tile service automatically falls back to
that local map with an explicit warning. The online manual video remains
supplementary and may be unavailable at sea without affecting the core
workflow. Folium's map-drawing A–B selector still needs online browser assets;
Vertical Section remains usable offline through manual A/B coordinate entry.

The static Cartopy maps (page 32 – Isotope Hydrographic Mapping) draw their
land mask from a Natural Earth 50m land shapefile that is bundled in the
repository under `coastline/natural_earth_50m_land/`. No external Natural
Earth download is required to render those maps.

Pages 03 (2D+ Visualizer), 04 (3D/4D Visualizer), and 05 (Quick Visualizer)
provide a **"Download interactive HTML"** button below each main figure.
The downloaded file embeds Plotly.js inline, so its Plotly interaction works
without a network connection. If a saved map uses an online background style,
its basemap tiles are not embedded; select **Coastline (offline)** before
exporting a map intended for offline geographic use.

---

## API Usage

Core functionality can be accessed programmatically:

```python
import envgeo_utils

df = envgeo_utils.load_isotope_data(envgeo_utils.data_source_GLOBAL)

df_filtered = envgeo_utils.sidebar_filter_and_display(
    df,
    ref_data=envgeo_utils.data_source_GLOBAL,
    data_source_ENVGEO=envgeo_utils.data_source_ENVGEO,
    data_source_AROUND_JAPAN=envgeo_utils.data_source_AROUND_JAPAN
)
```

---

## Testing

Run tests from the project root. After installing the development dependencies,
run the complete suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q test
```

For a quick development check, run the shared-utility and repository-health
tests:

```bash
python -m pytest -q test/test_envgeo_utils.py test/test_repository_health.py
```

The suite covers data loading, numeric conversion and quality information,
shared filtering, user-data handling, gap rows for depth profiles, map and
plotting helpers, public page structure, and documentation links. See
[`docs/testing.md`](https://github.com/envgeo/seawater_map/blob/main/docs/testing.md) for the complete test inventory and known
limitations.

GitHub Actions CI runs the full suite on Linux with Python 3.10 and 3.12 for
pushes, pull requests, and manual dispatch. It also builds a wheel and installs
it into a clean virtual environment outside the checkout, verifying imports,
packaged pages, the diagnostic tool, and exclusion of development-only pages.

Browser interaction, visual figure comparison, online-map behaviour, complete
scientific interpretation of every page, and performance are not yet fully
automated. Release preparation therefore also includes manual smoke tests in
Streamlit Community Cloud and local environments.

## Additional Documentation

Project checklists and longer development notes are kept under `docs/`.

- [Roadmap](https://github.com/envgeo/seawater_map/blob/main/ROADMAP.md): planned directions for the project.

- [Figure-supported online user guide](https://envgeo.github.io/seawater_map/): public English and Japanese, page-by-page operating guidance for the stable release.

- `docs/THIRD_PARTY_NOTICES.md`: concise source, attribution, and scope notice for bundled third-party data and geospatial assets.

- `docs/release_checklist.md`  
  Release and deployment checklist for local testing, Streamlit deployment,
  GitHub release preparation, and Zenodo archiving.

- `docs/testing.md`  
  Overview of the pytest suite, current coverage, limitations, and planned test expansion.

- `docs/manual/`  
  Source Markdown for the page-by-page manual published through the online user guide.

---

## Directory Structure

- `home.py`
  Main Streamlit entry point for EnvGeo-Seawater.

- `envgeo_utils.py`
  Shared utilities for dataset loading, data cleaning, filtering, common Plotly
  layout, map styles, coastline loading, and table display.

- `envgeo_assets.py`
  Resolves paths to read-only resources bundled with the application, without
  depending on the launch directory.

- `envgeo_user_data.py`
  Provides session-only browser-upload controls, column normalisation, and
  display helpers for user-supplied data. Browser uploads are not written to
  disk by this module.

- `envgeo_launcher.py`
  Starts the installed application through the `envgeo-seawater` command.

- `envgeo_diagnostic_launcher.py`
  Starts the local diagnostic tool through the `envgeo-seawater-check`
  command; it is separate from the public app navigation.

- `pages/`  
  Stable visualization page files shown in the app sidebar.

- `tools/`  
  Local support tools that are included in the package but not shown in the
  public Streamlit app sidebar.

- `dataset/`  
  Curated seawater isotope and hydrographic datasets used by the application.

- `data/`  
  Sample files and media used by the app, including template data, GIF/MP4
  examples, and temporary coastline sample files.

- `data_text/`  
  Markdown resources for about text, references, manuals, Japanese notes, and
  English/Japanese update logs.

- `images/`  
  Figures and example outputs used in README and documentation.

- `coastline/`  
  Local 50m and 110m coastline coordinate CSV files for map and 3D reference
  overlays, plus a bundled Natural Earth 50m land shapefile
  (`natural_earth_50m_land/`) used as the land mask on static Cartopy maps.
  Made with Natural Earth (https://www.naturalearthdata.com/). Public domain.

- `test/`  
  Basic pytest tests for imports, dataset loading, numeric conversion, gap-row
  insertion, colorscales, and coastline loading.

Core functionality is implemented as reusable Python functions in `envgeo_utils.py`, allowing programmatic access outside the Streamlit interface.

---

## Usage

1. Select a dataset (EnvGeo / EnvGeo + Around Japan / EnvGeo + Global)
2. Apply filters (location, depth, time, parameters)  
3. Explore:  
   - Maps  
   - T–S diagrams  
   - Depth profiles  
   - Regression plots  
4. Upload your own data for comparison (optional)  
5. Export figures  

---

## Reproducibility

This repository contains:

- The full source code of the visualization platform  
- All required public datasets (lightweight, <30 MB total)  
- A template for user-defined data integration  

Core visualizations can be regenerated locally using the provided code, datasets,
and documented settings. Reproducing a figure also depends on using the same
inputs, code, and compatible dependency versions; uploaded data are not included
in saved settings. See [Installation & Requirements](#installation--requirements)
and [Usage](#usage) to run the application. Experimental beta workflows may change
between development versions.

An automated pytest suite and GitHub Actions checks are complemented by manual
browser, visual, and download checks. Automated tests do not cover every browser
interaction or scientific interpretation.

See the [validation summary](docs/validation_summary.md) for the checks performed, the software environment, and the limits of the findings.

Experimental features are included for development purposes and may change in future versions. These features are clearly separated from the core functionalities.

---

## Limitations

- Interactive 3D/4D visualizations can be slow with large global selections.
- Plotly 3D interaction is best on a PC; 2D plots are more suitable for
  smartphones and tablets.
- Browser uploads accept CSV and Excel (XLSX/XLS) files and depend on a suitable
  column structure and column assignments. The standard dependencies include XLS
  support. Uploaded data are session-only.
- T–S diagram density contours are approximate reference guides, not pointwise
  TEOS-10 densities or a basis for quantitative water-mass classification.
- Vertical-section interpolation and extrapolation do not create observations;
  validate the method and data coverage. Downsampled GEBCO is used for seafloor
  context only. A–B sections crossing the date line use a local planar distance
  approximation, which can be inaccurate for long sections or near the poles.
- Data Overlap Check identifies duplicate candidates; it does not confirm them.
- Online basemap tiles require network access; an offline coastline option is
  available for supported maps.
- Dataset interpretation depends on the original data sources, analytical
  methods, and metadata. Users should cite and evaluate the underlying data
  providers when using outputs in publications.

---

## Data Sources and Attribution

Open the **Data Sources** tab on Home for citation details and links to the original datasets and individual studies. The [Bundled Asset and Data Provenance Inventory](https://github.com/envgeo/seawater_map/blob/main/docs/provenance_inventory.md) records the sources of bundled files and how they were prepared. When using figures or data from the app, cite EnvGeo-Seawater and the sources of the observations used.

## Software and geospatial acknowledgements

EnvGeo-Seawater uses Streamlit for the application interface and Plotly for
interactive figures. Selected scientific colour palettes are provided by
cmocean. The T–S diagram draws explicitly approximate σ0 reference contours
with the Gibbs SeaWater (GSW) implementation of TEOS-10; it does not perform a
per-observation conversion to Absolute Salinity and Conservative Temperature.
The Vertical Section Visualizer can use a project-derived, downsampled GEBCO
2025 Grid for seafloor context only; it is not a navigation product. Natural
Earth supports the bundled land assets; its attribution appears above. Full
bibliographic and provenance records are maintained in `docs/`.

## AI-assisted development and human oversight

From version 1.3 onward, development of EnvGeo-Seawater has made
substantial use of AI coding assistants — OpenAI Codex and Anthropic
Claude Code — for code review, implementation drafting, refactoring, test
design and authoring, bug investigation, and documentation.

AI tools are used as assistants, not as authors or co-developers. Every
adopted change is reviewed, edited, and verified by the human author before
being merged. The author is solely responsible for all scientific and
technical judgment, the accuracy of the software and its documentation,
licensing, and the content published under this project.

## Live Demo

- **Public app:** https://envgeo-seawater-map.streamlit.app — the main site for general use.
- **Public development app:** https://envgeo-seawater-pre.streamlit.app — for trying development updates; behavior may change.
- **Laboratory introduction:** https://envgeo.h.kyoto-u.ac.jp/sw_jpn/ — project background and links on the laboratory website. Its version details may lag behind the apps.

---

## Prior workflow use

Before EnvGeo-Seawater had an archival software DOI, it was used in the
author's and collaborators' workflows to select, explore, and visualize
subsets of the EnvGeo Dataset [ECS–Japan Sea], whose primary reference is
**Kodama et al. (2024)**. The
resulting publications cited the underlying dataset paper rather than this
software. They are therefore examples of workflow use, not direct software
citations.

---

## Future development

The data model can accommodate additional datasets after their sources,
provenance, and redistribution status have been recorded. Reusable
visualization, asset-resolution, and distribution components may support future
related EnvGeo applications. These are future directions, not functions or
datasets included in version 1.3.6.

---

## Citation

Ishimura, T. (2026).

*EnvGeo-Seawater: An Interactive Platform for Exploring Seawater Isotope and Hydrographic Data* (Version 1.3.6). Zenodo.
https://doi.org/10.5281/zenodo.25512099

The DOI badge above links to the DOI for all versions
(`10.5281/zenodo.23117783`). The DOI in the citation above identifies version
1.3.6. Cite the version-specific DOI for the version actually used when available. For published analyses, prefer an
archived stable version when suitable. If using a release candidate or development version, cite the
DOI for all versions and record the repository URL and exact commit; preserve any
uncommitted changes separately. The DOI for all versions alone does not identify or
archive a specific development snapshot.
Please also cite the original providers of every dataset used in an analysis.

---

## Examples

EnvGeo-Seawater enables multi-scale exploration of seawater isotope and hydrographic data, from global distributions to detailed interactive analysis.

---

### Global Isotope Distribution (Contour Map)

This March 2026 example uses the Global collection of that period, which combined EnvGeo, the regional Around Japan workbook, NASA GISS, PAGES CoralHydro2k and other global reports. It predates the addition of Wakita’s Tsugaru Strait observations and CISE-LOCEAN V6. The screenshot shows a 0–9,742 m depth range, with 46,445 observations plotted and 334 omitted because δ¹⁸O was missing.

![Global map](https://raw.githubusercontent.com/envgeo/seawater_map/main/images/contour_map.png)

---

### Temperature–Salinity Diagram

Temperature–salinity (T–S) relationships with overlaid approximate σ0 reference contours (Practical Salinity ≈ Absolute Salinity; in-situ temperature ≈ Conservative Temperature).
This visualization supports identification of water masses and examination of isotope–hydrography relationships.

![TS diagram](https://raw.githubusercontent.com/envgeo/seawater_map/main/images/ts_diagram.png)

---

### 4D Visualization (Longitude–Latitude–Depth–δ18O)

Multi-dimensional visualization of seawater isotope data, incorporating spatial coordinates and depth.  
This allows exploration of vertical structure and spatial gradients simultaneously.

![4D](https://raw.githubusercontent.com/envgeo/seawater_map/main/images/4d_d18O.png)

---

### Interactive Selection (Map–T–S Linkage)

Linked visualization between T–S space and geographic location.  
Selected subsets in the T–S diagram are dynamically highlighted on the map, enabling intuitive interpretation of water mass origins.


![](https://raw.githubusercontent.com/envgeo/seawater_map/main/images/selection_map.png)
![Highlight the corresponding sampling locations on the map.](https://raw.githubusercontent.com/envgeo/seawater_map/main/images/selection_ts.png)


---

## License

MIT License
