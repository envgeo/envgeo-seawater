# Overview

## What This App Does

EnvGeo-Seawater is an interactive application for exploring seawater isotope
and hydrographic datasets.

It supports maps, temperature-salinity diagrams, salinity–d18O relationships,
depth profiles, and 2D/3D/4D visualizations.

The collection includes the **EnvGeo Dataset [ECS–Japan Sea]** (Kodama et al., 2024) and regional and global reference datasets, including NASA GISS and PAGES CoralHydro2k. The bundled selections contain **2,222** records in EnvGeo, **4,245** in EnvGeo + Around Japan, and **63,931** in EnvGeo + Global before user filters. The selections are cumulative.

Wakita’s **1,604** Tsugaru Strait ship-based records are available in Around Japan and Global. CISE-LOCEAN V6 contributes **15,566** records to Global. [Wakita et al. (2023), JAMSTEC, DOI 10.17596/0002745](https://doi.org/10.17596/0002745) · [waterisotopes-CISE-LOCEAN (2026), SEANOE, DOI 10.17882/71186](https://doi.org/10.17882/71186)

The Global selection gives V6 priority in 27 reviewed correspondences with older CISE-LOCEAN records in CoralHydro2k. Data Overlap Check retains access to the records from both sources. The original sample IDs remain unconfirmed.

Cite the original sources shown in **Data Sources** and **Filtered dataset** when using results.

The EnvGeo Dataset is centered on seawater stable-isotope measurements made by Toyoho Ishimura of the EnvGeo Laboratory, Kyoto University, using consistent analytical procedures. The analyses were performed using a Picarro L2130-i at the National Institute of Technology, Ibaraki College and Kyoto University. Hydrographic variables and other reference datasets have their own sources.

## Target Users

- Marine geochemistry researchers
- Oceanography students
- Users who want to compare local seawater data with curated reference datasets

## Local Installation

The standard installation includes `japanize-matplotlib` for Japanese text in
Matplotlib figures. A supported local Japanese font can also be used when
running from source without that package. Without either, the app can still
run, but Japanese text in static figures may not display correctly.

Install and start the published local app without cloning the source
repository:

```bash
python -m pip install envgeo-seawater
envgeo-seawater
```

**Python 3.12 is recommended**. Python 3.13 is conditionally supported on all
platforms: a ready-made wheel for the pinned NumPy or PyProj version is not
always available, so pip may build it from source. That build can take several
minutes and needs a native build toolchain. This is not specific to M1 Macs or
to Cartopy. On macOS, install Apple's Command Line Tools before retrying
Python 3.13; otherwise, use the Python 3.12 Conda fallback in the
[stable README](https://github.com/envgeo/seawater_map/blob/main/README.md).
Python 3.14 is not supported by the fixed dependencies in v1.3.5 or v1.3.6. Use Python 3.12.

## Local Use And Online Services

After local installation, bundled-data loading, filtering, analysis, and figure
generation run without relying on a hosted EnvGeo-Seawater web service. This is
useful when a stable local workflow is needed. Online basemap tiles and external
documentation or source links still require a network connection; without one,
use the offline map option where available.

## Where To Find Controls

The sidebar contains dataset selection, file upload and column mapping, upload marker settings, and data filters. After selecting the data, use the main page for page-specific settings: open **Figure controls** near a plot for its appearance, **Map controls** near a map for its display, or **Section controls** for section selection. Available controls and their locations vary by page.

## Basic Workflow

1. Choose a page from the sidebar. For a one-time file, open **User Data Check
   & Quick Visualizer** and upload CSV/XLSX data. Files remain only in the
   current browser session.
2. To load a persistent local table, set `ENVGEO_LOCAL_USER_DATA_PATH` to an
   external CSV, XLSX, or XLS file before starting the app. The bundled
   `local_data/user_data.xlsx` is a zero-value public sample; do not place
   personal data in the repository or app folder.
3. In **Data filtering**, select the reference datasets and adjust the desired
   conditions. `User Excel data` appears when a persistent local table is
   configured; `Uploaded data` appears when a session upload is available.
4. Select **Apply settings** after changing filters, then adjust figure
   settings as needed.
5. Inspect maps, plots, tables, and quality flags.
6. Download figures or filtered-data summaries where a page provides that
   control.

### Compare sampling periods and coverage

1. Open [Mapping](32_isotope_hydrographic_mapping.md) or [Vertical Section](53_vertical_section.md). Keep the map area and water-depth filters, or the section line and corridor, consistent across comparisons. Change **Year** or **Month** in **Data filtering**, then select **Apply settings**.
2. In Mapping, compare **Contour Map** with **Scatter Map** or display the observations over the contours. In Vertical Section, compare the section with the **Section Overview Map** and the sample points. Look for clusters, gaps, and areas where the figure shows interpolated values between observations.
3. Use **Save a contour ZIP** on the corresponding manual page to archive each result. `settings.json` records the selected conditions, and `observations.csv`, `interpolation_inputs.csv`, and `grid.csv` show which observations were used and where the result has values or gaps. Use these files to trace what each saved figure represents.

## Main Data Types

- δ18O (`d18O`)
- δD (`dD`)
- d-excess
- Salinity
- Temperature
- Water depth
- Latitude and longitude
- Sampling year and month

## Notes And Limitations

- Some pages are labeled beta because their workflow or scientific design is still being refined.
- Very large global selections may make 3D/4D visualizations slow.
- Browser-uploaded data remain in memory for the current Streamlit session and
  are not saved by the app. Uploads are supported by **User Data Check & Quick
  Visualizer** and the salinity–d18O, mapping, T–S, custom-parameter,
  depth-profile, vertical-section, 2Dplus, and 3D/4D pages.
- `User Excel data` is a persistent local dataset loaded from an external path;
  it is separate from session-only `Uploaded data`.
- Vertical Section interpolation requires careful interpretation; inspect observed points,
  settings, and data coverage before using a section as an analysis result.
- Correlation Overview retains the exploratory workflow developed entirely by hand through version 1.2; it is an archive and receives only essential compatibility updates.
