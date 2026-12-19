# Temperature-Salinity Diagram

## What This Page Does

This page plots temperature-salinity (T–S) relationships for filtered reference
data and optional browser-uploaded data. It includes approximate σ0 reference
contours and a sampling-location map when coordinates are available.

## Basic Workflow

1. Select reference data. To change the sidebar filters, select **Apply settings** after adjusting them.
2. Optionally upload a CSV, XLSX, or XLS file, then assign its temperature and
   salinity columns. Longitude and latitude are also needed for the location map.
3. Open **Figure controls (click to open)** to adjust the axes, colors, background data, and σ0 reference-contour interval as needed.
4. Use **Download image** to save the figure. For CSV, open **Filtered Datasets (CSV Download)** → **Filtered reference dataset (CSV)** and select **Download filtered reference data (CSV)**.

## Main Controls

- **Show background data**
- **Show legend**
- **Color parameter**
- **Colorbar range**
- **Salinity minimum / maximum**
- **Temperature minimum / maximum**
- **Density contour interval (approx. σ0)** — spacing between approximate σ0 reference
  contour lines (0.2, 0.5, 1.0, or 2.0 kg m⁻³; default 1.0 kg m⁻³); **None** hides them
- **Fig width (x) / Fig height (y)**
- **Tick font size / Label font size**
- **X tick count / Y tick count**
- **Map controls / Map style**
- **Uploaded data quality** — reports usable rows and missing required values for
  the current browser upload.

## Outputs

- Temperature-Salinity diagram
- Density contours
- Sampling location map, when valid longitude and latitude are available
- Downloadable PNG figure
- Filtered dataset table and CSV; all filtered rows are included, with `Plotted` indicating whether each row appears in the T–S figure.

## Notes And Limitations

- Density contours require valid salinity and temperature values.
- Rows without valid salinity or temperature cannot be plotted. Uploaded points with missing color values can be shown or hidden according to the display setting; fixed-color points do not require a color value. The sampling map can also show color-missing locations independently. Figure counts and CSV `Plotted` describe the T–S figure.
- Browser uploads exist only for the current browser session. They do not alter a
  reference dataset or persistent **User Excel data**.
- The density contours are **approximate σ0 reference contours**, not pointwise sample density.
  They pass Practical Salinity (≈ Absolute Salinity) and in-situ temperature
  (≈ Conservative Temperature) directly to `gsw.sigma0`; the application does
  not convert each observation to Absolute Salinity and Conservative Temperature
  using its location and pressure. Differences from fully converted TEOS-10 values
  vary by data source, location, depth, and hydrographic conditions. Use the contour
  lines as visual reference guides,
  not as true TEOS-10 density values or a basis for quantitative water-mass classification.
- The contour grid is bounded by the selected display-axis range and clipped to the
  quality-checked input domain (Salinity 0–50; Temperature −5–45 °C), so negative
  salinity values selected on the axis are not passed to the density calculation.

## Save and restore settings

Select **Prepare settings JSON** at the bottom of the page, then download the
prepared file in the dialog to save the
bundled-data selection, filters, axes, colors, and figure settings, including
the density contour interval. Load the file using **Restore T–S settings
(JSON)** in the sidebar. Compatible settings are applied automatically once
per file selection. Restoration requires the same bundled data and, if used,
the same uploaded data. The JSON contains settings and data fingerprints, not
the data themselves: keep the original upload and load it before selecting the
JSON. Uploaded column assignments, marker appearance and color mapping are
saved. If data do not match or a required column is unavailable, restoration
stops with an explanation; after correcting the input, select the JSON again.

When settings were saved without uploaded data, clear any current upload before
restoring them. Settings are not automatically reapplied after an upload change.
Removing an upload clears settings that depend on it, such as column assignments
and uploaded-data color mapping; select the JSON again to restore them with the
original upload. Differences in values, columns, or row order can prevent a match.

The filename records the settings preparation time in UTC.

Changing the data source clears filters restored from JSON; select the JSON
again to restore its saved source and filters.
Use **Clear restored filters and selected JSON** to clear restored filters and
the selected file. Current figure settings remain unchanged.

The dialog keeps the prepared snapshot fixed; close it before changing settings.

The JSON also records the app version and fingerprints of relevant code files.
A difference is reported but does not prevent restoration; results may differ.
Differences may also reflect another environment or changes to comments. Code
fingerprints describe files on disk, so restart the app after local code updates.
Older settings without this information can still be restored. Files with settings
this version does not recognize are not applied; open them in the original or a
compatible newer version.
