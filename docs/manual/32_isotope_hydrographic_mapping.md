# Isotope & Hydrographic Mapping

## What This Page Does

This page maps isotope and hydrographic parameters such as δ18O, δD, d-excess,
salinity, and temperature.

## Basic Workflow

1. Select a reference data source and set the sidebar filters.
2. Optionally upload session-only data in **Uploaded data overlay**. Assign
   longitude and latitude columns to show uploaded points on maps.
3. Choose the mapped parameter and either **Scatter Map** or **Contour Map**.
4. Select **Apply settings** after changing filters.
5. Adjust map center, display extent, colormap, color range, and colorbar settings in the main-page **Static map controls**.
6. Review the static parameter map and the interactive sampling-location map.
7. Download the PNG. For an observation-only map, use **Download Observation Map**.

In Mapping, choose **Around Japan** under **Choose datasets** and **Wakita et al. (2023)** under **Reference / Citation** to isolate the Tsugaru Strait observations. For CISE-LOCEAN V6, choose **EnvGeo + Global**, then **Global (CISE-LOCEAN V6)**. When you apply both filters together, Mapping keeps selected references that are available in the new sub-datasets.

The bundled record counts are before depth, date, and other filters. Export the filtered reference CSV to inspect the observations and plot eligibility.

## Unknown filter values

**Include unknown values** is the default. Use **Require known values for selected fields** to exclude observations with unknown values in the selected sampling year, sampling month, depth or temperature fields. Choose the fields in **Fields for the missing-value policy**, then select **Apply settings**. The policy applies after the other data filters.

Open **Missing-value decisions** for the counts and a CSV of rows that reached this policy, including rows it excluded. Filter decisions are separate from marker visibility and interpolation eligibility. Settings JSON preserves both the policy and its fields. Older JSON files use the default.

## Map Types

- **Scatter Map** plots each available observation at its location.
- **Contour Map** interpolates available longitude, latitude, and parameter
  values onto a grid by linear interpolation, then overlays the observations.
  After filtering, values at identical coordinates are averaged only for
  interpolation. Markers and CSVs keep the original observations.
  If the data or map extent cannot support a contour, the map shows observation
  points only. Use **Download Observation Map** to save the PNG.

On opening Mapping, **Water Depth (m)** starts at 0–10 m for both map types. A manually selected range or a range restored from JSON takes precedence and applies when you switch map types. Set a range appropriate for the layer you want to show. To remove points of unknown depth, choose **Require known values for selected fields** and select **Water depth**. For contour interpolation, rows with unknown depth are always excluded, and values at identical coordinates are averaged across the depths that remain after filtering. If the upload has no usable depths, use **Uploaded data columns → Depth (Depth_m)** in the sidebar to select the source column in metres.

## Main Controls

- **Mapped parameter**
- **Map type**
- **Map center**
- **Colormap**
- **Map longitude / latitude range**
- **Colorbar range**
- **Colorbar thickness / length / font size**
- **Map controls / Map style**

The static map **Legend** controls let you show or hide the legend and choose its position. The legend is off by default and distinguishes reference and uploaded markers when both are present.

## Outputs

- Scatter map
- Contour-style map
- Sampling location map
- Downloadable map images
- Filtered dataset table
- Uploaded-data quality check and foreground overlay when applicable

## Saving and Restoring Settings

1. After changing filters, select **Apply settings** and wait for the page to finish updating. Under **Save mapping settings**, select **Export current settings as JSON**, then download the prepared file. The filename includes the preparation time in UTC.
2. If the settings used an upload, first upload the original CSV or Excel file. Select the JSON under **Restore mapping settings (JSON)** in the sidebar. Compatible settings are applied automatically once; remove and select the JSON again to reapply them.

The JSON records the data selection and filters, map type and parameter, static-map extent, colors, legend and colorbar, location-map style, and uploaded-data column assignments and marker appearance. It records fingerprints and app-version and code information, but **does not include the original data**. Keep the original file: changes to values, columns, column order or row order may prevent restoration.

Invalid settings, unavailable columns or datasets, mismatched data, or filters selecting no rows stop automatic restoration with a reason. If the JSON was saved without an upload, clear the shared upload and select the JSON again. A rejected JSON is not applied; previously restored filters and map settings remain and may have been edited since restoration. After changing the bundled-data source, or removing and reloading the upload, remove and select the JSON again to restore its saved settings. **Clear restored filters and selected JSON** clears those filters and the JSON selection while retaining the current map settings and shared upload.

Removing uploaded data can change upload-dependent map settings, including the selected color column and column assignments. To restore them, reload the original data, remove the selected JSON, and select it again.

The contour grid and image are not stored in JSON. A restored Contour Map is recalculated from the current data and code using the saved settings. The static-map extent affects the interpolation grid. A different app version or code is reported; results can also differ with dependencies. A data-match message does not compare the current filters or map settings. Interactive location-map zoom, pan and legend toggles are not saved.

### Edit filters after restoring JSON

Mapping applies a compatible JSON once. You can then edit the usual filters and select **Apply settings**. The restored ranges remain in effect until you change them.

1. Add a source under **Reference / Citation** and select **Apply settings**. If the current filters exclude every observation from the newly selected source and widening can recover some, an explanation appears immediately below the observation count.
2. Open **Review filters to widen**. The panel shows the current and proposed values. Choose only the conditions you want to change in **Filters to widen**, then select **Widen selected filters (+… observations)**. The button shows how many observations from the added source can be recovered with that selection.
3. Use **Undo widening** to restore the preceding filters while keeping the added source selected. To save the updated observations as CSV, open **Filtered reference dataset (CSV)** and prepare the CSV again after each change.

![Mapping after adding Horikawa. The count remains 873 and the panel lists six filters that can recover 83 observations.](../assets/images/mapping_json_restore_filter_review.png)

*Development Cloud example. A legacy Wakita JSON restores 873 rows at 0–50 m. Adding Horikawa initially leaves the count at 873. Widening the cruise/area/transect, longitude, latitude, salinity, δ¹⁸O, and water temperature filters gives 956 rows at the same depth. Undo returns to 873.*

To save a readable record, open **Current settings (text)**, choose **Prepare settings text**, and then **Download settings (TXT)**. Use the JSON export for restoration.

**Exclude NASA GISS (X) from contour interpolation** is on by default. When a saved JSON predates this option, the restore panel explains that the default ON was applied. This can change the contours that were drawn when the file was saved. To include these observations in interpolation, turn the option off in **Static map controls**. A JSON file with an explicit value restores that value.

For an open-ocean contour, **Static map controls → Exclude observations with coastal, freshwater or estuary notes from contour interpolation** is available and starts off. It excludes eligible bundled NASA GISS observations marked `(L)` and CoralHydro2k observations with corresponding environmental metadata before coordinates are averaged. It also excludes reference observations whose sampling environment (`Vertical`) is marked `Coastal shallow water`, regardless of source. The contour reports exclusion counts by annotation. Observation markers and CSV retain the measurements and notes. If coastal screening removes all interpolation inputs, the contour view shows observation markers only. Settings JSON saves the choice, and older JSON restores it as off.

## Reading the contour CSV

`Used in interpolation = True` means the original observation contributed to a location value used to draw the contour. Every included observation at a shared coordinate contributes to the mean. `Plotted` reports the marker on the static map.

| `Interpolation exclusion reason` | Meaning |
| --- | --- |
| `Missing or invalid coordinates or mapped value` | Coordinates or the mapped value are missing or invalid. |
| `Missing or invalid water depth` | The observation has no usable water depth. |
| `NASA GISS source note (X)` | The enabled NASA GISS filter excluded an observation with `(X)` in its source note. |
| `NASA GISS environmental note (L)` | The enabled environmental-note filter excluded a NASA GISS observation marked `(L)`. |
| `CoralHydro2k environmental metadata` | The enabled environmental-note filter excluded a CoralHydro2k observation with corresponding metadata. |
| `No contour area for linear interpolation` | The observation was eligible, but linear interpolation produced no drawable contour. |

<a id="contour-zip"></a>

## Save a contour ZIP

Draw a **Contour Map**. In **Save mapping settings**, select **Prepare contour package (ZIP)**, then **Download contour package (ZIP)**.

After changing the conditions, prepare a new ZIP to save the latest figure. Open **What's in the ZIP? / ZIPの内容** near the preparation button to read the included guide. The ZIP contains `README.md` and `README_Japanese.md`.

| File | Contents |
|---|---|
| `figure.png` | The saved figure. A vertical section contains the selected Color or Line figure. |
| `settings.json` | The filters and display settings used for the figure. |
| `grid.csv` | One row per grid node, with coordinates and the final plotted value. See `is_finite` and `blank_reason` for missing values. |
| `observations.csv` | The filtered observations and their use in the plot or interpolation. See `Used in interpolation` and `Interpolation exclusion reason`. |
| `interpolation_inputs.csv` | The coordinates and values actually passed to interpolation. Horizontal contours combine observations at the same location before interpolation. |
| `manifest.json` | The UTC preparation time, render ID, grid information and file checksums. |

An empty grid value with `is_finite=false` indicates a blank node. For example, `outside_support` indicates a node outside the interpolation support, and `land_crossing` indicates exclusion by the land-crossing filter.

## Notes And Limitations

- For interpolation inputs, methods, and limitations, see the [Mapping contour calculation notes](../Mapping_Contour_Method.md).
- **Exclude NASA GISS (X) from contour interpolation** matches the literal string `(X)` within the original `Notes` of bundled NASA GISS records. NASA GISS defines `X` as a flag for highly anomalous data, which may include erroneous values and observations from environments such as enclosed lagoons. The option affects contour interpolation. Under the same sidebar filters, markers and CSVs retain the observations and their notes. [NASA GISS database notes](https://data.giss.nasa.gov/o18data/notes.html)
- Contour maps are exploratory visual aids, not independently validated fields.
  Interpret them only together with the plotted observations, data coverage,
  and the selected interpolation behavior.
- Contour interpolation requires finite coordinates and parameter values; invalid coordinates and missing or infinite values are excluded. An uploaded point with an invalid color value may still be shown as a marker when the display settings permit it; it is not used for interpolation.
- Map display settings are independent from Data filtering settings.
- **Fit region and uploaded locations** in Static map controls adjusts the static-map extent to include the selected region and valid uploaded locations. It does not change the data filter.
- Static scatter and contour maps use bundled coastline and land data, so they
  do not download Natural Earth files at runtime. For the interactive sampling
  location map, select **Coastline (offline)** to use no external map tiles.
- Browser uploads remain in the current Streamlit session and do not alter
  reference data or persistent **User Excel data**.
