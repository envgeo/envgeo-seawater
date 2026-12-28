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
7. Download the scatter or contour PNG where provided.

## Map Types

- **Scatter Map** plots each available observation at its location.
- **Contour Map** interpolates available longitude, latitude, and parameter
  values onto a grid, then overlays the observations. It attempts linear
  interpolation when possible and falls back to nearest-neighbour interpolation
  for sparse, duplicate, or collinear locations.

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

1. After changing filters, select **Apply settings** and wait for the page to finish updating. Under **Save mapping settings**, select **Prepare settings JSON**, then download the prepared file. The filename includes the preparation time in UTC.
2. If the settings used an upload, first upload the original CSV or Excel file. Select the JSON under **Restore mapping settings (JSON)** in the sidebar. Compatible settings are applied automatically once; remove and select the JSON again to reapply them.

The JSON records the data selection and filters, map type and parameter, static-map extent, colors, legend and colorbar, location-map style, and uploaded-data column assignments and marker appearance. It records fingerprints and app-version and code information, but **does not include the original data**. Keep the original file: changes to values, columns, column order or row order may prevent restoration.

Invalid settings, unavailable columns or datasets, mismatched data, or filters selecting no rows stop automatic restoration with a reason. If the JSON was saved without an upload, clear the shared upload and select the JSON again. A rejected JSON is not applied; previously restored filters and map settings remain and may have been edited since restoration. After changing the bundled-data source, or removing and reloading the upload, remove and select the JSON again to restore its saved settings. **Clear restored filters and selected JSON** clears those filters and the JSON selection while retaining the current map settings and shared upload.

Removing uploaded data can change upload-dependent map settings, including the selected color column and column assignments. To restore them, reload the original data, remove the selected JSON, and select it again.

The contour grid and image are not stored in JSON. A restored Contour Map is recalculated from the current data and code using the saved settings. The static-map extent affects the interpolation grid. A different app version or code is reported; results can also differ with dependencies. A data-match message does not compare the current filters or map settings. Interactive location-map zoom, pan and legend toggles are not saved.

## Notes And Limitations

In **Static map controls**, the optional coastal, freshwater and estuary note filter starts off. An explicit `Coastal shallow water` note in `Vertical` excludes a reference observation from interpolation regardless of source. The filter also recognises NASA GISS `(L)` and the documented CoralHydro2k river, estuary and meltwater notes. Observation markers and CSV retain the original values and notes, and the contour CSV reports interpolation decisions and reasons. The choice is saved in Mapping JSON. An older file without the key restores it as off.

- For interpolation inputs, methods, and limitations, see the [Mapping contour calculation notes](../Mapping_Contour_Method.md).
- Contour maps are exploratory visual aids, not independently validated fields.
  Interpret them only together with the plotted observations, data coverage,
  and the selected interpolation behavior.
- Contour interpolation requires finite coordinates and parameter values; invalid coordinates and missing or infinite values are excluded. An uploaded point with an invalid color value may still be shown as a marker when the display settings permit it; it is not used for interpolation. The CSV's `Plotted` status describes the static-map marker, not whether a row was used for interpolation.
- Map display settings are independent from Data filtering settings.
- **Fit region and uploaded locations** in Static map controls adjusts the static-map extent to include the selected region and valid uploaded locations. It does not change the data filter.
- Static scatter and contour maps use bundled coastline and land data, so they
  do not download Natural Earth files at runtime. For the interactive sampling
  location map, select **Coastline (offline)** to use no external map tiles.
- Browser uploads remain in the current Streamlit session and do not alter
  reference data or persistent **User Excel data**.
