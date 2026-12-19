# Depth Profile

## What This Page Does

This page plots vertical profiles of δ18O, δD, d-excess, temperature, or salinity
against water depth. Filtered reference data and an optional browser upload can be
shown together.

## Basic Workflow

1. Select reference data, then choose a **Profile parameter** in Figure controls.
2. Optionally upload a CSV, XLSX, or XLS file. The selected parameter and
   `Depth_m` are required for a profile; coordinates are optional for the map.
3. Set the sidebar filters and select **Apply settings** to update the view.
4. Choose whether to show unfiltered background data.
5. Adjust the depth range, horizontal-axis scale, figure size, fonts, and ticks.
6. Inspect the profile and sampling map, then download a PNG figure if needed.

## Main Controls

- **Show background data**
- **Show figure title**
- **Show legend**
- **Legend font size / Legend position**
- **Profile parameter**
- **Color parameter / Colormap** — retain three-month colors, use a single color, or color profiles by a numeric mean or a category. Longitude uses a circular mean.
- **Colorbar range** — for numeric colors, edit the minimum and maximum shared by the profile figure and location map. Initial limits are derived from the drawable profile means. Changing the color parameter resets the range to defaults derived from the selected data; a previously edited range is not retained when switching back. Values outside the limits use the end colors. Correct invalid limits before saving settings.
- **Depth minimum / maximum**
- **X-axis minimum / maximum**
- **Show points without connecting lines**
- **Profile distance limit (m)** — maximum distance from the first sample for inferred groups without an explicit profile ID; default 100 m. Time differences do not automatically split a profile.
- **Line width / Line style / Transparency (Filtered Plot)** — adjust filtered reference profiles.
- **Point size / Show markers on profile lines** — set point size and optionally mark each connected measurement. The upload match setting follows these profile styles.
- **Show inferred bundled profiles** — show inferred lines for bundled data. Turning this off in the controls also turns on **Show points without connecting lines**; you can turn the point display off again. Restoring a settings JSON preserves both saved choices.
- **Figure width / height**
- **Tick font size / Label font size**
- **X tick count / Y tick count**
- **Map controls / Map style** — map colors follow the profile-line color setting. Numeric colors use the profile mean and the same color scale; missing or conflicting color values are gray. Fixed upload colors remain fixed.
- **Show uploaded data without Month information** — controls whether upload rows
  without a valid month remain visible in the profile.
- **Uploaded data quality check** — lists uploaded rows that trigger the current
  quality-flag criteria.

## Outputs

- Depth profile plot
- Sampling-location map showing one shallowest valid-coordinate sample per displayed filtered profile line, plus unconnected points when enabled. If the shallowest sample has no valid coordinates, the next shallowest sample with valid coordinates is used; profiles with no valid coordinates are omitted. Background profiles are not mapped.
- Downloadable PNG figure
- Expandable table for the filtered data used by the current view
- Reference and uploaded CSVs with group IDs, methods and plot status; use **Prepare settings JSON**, then download the prepared settings in the dialog. Close it before changing settings. The JSON can be automatically restored after input validation via **Restore depth settings (JSON)** in the sidebar.

## Notes And Limitations

- Each axis minimum must be less than its maximum. If a range is invalid, the figure is not drawn, but the map, CSVs and settings download remain available. The JSON uses the default range for each invalid axis; correct the range to save your chosen limits. While the figure is unavailable, CSV `Plotted` values indicate which rows would be eligible after correcting the ranges.
- The selected parameter and depth must both be valid numeric values. dD and
  d-excess may have many missing values; excluded-row counts are reported.
- Lines use profile/cast IDs or observation-based grouping; some bundled
  sources can use inferred lines based on adjacent rows. Separate casts may
  still be connected, so check the source data before scientific interpretation.
- Retain the original ordered inputs and matching code with the settings JSON: group IDs can change when inputs, order, settings or code change. The JSON does not contain original data and can contain sensitive source metadata or fingerprints.
- See [Depth Profile grouping and display notes](../Depth_Profile_Grouping_Method.md)
  for the criteria, missing-data handling and limitations.
- Browser uploads exist only for the current browser session. They do not modify
  reference datasets or persistent **User Excel data**.
- Long filter-condition titles are wrapped in downloaded images.

When re-uploading a Depth Profile CSV, select **Use saved profile groups from uploaded CSV** to reuse its saved line groups. The original `EnvGeo source` remains in the uploaded data. New exports include an export ID to keep groups from different exports separate. Older CSVs do not have that ID: do not combine rows from different exports before restoring groups. Filtering and display settings can still change the visible lines.

Depth Profile CSVs produced in the current format identify their own metadata columns. Re-uploading and saving them updates those columns rather than adding another set; original source and user columns are retained. Older files are preserved as supplied and receive a new set of managed columns on their first new export.

When compatible settings are loaded, the saved bundled data source and selected datasets are restored automatically. The page identifies the restored source and datasets. If a saved dataset is unavailable or the saved input has changed, automatic restoration stops with a warning.

Settings format version 2 records the numeric color range. Version 1 files remain readable and use data-derived initial color limits; their colors may therefore differ from the earlier application. Version 2 files cannot be restored by earlier versions of the page.

After restoration, selecting a different bundled source clears the restored filters and updates the compatibility message; select the JSON again to restore its saved source and filters.

Filters can be changed afterward and remain active when uploaded data changes. Review the input compatibility warning and filters, or select **Clear restored filters** to clear the filters and selected settings JSON. Other figure settings remain as currently shown.

A matching bundled-data message compares the input data, not the current filters or plot settings.

If settings were saved without an upload but an upload is currently loaded, click **Clear shared uploaded data** under **Uploaded data overlay**, then select the settings JSON again to restore it. If uploaded rows are missing after changing data, check **Uploaded data** under **Select sub-dataset**, then review Reference and the other filters.

If a newly selected JSON cannot be applied, filters from a previous restoration remain in effect, including any changes made afterward. Review the current filters or use **Clear restored filters**.

The saved app version is compared during restoration. A different version is
reported because results may differ, but it does not by itself prevent restoration.
Older settings without a recorded app version can still be restored.
