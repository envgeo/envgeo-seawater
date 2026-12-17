# Custom Parameter Plot

## What This Page Does

This page creates a flexible 2D scatter plot from selected numeric
parameters. It can combine filtered reference data with an optional browser upload.

## Basic Workflow

1. Select reference data and set the sidebar filters.
2. Optionally upload a CSV, XLSX, or XLS file. Any numeric uploaded columns can
   become X, Y, colour, or size parameters.
3. Select the X and Y axes, then optional **Color by** and **Size by** parameters.
4. Select **Apply settings** to update the figure.
5. Adjust the ranges, marker appearance, and figure layout as needed.
6. Inspect the plotted rows and download a PNG figure when needed.

## Main Controls

- **X axis**
- **Y axis**
- **Color by / Colormap / Color range**
- **Size by / Base marker size / Size contrast**
- **Marker transparency**
- **Show background data**
- **Show legend**
- **Regression line / Show regression equation and statistics** — independently show a least-squares line and its equation, RMSE, R² and sample count when sufficient valid X–Y pairs exist.
- **Axis ranges**
- **Figure width / height**
- **Tick font size / Label font size**
- **X tick count / Y tick count**
- **Uploaded data quality check** — lists uploaded rows that trigger the current
  quality-flag criteria.

## Outputs

- Custom 2D scatter plot
- Optional colour bar and size scaling
- Optional least-squares regression line
- **Sampling Location Map** below the plot, showing the currently filtered rows
  when valid longitude and latitude are available. The map can use the same
  colour parameter and colour range as the scatter plot; uploaded rows remain
  distinguishable in the foreground.
- Downloadable PNG figure
- Expandable filtered and uploaded plotted-data tables

## Saving and Restoring Settings

1. After changing filters, select **Apply settings** and wait for the page to finish updating. Under **Save custom plot settings**, select **Prepare settings JSON**, then download the prepared file. Its filename includes the preparation time in UTC.
2. To restore settings that used an upload, first upload the original CSV or Excel data. Then select the JSON under **Restore custom settings (JSON)** in the sidebar. Compatible settings are applied automatically once; remove and select the JSON again to reapply them.

The JSON records the bundled-data selection and filters, selected axes and numeric columns, ranges, colors, marker and regression settings, map style, and uploaded-data column assignments and marker appearance. It also records data fingerprints and app-version and code information. **The original data are not included.** Keep the original input file; changes to its values, columns, column order or row order can prevent restoration.

The app checks the saved data and selected columns before applying settings. Invalid settings, missing columns or datasets, or mismatched inputs stop automatic restoration with a reason. If the JSON was saved without an upload, clear any shared upload and select the JSON again. A rejected JSON does not apply new settings; previously restored filters remain, while figure settings may have changed since restoration. Removing an upload can reset axes, colors, sizes and column assignments that use its columns; reload the original data and reselect the JSON to restore them.

**Clear restored filters and selected JSON** clears the restored filters and JSON selection while retaining the current figure settings and shared upload. Changing the bundled-data source clears restored filters; remove and reselect the JSON to restore them. If uploaded data are removed or changed, reload the original data and reselect the JSON rather than expecting automatic reapplication.

Differences or missing app-version or code information are reported but do not by themselves stop restoration. Matching data does not guarantee identical results across code or dependency versions, and the match message does not compare current filter or figure settings.

## Notes And Limitations

- This is an exploration tool. It is useful for relationships such as dD versus
  δ18O, coloured by depth, but does not establish a scientific model.
- A plotted row requires valid numeric values for the selected X and Y parameters.
  If point size is scaled by a parameter, that value must also be valid. Excluded-row
  counts are reported below the controls.
- The Sampling Location Map excludes filtered rows without valid geographic
  coordinates. It is a location overview, not an interpolated distribution map.
- The regression line is a visual summary only. It has no automatic treatment of
  data-source differences, uncertainty, autocorrelation, or scientific outliers.
- Browser uploads exist only for the current browser session. They do not modify
  reference datasets or persistent **User Excel data**.
