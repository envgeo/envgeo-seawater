# Salinity-δ18O Relationship

## What This Page Does

This page plots the relationship between salinity and δ18O for filtered
reference data and, when supplied, browser-uploaded data.

## Basic Workflow

1. Select a reference data source and set the sidebar filters.
2. Optionally upload session-only data in **Uploaded data overlay**. The plot
   requires assigned salinity and d18O columns; valid longitude and latitude
   are also needed to show uploaded locations on the map.
   To color by another uploaded numeric column, select it under **Uploaded data
   columns → Uploaded column for color mapping**, then choose **Uploaded: [column]** in
   Figure controls. Reference points remain a fixed color and are retained in
   the filtered regression; this does not assume equivalent quantities or units.
3. Choose whether to show background data and a regression line.
4. Select **Apply settings** after changing filters.
5. Adjust color, color range, axis scales, size, and tick-label settings.
6. Review uploaded-data quality information when an upload is present.
7. Download the PNG figure or filtered table where provided.

## Main Controls

- **Show background data**
- **Regression line**
- **Color parameter**
- **Colormap** (available when a color parameter is selected; applies to the plot and map)
- **EnvGeo shallow depth** uses the depth palette with enhanced changes near the low end of the selected color range.
- **Salinity scale**
- **d18O scale**
- **Figure width / height**
- **Tick font size / Label font size**
- **X tick count / Y tick count**
- **Map controls / Map style**

## Outputs

- Salinity-d18O scatter plot
- Optional regression line
- Sampling location map
- Downloadable PNG figure
- Filtered dataset table
- Uploaded-data quality check and uploaded overlays when applicable
- Settings JSON for the current plot and filters

## Save and Restore Settings

1. Apply the desired filters and adjust the figure and regression settings. At the bottom of the page, select **Prepare settings JSON**, then download the prepared file. Close the download window before changing settings. The filename records the preparation time in UTC.
2. To restore settings, load the original uploaded data first if the JSON was saved with an upload. Then select the JSON under **Restore Sal–δ¹⁸O settings (JSON)** in the sidebar. Compatible settings are applied automatically once.

The JSON records the selected bundled source and datasets, filters, figure and regression settings, and uploaded-data column assignments and marker style when used. It does **not** contain the original data. Keep the original CSV or Excel file and upload it again before restoring. If settings were saved without an upload, clear any current shared upload and select the JSON again. When an upload is present, assign different uploaded columns for salinity and δ¹⁸O before saving, or clear shared uploaded data if it is not needed.

Restoration stops with an explanation if settings are invalid, bundled or uploaded inputs differ, or a saved dataset or uploaded column is unavailable. Upload values, columns and row order are part of the input check. After fixing the input, remove and select the JSON again. If a different JSON cannot be applied, previously restored filters may remain; review the current filters and figure settings. Removing or changing the upload can reset its column assignments and color settings. Reload the original data and select the JSON again to restore them.

After restoration, changing the bundled source clears the restored filters; select the JSON again to restore its source and filters. **Clear restored filters and selected JSON** clears those filters and the selected JSON while keeping the current figure and uploaded-point settings. The input-match message does not compare subsequent changes to filters or figure settings.

The JSON records the app version and fingerprints of related code files. Differences are reported without blocking restoration; the resulting figure may differ. If version or code information is unavailable, the app explains that reproducibility cannot be fully checked. A code difference can also reflect a different environment or comment changes. The original inputs, code and dependencies are needed to reproduce a figure.

## Notes And Limitations

- Regression is intended for exploratory interpretation.
- The sampling map follows the figure's color parameter, color scale, and range. Single color uses a single reference color; uploaded markers can retain their chosen highlighting style.
- Standard parameters can color both datasets when their columns correspond. The upload-only selection never assumes that a similarly named reference column has the same meaning or unit.
- **Include uploaded data in regression** is on by default. Turn it off to exclude uploaded points from the filtered regression while keeping them visible on the scatter plot; the equation and N reflect the fitted rows.

- The filtered regression uses eligible points shown in the scatter plot. When upload participation is on, this includes uploaded points shown in a fixed color when their color parameter is missing. Hidden points are excluded.
- Uploaded longitudes in 0–360° format are converted to −180° to less than 180° for filtering and mapping. When conversion occurs, `Longitude_original_degE` retains the input values in the uploaded table and CSV. Source files are unchanged. For regions crossing the dateline, use an appropriate area preset; a single manual longitude range cannot select both sides at once.
- Regression requires at least two valid salinity–d18O points; it is skipped
  when the requirement is not met.
- Points missing salinity or d18O are excluded from the relationship plot.
  Points without the selected color parameter can optionally be shown with the
  uploaded-marker fallback style.
- Browser uploads remain in the current Streamlit session and do not alter
  reference data or persistent **User Excel data**.
