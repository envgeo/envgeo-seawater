# Interactive 2Dplus Visualizer

## What This Page Does

This page links interactive Plotly relationship plots with sampling-location
maps for selected reference and uploaded datasets.

## Basic Workflow

1. Select a reference data source. Optionally upload a CSV or Excel file in **Uploaded data overlay**, check column mappings and marker style, and select **Uploaded data** in the sidebar filters.
2. Choose a plot type: Temperature–Salinity, δD–δ18O, custom 2D/2.5D, or
   Salinity–δ18O, or **Extract sampling data from map** (longitude–latitude).
3. Select a color parameter and colormap where those controls are available.
4. Select **Apply settings** after changing the filters.
5. Choose Box Select or Lasso Select in the plot toolbar, then select points on the interactive plot.
6. Inspect the corresponding sampling locations and selected-data table. In **Extract sampling data from map**, select points directly on the coastline map and download the selected rows as CSV.

To save a CSV or plot/map HTML, choose its **Prepare** button, then use **Download** in the dialog. Close the dialog before changing settings.

## Main Controls

- **Plot type** — Temperature–Salinity, δD–δ18O, custom 2D/2.5D,
  Salinity–δ18O, or Extract sampling data from map
- **X axis / Y axis** — choose the displayed variables directly below the plot type in the custom 2D/2.5D view.
- **Figure controls** — color, figure height, font and marker sizes, and plot-specific options
- **Color parameter**
- **Colormap**
- **Colorbar range** — the minimum and maximum start from the data range and can be edited. The active figure and its linked map share these values. The minimum must be less than the maximum.
- **Density contour interval (approx. σ0)** — spacing between approximate σ0
  reference contour lines on the T–S diagram (0.2, 0.5, or 1.0 kg m⁻³;
  default 1.0 kg m⁻³). Available only in the Temperature–Salinity view.
- **Show density contours** — show or hide the approximate σ0 reference lines
- **Regression line** — available for the salinity–δ¹⁸O, δD–δ¹⁸O and Custom views
- **Map controls / Map style**

## Outputs

- Temperature–Salinity interactive plot
- δD–δ18O interactive plot
- Custom 2D/2.5D plot
- Salinity–δ18O interactive plot
- Sampling location map
- Filtered dataset table
- Box/Lasso-selected dataset table

## Save and restore settings (JSON)

The JSON records the data source and filters, the **currently displayed plot type** and its figure settings, including colors, marker and font sizes, regression or T–S density contours where available, and the linked map style. For uploaded data it also records column assignments and marker appearance. It does **not** contain the original data, the settings of other plot types, selected points, or interactive zoom and pan positions.

The active color range is saved. Changing the color parameter resets the range to defaults derived from the selected data; a previously edited range is not retained when switching back.

1. Set the filters and figure controls, then choose **Prepare settings JSON** under **Save interactive 2D+ settings**. Download the prepared file from the dialog. Its filename uses the preparation time in UTC.
2. To restore, first upload the original CSV or Excel file if one was used, then select the JSON under **Restore 2D+ settings (JSON)** in the sidebar. The app checks the saved data and selected columns before automatically applying compatible settings once.
3. If the JSON is invalid, the input data or required columns differ, or the saved filters leave no usable data, a notice explains why the settings were not applied. The file is not applied partially. An app-version or code difference is also reported when the information is available; it does not by itself prevent restoration.

**Clear restored filters and selected JSON** clears the restored filters and the selected JSON; the current figure settings remain. Switching the data source also clears restored filters. To restore again, remove the selected JSON if necessary and select it again. Removing or replacing uploaded data can reset settings that depend on its columns; reload the original data and reselect the JSON to restore them.

## Notes And Limitations

- The regression line is intended for quick visual reference.
- Box/Lasso selection depends on Plotly interaction behavior.
- The initial tool is Zoom. Adjusting a Box updates the selected points, linked map and CSV; if selection does not update, choose Box Select or Lasso Select again in the toolbar.
- When uploaded data are present, reference points may temporarily disappear after selection. Click the zoom-in or zoom-out button once to refresh the display.
- Very dense selections may be slower on older computers.
- Uploaded data are kept only for the current Streamlit session. Plotting requires valid axis values; color-missing reference and uploaded points can be shown or hidden separately. Fixed-color uploaded points do not need a color value unless it is also an axis. The map also requires valid coordinates.
- If reference rows remain but no uploaded rows match the current selection and filters, a notice suggests checking the dataset selection and filter conditions. Adjust them and select **Apply settings** to include uploaded rows again. If no rows remain at all, the page displays **no data found**.
- The T–S diagram density contour lines are **approximate σ0 reference
  contours**, not pointwise sample density. They are computed by passing
  Practical Salinity (≈ Absolute Salinity) and in-situ temperature
  (≈ Conservative Temperature) to `gsw.sigma0`. The contour lines serve as
  visual reference guides only. Differences from true TEOS-10 σ0 vary by
  data source, geographic location, depth, and hydrographic conditions.
- The contour grid is bounded by the displayed axis range and clipped to the
  quality-checked input domain (Salinity 0–50; Temperature −5–45 °C).

The location-extraction plot uses the bundled coastline and an approximate aspect ratio based on latitude. Box/Lasso selection is available. For the five main plots, zoom by dragging or using the toolbar; mouse-wheel zoom is disabled. Valid coordinates are required; missing-color points follow the display settings described above. Selected rows can be saved as CSV and reused on other pages; check for duplication if comparing them with the same bundled records.
