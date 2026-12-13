# Interactive 3D/4D Visualizer

## What This Page Does

This page visualizes selected reference data using 3D scatter plots with a
fourth variable shown by color. It includes hydrographic and map-depth views.

## Basic Workflow

1. Select a reference data source and set the sidebar filters.
2. Select **Apply settings** after changing the filters.
3. Choose one of the six standard **4D view** options or **Custom 4D view
   beta**.
4. Open **Figure controls** above the plot to adjust the colormap, colorbar
   range, depth range, and marker size. Map-depth views also offer map-center
   and region settings.
5. For custom views, choose the view type, axes, and color parameter there.
6. Inspect the 3D/4D figure and linked sampling-location map.
7. Download interactive HTML or current-view CSV data where provided.

## 3D Camera Controls

- Drag within a 3D figure to rotate the view.
- Use the Plotly toolbar at the upper right of the figure to switch rotation,
  pan, zoom, or reset the camera to its initial view.
- Holding **Shift**, **Control**, or **Command** can change drag behavior. The
  exact behavior depends on the browser and operating system.
- Box and Lasso selection are not available for the 3D scatter plot.

## Standard Views

- Salinity–δ18O–depth, colored by temperature (Fig. 1)
- Salinity–temperature–depth, colored by δ18O (Fig. 2)
- Map–depth views colored by δ18O, temperature, salinity, or d-excess
  (Fig. 3–6)

**Custom 4D view beta** provides salinity–δ18O, temperature–salinity,
map–depth, and fully custom X–Y–Z–color layouts. The full custom layout
requires different X, Y, and Z variables and at least four numeric columns.

Numeric columns from uploaded data are available for custom axes and for color in standard and custom views. Valid axis values are required; reference and uploaded points missing a color value can be shown or hidden independently. Fixed-color uploads do not need a color value unless it is also an axis. The filtered CSV reports `Plotted` and exclusion reasons. The location map uses the selected color parameter and colormap, with a separately adjustable range.

## Main Controls

- **4D view**
- **Custom view type**
- **Map center for map-depth views**
- **Map-depth region preset**
- **Colormap**
- **Reverse colormap** — reverses the 3D figure and location-map scales; off by default
- **Colorbar range**
- **Map controls / Map style**

The 3D and location-map colorbar ranges use separate numeric minimum and
maximum inputs. Narrow data ranges initialize from the data; a small interval
is provided around a constant value.
For map-depth views, region presets set the initial region and map center; both can be adjusted. **Fit region and uploaded locations** expands the display to include the region and valid uploaded locations. Plot counts and CSV `Plotted` can include points outside the visible range.

## Outputs

- Six standard 4D views
- Custom 4D view beta
- Sampling location map
- Self-contained interactive HTML for the selected figure and location map
- Current-view data table and CSV download

## Notes And Limitations

- This page can be slow for large global selections.
- Map-depth views use geographic scaling and coastline overlays.
- Custom 4D view beta is experimental and may change.
- This page supports session-only browser uploads. An optional persistent **User
  Excel data** table can be supplied from an external path before app startup;
  see [Data Filtering](01_data_filtering.md).
