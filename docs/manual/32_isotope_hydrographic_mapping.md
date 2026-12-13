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

## Notes And Limitations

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
