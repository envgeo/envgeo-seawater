# Mapping page: contour calculation notes

Last checked: December 6, 2026. This note describes the current implementation in `pages/32_Isotope_Hydrographic_Mapping.py` in this version. Before reuse or publication, verify the implementation and settings of the version actually used.

[日本語版](Mapping_Contour_Method_Japanese.md)

## Input data

The contour uses the filtered reference data and, when selected, browser-uploaded data. Longitude, latitude and the selected mapped variable are converted to numeric values. Rows with missing or non-finite values, longitude outside −180 to 180 degrees, or latitude outside −90 to 90 degrees are excluded from interpolation. Filtered locations outside the displayed map extent may still contribute to interpolation. Uploaded rows with invalid color values may still be displayed as points, depending on display settings.

## Interpolation and display

1. Longitudes are transformed to the 360-degree domain of the map center: −180 to 180 degrees for Atlantic-centered maps and 0 to 360 degrees for Pacific-centered maps.
2. A regular grid of 360 longitude points by 250 latitude points spans the static map extent. Grid spacing therefore depends on the displayed extent.
3. With at least three valid rows, SciPy `griddata` with `linear` interpolation operates in the longitude–latitude plane. Values outside the convex hull of the sample locations are normally missing.
4. With fewer than three rows, or if linear interpolation raises an error, `nearest` interpolation is used instead. It can assign values beyond the sampled area. When linear interpolation succeeds but produces no drawable grid cells, the application does not switch to nearest-neighbor interpolation.
5. Matplotlib `contourf` draws valid interpolated values using 51 equally spaced boundaries between the selected color-range limits. Values outside those limits are not included in the specified contour levels.
6. The land mask and coastline are drawn over the contours, followed by sample markers. Uploaded markers follow the selected marker-style settings.

## User-facing guidance

- Contour maps always explain that colors are interpolated between locations and that sparsely observed areas require caution.
- An additional warning identifies nearest-neighbor interpolation and its possible extension beyond sampled locations.
- If no grid cell has finite values at three or more of its four corners, the app warns that no contour area can be drawn. This is a drawing heuristic; it does not fully predict the final appearance after masking and color-range selection.
- For a narrow linear-interpolation region, a warning recommends cautious interpretation and suggests a scatter map. The centered positions of drawable grid cells are analyzed by singular value decomposition; a short-to-long singular-value ratio below 0.05 is treated as narrow. This is an empirical display heuristic, not a scientific quality threshold.
- These notices appear in the app, not in the downloaded image.

## Interpretation and future checks

- Interpolation treats longitude and latitude in degrees as planar coordinates. It does not account for spherical distance, currents, or land barriers. The land mask is applied after interpolation and does not prevent interpolation across land.
- Interpolation is not constrained by observation density, distance between stations, or differences in sampling time and depth, and uncertainty is not estimated. Apply appropriate filters and interpret the result alongside the sampling locations.
- This contour calculation does not explicitly aggregate or weight repeated observations at identical coordinates. Their effect on SciPy triangulation should be examined before publication.
- Check dateline behavior, changes of map center and extent, sparse observations, and values outside the selected color range for the version used. Changing the extent changes grid spacing and may change the appearance.
- For publication, record the software version, selected data, filters, map extent, mapped variable, color range, and interpolation method; record the SciPy and Matplotlib versions when needed.
