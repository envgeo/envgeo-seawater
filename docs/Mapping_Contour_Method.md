# Mapping page: contour calculation notes

Implementation snapshot: December 27, 2026. This note describes `pages/32_Isotope_Hydrographic_Mapping.py` in the local source. Before reuse or publication, verify the implementation and settings of the version actually used.

[日本語版](Mapping_Contour_Method_Japanese.md)

## Input data

The initial sidebar **Water Depth (m)** range is 0–10 m for both Mapping map types. A manually selected range or one restored from settings JSON takes precedence. Rows without a usable water depth are excluded before observations at identical coordinates are averaged. If other filters retain them, these rows remain in the observation CSV with the depth exclusion reason. If depths in an upload are unavailable, assign the source column in metres in **Uploaded data columns → Depth (Depth_m)**.

The contour uses the filtered reference data and, when selected, browser-uploaded data. Longitude, latitude and the selected mapped variable are converted to numeric values. Rows with missing or non-finite values, longitude outside −180 to 180 degrees, or latitude outside −90 to 90 degrees are excluded from interpolation. Filtered locations outside the displayed map extent may still contribute to interpolation. Uploaded rows with invalid color values may still be displayed as points, depending on display settings.

**Exclude NASA GISS (X) from contour interpolation** is on by default. For bundled NASA GISS observations, it matches the literal string `(X)` anywhere in the original `Notes`. Labels such as `(Dx)`, `(Ox)`, and `(LX)` do not match on their own. The filter is applied before the coordinate mean. Under the same sidebar filters, the contour markers, scatter map and observation CSV retain the original observations and notes.

NASA GISS defines `X` as a flag for highly anomalous data, which may include erroneous values and observations from environments such as enclosed lagoons. EnvGeo uses default exclusion as a precaution for contour interpolation. [NASA GISS database notes](https://data.giss.nasa.gov/o18data/notes.html)

The setting is saved in JSON. When an older JSON lacks it, the restore panel reports that the default ON was applied. The reconstructed contour can differ from the original.

The optional environmental-note filter is off by default. It matches literal `(L)` in bundled NASA GISS `Notes`. For bundled CoralHydro2k rows, it matches explicit river, estuary, or meltwater labels in `Location type`, or the corresponding explicit annotation in `Location description`. Any reference observation with the explicit `Coastal shallow water` label in `Vertical` is also eligible for exclusion. The comparison ignores case and surrounding spaces. A tentative coastal label alone is insufficient. The rule runs after coordinate, depth and `(X)` checks and before the coordinate mean. Counts reflect rows additionally excluded at this step. The choice is saved in JSON. An older JSON without this setting restores it as off. The filter classifies source annotations and leaves the original observations and notes available in scatter maps and CSVs.

## Interpolation and display

1. Longitudes are transformed to the 360-degree domain of the map center: −180 to 180 degrees for Atlantic-centered maps and 0 to 360 degrees for Pacific-centered maps. After filtering, finite values at exactly the same longitude and latitude in this domain are averaged with equal weight for interpolation. The page reports eligible observations and distinct locations. Markers and observation CSVs retain the original rows and values.
2. A regular grid of 360 longitude points by 250 latitude points spans the static map extent. Grid spacing therefore depends on the displayed extent.
3. With at least three distinct locations, SciPy `griddata` with `linear` interpolation operates in the longitude–latitude plane. Values outside the convex hull of the sample locations are normally missing.
4. The map shows observation markers only if there are fewer than three distinct locations, the locations cannot form a triangulation, or the selected extent contains no drawable grid cells. The point-only map is available as a PNG. The CSV keeps the original rows and records whether a contour could use them.
5. Matplotlib `contourf` draws valid interpolated values using 51 equally spaced boundaries between the selected color-range limits. Finite values below and above those limits are colored using the two ends of the palette. Pale endpoint colors are darkened for contrast with the white background. Triangles at the ends of the colorbar identify the two out-of-range bands in the displayed and saved figures. Missing grid values remain blank. The selected color limits only affect rendering.
6. The land mask and coastline are drawn over the contours, followed by sample markers. Uploaded markers follow the selected marker-style settings.

## Observation CSV

`Used in interpolation = True` means the original observation contributed to a location value used to draw the contour. Every included observation at a shared coordinate contributes to the mean. `Plotted` reports the marker on the static map.

| `Interpolation exclusion reason` | Meaning |
| --- | --- |
| `Missing or invalid coordinates or mapped value` | Coordinates or the mapped value are missing or invalid. |
| `Missing or invalid water depth` | The observation has no usable water depth. |
| `NASA GISS source note (X)` | The enabled NASA GISS filter excluded an observation with `(X)` in its source note. |
| `NASA GISS environmental note (L)` | The environmental-note filter excluded a NASA GISS observation marked `(L)`. |
| `CoralHydro2k environmental metadata` | The environmental-note filter excluded a CoralHydro2k observation with corresponding metadata. |
| `Coastal shallow-water sampling (environmental note)` | The sampling environment is explicitly marked as coastal shallow water. |
| `No contour area for linear interpolation` | The observation was eligible, but linear interpolation produced no drawable contour. |

## User-facing guidance

- Contour maps always explain that colors are interpolated between locations and that sparsely observed areas require caution.
- The app explains when only observation points are shown. A grid cell needs finite values at three or more of its four corners to support a contour before land masking.
- For a narrow linear-interpolation region, a warning recommends cautious interpretation and suggests a scatter map. The centered positions of drawable grid cells are analyzed by singular value decomposition; a short-to-long singular-value ratio below 0.05 is treated as narrow. This is an empirical display heuristic, not a scientific quality threshold.
- These notices appear in the app, not in the downloaded image.

## Environmental-note filter check

In the local post-1.3.6 source, we compared the filter off and on for δ¹⁸O in EnvGeo + Global at 0–10 m, with salinity 0–42 and a Pacific-centered global grid. The filter removed 1,182 NASA GISS observations and 264 CoralHydro2k observations from interpolation. Of 58,072 common finite grid centers outside the bundled land polygons, 1,088 rose by more than 1‰ and 192 rose by more than 5‰.

| Region | Minimum with filter off (‰) | Minimum with filter on (‰) |
| --- | ---: | ---: |
| Peru offshore | −10.843 | −0.458 |
| Río de la Plata and southern Brazil | −4.662 | −0.292 |
| Northern Brazil and Guyana | −5.510 | −5.510 |

This comparison measures sensitivity to the included observations. It does not assess measurement accuracy or establish the true offshore distribution. The filter applies to the source annotations, and the land mask is drawn after interpolation. Because the result depends on the chosen inputs, record the filter setting alongside the figure or exported data.

## Interpretation and future checks

- Interpolation treats longitude and latitude in degrees as planar coordinates. It does not account for spherical distance, currents, or land barriers. The land mask is applied after interpolation and does not prevent interpolation across land.
- Interpolation is not constrained by observation density, distance between stations, or differences in sampling time and depth, and uncertainty is not estimated. Apply appropriate filters and interpret the result alongside the sampling locations.
- The coordinate mean can combine observations from different cruises, dates, depths or sources. Use **Water Depth (m)** in the sidebar to select the layer of interest before interpolation, and set the date filters if the figure represents a particular sampling period.
- Check dateline behavior, changes of map center and extent, sparse observations, and values outside the selected color range for the version used. Changing the extent changes grid spacing and may change the appearance.
- For publication, record the software version, selected data, filters, map extent, mapped variable, color range, and interpolation method; record the SciPy and Matplotlib versions when needed.
