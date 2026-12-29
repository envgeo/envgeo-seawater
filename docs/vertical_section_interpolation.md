# Vertical Section: interpolation and bathymetry notes

Implementation snapshot as of 2026-12-27. Before reuse or publication, check the code version and settings actually used. Source: `pages/53_Vertical_Section_Visualizer.py`.

[日本語版](vertical_section_interpolation_Japanese.md)

## Inputs and section geometry

- After filtering, rows require longitude, latitude, depth and the target parameter. When the uploaded dataset is selected, Section controls determines whether it enters interpolation or is shown only as points. The unknown-month setting applies in both cases.
- A–B mode projects each point onto the nearest segment of the finite polyline in a local planar approximation and retains points within the corridor half-width. Along-section and cross-track distances are calculated. Longitudes are unwrapped across the antimeridian before projection. Distances use a local planar approximation and can be inaccurate for long sections or near the poles.
- Axis-based mode uses the selected horizontal coordinate. Distance_km is an approximate distance from an origin, not projection along the A–B section.
- Five or fewer interpolation rows produce an insufficient-data message instead of a section. Six or more do not guarantee a well-supported interpolation.
- CSV `Plotted` indicates that a point was added to the section plot. `Within plot range` and `Outside plot range reason` classify point centres against initial axis bounds; subsequent zoom, legend interaction and overlap are not reflected. `Used in interpolation` records the separate interpolation role.

## Interpolation and smoothing

1. A regular grid spans the minimum to maximum input section coordinate and zero to the maximum displayed depth, with the selected Resolution on both axes.
2. SciPy `griddata` linearly interpolates within the convex hull of the observations in section-distance and depth coordinates. Grid cells outside the hull remain blank. If the sample geometry cannot support a two-dimensional grid, the figure shows sample points without a colored field. The horizontal axis uses km in A–B mode and the selected units in Axis-based mode; the vertical axis uses metres.
3. An available seafloor depth masks grid cells below it. Smoothing is off by default. Positive smoothing uses only valid cells and preserves the interpolation and seafloor masks.

A convex hull can enclose large gaps between observations. Interpolated values in those gaps need careful interpretation, especially when the section combines seasons, years, or cruises.

## Bathymetry

- With `Show seafloor` off, the bottom line and bottom mask are not applied.
- In A–B mode the built-in lightweight GEBCO 2025 grid is interpolated at the actual distances of the displayed grid; land elevations are treated as missing. If loading fails or all values are missing, observed deepest samples are used with an on-screen notice. Partially missing positions are not individually replaced.
- Uploaded bathymetry points in the corridor are interpolated onto the section using linear interpolation and nearest for gaps. If unusable, the page falls back to observed deepest samples.
- Negative uploaded elevations are converted to positive depths; positive values are treated as depths. Positive land elevations are therefore also interpreted as depths; check input sign conventions and coverage.
- `Observed deepest samples`, and Axis-based mode, join the deepest observations at each horizontal coordinate. The legend and notice identify this approximation as distinct from actual seafloor depth. In Axis-based mode, the notice also states when the selected bathymetry source is not used.
- The region below a valid bottom profile is masked. Missing bathymetry positions do not impose a bottom mask.

## Reproducibility

Record data and code versions, parameter and filters, upload column mappings, A–B vertices or horizontal axis, corridor width, Resolution, Smoothing, bathymetry source and file version, displayed depth, color range and contour interval. `Section plot data (CSV)` identifies interpolation inputs and uploaded overlays, but does not contain the computed grid or all settings needed for complete reproduction.

The default displayed depth is based on interpolation inputs. Overlay-only uploaded points do not change that default but can extend the allowed input maximum. Changing displayed depth recomputes the interpolation grid and can change grid values, not merely the visible crop; record the setting alongside the CSV range classifications.

## Blank areas

Blank areas show the limits of the interpolation or the seafloor mask. Closely spaced points in one part of a section can span a large unsampled area elsewhere within the hull.

Where bathymetry is partially missing, the bottom line and fill are interrupted and the unknown interval is indicated by a band and legend. No bottom mask is applied there, so interpolated values may lie below the actual seafloor. Missing bathymetry may also indicate land.
