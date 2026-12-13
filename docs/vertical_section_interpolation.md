# Vertical Section: interpolation and bathymetry notes

Implementation snapshot as of 2026-12-08. Before reuse or publication, check the code version and settings actually used. Source: `pages/53_Vertical_Section_Visualizer.py`.

[日本語版](vertical_section_interpolation_Japanese.md)

## Inputs and section geometry

- After filtering, rows require longitude, latitude, depth and the target parameter. When the uploaded dataset is selected, Section controls determines whether it enters interpolation or is shown only as points. The unknown-month setting applies in both cases.
- A–B mode projects each point onto the nearest segment of the finite polyline in a local planar approximation and retains points within the corridor half-width. Along-section and cross-track distances are calculated. Longitudes are unwrapped across the antimeridian before projection. Distances use a local planar approximation and can be inaccurate for long sections or near the poles.
- Axis-based mode uses the selected horizontal coordinate. Distance_km is an approximate distance from an origin, not projection along the A–B section.
- Five or fewer interpolation rows produce an insufficient-data message instead of a section. Six or more do not guarantee a well-supported interpolation.
- CSV `Plotted` indicates that a point was added to the section plot. `Within plot range` and `Outside plot range reason` classify point centres against initial axis bounds; subsequent zoom, legend interaction and overlap are not reflected. `Used in interpolation` records the separate interpolation role.

## Interpolation and smoothing

1. A regular grid spans the minimum to maximum input section coordinate and zero to the maximum displayed depth, with the selected Resolution on both axes.
2. SciPy `griddata` attempts cubic when there are at least four points and both coordinates vary, fills gaps with linear, then fills remaining gaps with nearest. Failures of cubic or linear fall through to the next method. The horizontal coordinate is km for A–B, or degrees of longitude/latitude or km in Axis-based mode; depth is in m. Coordinates are not normalized to a common scale, so units affect interpolation and nearest-point selection.
3. Cells filled only by nearest are marked with a pale white overlay, explained in the plot heading's help. An entire grid filled by nearest is identified above the plot.
4. Values below the seafloor are masked; missing cells below each column's deepest valid grid value are filled with that value up to the specified limit and bottom. If smoothing is positive, Gaussian smoothing excludes missing cells from its weights, followed by masking and extension again. The deepest valid grid value is not necessarily the deepest measured observation.

Nearest extrapolation and smoothing can create values away from observations. The extrapolation mask does not quantify the influence of extrapolated cells after smoothing. Sparse or nearly collinear observations require particular care. Mixing seasons, years or cruises can produce a misleading section.

## Bathymetry

- With `Show seafloor` off, the bottom line, bottom mask and bottom extension are not applied.
- In A–B mode the built-in lightweight GEBCO 2025 grid is interpolated along the section; land elevations are treated as missing. If loading fails or all values are missing, observed deepest samples are used with an on-screen notice. Partially missing positions are not individually replaced.
- Uploaded bathymetry points in the corridor are interpolated onto the section using linear interpolation and nearest for gaps. If unusable, the page falls back to observed deepest samples.
- Negative uploaded elevations are converted to positive depths; positive values are treated as depths. Positive land elevations are therefore also interpreted as depths; check input sign conventions and coverage.
- `Observed deepest samples`, and Axis-based mode, join the deepest observations at each horizontal coordinate. The legend and notice identify this approximation as distinct from actual seafloor depth. In Axis-based mode, the notice also states when the selected bathymetry source is not used.
- The region below a valid bottom profile is masked. Bottom extension uses the deepest valid grid value in each column up to the chosen distance; depending on the grid and mask it may have no visible effect. Missing bathymetry positions do not impose a bottom mask.

## Reproducibility

Record data and code versions, parameter and filters, upload column mappings, A–B vertices or horizontal axis, corridor width, Resolution, Smoothing, bathymetry source and file version, bottom-fill limit, displayed depth, color range and contour interval. `Section plot data (CSV)` identifies interpolation inputs and uploaded overlays, but does not contain the computed grid or all settings needed for complete reproduction.

The default displayed depth is based on interpolation inputs. Overlay-only uploaded points do not change that default but can extend the allowed input maximum. Changing displayed depth recomputes the interpolation grid and can change grid values, not merely the visible crop; record the setting alongside the CSV range classifications.

## Interpretation of extrapolation and missing bathymetry

The fraction of cells filled only by nearest-neighbor interpolation depends on displayed depth, bottom masking, grid resolution and observation geometry. A low fraction does not establish adequate observational coverage or quantify smoothing effects or interpolation reliability. The current interface does not display the fraction or threshold-based warnings; it identifies an entire grid filled by nearest-neighbor above the plot.

Where bathymetry is partially missing, the bottom line and fill are interrupted and the unknown interval is indicated by a band and legend. No bottom mask is applied there, so interpolated values may lie below the actual seafloor. Missing bathymetry may also indicate land.
