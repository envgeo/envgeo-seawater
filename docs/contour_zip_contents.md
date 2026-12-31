### Contour ZIP contents

A ZIP contains the figure and numerical output from one prepared horizontal contour or vertical section. Start with `figure.png` to see the saved figure, then open `settings.json` to check the applied conditions.

| File | Contents |
|---|---|
| `figure.png` | The saved figure. A vertical section contains the selected Color or Line figure. |
| `settings.json` | The filters and display settings used for the figure. |
| `grid.csv` | One row per grid node, with coordinates and the final plotted value. See `is_finite` and `blank_reason` for missing values. |
| `observations.csv` | The filtered observations and their use in the plot or interpolation. See `Used in interpolation` and `Interpolation exclusion reason`. |
| `interpolation_inputs.csv` | The coordinates and values actually passed to interpolation. Horizontal contours combine observations at the same location before interpolation. |
| `section_axis.csv` | Vertical sections only. The horizontal coordinate, bottom depth and bottom-depth status for each column. Join to `grid.csv` by `col`. |
| `manifest.json` | The UTC preparation time, render ID, grid information and file checksums. |

An empty grid value with `is_finite=false` indicates a blank node. For example, `outside_support` indicates a node outside the interpolation support, and `land_crossing` indicates exclusion by the horizontal land-crossing filter. Vertical sections record `outside_support` and `below_bottom` in separate columns so both reasons can be tracked for the same node. An unavailable bottom depth is also recorded separately and can coexist with a finite value.
