# Vertical Section Visualizer

For CSV or map HTML, choose **Prepare** and then **Download** in the dialog. For a PNG, choose **Prepare image (PNG)** and choose **Prepare PNG** and then **Download PNG** in the dialog. Adjust zoom there if needed; close the dialog before changing page settings.

## What This Page Does

This page produces an interpolated vertical section along a selected
axis or A–B line. It is intended for exploratory inspection, not final scientific
interpretation without independent validation.

## Basic Workflow

1. Select a reference dataset and set the shared filters.
2. Open **Section controls** above the map; choose **Axis-based**, or choose **A-B section** and enter endpoints or
   draw a line on the Section Selection Map and click **Apply drawn A-B line** below it; apply again after editing. For Manual, enter coordinates below Map controls, directly above the preview map. Initial endpoints are chosen from a local cluster of distinct filtered reference stations (or uploaded stations when no reference rows remain); adjust them for the intended section.
3. Set the corridor half-width. In A-B mode, only observations inside this corridor
   are projected onto the section.
4. Select a target parameter, bathymetry source, and display settings.
5. Inspect the colour and line section views, the Section Overview Map, and the section table.
6. Narrow the filters or corridor if too many rows remain for interpolation.

## Uploaded Data In Section Calculations

Upload or reuse session data with longitude, latitude, depth, and the selected
target parameter. In A-B mode, uploaded samples inside the active corridor are
projected onto the section line. In Axis-based mode, they use the same axis
coordinate and distance origin as the reference data. Select **Uploaded data** in
the shared Data filtering form to make uploaded rows available. **Include uploaded data in
interpolation** in Section controls determines whether eligible rows enter interpolation
and the observed-depth seafloor fallback or are displayed only as points. Deselecting
**Uploaded data** in Data filtering removes those rows from both calculation and display. Uploaded samples remain
distinct foreground markers in the selector map, section plots, and Section Overview Map.
The page reports valid and missing/invalid counts for the selected target parameter. Rows without valid longitude and latitude are omitted from the section-selection map but remain in the uploaded data.

**Include uploaded data in interpolation** is on by default; review this setting before interpreting the section.

## Main Controls

- Shared user-data upload, column assignment, and marker-style panels
- Common Data filtering form used by the other visualization pages
- **Section controls** above the map contains the section mode, corridor and row limit. Manual endpoint inputs appear below Map controls, directly above the map. The row limit applies to interactive map drawing and section interpolation.
- **Section mode** — Axis-based (`Longitude_degE`, `Latitude_degN`, or `Distance_km`)
  or A-B section.
- **A-B endpoints / Draw on map** — manual endpoints always work; drawing requires
  `folium` and `streamlit-folium` and is unavailable in **Coastline (offline)** mode.
- **Half-width of section corridor** and **Show section corridor**.
- **Figure controls → Seafloor / bathymetry** — related settings are hidden when seafloor display is off. Sources include built-in GEBCO, an uploaded CSV/Excel table, or deepest
  observations. GEBCO is used only for A-B sections; a readable fallback is shown
  if it cannot supply a profile.
- **Figure controls → Interpolation** includes **Resolution** and **Smoothing (visual only)**. The page enforces an internal row cap to protect shared/Cloud environments.
- Target-parameter range, colormap, and horizontal colour-bar controls.

## Save and restore settings (JSON)

After creating a section, use **Save vertical section settings → Download vertical section settings (JSON)** to save the current settings. The file records the data source and filters, section mode and applied A–B line or axis, figure and map settings, and uploaded-data column assignments and marker style. It also records whether the seafloor is shown; when shown, the selected bathymetry source and bottom fill limit are saved.

To restore settings:

1. If the saved settings used uploaded observations, load the original observation file through **Uploaded data overlay**. For an A–B section with an uploaded bathymetry file, enable **Figure controls → Seafloor / bathymetry → Show seafloor**, choose **Bathymetry source → Upload bathymetry CSV/Excel**, and select the original file.
2. Open **Restore vertical section settings (JSON)** in the sidebar and select the saved JSON. The saved bundled-data source is checked even if a different source is currently selected.
3. If the inputs and saved section are compatible, the saved source and settings are applied once. If they are not compatible or the JSON is invalid, an explanation appears and the settings are not partially applied. Correct the inputs and select the JSON again.

The original observation and bathymetry files are not included in the JSON. Interactive map position and zoom are not saved. Clearing restored filters also clears the selected JSON; to restore again, reselect it. After changing a data source or removing an upload, select the necessary original data and JSON again to restore the saved settings.

The default seafloor source is **Built-in GEBCO**, with a **250 m** bottom fill limit below the deepest data. Uploaded bathymetry and GEBCO are used for A–B sections; Axis-based sections use observed deepest samples as an approximate line. When seafloor display is off at save time, only the off state is saved, not the hidden source or fill limit. A section must be plotted before its settings can be saved; settings that cannot produce a valid section are not restored.

## Outputs

- Colour-filled and contour-line section views
- A Section Overview Map showing the line, corridor, and observations used
- Expandable table of the rows used for the section calculation

## Notes And Limitations

- For interpolation, extrapolation, bathymetry, and reproducibility details, see the [Vertical Section calculation notes](../vertical_section_interpolation.md).
- Vertical-section interpolation is scientifically and
  computationally sensitive; validate the method and display settings before using
  an output as a final analysis figure.
- The interpolation uses a safe fallback sequence (cubic, then linear, then nearest
  neighbour when needed). Cells filled only by nearest-neighbour extrapolation are
  visually marked as lower-confidence areas; they are not observations.
- Smoothing changes the displayed interpolated grid only. It does not add observations
  or demonstrate physical continuity.
- The seafloor is a display constraint, not a bathymetric analysis. If a source cannot provide any usable profile, the page falls back to observed maximum depth. Partially missing bathymetry remains unknown: the bottom line and fill are interrupted, the interval is marked, and no bottom mask is applied there.
- A line that directly crosses the antimeridian (180°/−180°) uses a local planar
  approximation with continuous longitudes. Distances can be inaccurate for long
  sections or near the poles. Crossing behavior has been checked with synthetic
  examples but has not been globally validated with real-world data; check the
  geometry and data coverage before interpretation.
- Browser uploads are session-only and never modify reference datasets or persistent
  **User Excel data**.

Section input counts are interpolation candidates after section selection, split into reference and uploaded rows. Open **Section input and upload details** for filtered and eligible row counts. Uploaded points shown only as an overlay are not counted as interpolation inputs; the overlay status reports points included in the plot trace.

An applied A–B line is retained with all its vertices when switching to Coastline (offline). To replace it with a straight, manually editable A–B line, click **Switch to manual straight line**; its endpoints initialize the manual inputs.

Color minimum and maximum are numeric inputs with automatic initial values; maximum plotting depth can also be entered numerically. If the color bounds are reversed or equal, the automatic range is used until corrected.

In Figure controls, contour values are hidden on the Color plot and shown on the Line plot by default; each can be toggled separately. Contour interval 0 uses an automatic interval. A positive value sets the interval for both plots; excessively small intervals fall back to automatic with a warning. Labels use precision appropriate to the interval.
