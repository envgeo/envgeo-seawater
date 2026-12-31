# Update History

Detailed development log for recent EnvGeo-Seawater updates.

## Changes after the 1.3.6 release

These updates were made in the source after the 1.3.6 release. The Streamlit requirement below applies to the next version.

- Interactive 2D+ and Interactive 3D/4D prepare CSVs and plot or map HTML using the current view and settings. After changing the plot type, axes, colors, or filters, select **Prepare** and then download from the dialog. Custom 2D/2.5D downloads remain visible in that dialog after an axis change.
- Quick Visualizer and Vertical Section also prepare their supported CSV, HTML, and PNG exports before download. Vertical Section PNG exports preserve the figure's aspect ratio.
- To export CSV from tables on the interactive 2D and 3D pages, use the page's **Prepare** button. Table search, column visibility, and fullscreen remain available. Saving a prepared CSV or HTML leaves the download dialog open.
- Image filenames include a timestamp. A note below the interactive 2D and 3D plots explains that macOS Safari may omit points or lines from PNG exports of WebGL figures. If that happens with a 2D scatter plot of more than 1,000 points or with a 3D figure, try Chrome.
- **Report a bug** opens [GitHub Issues](https://github.com/envgeo/seawater_map/issues). The citation information includes the [version-specific DOI for 1.3.6](https://doi.org/10.5281/zenodo.25512099).
- The next version requires Streamlit 1.55.0 through 1.63.0. This source was verified with Python 3.10 and Streamlit 1.55.0, and with Python 3.12 and Streamlit 1.63.0.
- Added English and Japanese validation summaries and linked them from the reproducibility sections of both READMEs. The summaries identify the source revision tested, the checks performed, and the limits of the findings.
- Mapping excludes observations whose NASA GISS source notes contain the exact text `(X)` from contour interpolation by default, and retains the observations and their notes in scatter maps and CSVs. Contour CSVs record interpolation eligibility and exclusion reasons. Restoring an older settings JSON without this option reports that the default ON was applied.
- **Horizontal contours for open-ocean studies.** River, estuary, and meltwater observations can strongly influence contours offshore. A new optional filter uses NASA GISS `(L)` and corresponding CoralHydro2k notes to exclude those observations from interpolation. It starts off and preserves the original observations and notes in scatter maps and CSVs. In a global surface δ¹⁸O check, enabling the filter excluded 1,446 observations and changed the minimum from −10.843 to −0.458‰ off Peru and from −4.662 to −0.292‰ near the Río de la Plata. [Calculation notes and validation conditions](https://github.com/envgeo/seawater_map/blob/main/docs/Mapping_Contour_Method.md#environmental-note-filter-check).

- **Horizontal contours.** Mapping starts at 0–10 m, leaves unknown-depth observations out of contours, and averages values at identical coordinates only for interpolation. When linear interpolation cannot draw an area, the map shows observation points. Finite values outside the selected color range have a distinct colorbar indication. The optional land-crossing exclusion starts on and leaves a cell blank when the path to a contributing observation crosses the bundled coastline.
- **Mapping workflow.** Choose 50 or 100 color levels, toggle reference or uploaded markers independently, and set separate uploaded-observation bounds while retaining the data-source map extent. Observation tables, CSV preparation and the sampling-location map load on demand. CSVs distinguish filtering, drawing and interpolation and reflect the current selection after a data-source or filter change.
- **Vertical sections.** Linear interpolation is limited to the convex hull of the section observations. Smoothing preserves valid cells, and an available seafloor profile masks cells beneath it. Gaps within the hull can still be filled. Sections restored from legacy JSON use the current interpolation and masking behavior.
- **Filtering and settings.** Keep rows with unknown filter values by default or require known values for selected fields. The decision CSV records the outcome and reason. On supported pages, the settings sidebar groups upload and restore controls, and the same settings can be saved as JSON or TXT. An uploaded filename can be recorded as a note, and restoration matches the input data by content.
- **Interactive 2D+.** Custom scatter plots show the X, Y and color choices above the drawing area. PNG exports leave room for the colorbar label and for cropping the heading. The standard scatter plots omit an empty title.
- **Salinity–δ¹⁸O and T–S.** Salinity–δ¹⁸O reports the number of observations used in the fit and explains how missing colors affect the filtered fit. Representative T–S checks compare plotted coordinates and CSV eligibility with the underlying observations.
- **Data Overlap Check.** Provenance-based candidates are shown separately from the existing candidates. The table shows the matching evidence and missing fields. Candidate display leaves the original observations available.
- **Dataset additions.** Wakita’s **1,604** Tsugaru Strait ship-based records are available in Around Japan and Global. CISE-LOCEAN V6 contributes **15,566** records to Global. Wakita, M., Sasaki, K., Abe, H., and Okunishi, T. (2023). *Ship-based Time-series Data at the Tsugaru Strait*. JAMSTEC. [Dataset DOI 10.17596/0002745](https://doi.org/10.17596/0002745) · [waterisotopes-CISE-LOCEAN (2026), SEANOE, DOI 10.17882/71186](https://doi.org/10.17882/71186) The Global selection gives V6 priority in 27 reviewed correspondences with older CISE-LOCEAN records in CoralHydro2k. Data Overlap Check retains access to the records from both sources. The original sample IDs remain unconfirmed.

- **Contour ZIP export.** Mapping and Vertical Section Visualizer can save the figure, settings, grid and observation decisions together. The archive includes English and Japanese READMEs, and the ZIP controls link to the file guide.

## 1.3.6

- Added Excel sheet selection; the first sheet is read initially, and an empty or unreadable selection clears the previous upload.
- Quick Visualizer now focuses on uploaded data; comparisons with bundled datasets are available on the individual visualization pages. When the plot-candidate limit is exceeded, uploaded rows are sampled for figures while the filtered CSV retains all rows.
- Salinity–δ¹⁸O can include or exclude uploaded points from regression (on by default), and Mapping offers an optional positioned legend. Vertical Section upload interpolation remains on by default.
- Dataset selection and CSV distinguish EnvGeo Dataset, Around Japan and uploaded data.

### Recent changes and representative checks

- Interactive 2D+ figures start in Zoom mode. Select Box or Lasso in the toolbar to select points; editing a Box updates the selection, linked map and CSV. Downloaded plot HTML also starts in Zoom mode.
- Added settings JSON for Vertical Section, including filters, the applied section line or axis, figure settings, uploaded-data assignments and markers, and seafloor options. Inputs are checked before one-time restoration; original observation and bathymetry files are not included.
- Clarified how to select an uploaded bathymetry file for Vertical Section settings, and corrected guidance after removing and re-adding it. Unreadable files now show a message instead of stopping the page.
- Fixed Interactive 3D/4D settings JSON validation after the Interactive 2D+ settings format changed; existing 3D/4D files remain readable.
- Added editable numeric profile-mean color limits shared by the Depth Profile figure and map, saved in settings JSON. Reduced the numeric colorbar's size; version 1 settings remain readable with data-derived limits.
- Fixed Depth Profile PNG exports so colorbar labels, titles and legends are not cut off; preserve the requested figure canvas and add margins where needed. Added title space when compact figures would otherwise overlap the plot.
- Added editable color ranges to each Interactive 2D+ view, shared with its linked map and saved in settings JSON.
- Added a shared editable color range to Quick Visualizer figures and maps, including settings JSON save and restore.
- In Quick Visualizer, select `Depth_m` for the Z axis when depth becomes available unless the axis was manually chosen; automatically set Z reversal until it is manually changed. Restored JSON preserves its saved choices. Renamed the restore panel to “Restore Quick Vis. settings (JSON)” and clarified where to upload data.
- Added settings JSON for User Data Check & Quick Visualizer, including upload column assignments, filters, shared axes and colors, markers, and 2D/3D/map settings. Compatible uploaded data are checked before one-time restoration; original data and interactive camera/zoom are not stored. Clearing or changing an upload may reset column or figure settings and change effective filter ranges; restoring the saved settings requires reselecting the original data and JSON.
- Kept Quick Visualizer axis and color choices across reruns, and reorganized the figure-controls heading and spacing. Standardized the restore-panel labels for Interactive 2D+, 3D/4D, Salinity–δ¹⁸O and Depth Profile.
- Added settings JSON for the active Interactive 3D/4D view, including filters, axes, colors, map-depth display ranges, and uploaded-data column assignments and marker appearance. Compatible inputs are checked before one-time restoration; original data and interactive camera and map positions are not included.
- Improved Interactive 3D/4D restoration: reject figure depth ranges outside the available limits derived from the effective filter range before applying settings, avoid widget default/Session State warnings, and remove duplicate reselection guidance after a data-source change.
- Clarified in the Interactive 3D/4D manuals that the figure depth display range is saved when the Z axis is Depth_m, separately from the sidebar depth filter.
- Added settings JSON for the active Interactive 2D+ view, including filters, figure and linked-map settings, and uploaded-data column assignments and markers. Compatible inputs are checked before one-time restoration; original data and interactive selections are not included.
- Added guidance in Interactive 2D+ to check the dataset selection and filters when no uploaded rows remain but reference data are available.
- Fixed Custom Parameter Plot so a scatter plot with no valid axis pairs does not interrupt the sampling-location map, CSV or settings JSON when an uploaded column is used for color.
- Added settings JSON for Isotope & Hydrographic Mapping, including filters, map display and uploaded-data assignments and markers. Compatible inputs are checked before one-time restoration; contour grids are recalculated rather than stored, and original data are not included.
- Fixed Mapping settings restoration for regions crossing the antimeridian so the figure title and sampling-location map use the restored geographic preset. Clarified the notices after changing data sources or removing uploaded data, including how to reselect the JSON.
- Added settings JSON for Custom Parameter Plot, including data selection, filters, numeric columns, figure, regression and map settings, and uploaded-data mappings and markers. Input checks precede one-time automatic restoration; the original data are not included.
- Made uploaded-data quality tables on Salinity–δ¹⁸O, Mapping, T–S, Custom Parameter Plot, Depth Profile and Vertical Section handle mixed numeric and text identifiers safely. The conversion is limited to the displayed table; uploaded data and CSV exports retain their values.
- Added settings JSON for Salinity–δ¹⁸O Relationship, including filters, plot and regression settings and uploaded-data column mapping and marker style. Compatible settings are applied once after input checks; the original data are not included.
- Added `xlrd` to the standard dependencies so XLS files can be read alongside CSV and XLSX files.
- Standardized the salinity label as “Salinity” in T–S and Salinity–δ¹⁸O figure titles and horizontal axes.
- The T–S diagram currently offers density contour intervals of 0.2, 0.5, 1.0 or 2.0 kg m⁻³, or None; the default is 1.0 kg m⁻³.

- Added settings JSON for T–S diagrams, including filters, axes, colors, density contours, and uploaded-data column assignments and marker appearance. Compatible settings are restored automatically after input checks; original data are not included.
- T–S diagram and Depth Profile now prepare settings JSON in a download dialog before saving. Changing the bundled data source after restoration clears restored filters; select the JSON again to restore its saved selection.
- In Depth Profile, turning off inferred bundled profiles now enables unconnected points; the choice can be changed afterward, and settings JSON restores both saved choices. Invalid axis ranges show a warning while the map and downloads remain available; settings JSON uses default limits for invalid axes.
- Fixed Depth Profile display settings changing unexpectedly when switching datasets during initial rendering.
- Depth Profile restores compatible settings JSON automatically. Clearing restored filters also clears the selected JSON. Re-uploaded profile CSVs can retain their source and saved line groups without repeatedly adding metadata columns; reference CSV columns remain stable.
- Depth Profile now rejects invalid settings and stops automatic restoration when saved inputs or selected datasets are unavailable. The restore panel identifies the data selection, explains mismatches and upload-clearing steps, and makes clear when a rejected JSON leaves previously restored filters in place.
- Unreadable values in recognized numeric upload columns are flagged with their original values, and lowercase `year` and `day` are recognized. Re-uploaded rows remain visible when bundled-data overlap candidates are hidden.
- Vertical Section omits rows without valid coordinates from the section-selection map while retaining the uploaded data.

- Isolated static Matplotlib figures and serialized their page processing to prevent overlapping sessions from mixing figures or saved images. Representative simultaneous sessions and PNG exports were checked; concurrent users may wait for other static-figure pages to finish.
- Removed Integrated Visualizer's process-wide data-loader replacement. Correlation Overview no longer combines uploaded data; workflows with native upload support retain their existing behavior. A synthetic concurrent-session check verified that the shared loader is not replaced.

- Made Depth Profile's below-figure legend measurement compatible with canvases that do not provide a renderer. Checked the displayed figure and downloaded PNG with the legend below the plot.
- Removed the Vertical Section bathymetry widget's duplicate-default warning while preserving the GEBCO and 250 m defaults and restoring the selected source and fill limit after toggling seafloor display.

- Flag unreadable nonempty uploaded coordinates while preserving their original values in quality details, and flag numeric months and days outside their valid integer ranges. Invalid-month rows excluded by the shared filter can be inspected with their source and quality details and downloaded as CSV; blank coordinates retain their existing missing-value treatment.

- Clarified the required CSV format and warning for a possibly semicolon-delimited header; delimiters and decimal formats are not automatically converted. The upload panel explains that Date is not split into Year, Month and Day. When year values are unavailable, the shared filter shows an explanatory notice and five static-figure pages display `Y:Unknown`; representative synthetic cases were checked on screen.

- Excluded non-finite coordinates and values from Mapping contour interpolation and aligned plot-status CSV checks. Summary statistics now use finite values while retaining filtered input rows; a synthetic case was checked in the app and in a downloaded statistics report.
- Reorganized page-specific figure, map and section controls in the main page while keeping data upload and filtering in the sidebar. Updated the English and Japanese manuals and clarified the division of controls.
- Improved uploaded numeric-column selection and coloring in interactive views, with separate missing-color visibility for reference and uploaded data. Fixed-color points are not excluded solely for a missing color value. Clarified plotted and excluded counts and CSV status.
- Added the selectable **Extract sampling data from map** view and CSV export. Improved linked-map legends, missing-value markers, geographic extents and antimeridian handling. Upload geographic filtering can be disabled while other filters remain active.
- Refined Depth Profile grouping and display, including source-specific handling, configurable distance, and settings JSON export, review and restore. Grouping information and plot status are included in CSV exports. Inferred profiles and repeated observations require careful interpretation.
- Improved Vertical Section line selection, including antimeridian-crossing lines and retained intermediate vertices, and clarified interpolation inputs, missing bathymetry, extrapolation and exports. Removed the page's beta label while retaining scientific limitations in the documentation.
- Consolidated Quick Visualizer controls, clarified candidate counts and quality information, and added color-scale reversal. Updated Data Overlap Check criteria, eligible/excluded counts, candidate descriptions and session-only provisional decisions; recorded decisions do not change source data or the current display.
- Made interactive HTML exports responsive to browser size and added local timestamps to filenames. Two-dimensional exports preserve the saved figure's aspect ratio; 3D exports use the available browser area.
- Checked representative plots, maps, CSV and HTML exports using synthetic and bundled data. The user also confirmed selected layouts and resized and color-reversed HTML exports. These checks do not cover all datasets, settings or devices.
- Remaining work includes interactive selection display and cross-browser checks with uploads, large-data performance, resumable overlap decisions, page-wide settings JSON, and review of colormap reversal on other pages.

- Enabled uploaded numeric columns as Custom 2D/2.5D X/Y axes, retaining original values in selected-data exports.

- Interactive 2Dplus Custom selected-data table and CSV now retain original uploaded columns.

- Matched Interactive 2Dplus Plot type and Figure controls styling and placed the controls below the selected plot heading.

- Added optional depth, salinity, temperature, δ18O and δD upload column mappings to Interactive 2Dplus; original columns are retained.

- Clarified the Japanese font dependency in the environment checker and report a usable local fallback when it is the only missing dependency.

- Updated the local environment checker to assess Python version without relying on Anaconda environment names and aligned its required package list with runtime dependencies.

- Removed the beta label from Vertical Section and updated its current manuals, including antimeridian and uploaded-data behavior. Scientific limitations remain documented.

- Preserve the Mapping missing-upload-point visibility setting when switching map regions.

- Added the sidebar upload settings hint to Mapping when data is uploaded.

- Aligned plot counts, upload breakdown, and quality-check placement across Salinity–δ¹⁸O and Mapping.

- Aligned Mapping plotted counts and CSV flags with coordinates, display extent, and uploaded marker settings.

- Added geographic tick count and font size controls for Mapping scatter and contour figures.

- Default Mapping upload-only color ranges to the actual data minimum and maximum, except for constant values.

- Adapt Mapping upload-only color input precision and step to narrow value ranges.

- Display the original uploaded column name in the Mapping missing-value legend.

- Aligned Mapping CSV headings, filter details, and sampling-map controls with the Salinity–δ¹⁸O page.

- Moved Mapping plot counts and exclusion details above the map section.

- Moved the Mapping upload quality check above the map heading.

- Added upload-only numeric-column coloring to Mapping scatter and sampling-location maps, with reference points in a fixed color.

- Placed the Mapping Colors heading above both the mapped parameter and colormap.

- Matched the Salinity–δ¹⁸O figure-control heading weight to Mapping.

- Standardized the font weight of headings in Mapping static map controls.

- Moved the Mapping parameter selector into the static map controls, beside the color settings.

- Placed Mapping map type beside map center at the top of the static map controls.

- Show Mapping upload-specific settings only when data has been uploaded.

- Matched the Mapping map-center heading font size and weight to the Colors heading.
- Standardized the Mapping map-center label and added help explaining its effect.
- Added a title visibility toggle to Mapping static maps, enabled by default.
- Close Mapping land-mask shapefile handles after loading, including on errors.
- Arranged related Mapping extent and colorbar settings in two columns.
- Added numeric colorbar length and thickness controls in Mapping and set both EnvGeo and Japan-region default lengths to 50.
- Replaced Mapping color-range slider with numeric minimum and maximum inputs.
- Placed Mapping map-center controls first and grouped colormap and color-range settings.
- Highlighted the Mapping static-map controls and grouped their settings under headings.
- Moved Mapping static-map controls and isotope label style into a popover above the figure.
- Adjusted Salinity–δ¹⁸O figure margins and wrapped titles and regression notes for small figures.
- Arranged Salinity–δ¹⁸O figure visibility controls in two rows.
- Added independent visibility controls for regression lines and equation statistics on Salinity–δ¹⁸O.
- Added an option to show or hide Salinity–δ¹⁸O figure titles (shown by default).
- Moved Salinity–δ¹⁸O regression equations and statistics below the plot to avoid covering data points.
- Allowed an uploaded depth column with a nonstandard name to be mapped in Salinity–δ¹⁸O.
- Clarified how to select an uploaded column for color mapping in Salinity–δ¹⁸O.
- Kept the Salinity–δ¹⁸O map colorbar for upload-only columns inside the map.
- Fixed missing Japanese characters in figure titles combining Japanese column names with VSMOW subscripts.
- Prevented duplicate uploaded location markers in Mapping, T–S, Depth Profile, and Vertical Section views.
- Prevented uploaded locations from being drawn twice on the Salinity–δ¹⁸O map.
- Restored source-specific default axis ranges when changing the Salinity–δ¹⁸O data source.
- Combined the automatic-update and scrolling hints in the Salinity–δ¹⁸O figure controls.
- Moved the Salinity–δ¹⁸O figure heading below plot counts and above its controls.
- Added a page heading above the downloadable Salinity–δ¹⁸O figure and removed the divider above its sampling map.
- Added subscripted VSMOW to isotope colorbars on the Salinity–δ¹⁸O figure; map labels remain compact.
- Added subscripted VSMOW to the standard isotope labels in Custom Parameter Plot.
- Extended isotope label style choices to mapping, profile, custom, interactive, and section views.
- Displayed VSMOW as a subscript on the Salinity–δ¹⁸O figure axis.
- Salinity–δ¹⁸O offers selectable isotope label styles for the figure and map without changing numerical values.
- Added Japanese font fallback for labels and exports on pages with static figures.
- Added EnvGeo shallow depth to the shared colormap choices for any color variable on supported pages.
- Labeled the Salinity–δ¹⁸O filtered-data statistics section with its CSV download option.
- Added an independently selectable EnvGeo shallow-depth palette to Salinity–δ¹⁸O.
- Added a shared Colormap selector for the Salinity–δ¹⁸O plot and map.
- Salinity–δ¹⁸O supports color mapping by a selected uploaded numeric column while retaining reference points in a fixed color.
- Added a red sidebar-settings hint below Figure controls for uploaded data on the Salinity–δ¹⁸O page.
- The Salinity–δ¹⁸O sampling map now follows the figure's color parameter and range.
- Added a heading for the Salinity–δ¹⁸O filtered data tables and CSV downloads.
- Removed the redundant caption describing the locations of the figure and map controls.
- Improved the Salinity–δ¹⁸O sampling map's initial view for locations spanning the antimeridian.
- Grouped Salinity–δ¹⁸O figure settings under clear headings.
- Salinity–δ¹⁸O color ranges can now be entered using minimum and maximum values.
- Color-range input precision follows the selected variable: integer year/month, one decimal for depth, and two decimals for other variables.
- Moved Salinity–δ¹⁸O color settings above marker appearance controls.
- Mapping reports missing or invalid coordinates separately from missing mapped values when uploaded points are excluded.
- Normalize alternate uploaded longitude conventions for filtering and mapping while retaining original values.
- Added a click-to-open hint to the Salinity–δ¹⁸O map controls.

### Salinity axis labels

- Salinity axis labels now use decimal precision appropriate to the selected tick spacing.
- δ¹⁸O axis labels also adapt their decimal precision while retaining positive signs.



### Regression counts

- Hide the missing-color setting and explanation when Single color is selected.
- Placed the missing-color upload switch below Color parameter and explained its effect on regression N.
- The filtered regression now includes visible uploaded fallback markers and excludes hidden points, consistently with the plotted-row counts and CSV flags.
- Labeled RMSE and R² with the corresponding regression datasets instead of internal abbreviations.

- Clarified the background and filtered regression labels, including whether uploaded rows contribute to the filtered fit.

- Corrected Salinity–δ¹⁸O regression N labels to reflect the actual rows used in each fit.


### Interactive user data

- Preserved reference marker appearance when uploads are emphasized in interactive 2D/3D; adjusted upload defaults to size 50 / outline 1.00 for 2D and size 10 / outline 0.01 for 3D/4D.

- Added reference-style switches for uploaded data in the mapping, profile, section, and static scatter pages.

- Added a reference-style toggle for uploaded points in interactive 2D and 3D/4D.

- Added upload marker controls for shape, size, opacity, outline, and fixed or shared-colorbar color in interactive 2D and 3D/4D plots.
- Added session uploads and shared filtering to the interactive 2D and 3D/4D pages, with separate filtered reference and upload CSV downloads.

### Vertical section exports

- Export filtered reference and uploaded data separately, with section-plot status and reasons.

### Mapping exports

- Separated filtered reference and uploaded exports and added static-map plot status.

### Depth profile exports

- Separated filtered reference and uploaded data exports and added plot status and exclusion reasons.

### T–S and custom plot exports

- Separated filtered reference and uploaded data exports and added plot status and missing-input reasons.

### Salinity–δ¹⁸O filtered data

- Download filtered reference and uploaded data separately, with scatter-plot status and exclusion reasons.

### Lower-barrier feedback and contribution guidance

- Rewrote the bilingual contribution guidance so that users can share a short
  question, observation, usability concern, documentation improvement, or
  workflow idea without writing code, knowing Git, preparing a complete
  proposal, or opening a pull request.
- Clarified the optional information that helps reproduce a problem and the
  safeguards for unpublished, restricted, personal, or otherwise non-public
  uploaded data.

## v1.3.5 (2026-10-17)

The entries below define stable v1.3.5. CI and the wheel build passed; the
GitHub Release and matching Zenodo archive are public at
<https://doi.org/10.5281/zenodo.23428743>.

### Custom Parameter Plot location map (2026-10-15)

- Repositioned the development-only Integrated Visualizer beta as a permanent
  development workspace for testing existing-page workflows with session-only
  uploads. Its duplicate Shared-filter beta is now an opt-in legacy
  compatibility check; the public User Data Check & Quick Visualizer remains
  the normal route for upload validation, combined filtering, and quick
  2D–4D exploration.
- Removed internal overlap-provenance identifiers from Custom Parameter Plot
  and User Data Check & Quick Visualizer axes, preview tables, and
  user-facing downloads. They remain available only to the reversible
  overlap-candidate display screen.
- Restored mouse-wheel zoom and the Plotly navigation toolbar for the
  development-only Integrated Visualizer beta shared-filter map. This change
  is limited to the development page and is not part of the stable release.
- Fixed the development-only Integrated Visualizer beta shared-filter map so
  valid uploaded values receive the selected colourscale explicitly rather
  than relying on a Plotly Mapbox colour-axis inheritance that could render
  them black. Rows genuinely lacking the selected colour value keep the
  configured fixed marker colour.
- Fixed the upload-only Sampling Location Map so each uploaded row is drawn
  once with the configured foreground style. When the uploaded overlay shares
  the selected colour parameter, it owns the colourbar if no reference trace
  is present.
- Added a Sampling Location Map below Custom Parameter Plot. It maps the
  currently filtered reference and session-uploaded rows with valid coordinates,
  optionally sharing its selected colour parameter and range.
  The map is a location overview only; it does not interpolate values or alter
  source data.
- Fixed browser uploads whose source table already contains a `Dataset` column.
  They are now always categorised as `Uploaded data` for shared filtering and
  foreground rendering; the original values are retained as `Uploaded source
  Dataset`. This prevents uploads from being mistaken for bundled records.
- Improved Custom Parameter Plot upload feedback and control persistence.
  The page now reports valid uploaded-row counts for the selected X/Y (and
  size, when used) parameters, making a missing measurement column distinct
  from a rendering problem. Compatible X/Y, colour, and size selections remain
  unchanged when `Select sub-dataset` is applied; a control falls back only
  when its parameter is no longer available. Duplicate selected parameter
  names are also handled safely in exported display tables.

### Defer static map-projection selector (2026-10-13)

- Withdrew the experimental static Cartopy projection selector from the Mapping
  page after Streamlit Community Cloud became unstable during repeated global
  rendering. The established Plate Carrée Mapping workflow remains unchanged.
  Projection choices will be reconsidered after a separate Cloud-safe design
  and reproducible resource testing are available.

### Workflow positioning and local-use clarification (2026-10-10)

- Clarified the project positioning in the bilingual README, overview manuals,
  and paper draft. EnvGeo-Seawater complements general-purpose oceanographic
  visualization by focusing on seawater-isotope datasets, source provenance,
  citation-aware filtering, overlap-candidate screening, and figure generation
  across EnvGeo, regional, global, and session-only uploaded data.
- Documented the boundary of local use: after installation, bundled-data
  loading, filtering, analysis, and figure generation do not rely on a hosted
  EnvGeo-Seawater service. Online basemap tiles and external links remain
  network-dependent.

### Overlap-audit scope alignment (2026-10-07)

- Confirmed the release scope of the overlap workflow: it provides read-only
  Strong/Review candidate screening, source-row inspection, audit exports, and
  reversible display sensitivity screens. It does not modify source workbooks
  or require users to record a decision for every candidate.
- Recorded limited visual checks of bundled-data candidates in a non-public
  working note. These checks support the usefulness of the audit screen but do
  not create a confirmed-duplicate manifest or permanent exclusion rule.
- Aligned the manual wording with this boundary. Persistent review decisions
  and permanent exclusions remain outside the v1.3.5 workflow and will be
  considered only if a scientific use case requires them.

### Overlap-audit refinement and user documentation (2026-10-06)

- Grouped the two supporting pages in the Streamlit sidebar as **[Utils]**:
  User Data Check & Quick Visualizer and Data Overlap Check. Their page titles
  and functions are unchanged.
- Added a bilingual **Data Overlap Check** manual and documented the shared
  source-reference filter. The audit page retains original source workbooks
  and never removes observations.
- Added an explicit provisional subset of Strong candidates: all compared
  values must be compatible with decimal precision inferred from imported
  numeric values, and a deterministic one-to-one pairing prevents a source
  row from being linked to multiple records in the same year-month group.
  This exported list is for source review; it is not a confirmed-duplicate or
  exclusion list.
- Added an opt-in, reversible duplicate-display screen to the common sidebar.
  It calculates only when selected, retains all records by default, and can
  hide either the one-to-one rounding-compatible subset (recommended) or the
  broader Strong screen for sensitivity checks. It never edits bundled
  workbooks, source values, or session-only uploaded data.
- Documented the current adjustable provisional defaults: Strong requires
  latitude/longitude ≤0.1°, depth ≤5 m, salinity ≤0.1, and δ18O ≤0.1‰;
  Review uses ≤0.2°, ≤10 m, ≤0.2, and ≤0.2‰. These are screening criteria,
  not universal measurement-error thresholds.
- Recorded a post-stabilization plan to split the growing shared utility
  module by responsibility without changing public application behavior.

### CoralHydro2k citation-helper update (2026-10-06)

- Completed the project-added compact `reference` field for all 18,598
  CoralHydro2k records. The 3,258 previously blank labels were filled only
  from retained `Dataset citation` metadata using seven reviewed source-level
  mappings; observation values and full source/provenance fields were not
  changed.
- Versioned the edited source-preserving workbook as
  `71_GLOBAL_Atwood_et_al_2026_v02.xlsx` and updated the application asset
  path, overlap-check catalogue, bilingual provenance records, and current
  checksum record. The v02 workbook is synchronized with the current
  development, test2, and stable release-candidate repositories.
- Added the shared **Reference / Citation** sidebar filter above **Area /
  Transect**. All bundled seawater rows have a source-reference label.
  Browser-uploaded rows without an optional reference field receive the
  display-only fallback label `No reference recorded`, so they remain usable
  with the shared filter.

### Cross-dataset overlap screening (2026-10-05)

- Recorded a read-only initial overlap screen for the bundled NASA GISS,
  PAGES CoralHydro2k, and Around Japan collections. It found 4,068 NASA–Coral
  candidate pairs at a review threshold (2,463 at a stricter threshold), and
  139 strict Around Japan–NASA candidate pairs involving 131 rows principally
  labelled `Yamamoto et al. (2001)` / `PI=KAWAI`.
- Clarified that candidate-pair counts are not confirmed unique duplicate
  observations and that v1.3.4 removes no source records. This preliminary
  screen was superseded by the later public audit page and its documented
  Strong/Review criteria.
- The early prototype used a distance-based candidate table. Before the public
  audit page was adopted, it was replaced by separately inspectable latitude
  and longitude differences, matching valid year/month, and explicit depth,
  salinity, and δ18O thresholds.

### Python 3.13 conditional-support clarification (2026-10-10)

- Recorded a Python 3.13 installation failure on an Apple Silicon M1 MacBook
  Air: the pinned `numpy==1.26.4` fell back to a source build, but no native C
  compiler was available. This is distinct from the successful MacStudio
  installation record and is not a Cartopy failure.
- Revised the English and Japanese README files, overview manuals, migration
  record, runtime-dependency comments, and paper draft. CI remains Python
  3.10 and 3.12; Python 3.12 is the recommended local-installation environment;
  Python 3.13 is conditionally supported with Apple's Command Line Tools or an
  equivalent native build toolchain; Python 3.14 remains unsupported.

### Installation documentation update (2026-10-04)

- Added a bilingual **Cite** tab next to About in Home. It provides the fixed
  v1.3.4 software citation and explains that each dataset used in an analysis,
  figure, table, or presentation must also be cited from its original provider
  record.
- Reclassified Isotope & Hydrographic Mapping and the Temperature–Salinity
  Diagram under analysis and figure generation, rather than interactive
  exploration, in the English and Japanese online-manual navigation.
- Updated the English and Japanese README files, overview manuals, and runtime
  dependency comments to make `python -m pip install envgeo-seawater` the
  standard installation path. The Apple Silicon Conda procedure is now a
  fallback only for a PyProj or Cartopy installation failure.
- Recorded Apple Silicon MacStudio clean-environment checks: Python 3.10–3.13
  installed the published v1.3.4 package and started its launcher. Python 3.13
  builds the pinned NumPy and PyProj from source, so installation can take
  several minutes. Python 3.14 remains unsupported by the v1.3.4 fixed
  dependencies.
- This is a documentation and verification-record update only. It does not
  replace the immutable v1.3.4 tag, PyPI artifacts, GitHub Release, or Zenodo
  archive.

## Version 1.3.4 — Stable release (2026-10-03)

- Released the reviewed stable commit `948b384` as Git tag `v1.3.4` and as the
  GitHub Release **EnvGeo-Seawater v1.3.4**.
- Published the installable package `envgeo-seawater` 1.3.4 on
  [PyPI](https://pypi.org/project/envgeo-seawater/1.3.4/) after a separate
  [TestPyPI](https://test.pypi.org/project/envgeo-seawater/1.3.4/) check.
  Both the wheel and source distribution passed `twine check`.
- Repeated installation from the public PyPI index on a clean Apple Silicon
  macOS Conda Python 3.12 environment. After installing the documented
  conda-forge geospatial prerequisites, `pip check` passed and
  `envgeo-seawater` started successfully.
- Archived the GitHub Release in Zenodo as
  [record 23117784](https://zenodo.org/records/23117784). Cite the fixed
  version DOI, <https://doi.org/10.5281/zenodo.23117784>, for work using
  v1.3.4. The all-versions concept DOI is
  <https://doi.org/10.5281/zenodo.23117783>.

### Release-preparation history
- Defined the stable public scope as the 10 Seawater pages in `seawater_map`.
  Development Pages 90 and 91, and local diagnostic Page 99, are excluded from
  the stable release, GitHub Release, and Zenodo archive.
- Retained every current `dataset/*.xlsx` workbook as a cited scholarly-use
  reference collection. Provenance, source citations, and documented
  application-side transformations remain part of the release record; the
  package decision did not alter workbook observations.
- Renamed the geospatial-resource directory from `data_beta/` to
  `bathymetry/`. The bundled derived GEBCO grid remains available for the
  Vertical Section workflow; its development generator remains outside the
  wheel.
- Updated public Home text, English/Japanese manuals, dataset guidance,
  release checks, and code comments. Browser uploads remain session-only, and
  the bundled User Excel workbook remains a zero-row public sample.
- Published bilingual, figure-supported user guides through GitHub Pages at
  <https://envgeo.github.io/seawater_map/>. Home now links directly to the
  detailed guides from the Manual and Japanese tabs while retaining its short
  in-app guide.

### Historical preparation notes

- Home content: clarified the stable public scope, browser-upload boundary,
  citation guidance, and the distinction between the short Home guide and the
  page-by-page English/Japanese manuals. Removed obsolete browser and
  concurrency notices from the Japanese overview.

- Release preparation: established 1.3.4 as the release-candidate version.
  Python 3.10 and 3.12 CI both build and validate an isolated wheel, with a
  separate artifact retained for each Python version. The planned stable
  release is `seawater_map`; Pages 90 and 91 remain development-only.

- Distribution documentation: confirmed the selected scholarly-use package
  scope includes every current `dataset/*.xlsx` workbook. Source citations,
  access/provenance records, and documented schema or display transformations
  remain attached to the collection; inclusion does not claim ownership of
  third-party records. No workbook data were changed for this decision.

- Cleanup: removed the unused `outputs/` directory, which contained only two
  discarded user-workbook draft exports and Finder metadata.

- Documentation cleanup: removed the superseded root-level offline-map sprint
  report (2026-09-23). Current offline and degraded-network behavior is
  maintained solely in `docs/offline_operation_log.md` and its Japanese
  counterpart; Git history retains the implementation-era record.

- Completed distribution-foundation Sprint 2D as a documentation-only design
  review. Applied six Codex-confirmed corrections to the audit report:
  (1) test result is 403 passed, 1 existing pytest deprecation warning, not a
  skip; (2) `ENVGEO_OFFLINE` covers two separate concerns — explicit offline
  launch (future feature) and test network isolation (separate, already
  resolved via monkeypatch; `ENVGEO_OFFLINE` is not a test-fix tool);
  (3) `home.py` `resolve_path()` delegates to `envgeo_assets.asset_path()`,
  and `BASE_DIR` is an auxiliary base for relative image resolution in Home's
  Markdown display, used in both `render_markdown_file()` and direct
  `render_markdown_streamlit(..., base_dir=BASE_DIR)` calls for the English
  and Japanese README — not a parallel asset loader;
  (4) `--no-binary :all:` selects source distribution, not zip-import;
  `importlib.resources` migration condition is non-filesystem loaders,
  zipapp, or embedded distribution, not standard pip install; (5) `open_asset()`
  is not added; (6) `data_beta/make_lightweight_gebco.py` is recorded as a
  Sprint 3 package-data allowlist audit item. Confirmed ten Sprint 2D design
  decisions in the bilingual distribution plan: standard pip/wheel distribution
  with real files, `asset_path()` maintained, no `importlib.resources`
  migration or `open_asset()`, Cartopy/GEBCO consumers keep real `Path` objects,
  `BASE_DIR` role clarified, no persistent OS cache this sprint, explicit offline
  launch deferred, GEBCO stays bundled, `envgeo-utils`/Earthquake/`src/` move
  deferred, Sprint 3 to address dependency truth, clean install, and
  package-data allowlist. No code, tests, configuration, dataset, or bundled
  asset was changed.

- Completed the local Sprint 2B–2C wheel proof without moving `home.py`,
  `pages/`, or bundled assets. Added minimal experimental build metadata, an
  installed `envgeo-seawater` launcher, focused packaging tests, and a
  bilingual proof report. A Python 3.12 wheel installed outside the checkout,
  included all 12 public pages and representative assets, excluded the local
  environment-check page and generated files, passed Home/Page 34 read-only
  installation checks, and started a healthy Streamlit server. Full suite:
  **403 passed, 1 existing pytest deprecation warning**. This remains a local
  proof; dependency ownership, Cloud configuration, resource/cache APIs, and
  release packaging are unchanged.

- Completed distribution-foundation Sprint 2A as a documentation-only design
  gate. The bilingual plan now keeps the existing `home.py` plus sibling
  `pages/` layout, preserves `asset_path()` during the initial wheel proof,
  keeps GEBCO bundled, and defers `src/` migration, dependency-source changes,
  OS cache/offline implementation, and shared `envgeo-utils` extraction. It
  also defines the scope and acceptance gates for a local, non-release wheel
  proof in Sprints 2B–2C. No code, dataset, Cloud configuration, or bundled
  asset was changed.

- Added bilingual external-dataset workbook notes
  (`docs/external_dataset_workbook_notes*.md`). They record current,
  verifiable workbook facts without claiming a complete raw-source diff:
  citations, access dates, worksheet/row counts, and the NASA convention that
  all rows use `Transect = Nasa_database` solely for application sub-dataset
  selection. The notes do not contain private correspondence.
- Updated those notes after comparing the supplied local source snapshots.
  NASA's 25,514 source records are value-equivalent after common-schema header
  mapping; only application fields, `Transect = Nasa_database`, and one manual
  QC note are added. PAGES retains all 18,598 source rows and maps all 50
  source columns; it adds common-schema fields and a short `reference` field.
  That field is an author-and-year form extracted from `Publication citation`:
  a project-side Python transformation creates `Surname (year)` or `Surname et
  al. (year)` (intermediate field name `reference_short`), while the full
  source citation remains in `reference_full`.
  The comparison also documents date-formatted metadata stored as Excel serial
  values (5,969 analysis-date cells and 9 station cells), without modifying
  either workbook.

- Added a bilingual, evidence-focused dataset redistribution audit
  (`docs/dataset_redistribution_audit*.md`). It separates confirmed terms for
  the public template/geospatial assets from third-party `dataset/` workbooks
  whose redistribution evidence requires clear provenance. It records the
  source, version, transformation, and citation fields to preserve in any
  full-data package, and notes that NASA GISS temperature metadata
  cannot support a blanket T–S Stage 2 TEOS-10 conversion.
- Corrected that audit and the provenance inventory to point to the already
  recorded source metadata: NASA GISS v1.22 URLs/citation/access date
  (2026-03-01) in `NASA_references.md`, and PAGES/NCEI study URL,
  DOI/citation/access date (2026-03-16) in `CoralHydro2_references.md`.
  The remaining gap is redistribution terms and transformation evidence, not
  a missing source or access-date record.
- Completed an official terms review. The NASA GISS page permits download for
  one's own research and requests citation, but provides no redistribution
  licence and includes some originator-permission unpublished data. NCEI's
  policy distinguishes federally produced public-domain data from non-federal
  deposits whose creators may retain rights; the CC BY 4.0 on the Atwood et al.
  article does not automatically license the NCEI dataset. The bilingual audit
  records these evidence-based boundaries. Project policy is now explicit:
  retain the cited scholarly-use distribution and provenance records, and make
  no additional provider enquiry before release or publication.
  Reassess only for an explicit restriction, reviewer concern, or
  rights-holder request.
- Corrected the handling note: the project workbooks do contain project-side
  changes, so they must not be described as unmodified. The known NASA
  convention is `Transect = Nasa_database` for every NASA row because the
  source has no application-usable transect metadata; this is an application
  grouping label, not a source-supplied oceanographic transect. A concise
  source-to-workbook change record remains a future documentation task.

- Archived the unused source-only workbook
  `dataset/d18O_upload_data_tmp_seawater.xlsx` to
  `../過去のパーツ/`. It had no code, test, document, or public-clone
  reference. The workbook was moved rather than deleted; `dataset/` data still
  require a dedicated review before any other change.

- Corrected the English and Japanese geospatial-asset records to match the
  bundled files and official GEBCO terms: actual coastline filenames/columns,
  the ~13 MB derived GEBCO file, its `scipy.io.netcdf_file()` loader, the full
  GEBCO 2025 DOI, public-domain status, attribution, and non-navigation
  disclaimer.
- Added a bilingual working provenance inventory
  (`docs/provenance_inventory*.md`). It explicitly distinguishes assets with a
  known redistribution direction from `dataset/` workbooks that still require
  file-level source, version, transformation, and reuse evidence before any
  full-data package or wheel can be claimed.

- Added bilingual concise code guides (`docs/code_guide.md` and
  `docs/code_guide_Japanese.md`) covering the role and safety boundary of
  core modules, page scripts, resource directories, tests, and documentation.
  Added a Japanese purpose/boundary note to `envgeo_assets.py`. Longer
  explanations remain in `docs/` rather than duplicating every source line as
  comments.

- Hardened `envgeo_assets.asset_path()` to reject Windows-format absolute paths
  on any OS: `C:/...`, `C:\\...` (drive + root), and `\\\\server\\share\\...` / `//server/share/...`
  (UNC) now raise `ValueError('absolute')` regardless of the running OS.
  Uses `pathlib.PureWindowsPath.is_absolute()` alongside `os.path.isabs()`.
  Drive-relative paths such as `C:relative` are not rejected (per design).
- Improved `test_result_is_under_app_root` to use `Path.relative_to()` instead
  of `str.startswith()` — semantically correct and immune to prefix collisions.
- Added regression tests: `test_rejects_windows_drive_forward_slash`,
  `test_rejects_windows_drive_backslash`, `test_rejects_unc_backslash`, and
  `test_allows_drive_relative_path`. Test count raised from 21 to **25 passed**.

- Added `envgeo_assets.py` — a small, CWD-independent asset resolver (Sprint 1
  of the distribution-foundation plan). `application_root()` anchors to this
  module's own location; `asset_path(*parts, required=True)` returns an absolute
  ``Path`` relative to that root, rejects absolute inputs and ``..`` traversal,
  and raises ``FileNotFoundError`` with a descriptive message for missing required
  assets. No directories were moved and no packaging configuration was added in
  this sprint.
- Migrated the following direct or CWD-relative paths to `envgeo_assets.asset_path()`:
  `envgeo_utils.py`: `DEFAULT_LOCAL_USER_DATA_PATH`, `dataset/*.xlsx` (5 files),
  coastline CSV lookup in `load_coastline_data()`, and the Page 01 cruise-track
  GIF; `home.py`: `resolve_path()` now delegates to `asset_path(required=False)`,
  covering the home video and all text/manual files; `pages/32`: `_NE50M_LAND_DIR`;
  `pages/53`: `DEFAULT_GEBCO_PATH`; `pages/80`: cruise-track GIF.
- Added `test/test_envgeo_assets.py`: initial coverage of root detection,
  CWD-independence for representative assets (coastline CSVs, Natural Earth
  shapefile, user-data sample, cruise-track GIF, GEBCO absent-ok), and rejection
  of absolute paths and ``..`` traversal. The later cross-platform security
  additions above expanded this file to **25 passing tests** against the source
  checkout.
- Not implemented in this sprint: `importlib.resources` / package-data lookup,
  `pyproject.toml`, OS user-cache directory, physical relocation of `coastline/`,
  `data_beta/`, or `dataset/`. These are deferred to Sprint 2 (resolver proof)
  and Sprint 3 (package skeleton) per the design record.
- Verified the complete suite in the supported Python 3.12 / Streamlit 1.63 /
  Plotly 5.24 environment after the cross-platform path-security patch:
  **397 passed, 1 existing pytest deprecation warning**. The warning is the
  existing class-scoped fixture warning in `test/test_self_contained_html.py`,
  not an asset-resolver failure.

- Added a bilingual distribution-foundation audit and staged design record
  (`docs/distribution_foundation_audit_and_plan*.md`). It establishes an
  asset resolver and source-checkout compatibility as prerequisites for a
  future `pyproject.toml` / `pip install git+...` workflow, rather than
  extracting a cross-application core first.
- Rechecked official GEBCO terms: the GEBCO Grid is public domain and permits
  distribution and commercial use with attribution and the stated disclaimer.
  The obsolete non-commercial wording in `docs/geospatial_assets.md` is now a
  documented correction for the next documentation-maintenance sprint.

- Fixed pandas future-compatibility handling for the tracked, zero-value
  `local_data/user_data.xlsx` sample. Empty or all-NA local user tables are
  now read but excluded from the reference-data concatenation, because they
  contribute no observations. Non-empty local user tables continue to load as
  `User Excel data`.
- Added a regression test confirming that an empty configured user workbook
  neither adds user rows nor emits a pandas `FutureWarning` while loading the
  global reference dataset.
- The separate upload-overlay edge cases that can still exercise pandas
  all-NA concatenation warnings remain a future compatibility maintenance item;
  they are unrelated to the public local-user sample workflow.

- Clarified that `local_data/user_data.xlsx` is a tracked zero-value public
  sample. It may be edited for local researcher use, or an external file may be
  selected with `ENVGEO_LOCAL_USER_DATA_PATH`; restore the zero-value sample
  before committing or synchronizing a public copy.
- Added English and Japanese citation, license, and release-preparation
  checklists.

## 1.3.3 - 2026-09-23

### Release summary

- Added safe degraded-network map behaviour: Plotly maps retain a bundled
  coastline overlay, and `Coastline (offline)` provides a tile-free local map.
- Bundled Natural Earth 50m land polygons for page 32 static Cartopy maps so
  correct land masking does not require a first-run external download.
- Made interactive HTML downloads self-contained on pages 03, 04, and 05.
  Saved figures embed Plotly.js and retain zoom, the mode bar, and responsive
  sizing; online basemap tiles remain external assets.
- Completed the persistent local `User Excel data` workflow, while browser
  uploads remain session-only, and clarified data origin in Quick Visualizer.
- Retained Vertical Section as a beta workflow with its scientific and
  offline-input limitations documented separately.
- Hardened uploaded-data-only workflows in pages 31, 34, and 37: single-value
  coordinate filters no longer crash, invalid coordinates degrade safely, and
  a valid uploaded location can render a map without reference rows.
- Verified the full suite in the supported Python 3.12 / Streamlit 1.63 /
  Plotly 5.24 environment: **302 passed**. One pytest deprecation warning is
  recorded for future fixture cleanup; it does not indicate an app failure.

### T-S Density Contours Stage 1 (2026-09-24)

- Renamed internal variable `sigma_theta` to `sigma0_approx` in
  `pages/34_T-S_diagram.py` to reflect that the quantity is an approximate
  σ0 value, not σθ.
- Changed the density-contour grid from data-extrema ±5 to the displayed
  axis range (`lim_min_X/max_X`, `lim_min_Y/max_Y`) so contours are always
  bounded by the selected salinity and temperature axes.
- Added domain clipping: the contour grid is clipped to the quality-checked
  valid input range (Salinity 0–50; Temperature −5–45 °C), so negative salinity
  values selectable on the Global axis are never passed to `gsw.sigma0`.
- Added **Density contour interval (approx. σ0)** selectbox inside Figure controls
  (options: 0.2, 0.5, 1.0 kg m⁻³; default 0.5 kg m⁻³). Replaced the previous
  `levels=50` fixed level count with an explicit contour-value array derived from
  the selected interval. Degenerate ranges or missing valid values are handled
  safely without raising an exception.
- Added an inline `st.caption` below the T-S figure stating the contours are
  approximate σ0 reference contours (Practical Salinity ≈ Absolute Salinity;
  in-situ temperature ≈ Conservative Temperature) and not pointwise sample density.
- Updated README.md and README_Japanese.md: replaced σθ with σ0 approximation wording.
- Updated English and Japanese T-S manuals: added contour interval to Main Controls;
  corrected approximation note to state differences vary by source, location, and
  depth (removed earlier audit-specific 0.4 kg m⁻³ figure).
- Added focused test `test/test_ts_density_contour.py` verifying axis-limit
  grid bounds, domain clipping, absence of `levels=50`, contour interval options
  and default, explicit level generation, and approximation wording.
- Stage 2 (TEOS-10 data transformation) and Stage 3 (SA–CT mode) remain
  pending; design record: `docs/ts_density_contour_review_and_plan.md`.

### Approximate σ0 Reference Contour Overlay — Page 03 Pilot (2026-09-24)

- Finalized the pilot after manual review: the default interval is **1.0 kg
  m⁻³** (0.2 and 0.5 remain available), and **Show density contours** hides
  the reference layer without changing the plotted points.
- Plotly derives contour-line colors from `colorscale` when
  `contours.coloring="lines"`; the pilot therefore uses a fixed translucent
  grey colorscale rather than `line.color`. Contour-value labels remain shown
  in subdued grey at the user's request.
- Moved the approximation note to immediately below the T-S figure and before
  the interactive-HTML download action.
- After the Page 34 Stage 1 and Page 03 pilot work, the supported Python 3.12
  environment passed the full suite: **371 passed, 1 existing pytest
  deprecation warning**.
- Added a **Show density contours** checkbox so the approximate reference
  layer can be hidden without changing the data points. Lightened the contour
  lines and labels so they remain visual context rather than a dominant layer.
- Added approximate σ0 reference contour overlay to the T–S scatter plot in
  `pages/03_[Interactive]_2Dplus_Visualizer.py` as a limited pilot.
  The overlay applies to the Temperature–Salinity view only; Salinity-d18O,
  Custom, and dD views are unaffected.
- Used `go.Contour` (physical isoline of a 2-D scalar field) rather than
  `px.density_contour` (point kernel density). The grid is computed with
  `gsw.sigma0(S_grid, T_grid)` where the salinity and temperature grid spans
  the current scatter-plot axis range, clipped to the quality-checked domain
  (Salinity 0–50; Temperature −5–45 °C). Negative salinity is never passed to
  `gsw.sigma0`.
- Contour trace is prepended to `fig.data` (behind scatter points). No fill,
  no extra colorbar (`showscale=False`), no hover (`hoverinfo="none"`), no
  legend entry. Line labels are drawn in grey.
- Added **Density contour interval (approx. σ0)** selectbox in the T–S
  section (options: 0.2, 0.5, 1.0 kg m⁻³; default 1.0 kg m⁻³). The
  `contours.size` parameter is used; Plotly draws one contour line per
  interval step.
- Updated `selected_point_indices` to accept a `scatter_curve_number`
  parameter (default 0). When the contour trace is prepended the scatter trace
  shifts to `curveNumber=1`; the function receives the correct index so
  Box/Lasso selection is not broken.
- Added an inline `st.caption` below the T–S figure stating the contours are
  approximate σ0 reference contours and not pointwise sample density.
- Updated English and Japanese manuals for page 03
  (`docs/manual/03_2dplus_visualizer.md`,
  `docs/manual_Japanese/03_2dplus_visualizer.md`): added density contour
  interval to Main Controls; added approximation note to Notes And Limitations.
- Added focused static-analysis tests in `test/test_p03_ts_density_contour.py`
  covering: `go.Contour` usage, absence of `px.density_contour`, domain
  clipping constants, selectbox options and default, `showscale=False`,
  approximation caption wording, and `scatter_curve_number` parameter.

### Detailed development log

- Replaced the former fixed local workbook with an always-loaded
  `local_data/user_data.xlsx` workflow. Its rows receive the `User Excel data`
  dataset label and are appended to the Japan Sea, Around Japan, and Global
  reference selections. Browser `Uploaded data` remain session-only and
  independent.
- Matched the former workbook ingestion order: read the local table, assign its
  dataset category, concatenate it with the selected reference source, and then
  apply the shared cleaning and quality pipeline.
- Fixed spreadsheet numbers copied with invisible Unicode whitespace. Regular,
  non-breaking, narrow non-breaking, and full-width spaces are removed before
  numeric conversion; Unicode minus signs are normalized. Literal replacement
  is used for compatibility with both Python- and PyArrow-backed Pandas strings.
- Improved Salinity-d18O diagnostics. The sub-dataset panel reports the number
  of always-loaded local rows, plotting reports local rows excluded by filters
  or missing required axes, and the Filtered dataset table now retains every
  row that passed Data filtering rather than showing only plot-ready rows.
- Changed Custom Parameter Plot so valid X/Y rows remain visible with a fixed
  fallback color when the selected color parameter is missing.
- Added regression coverage for invisible spreadsheet spaces, PyArrow strings,
  configured local-table merging, and non-fatal missing local files.
- Added a shared English coordinate-entry note below browser upload controls:
  use decimal degrees rather than degrees–minutes–seconds, with valid latitude
  and longitude ranges and concrete decimal-degree examples. The same note
  appears in Integrated Visualizer.
- Clarified that browser uploads are session-only and that `User Excel data`
  is a separate always-loaded local table. The upload panel directs users to
  Home → Show README → User Data Integration for the full workflow; the
  compact upload-panel guidance is English-only.
- Fixed the Home-page Japanese README link. Streamlit rendered the relative
  Markdown link as a browser URL, so Home now provides a dedicated
  `日本語版 README` expander instead.
- Fixed mouse-wheel zoom in the `User Data Check & Quick Visualizer` 2-D map.
  The Plotly map now enables `scrollZoom`; a regression test protects this
  setting.
- Reordered the Quick Visualizer sidebar so `Uploaded marker style` appears
  before Data filtering, matching the other upload-enabled pages. Marker
  controls now remain available even when current filters exclude all uploads.
- Clarified the Quick Visualizer empty-state message: users should use the
  sidebar to upload a file or select comparison data.
- Expanded `CONTRIBUTING.md` to welcome issue reports, feature and application
  proposals, and help with sustainable software development. It now also
  documents expectations for shareable data, scientific changes, and pull
  requests.

## 1.3.2 - 2026-09-22

### Release summary

- From version 1.3 onward, development has substantially adopted AI coding assistants (OpenAI Codex, Anthropic Claude Code) for code review, implementation drafting, refactoring, tests, bug investigation, and documentation; every adopted change is reviewed, edited, and verified by the human author. See the project README for the public-facing policy.
- Established the shared browser-upload workflow for `User Data Check & Quick Visualizer` and compatible specialist workflows.
- Made selected `Uploaded data` available through common Data filtering and integrated it into compatible calculations while preserving foreground marker rendering.
- Improved Vertical Section upload handling and colorbar controls; its interpolation remains an experimental workflow requiring scientific validation.
- Restored consistent tab styling under Streamlit 1.63 and documented the planned retirement of the legacy local user-data workbook.
- Verified the current 1.3.2 consolidation in the Streamlit 1.63 / Plotly 5.24 environment: 108 pytest tests passed.

### Detailed development log

### 2026-09-22

- Renamed page 05 to `User Data Check & Quick Visualizer` and its source file to `05_User_Data_Check_Quick_Visualizer.py`; removed the beta label because the page is now the public user-data entry point.
- Replaced the fixed legacy workbook with a configurable always-loaded local user table. Researcher-owned CSV/XLSX/XLS files use the same preparation path as browser uploads, receive the `User Excel data` dataset label, and are appended to each selected reference source; browser uploads remain a separate session-only category.
- Changed page 05 from upload-only `User Data Quick Visualizer` into `User Data Check & Quick Visualizer`. It now places the shared reference-plus-upload Data filtering workflow after the upload controls and applies the selected combined dataframe to Overview & Quality, arbitrary 2D, Salinity-d18O, Temperature-Salinity, arbitrary 3D/4D, 2D Map, Geographic 3D, and filtered CSV export. Summary, upload preview, data table, and quality checks formerly separated across Integrated Visualizer tabs are consolidated into this user-facing entry page; page 90 remains available during migration.
- Improved page 05 with shared ocean-region presets, Atlantic/Pacific-centred Geographic 3D, common color-palette selection, page-04-style depth-map presentation, bounded rich hover metadata, and Arrow-safe mixed identifier previews. The map and geographic 3D view use the same filtered integrated dataframe.
- Improved: unified all tab interfaces in Home, Integrated Visualizer beta, User Data Quick Visualizer, and Vertical Section Visualizer with the blue card-style selected-tab treatment from Earthquake Advanced. The styling supports light/dark themes and narrow screens; Vertical Section Color/Line tabs now also include purpose icons.
- Changed the former 3D/4D Visualizer Uploader into the public `User Data Quick Visualizer`: it now provides shared-session CSV/XLSX upload, recognized/editable columns, quality review, arbitrary numeric-column 2D and 3D/4D scatter plots, longitude-latitude-depth geographic 3D, optional reference context, a plotted-row cap, and interactive HTML export. It remains the dedicated upload-first route for 4D exploration.
- Maintenance: standardized the leading headers of every Python source, helper tool, and test. Existing module explanations remain; each now explicitly identifies its Python 3 executable declaration, UTF-8 declaration, known creation/author metadata or a maintainer when creation metadata was not recorded, and its last-updated date.
- Changed the selected-data regressions in Salinity-d18O Relationship and Custom Parameter Plot beta, and the Scatter/Contour calculations in Isotope & Hydrographic Mapping, to use the local integrated dataframe of reference rows plus the `Uploaded data` rows selected in Data filtering. Uploaded-only selections are therefore calculation inputs too. When Mapping cannot perform linear contour interpolation because fewer than three points are selected or locations are collinear/duplicated, it now safely falls back to nearest-neighbour interpolation. The frontmost uploaded-marker redraw remains in place.
- Restored the prior Integrated-style workflow for Vertical Section Visualizer: `Uploaded data` appears in Data filtering → Select sub-dataset. When selected there, valid uploaded rows follow the common filters and are combined locally with reference rows for section projection, interpolation, contours, and observed-depth seafloor fallback; deselecting it removes them from both section calculation and display. The maximum valid-row safety limit applies to the combined section input.
- Fixed Uploaded data-only selection in Vertical Section Visualizer. The common filter now receives a local reference-plus-upload dataframe, so selecting only `Uploaded data` no longer produces a false “no data found” state. Optional absent upload columns use safe filter defaults; the section still requires valid longitude, latitude, depth, and target values.
- Added the filtered Uploaded data count in parentheses beside the main `data found` total when Vertical Section Visualizer uses its Uploaded data sub-dataset.
- Extended the local reference-plus-upload Data filtering workflow to Salinity-d18O Relationship, Isotope & Hydrographic Mapping, T-S Diagram, Custom Parameter Plot beta, and Depth Profile. Each now exposes `Uploaded data` in Select sub-dataset and applies the common filters to selected uploaded rows without changing source files. Mapping keeps uploaded rows out of contour interpolation to avoid silently changing the calculated field.
- Ensured uploaded rows are always rendered in the foreground across all upload-enabled figures. In particular, Vertical Section now redraws selected uploaded section points as the final outlined trace even when they are included in the interpolation input.
- Reduced the default uploaded-marker size in Depth Profile from 140 to 10, with a 1-unit minimum, so dense uploaded profiles begin with unobtrusive markers while retaining manual size control.
- Fixed uploaded-data-only filtering in Depth Profile: valid selected uploaded rows now satisfy the profile drawing check even when no reference rows remain. Added uploaded-only AppTests across pages 31, 32, 34, 35, 37, and 53; also made Salinity-d18O Relationship skip its selected-reference regression safely when no reference rows are selected.
- Added an `Uploaded data` item inside the shared Data filtering form for all native-overlay pages (31, 32, 34, 35, 37, and 53). It provides overlay visibility and optional application of the common time, position, depth, salinity, isotope, and temperature ranges without merging uploaded rows into reference data. Vertical Section now passes only these filtered uploaded rows to its A-B selector map before the existing 3,000-point display cap is applied.
- Added selected-target availability reporting to Vertical Section Visualizer: it now shows valid versus missing/invalid values for the active target parameter, alongside the existing count of rows ready for section plotting. Uploaded markers are now also visible while drawing an A-B line on the Folium selector map; both the selector and the Section Map report coordinate-based overlay counts and exclusions.
- Expanded Vertical Section Visualizer color controls with the shared EnvGeo colormap choices plus adjustable horizontal colorbar thickness, length, font size, and approximate tick count. Colorbar ticks now use horizontal, human-readable rounded values instead of densely angled decimal labels.
- Matched the Vertical Section Visualizer data-source selector to the other pages by displaying its three choices horizontally on one line.
- Aligned the Vertical Section Visualizer sidebar with the other visualization pages: the three shared user-data upload panels now appear first, followed by the common Data filtering form with the same dataset/transect selectors, Month segmented control, area preset, range sliders, Apply buttons, and filtered-data summary. Section-specific, bathymetry, and display controls follow afterward.
- Added native shared-upload overlays to Vertical Section Visualizer beta. Uploaded longitude, latitude, depth, and selected target values are projected onto the active A-B corridor or the matching Axis-based coordinate and drawn as distinct foreground markers on both section plots and the section map; they remain excluded from reference filtering, interpolation, and seafloor estimation. Registered page 53 as a native overlay owner in Integrated Visualizer and added standalone/embedded AppTests.
- Confirmed 87 passing tests in the Streamlit 1.42 baseline environment and 12 targeted upload-overlay AppTests in the Streamlit 1.63 environment after the page 53 rollout, sidebar alignment, and colorbar controls.
- Expanded uploaded-location map hover text to show available uploaded metadata and experimental fields, including Year, Month, Cruise, Station, and arbitrary user columns. Quality-report internals remain hidden; hover content is bounded to avoid slow maps for unusually wide tables.
- Added Month alias recognition for `month`, `sampling_month`, `sample_month`, and the Japanese label `月`, plus an editable Month assignment in Depth Profile so uploaded profiles retain month-based coloring when labels differ.
- Added a shared optional line-style extension to uploaded marker controls and enabled it for Depth Profile. Users can now adjust uploaded profile line width and choose dotted, dashed, solid, or dash-dot lines while preserving the previous dotted 2.0-width default.
- Added the uploaded-data quality-check expander to Depth Profile and placed it above the profile figure, consistent with the other upload-enabled pages.
- Extended Custom Parameter Plot beta so uploaded-only numeric fields can be selected as axes, values missing the selected shared color parameter use the fixed marker color instead of being excluded, and figure-size, font-size, and tick-count controls use a compact two-column layout.
- Expanded common upload AppTests for the five upload-enabled pages, Integrated embedding ownership, Depth Profile line controls, and uploaded-only Custom Parameter Plot axes. Confirmed 83 passing tests in the Streamlit 1.42 baseline environment and 8 targeted AppTests in the Streamlit 1.63 environment.

### 2026-09-21

- Fixed Integrated Visualizer so `uses_native_upload_overlay` recognizes every Full-existing-page workflow that has its own upload panel (Salinity-d18O Relationship, Isotope & Hydrographic Mapping, T-S Diagram, Custom Parameter Plot beta, Depth Profile) instead of only T-S Diagram. Previously, opening any of the other pages through Integrated's Full existing page mode with uploaded data present silently merged the uploaded rows into the reference dataset via the legacy `load_isotope_data` patch (affecting background statistics and, for the Mapping page, the contour interpolation) while also rendering a duplicate native upload panel. Added a regression test asserting `NATIVE_UPLOAD_OVERLAY_PAGES` stays in sync with pages that actually implement `envgeo_user_data.render_upload_panel` and the `INTEGRATED_EMBEDDED_PAGE_KEY` check.
- Registered Custom Parameter Plot beta in Integrated Visualizer's Full-existing-page workflow list so its already-implemented upload overlay is reachable from Integrated, not only as a standalone page.
- Fixed Depth Profile so the uploaded-overlay caption is always shown once required columns are assigned, including when every uploaded row is excluded (missing/invalid X parameter or depth); it now reports "0 / N plotted (N excluded due to missing values)" instead of showing nothing, matching the other upload-enabled pages.
- Added the shared uploaded-location overlay to the Isotope & Hydrographic Mapping page: longitude and latitude columns (the only required roles) are auto-detected or manually assigned, the currently selected parameter (d18O, dD, d-excess, Salinity, Temperature) drives shared-colorbar coloring when available, frontmost outlined markers (zorder=10) appear on both the Scatter Map and the Contour Map without being mixed into the griddata interpolation, the Plotly Sampling Location Map gains an `add_uploaded_map_overlay` overlay, automatic map framing includes uploaded locations, and a quality-check expander is shown when uploaded data is present.
- Added the shared uploaded-location overlay to the Salinity-d18O Relationship map, including frontmost outlined markers, shared d18O colors or fixed-color fallback, automatic map framing, and an explanation when coordinates are unavailable.
- Fixed quality flags being cleared when T-S or another individual page reconfirmed automatically recognized upload columns; existing flags are now preserved and merged with any new flags found after manual column assignment.
- Added uploaded sampling locations to the T-S Diagram map when valid longitude and latitude are available, using frontmost outlined markers, shared d18O map colors when possible, fixed-color fallback, and uploaded locations in automatic map framing.
- Extracted the shared upload, editable column-assignment, and marker-style sidebar panels into `envgeo_user_data.py`, retaining page-specific plotting in each visualization page.
- Added uploaded-data support to Salinity-d18O Relationship with automatic/manual Salinity and d18O assignment, shared-colorbar or fixed-color markers, quality reporting, and frontmost Matplotlib overlay rendering.
- Added a pilot `Uploaded data columns` panel between upload and marker controls in T-S Diagram, with editable automatic assignments and explicit manual selection for unknown temperature and salinity labels.
- Added a shared manual column-mapping helper that retains original experimental columns and reapplies standard numeric conversion and quality checks.
- Clarified the final user-data workflow: every supported page registers uploads in shared session state, User Data Validator applies the same core quality rules regardless of upload origin, and Integrated's uploader is retired only after all target-page overlays and equivalent Validator checks are verified.
- Replaced the active 50m and 110m coastline Excel assets with CSV files and centralized CSV loading in `envgeo_utils.py`.
- Removed the legacy direct Japan-coastline Excel dependency from the local 3D/4D uploader and moved the superseded 10m, 50m, 110m, and Japan coastline workbooks to the workspace archive.
- Refined the upload migration strategy: extract Shared-filter beta into an independent User Data Validator, keep individual visualization pages as first-class workflows, and retain Integrated Visualizer as a working migration fallback until it can become a hidden development archive.
- Added incremental migration rules so each change is limited to one shared component or one page, with the existing workflow retained until its replacement passes tests and screen-level checks.
- Planned a focused `envgeo_user_data.py` module for shared upload processing and UI instead of continuing to enlarge `envgeo_utils.py`.

### 2026-09-20

- Added shared, memory-only upload state so prepared user data can be reused across Integrated Visualizer and individual pages during the same Streamlit session.
- Moved CSV/Excel reading, upload preparation, template generation, quality-row extraction, numeric conversion, quality normalization, and d-excess calculation into reusable `envgeo_utils.py` functions.
- Added initial user-data upload, quality review, marker styling, shared-colorbar coloring, and frontmost overlay plotting to Temperature-Salinity Diagram.
- Grouped upload and uploaded-marker controls into two collapsed panels at the top of the T-S Diagram sidebar, separate from reference-data filters and figure controls.
- Prevented duplicate upload controls and double plotting when T-S Diagram is opened inside Integrated Visualizer: Integrated owns file upload, while the native T-S page owns marker styling and overlay rendering.
- Documented the accepted Integrated Visualizer architecture and migration plan in dedicated English and Japanese strategy files, retaining individual pages as first-class workflows.
- Added unambiguous Japanese aliases for longitude, latitude, depth, temperature, and salinity upload columns.
- Expanded upload tests and confirmed 65 passing tests plus successful T-S Diagram AppTest runs with and without shared uploaded data.

### 2026-09-19

- Updated the development version to 1.3.1 for the Python 3.10-3.12 and Streamlit 1.42-1.63 compatibility cycle.
- Set the test-site Streamlit requirement range to 1.42-1.63 while retaining Plotly 5.24 as the release baseline.
- Fixed Matplotlib/Cartopy figure-state conflicts in Correlation Overview and Salinity-d18O Relationship by drawing on explicit GeoAxes, saving explicit figures, and closing completed figures.
- Disabled exploratory `print()` output in Correlation Overview to keep Streamlit server logs readable.
- Restored automatic Custom Parameter Plot axis and color ranges when switching data sources by keeping widget state separate for each dataset.
- Replaced Custom Parameter Plot mathtext isotope labels with Unicode labels to avoid a Matplotlib parsing error on Streamlit Cloud.
- Matched the Vertical Section Visualizer page-title size to the other main visualization pages.
- Adopted a staged Plotly migration policy: move to MapLibre APIs while still using Plotly 5.24, then verify the same code with Plotly 6.7 and 7.1.
- Confirmed the long-term plan to add memory-only user-data upload and overlay plotting to individual pages through shared utility functions and staged tests.
- Defined Correlation Overview as an archive display of the original hand-written exploratory workflow; it is excluded from new-feature and upload integration work.
- Clarified sidebar update behavior with red captions for settings that require an Apply button and blue captions for settings that update automatically.
- Changed Interactive 3D/4D figure-scale controls and Isotope & Hydrographic Mapping display controls to update automatically, removing mixed manual and automatic behavior within those sections.
- Added a trial responsive layout to Interactive 2D/2.5D plots: desktop width remains capped at 850 px while the plots shrink to the available width on narrow screens.
- Renamed the current interactive page files to include `[Interactive]`, making their exploratory Plotly role clear in the Streamlit page list and repository.

### 2026-09-18

- Started compatibility testing with a separate Python 3.12.14 / Streamlit 1.63.0 Conda environment while retaining the verified Streamlit 1.42 environment.
- Confirmed dependency consistency, 57 passing Seawater tests, 9 passing Earthquake tests with 4 optional skips, and successful Seawater Home startup on the new environment.
- Added a separate Streamlit 1.63 / Plotly 5.24.1 comparison environment after identifying Plotly 7 Mapbox API removal as the main source of interactive map errors; documented the migration policy and results in dedicated development notes.
- Added shared compatibility handling for full-width Streamlit elements and Pandas future options, removing repeated deprecation warnings while retaining Streamlit 1.42 support.
- Re-ran 57 Seawater tests in both Streamlit 1.42 and 1.63 environments and confirmed clean initial rendering of all pages in Streamlit 1.63.

### Version 1.3.0 concise summary - 2026-09-11

- Refined the EnvGeo-Seawater interface for clearer public testing, including updated page titles, sidebar labels, map guidance, and figure-control wording.
- Expanded plotting options for seawater parameters, including d18O, dD, d-excess, salinity, temperature, depth, latitude, and longitude.
- Improved map and Plotly visualization workflows with shared map presets, API-key-free map backgrounds, cmocean/EnvGeo colormap options, and cleaner color controls.
- Added and improved user-upload support in the integrated beta workflow, including overlay styling, shared colorbar use, and uploaded-data quality summaries.
- Added reusable data-quality handling for invalid depth, temperature, and salinity values, preserving original values through quality-flag columns.
- Centralized common utilities such as d-excess calculation, filename generation, UI labels, map styles, colormap options, and filtered-data summaries in `envgeo_utils.py`.
- Added CSV/PDF export support for environment diagnostics and CSV export for filtered-data statistics.
- Improved project documentation, Japanese README content, update logs, and repository cleanup toward a future public release.
- Expanded pytest coverage for public structure, data loading, quality rules, filename helpers, and core utility behavior.

### 2026-09-17

- Clarified that the Interactive 2D/2.5D and 3D/4D Visualizers are Plotly-based exploration tools, while publication- and presentation-ready static figures should be created with the corresponding individual pages.
- Added `TODO_Japanese.md` and linked the English and Japanese ToDo files for easier local development tracking.
- Reduced `91_EnvGeo_Earthquake.py` to a lightweight redirect page because the active Earthquake implementation is maintained in the dedicated application.

### 2026-09-16

- Renamed the former 3D/4D pages to `Interactive 2D/2.5D Visualizer` and `Interactive 3D/4D Visualizer`, with shorter page filenames.
- Added `dD-δ18O relationship` and `Custom 2D/2.5D plot beta` options to the Interactive 2D/2.5D Visualizer, reusing Box/Lasso selection and linked sampling-location maps.
- Added a single-color option to the Custom 2D/2.5D plot so it can be used as either a pure 2D plot or a color-coded 2.5D plot.
- Renamed the 2D/2.5D page file to `03_2Dplus_Visualizer.py` and aligned Custom plot color controls horizontally; the default Custom color mode now uses a data parameter instead of single color.
- Added a `Full custom X-Y-Z-color` mode to the 4D Visualizer custom view so users can choose all three axes and the color parameter.
- Clarified 3D/4D Visualizer labels so map-depth scale settings are identified as Fig.3-Fig.6 controls and sampling-location map settings are labeled separately.
- Standardized data-table wording: sidebar-filtered results are labeled `Filtered dataset`, while Plotly Box/Lasso outputs remain `Box/Lasso-selected dataset`.
- Applied low-risk cleanup from an external code review, including clearer radio-widget calls, idiomatic empty `else` blocks, top-level imports, and removal of a no-op uploaded-marker colorscale setting.
- Added Claude review follow-up items to `TODO.md` for future data-source selector, auto-zoom, month-display, XY scatter, legacy-variable, and upload-loader refactoring.
- Applied additional low-risk cleanup from the full-file Claude review, including boolean empty-data checks, removal of unused 4D variables, corrected Custom plot exclusion counts, removal of unused month-display variables, and safer Vertical Section color-scale/import handling.
- Added publication/package follow-up notes to `TODO.md` for research-impact citations, paper figures, packaging, development requirements, dependency pins, and future refactoring.

### 2026-09-14

- Fixed a Streamlit Cloud Cartopy error in Isotope & Hydrographic Mapping by avoiding exact full-globe longitude bounds when changing map centers.
- Removed duplicate-looking coastline outlines in Isotope & Hydrographic Mapping by using the land layer only as a fill and keeping coastline lines separate.
- Added a `Region preset` control to Isotope & Hydrographic Mapping map display settings so the figure extent can be changed without changing the filtered dataset.
- Refined the Isotope & Hydrographic Mapping page by moving the mapped-parameter selector next to the map-type control and removing redundant parameter captions.
- Tested collapsible sidebar panels in Custom Parameter Plot beta, then restored the standard bordered sidebar layout because nested expanders are not suitable for the current filtering UI.
- Updated the shared map guidance text to mention map center, extent, colormap, and figure settings in the sidebar.
- Added colormap selection beside `Color filtered` in the 3D Visualizer Plotly views and connected the selected colormap to both the scatter plot and matching map.
- Added an optional regression line to the 3D Visualizer salinity-d18O Plotly view, including compact regression statistics beside the control.
- Kept the Temperature-Salinity view in the 3D Visualizer free of regression-line controls after testing the feature.
- Fixed Box/Lasso selection in the 3D Visualizer so added regression-line traces do not interfere with highlighting matching sampling locations on the map.
- Added `Custom 4D plot beta` to the 4D Visualizer while preserving Fig.1-Fig.6.
- Added custom 4D templates for `Salinity-d18O-[custom]-[custom]`, `T-S-[custom]-[custom]`, and `Lon-Lat-depth-[custom]`.
- Adjusted the `Lon-Lat-depth-[custom]` template to behave like the existing Fig.3-Fig.6 map-depth views, including map-centered longitude handling, coastline traces, and geographic aspect scaling.
- Removed an implementation-oriented custom-beta caption from the 4D Visualizer UI.
- Added a shared `Area filter preset` control to the common Data filtering sidebar so users can initialize longitude and latitude filters from familiar ocean-region presets and still fine-tune the sliders manually.
- Refined 4D Visualizer UI wording for the main view selector, custom view controls, map-depth settings, colorbar range controls, and sampling-location map labels.
- Harmonized visible UI wording across the 3D Visualizer, T-S, salinity-d18O, isotope/hydrographic mapping, Depth Profile, and Custom Parameter Plot pages, including map labels, map-style controls, color-parameter controls, background-data toggles, and selection-table labels.
- Moved 2D figure download buttons below their corresponding figures in the T-S, salinity-d18O, Depth Profile, isotope/hydrographic mapping, and Custom Parameter Plot pages.
- Added concise help text to common user controls, including color-parameter selectors, background-data toggles, regression-line controls, map-style selectors, 4D view selectors, and profile-parameter controls.
- Adjusted the Depth Profile figure title wrapping and top margin so long filter-condition titles fit better in downloaded images.
- Changed Depth Profile figure width and height controls from a paired slider to numeric inputs for more precise layout adjustment.
- Standardized precise figure controls by using numeric inputs for figure size, font size, tick counts, and the mapping-page colorbar font size where applicable.
- Updated the English and Japanese README files to reflect the current page structure, beta/local-development page roles, environment-check workflow, user-data integration status, and a more cautious reproducibility description.
- Added `docs/README.md` and `docs/release_checklist.md` to separate release, deployment, Zenodo, and internal planning notes from the top-level README.
- Added `docs/testing.md` and `docs/testing_Japanese.md` to explain the current pytest suite, its scope, limitations, and planned expansion in a public-facing format.
- Added English and Japanese user-manual skeletons under `docs/manual/` and `docs/manual_Japanese/`, including overview, shared filtering, and page-by-page manual templates.
- Revised the testing documentation to keep it public-facing, moving internal planning out of `testing.md` and `testing_Japanese.md`.
- Added project ToDo notes for future user-data upload support in individual pages, Streamlit submit-button key cleanup after upgrade, Integrated Visualizer publication strategy, and the likely private/development-only role of the standalone 3D/4D uploader.

### 2026-09-11

- Renamed `32_d18O_mapping.py` to `32_Isotope_Hydrographic_Mapping.py` and updated the page title to `Isotope & Hydrographic Mapping` because the page now maps multiple isotope and hydrographic parameters.
- Renamed the Depth Profile page file from `37_Depth_Profile_(T,S,d18O).py` to `37_Depth_Profile.py` because the page now supports additional parameters.
- Added a `Size contrast` control to Custom Parameter Plot beta so marker-size differences can be emphasized more strongly.
- Added colormap selection for the Custom Parameter Plot beta colorbar.
- Added legend on/off and regression-line on/off controls to the Custom Parameter Plot beta page.
- Added a legend on/off control next to the background-data option in the Temperature-Salinity Diagram page.
- Simplified README content by removing internal project-management notes and keeping only public-facing setup, usage, data, and citation guidance.
- Added fallback UI labels in active pages to reduce errors when a test deployment has an older `envgeo_utils.py`.
- Changed the default background-data setting in the Salinity-d18O Relationship page to `No`.
- Added numeric figure-size, tick-count, and font-size controls to the Salinity-d18O Relationship page.
- Added parameter-based colorbar support to the Salinity-d18O Relationship page for filtered data points.
- Removed implementation-oriented `Auto-Zoom` wording from visible plot and map headings while keeping the existing map update behavior.
- Changed the 3D Visualizer Plotly color controls from radio buttons to `Color filtered` selectors with expanded available parameter options.
- Improved remaining sidebar and map guidance labels by replacing decorated legacy phrases with plain shared UI text.
- Improved figure-control wording by replacing old red map-area notes with a quieter shared caption and unified sidebar label.
- Improved figure download filename handling by adding shared filename helpers in `envgeo_utils.py` and applying them to active plotting pages.
- Renamed the Correlation Overview page title from `Compiled figs` to `Correlation Overview`.
- Added `35_Custom_Parameter_Plot_beta.py` as an experimental T-S-style custom 2D plotting page with selectable X axis, Y axis, color, marker size, numeric plot controls, and missing-value counts.
- Changed paired font-size and tick-count controls from range sliders to separate numeric inputs in the Temperature-Salinity Diagram and Depth Profile pages.
- Corrected current app and page version displays to `1.3.0`.
- Added dD and d-excess as target parameters in the Depth Profile page, with missing-value counts and selected-parameter map coloring.
- Changed the isotope and hydrographic mapping page into a broader workflow with selectable d18O, dD, d-excess, salinity, and temperature map parameters.
- Added a filtered-data color-by selector to the Temperature-Salinity Diagram page, with support for depth, latitude, longitude, year, month, d18O, dD, and d-excess.
- Added user-adjustable colorbar ranges for each selected T-S color parameter.
- Added figure-size, tick-count, and font-size controls to the Temperature-Salinity Diagram page.
- Simplified the Temperature-Salinity Diagram controls by removing the separate T-S colormap selector and keeping only the color parameter and color range controls.
- Changed the default background-data setting in the Temperature-Salinity Diagram page to `No`.

### 2026-09-10

- Added adjustable Matplotlib colorbar thickness, length, and font-size controls to the isotope and hydrographic mapping page.
- Improved the Home main-tab guidance, About text, Data Sources headings, and Manual starting-point notes.
- Improved Home/About/Manual wording for dataset scope, device guidance, and figure-use citation guidance.
- Removed the old heavy-traffic warning from the Home page main tab.
- Improved the Home page tabs with compact styling, clearer active-tab highlighting, and readable Title Case labels.
- Changed Vertical Section Visualizer to a beta-labeled workflow while section interpolation and display behavior are still being refined.
- Improved the integrated beta Map tab with `st.fragment` so map-control changes can rerun only the map section instead of the full page.
- Improved the integrated beta Map tab controls with color and region settings on the left and Map Style in the right one-third column.
- Improved the integrated beta Shared-filter tab labels and tab CSS with a clearer style similar to the earthquake Advanced page.
- Added a compact quality-flag criteria note below the `Filtered dataset (CSV)` table.
- Added CSV export for `Details and statistics of filtered data`, including filter conditions, filtered-data counts, row counts, quality-flag counts, and summary statistics.
- Changed the shared standard map background from `carto-positron` to API-key-free `open-street-map` because CARTO basemaps now require API keys.
- Added CSV and PDF report export to the environment checker for runtime, dependency, and project-file diagnostics.
- Kept the Streamlit environment checker implementation in `tools/env_check_streamlit.py` and added `pages/99_Environment_Check.py` as a local-development sidebar wrapper.
- Updated `requirements.txt` to match the current Anaconda `envgeo_st142_py310_plotly5` environment and document the verified Python 3.10 dependency set.
- Expanded shared ocean-region map presets for Japan-adjacent seas, Kuroshio/Oyashio regions, North Pacific, tropical Pacific, Indian Ocean, Atlantic Ocean, Mediterranean Sea, Arctic Ocean, and Southern Ocean sectors.
- Restored `Jet` as the default colormap for the isotope and hydrographic mapping page while keeping EnvGeo and cmocean options selectable.
- Added cmocean/EnvGeo colormap selection to the isotope and hydrographic mapping page for both Matplotlib Cartopy maps and Plotly Mapbox maps.
- Adopted cmocean colormap options for oceanographic variables while keeping `EnvGeo variable default` as the initial selection for continuity with existing figures.
- Added shared colormap-selection helpers for Plotly figures.
- Imported the latest working-page revisions for 4D Visualizer and 3D/4D Uploader, and added Correlation Overview and Vertical Section Visualizer as active candidate pages.
- Added automatic standardization for common uploaded-data column aliases such as lon, lat, Depth, Temp, S, delta18O, and delta_D.
- Improved the integrated beta quick-view color settings so numeric Plotly views use the shared EnvGeo-Seawater color-scale function.
- Added uploaded-data quality-check summaries to the integrated beta Summary, Upload, and Quality tabs.
- Improved the integrated beta salinity-d18O color selector so numeric colorbar-compatible columns are listed before categorical columns.
- Added help text for Map marker offset and a marker outline-width control for uploaded-data overlays in the integrated beta page.
- Added a marker color mode that lets uploaded data share the active colorbar in the integrated beta Map, T-S, and salinity-d18O views when the selected color column is numeric.
- Fixed uploaded-data overlays in the integrated beta T-S and salinity-d18O Plotly views so they use WebGL traces and stay visible above dense reference-data plots.
- Added uploaded-data marker style controls for size, color, shape, opacity, Mapbox top-layer rendering, and optional map offset in the integrated beta page.
- Added shared ocean-region map presets and connected them to the integrated beta Map view.
- Improved the shared sidebar-filter summary with row count, quality-flag count, and parameter statistics for d18O, dD, d-excess, salinity, temperature, and depth.
- Added `90_Integrated_Visualizer_beta.py` as an experimental integrated visualizer with full existing-page compatibility mode and shared-filter beta mode.
- Added uploaded-data support to the integrated beta page for selected original visualization workflows, map, T-S, salinity-d18O, and custom 2D/3D plots.
- Removed the standalone 3D/4D uploader from the integrated beta workflow selector because it uses a separate upload-first workflow.
- Changed the shared app version metadata to `1.3.0`.
- Added Japanese explanations to `envgeo_utils.py` for quality normalization and d-excess calculation.
- Added reusable quality-rule metadata for invalid depth, temperature, and salinity values.
- Centralized d-excess calculation in `envgeo_utils.py` for reuse across Streamlit pages.
- Added quality flag columns to preserve original invalid values after NaN conversion.
- Prepared repository cleanup for future public releases.
- Merged the former standalone about page into `home.py`.
- Removed retired navigation pages, duplicate page copies, and obsolete beta pages from the current source tree.
- Added `.gitignore` and cleaned generated local files such as `.DS_Store`, `__pycache__`, and `.pytest_cache`.
- Added a Japanese README.
- Simplified public-facing repository wording in README and app update history.

## 1.0.1 - 2026-03-24

- Improved stable Streamlit app structure for the EnvGeo-Seawater public release.
- Updated home, about, data-source, manual, update-log, and Japanese information pages.
- Prepared repository materials for future public releases.

## 1.0.0 - 2026-03-18

- Changed the seawater isotope and hydrographic visualization app with a major update.
- Added updated 3D/4D, 2D mapping, T-S diagram, depth-profile, and salinity-δ18O workflows.
- Improved data filtering, figure output, and source-aware display.

## 0.2.0 - 2026-02-18

- Changed the integrated Streamlit app with a major pre-1.0 update.
- Improved page organization and visualizer behavior.

## b20 - 2024-12-14

- Added Excel upload support and custom plotting.
- Added datasets from additional references.
- Expanded the "Including data from other papers" section with new reference data.
- Improved and optimized visualizers.

## Public release - 2024-05-15

- Released the public Streamlit app.

## Maintenance - 2023-07-22

- Fixed general bugs.

## b03 - 2023-05-22

- Added pre-release version b03.
