# Data Filtering

## What This Section Does

Most EnvGeo-Seawater pages use a shared sidebar filter to select the data shown in figures and tables.

## Basic Workflow

1. Choose datasets, source references, and, where available, transects.
2. Select year and month ranges.
3. Choose an Area filter preset if useful.
4. Fine-tune longitude and latitude.
5. Adjust depth, salinity, d18O, and temperature ranges as needed.
6. Click **Apply settings** to update the figures.

In Mapping, choose **Around Japan** under **Choose datasets** and **Wakita et al. (2023)** under **Reference / Citation** to isolate the Tsugaru Strait observations. For CISE-LOCEAN V6, choose **EnvGeo + Global**, then **Global (CISE-LOCEAN V6)**. When you apply both filters together, Mapping keeps selected references that are available in the new sub-datasets.

## Moving between pages

Uploaded observations are shared by supported pages in the same browser session. Each page applies its own filters. Manually changed filters and figure controls generally return to their defaults when you leave a page and come back. Save the page’s settings JSON if you want to reproduce a selection or figure later.

## Uploaded Data

Browser uploads are available on **User Data Check & Quick Visualizer**,
salinity–d18O, mapping, T–S, custom-parameter, depth-profile,
vertical-section, 2Dplus, and 3D/4D pages. On these pages, uploaded rows appear as **Uploaded
data** in the dataset selector. Select it alone to plot only uploaded rows, or
select it with reference datasets to filter both. **Apply geographic filters to uploaded data** is on by default; turn it off to retain uploaded locations outside the selected geographic range. Other filters still apply, and retained uploaded data may contribute to statistics and regression. Uploaded
markers are drawn in the foreground where overlays are supported.

**Excel sheet:** For a workbook with multiple sheets, the first sheet is read initially; choose another using **Excel sheet** in the upload panel. If the first sheet contains explanatory rows, those rows can be read as data, so select the sheet containing observations. In the dataset selector and exported `Dataset` values, EnvGeo Dataset and Around Japan are distinct; uploaded rows are identified as Uploaded data.

If an uploaded table already contains a `Dataset` column, its values are
preserved as **Uploaded source Dataset**. The shared selector still uses
**Uploaded data**, so browser-uploaded rows remain a distinct, selectable
foreground series rather than being mistaken for bundled records.

### CSV and dates

Use UTF-8 CSV (with or without BOM), comma-separated fields, and a period for the decimal separator. A header that appears semicolon-separated triggers a warning; the app does not automatically convert delimiters or decimal formats. Check the imported columns and values.

A `Date` column is retained but does not automatically populate `Year`, `Month`, or `Day`. Supply separate year and month columns to filter on them. The shared filters ordinarily retain rows with missing year or month; page-specific options and other upload-filtering paths can handle missing values differently. Depth Profile may use `Date` when grouping observations, without filling the filter columns.

When the data available to the shared filter have no valid year values, the sidebar states that year filtering is unavailable. The Salinity–δ¹⁸O, Mapping, T–S, Custom Parameter Plot and Depth Profile figure titles display `Y:Unknown`.

### Quality flags and invalid months

For uploaded data, a nonempty latitude or longitude that cannot be read as a number (such as degrees–minutes–seconds) is treated as missing for numeric processing; `Quality_Flags` records the reason and `Quality_Original_Values` retains the input. Blank coordinates remain missing without this unreadable-value flag. Numeric months outside 1–12 and days outside 1–31, including fractional values, are flagged and retained. These range checks do not validate whether a day exists in a particular month or year.

In the shared filters, rows with an invalid numeric month are excluded by the month filter. When present, a warning and **Rows excluded for invalid month** appear near the filter. Expand it to inspect the source, month, available quality details and other columns, or choose **Download excluded rows (CSV)**. The list is evaluated after dataset, reference, transect and year filters and before the month and subsequent filters; quality details can be empty for reference rows. Missing months are normally retained by the shared month filter, subject to page-specific handling.

See each page-specific manual for plotting and calculation limitations.

## Always-loaded User Excel Data

The bundled zero-value public sample at `local_data/user_data.xlsx` is the
default optional local table. Because it contains no observations, **User
Excel data** appears in the dataset selector only when the configured local
table contains data rows.

For persistent personal data, set `ENVGEO_LOCAL_USER_DATA_PATH` before
starting the app to an external CSV, XLSX, or XLS file. Do not place personal
data in the repository or application folder. `ENVGEO_DISABLE_LOCAL_USER_DATA`
can disable optional local-table loading when needed.

**User Excel data** and browser **Uploaded data** are independent categories.
Selecting both includes both; the browser upload does not replace or rewrite
the always-loaded workbook.

Numeric cells copied from another spreadsheet may contain invisible whitespace,
including non-breaking or full-width spaces. The shared loader removes these
characters before numeric conversion. Values that still cannot be interpreted
as numbers remain missing and are handled by the normal quality checks.

## Main Controls

- **Area filter preset**  
  Initializes longitude and latitude ranges using common ocean-region presets.

- **Reference / Citation**
  Filters bundled seawater records by their source-reference label.
  It is useful for comparing or plotting one cited source within an integrated
  collection. Some legacy source labels retain cruise or processing context;
  the full citation remains in dataset metadata and source documentation. This
  control does not filter browser-uploaded rows, whose reference field is
  optional.

- **Duplicate-candidate display / 重複候補の表示**
  Leaves all rows visible by default. When selected and applied, it can hide
  only bundled-data overlap candidates from the Data Overlap Check: the
  recommended one-to-one rounding-compatible subset, or the broader Strong
  screen for a sensitivity check. This is reversible and never edits source
  workbooks or uploaded rows.

- **Longitude / Latitude**  
  Manually adjusts the geographic range.

- **Year / Month**  
  Filters sampling time.

- **Water Depth, Salinity, d18O, Temperature**  
  Filters hydrographic and isotope conditions.

## Outputs

- Filtered dataset
- Details and statistics of filtered data
- Filtered-data summary CSV
- Quality information and export controls where the current page provides them

## Notes And Limitations

- Changing filters does not update figures until **Apply settings** is clicked.
- The reference filter is applied before **Area / Transect**, so the latter
  lists only locations available in the selected source records.
- The duplicate-candidate screen is calculated only when it is selected. Use
  **Show all records (default)** to restore all bundled rows immediately.
- Area presets initialize the filter range; users can still fine-tune sliders afterward.
- Some filters retain missing values so that gap rows used to preserve data
  segmentation are not removed unintentionally.
- **Summary statistics** and its report CSV calculate counts and descriptive statistics from finite values only. Filtered rows containing missing or infinite values are still retained in the filtered data; total row count can therefore exceed a parameter's statistical count.
- **Filtered dataset** contains every row that passes the sidebar filters. A plot
  may show fewer rows when its required axes, such as Salinity and d18O, are
  missing; the page reports this excluded count separately.

### Uploaded d-excess

The app calculates d-excess as δD − 8 × δ¹⁸O for figures and exports. If either isotope value is missing, the calculated value is missing; the uploaded value does not fill it. If supplied, the uploaded value is retained as `d-excess (uploaded)` and the calculated value as `d-excess`. Re-uploading a CSV retains the uploaded-value column and recalculates `d-excess`. Numeric conversion and ordinary floating-point arithmetic apply; the original uploaded file is unchanged.
