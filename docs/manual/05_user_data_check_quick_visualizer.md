# User Data Check & Quick Visualizer

## Purpose

Use this page as the public, upload-first entry point for checking a CSV, XLSX,
or XLS file before making specialist figures. It combines in-memory upload,
editable coordinate-column assignment, quality and missing-value review,
shared Data filtering, and simple 2D–4D exploration.

## Basic Workflow

1. Upload a CSV, XLSX, or XLS file in the **Uploaded data overlay** sidebar
   panel. A CSV template is available before a file is loaded.
2. Review the recognized columns. Any numeric columns can be used as 2D/3D
   axes; assign longitude, latitude, and depth in **Uploaded data columns**
   when a geographic map or geographic 3D view is needed.
3. Use Data filtering to select the uploaded data and click **Apply settings**.
4. To compare with bundled data, use the other visualization pages.
5. Review **Figure candidates preview and filtered CSV** and **Overview & Quality**. Open **Shared figure controls** for axes, color, palette, missing-color visibility, row limit, and map region; use each tab's controls for settings specific to that view.
6. Choose a plot or map tab and download its interactive HTML, or download all filtered rows as CSV from the preview or **Data & Export**.

For CSV or HTML, choose **Prepare** and then **Download** in the dialog. For PNG, choose **Prepare image (PNG)** and choose **Prepare PNG** and then **Download PNG** in the dialog. Adjust zoom or camera position there if needed; close the dialog before changing page settings.

## Depth and the 3D Z axis

When an assigned depth column makes `Depth_m` available, it is selected for the Z axis if you have not chosen a Z axis yourself. Until you set **Reverse Z axis** yourself, it is on for `Depth_m` and off for other Z-axis columns. Your manual Z-axis and reversal choices are retained while the selected column is available. Restoring settings JSON uses the saved Z axis and reversal instead of replacing them with automatic defaults. The geographic 3D map uses the assigned depth column separately.

## Saving and restoring settings

1. Under **Save Quick Visualizer settings**, select **Prepare settings JSON** and download the prepared file. It records the filter choices, coordinate-column assignments, shared axes, colors, markers and row limit, and the 2D, 3D and map controls. The original uploaded data are **not included**. The filename uses the preparation time in UTC.
2. To restore, first upload the **original CSV or Excel data**; for a workbook, select the same sheet. Then choose the JSON under **Restore Quick Vis. settings (JSON)** in the sidebar. After the app checks the data, column assignments and saved filters, compatible settings are applied automatically once.
3. If the data differ, a required column is missing, or the JSON is invalid, an explanation is displayed and settings are not partially applied. If a previously restored configuration remains, the page says so. App-version or code differences are reported separately and may affect the result.
4. **Clear restored filters and selected JSON** clears the restored filters and selected JSON while retaining the uploaded data and, where still available, figure settings. To apply the same JSON again, select it again. Clearing or replacing the upload can reset column assignments and some figure settings, and can change the effective filter ranges. To restore the saved settings, load the original data, then remove and reselect the JSON; it is not silently reapplied.

The JSON does not contain the uploaded file, figure or CSV outputs, the active tab, interactive camera position or map zoom. Figures and tables are regenerated from the data and settings. A file whose saved filters select no rows or leave insufficient numeric columns cannot currently be restored; the page also stops before the save section in those cases.

## 3D Camera Controls

The **3D / 4D** and **3D Map** tabs use the same camera controls as the main
3D/4D visualizer: drag to rotate and use the Plotly toolbar at the upper right
to switch rotation, pan, zoom, or reset the camera. Holding **Shift**,
**Control**, or **Command** can change drag behavior; the exact behavior
depends on the browser and operating system.

## Upload Handling

The application recognizes common English and unambiguous Japanese column
names. Automatic recognition remains editable. Numeric values that cannot be
interpreted after standard cleanup are treated as missing and appear in the
quality review. For recognized numeric fields, unreadable nonempty values are flagged and their original values are recorded in the quality details. Internal application metadata is excluded from previews,
downloads, and axis menus.

Use **Clear shared uploaded data** in the upload panel to remove the shared
browser-session upload. It does not modify any local file or bundled dataset.

## Tabs

- **Overview & Quality**: row counts, missing/valid availability and quality flags.
- **2D Explore**: arbitrary X-Y scatter, Salinity-d18O, and
  Temperature-Salinity views.
- **3D / 4D**: selectable X, Y, Z, and color dimensions.
- **2D Map** and **3D Map**: geographic inspection with palette, region, and
  viewpoint controls. Geographic 3D requires assigned longitude, latitude,
  and depth columns.
- **Data & Export**: filtered table and CSV download.

When uploaded rows exceed the row limit, a reproducible sample is used for figures; the filtered CSV still contains all filtered rows.

The preview contains the figure candidates after the row limit is applied; the CSV contains all filtered rows. Each figure reports plotted and excluded candidate rows. Map counts can include eligible locations outside the visible map extent. Missing-color uploaded points can be shown or hidden; fixed-color points do not require a color value unless it is also an axis. **Reverse colormap** applies to all four figure/map tabs and is off by default.

Under **Shared figure controls**, the color minimum and maximum start from the data range and can be edited; the same values apply across figures and maps. Changing the color column resets the range to defaults derived from the selected data; a previously edited range is not retained when switching back. The minimum must be less than the maximum. The selected range is included in settings JSON.

## Performance And Data Handling

The default **Maximum plotted rows** is 5,000 for responsive Plotly figures.
The information message states when this cap is active; raise it to at most
50,000 when the browser and dataset permit. Uploaded files remain in the current Streamlit session only and
are not saved by the app. Uploading does not alter bundled reference datasets
or optional persistent **User Excel data**.

Downloaded interactive HTML filenames include the local time when the page prepared the download. A repeated download without a page rerun can use the same name. Saved 2D figures retain their export aspect ratio; 3D figures use the browser's available area.
