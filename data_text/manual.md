# Getting started

Choose a page from the sidebar to explore the included seawater isotope and
hydrographic data. A desktop or laptop browser is recommended; mobile and
tablet layouts may have limited space for interactive figures and controls.

Use the sidebar for dataset selection, file upload, column mapping, upload marker settings, and filtering. On the main page, use controls near each figure or map to adjust its appearance and other page-specific settings. Available controls vary by page.

The EnvGeo Dataset is centered on seawater stable-isotope measurements made by Toyoho Ishimura of the EnvGeo Laboratory, Kyoto University, using consistent analytical procedures. The analyses were performed using a Picarro L2130-i at the National Institute of Technology, Ibaraki College and Kyoto University. Hydrographic variables and separate reference datasets have their own sources; see **Data Sources**.

## A first workflow

1. In **User Data Check Quick Visualizer**, upload a CSV, XLSX, or XLS file
   using **Uploaded data overlay**. Check the column assignments and use
   **Data filtering** to select the uploaded data and apply filters. Review
   missing values and quality flags, then make a simple 2D–4D plot.
2. On supported specialist pages, use **Data filtering** to choose bundled
   reference data and, when appropriate, **Uploaded data**. Change filters,
   then select **Apply settings** to update the figure.
3. Use the specialist pages for the bundled reference data or the optional
   local **User Excel data**: **2Dplus Visualizer** for a spatial overview;
   **3D 4D Visualizer** for longitude, latitude, depth, and variable
   relationships; or the salinity–d18O, mapping, T–S, and depth-profile
   pages for focused hydrographic and isotope exploration. Use **Data Overlap
   Check** to compare uploaded data with a bundled dataset for possible overlaps.

## User data

`local_data/user_data.xlsx` is a zero-value public sample supporting the
always-loaded **User Excel data** workflow. For researcher-owned CSV, XLSX, or
XLS data outside the repository, set `ENVGEO_LOCAL_USER_DATA_PATH` before
starting the app. Uploaded files are used only for the current browser session
and are not written into the bundled reference datasets. Browser uploads are
available in **User Data Check Quick Visualizer**, Interactive 2Dplus and 3D/4D,
and as overlays on the salinity–d18O, mapping, T–S, custom-parameter,
depth-profile, and vertical-section pages. **Data Overlap Check** also accepts
an uploaded dataset for comparison with a bundled dataset.

## Page status and interpretation

The **Vertical Section Visualizer** produces interpolated sections. Check
vertical-section interpolation against observed points and data coverage before
using it as an analysis result. The
**Correlation Overview** page is a preserved exploratory/archive workflow; it
is not a target for new feature development.

Reference data sources, citation guidance, and known limitations are available
in the Home-page **Data Sources**, **About**, and **Updates** tabs and in the
repository documentation.
