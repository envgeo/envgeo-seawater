# Depth Profile: line grouping and display notes

Last checked: December 7, 2026. This describes the current implementation in `pages/37_Depth_Profile.py` in this version. Before publication or reuse, check the version and settings actually used.

[日本語版](Depth_Profile_Grouping_Method_Japanese.md)

## Inputs and display

The drawing, counts, CSV status and source-specific inference require finite numeric values for the horizontal parameter and `Depth_m`. The reference data and browser uploads are filtered separately for drawing, and their lines are never joined to one another. The page groups the selected rows into January–March, April–June, July–September and October–December for line color. Reference rows without a valid month use gray; uploaded rows without a valid month use the upload style if **Show uploaded data without Month information** is enabled.

**Show points without connecting lines** is off by default. When enabled, a valid row is displayed as a point if its group has only one drawable row or cannot be assigned a line group. Filtering and the selected parameter can leave an otherwise multi-depth profile with one drawable point. Points outside manually selected axis limits are still included in the page's eligible drawing counts and CSV status.

## Pre-filter profile grouping

Bundled source files and uploaded rows are grouped independently in their original order before filtering. Source boundaries are never crossed, and filtering does not join previously separated groups. Changing the distance or upload column assignments rebuilds groups from the original rows.

For drawing, rows retained in each group are sorted by increasing depth; rows at the same depth retain their original relative order. Sorting does not establish the original sampling sequence or prove that a group represents a single cast.

**Profile distance limit (m)** defaults to 100 m and accepts values such as 500 or 1000 m. For inferred groups without an explicit ID, the first valid coordinate is the distance anchor; spherical distance handles the dateline and prevents chaining. Changes in available source, reference, cruise, station, year, month or date create boundaries. Missing dates and station IDs in bundled data permit a less certain inference when coordinates are available. Known continuous surface measurements from Munksgaard et al. (2012) are never joined into vertical profiles.

Uploads require a Profile/Cast ID or a site, cruise and complete date. Without an ID, a missing coordinate cannot form a line. Explicit IDs do not use the distance limit; changes in ID, reference, cruise, station, year, month or date create boundaries. The original row sequence is also used, so check uploads that are not ordered by observation. Disabling **Show inferred bundled profiles** leaves only explicit-ID bundled groups; it does not change upload groups.

At least two distinct valid depths are needed for a line. Single-depth observations, continuous surface rows and unidentifiable rows are shown as points only when **Show points without connecting lines** is enabled. Repeated depths in groups with at least two distinct depths remain in source order. Time differences do not automatically split profiles. Profile details counts filtered candidates spanning more than one hour in recorded clock times; a separate Time field takes precedence over the time in Date. Check the source and date boundaries: this is a warning, not proof of a different cast. Known EnvGeo Date/day inconsistencies remain pending the separate data revision.

## Profile color

The initial **3-month groups** coloring remains available, as does a single fixed color. Numeric columns from filtered reference and uploaded data can color each line by the arithmetic mean of finite values among its drawable rows, after the same group and month partition used for drawing. The colorbar is labelled `Mean …`; its range is based on eligible profile means, not individual sample extremes. `Longitude_degE` and `Longitude_original_degE` use a circular mean normalized to −180 to <180 degrees; a near-zero resultant is undefined. Other numeric columns are not automatically interpreted as longitude.

Text columns can be selected as `Category: …`; a group with one distinct nonmissing value uses that category. Missing, conflicting or undefined group color values use gray; partial missing values are ignored. For large category lists, Profile details provides the color mapping. Uploads use the common scale when their marker style uses the current colorbar or matches reference; fixed upload-color mode retains its own color. A missing reference column therefore leaves reference profiles gray. Color missingness does not remove rows from profiles or CSV. The Sampling Location Map uses the same line colors, including profile means or categories, and respects fixed upload colors.

Means are unweighted by depth or sample spacing. Recording density and the group boundaries can materially affect the result; an inferred group is not necessarily one cast. Record the selected parameter, colormap, filtering and source when interpreting or exporting figures.

## Saving profile groups and settings

The filtered reference and upload CSVs include `EnvGeo source`, `EnvGeo source row (0-based)`, `EnvGeo profile group ID`, `EnvGeo profile grouping method` and `EnvGeo profile display state`. Existing user columns are preserved; collisions receive numbered names recorded in JSON. States are `profile line`, `unconnected point` and `not plotted`; the existing `Plotted` and exclusion reason remain. Source row is a zero-based position after preparation and before filtering, not necessarily a provider workbook row. Group IDs are run-specific candidates, not permanent or verified cast IDs. A group may be split into separate lines by month band.

The JSON filename contains the UTC time when the settings were prepared, also recorded as `settings_prepared_at_utc` inside the file. Preparation occurs when the page updates, so it may precede the download click.

**Download profile settings (JSON)** records distance, grouping rules, selected sources, overlap and filters, upload column mapping, plot settings, prepared-input fingerprints, code identifiers and runtime versions. The file hashes describe files on disk and can differ from modules already loaded by a running application. Selected loaded-function hashes help identify the running code but do not cover all dependencies. Restart the app after updates; check `missing_filter_fields` and the on-screen message if filter settings could not be recorded.

Use **Restore profile settings (JSON)** in the sidebar to load and review a saved JSON, then select **Apply saved profile settings** to restore recorded settings. The app reports differences in bundled or uploaded inputs, columns, code and runtime; application is blocked when required uploaded data or columns are missing. Settings absent from older JSON files cannot be restored. The JSON does not contain the original data. Recalculation requires the full original ordered inputs, column mapping, actual code and environment as well as the saved settings. Filtered CSVs alone may not preserve the original boundaries. Metadata and input fingerprints may be sensitive and should be shared appropriately.

## Counts, CSV and verification

The selected-profile count concerns filtered reference rows; uploaded counts are reported separately. The reference and uploaded CSVs retain filtered rows and include `Plotted` and `Plot exclusion reason` for the profile. A row with invalid axis values is excluded; other exclusions reflect the point, month and inference settings. These statuses concern drawing eligibility rather than whether a point falls inside the chosen axis limits. The map uses the same filtered, displayed profile groups and shows one representative per connected group: the shallowest plotted row with valid longitude and latitude. If the shallowest row has no valid coordinates, the shallowest eligible row with valid coordinates is used; a group without any valid coordinates is omitted. When unconnected points are enabled, each eligible point with valid coordinates is also mapped. Background profiles are excluded. Map counts are profile representatives and unconnected points, not CSV row counts. Map representatives use their profile line color, including a shared mean or category scale; unconnected points use their own color values. Uploads use their selected fixed color when applicable.

Regression tests are in `test/test_depth_profile_grouping.py` and `test/test_uploaded_page_overlays.py`. They cover observation boundaries, source-specific inference, missing metadata and selected toggle/CSV cases; they do not prove that real source rows belong to the same cast. For publication, record the software version, source, selected parameter, filters and display settings, and verify the source data and identifiers.
