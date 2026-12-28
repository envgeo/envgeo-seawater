# Dataset versions

[日本語](README_Japanese.md)

## Around Japan

**EnvGeo + Around Japan** and **EnvGeo + Global** use the same active regional workbook. Workbook versions are independent of app versions.

| Data version | Workbook | Rows | Contents and changes |
| --- | --- | ---: | --- |
| **v03** · 2026-12-29 | [11_AROUND_JAPAN_PUB_v03_20261229.xlsx](11_AROUND_JAPAN_PUB_v03_20261229.xlsx) | 419 | Current regional workbook. Restores the original v01 contents verbatim. |
| v02 · 2026-12-28 | `11_AROUND_JAPAN_PUB_20261228.xlsx` | 483 | Trial integration of 64 coastal observations from Kubota et al. (2022) with the 419 v01 rows. Kept locally in `old/`. |
| v01 · 2026-03-05 | `11_AROUND_JAPAN_PUB_20260305.xlsx` | 419 | Regional compilation of Yamamoto, Sakamoto, Kodaira and Horikawa observations. Kept locally in `old/`. |

The v02 addition comes from [Kubota et al. (2022), Table 1](https://doi.org/10.2343/geochemj.GJ22021).

## Updating Around Japan

1. Name new versions `11_AROUND_JAPAN_PUB_vNN_YYYYMMDD.xlsx`. Keep the verified filenames for v01 and v02. Record the version, date, source, changes and row count above.
2. Update the shared data catalogue and the distribution file list. Confirm row counts, source IDs and overlap candidates through the normal loader and Data Overlap Check.
3. Store source inputs in `original/` and superseded workbooks in `old/`. Both folders stay local and are excluded from Git, source archives and wheels.
