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

### Wakita ship-based observations

[12_Wakita_Tsugaru_20250404.csv](12_Wakita_Tsugaru_20250404.csv) adds 1,604 observations with δ¹⁸O to both regional and global selections. In both selections, choose the Around Japan sub-dataset and the Wakita et al. (2023) reference to isolate these rows. The file follows the April 4, 2025 update of the ship-based time series provided by JAMSTEC. Seven US476/OS1 records with unconfirmed longitude are held out. Source spreadsheet row numbers, reported values, and quality flags are retained. Two salinity values and three converted depths are held from use in those fields, and the reasons are recorded with the rows. [Wakita et al. (2023), DOI 10.17596/0002745](https://doi.org/10.17596/0002745)

## CISE-LOCEAN V6 (Global)

[73_CISE_LOCEAN_V6_133142.csv](73_CISE_LOCEAN_V6_133142.csv) contains 15,566 records derived from V6 file 133142. It retains the source row number, reported and pre-adjustment isotope values, provider flags, and EnvGeo notes. Depth is derived from pressure using the observation latitude. Four source records with conflicting dates are held out of the bundled selection. Ovide2016 source row 1928 retains its original isotope values and flags. The loader withholds δ¹⁸O and d-excess for that row.

[73_CISE_LOCEAN_V6_priority_pairs.csv](73_CISE_LOCEAN_V6_priority_pairs.csv) lists the 27 reviewed correspondences for which Global gives V6 priority. Data Overlap Check can still inspect the separate CoralHydro2k source records. These correspondences have strong provenance evidence and the original sample IDs remain unconfirmed.

Data source and licence: waterisotopes-CISE-LOCEAN (2026), *Water isotopes of sea water analyzed since 1998 at LOCEAN*, V6, SEANOE. [Dataset DOI 10.17882/71186](https://doi.org/10.17882/71186) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Reverdin et al. (2022), data description](https://doi.org/10.5194/essd-14-2721-2022)

## Updating Around Japan

1. Name new versions `11_AROUND_JAPAN_PUB_vNN_YYYYMMDD.xlsx`. Keep the verified filenames for v01 and v02. Record the version, date, source, changes and row count above.
2. Update the shared data catalogue and the distribution file list. Confirm row counts, source IDs and overlap candidates through the normal loader and Data Overlap Check.
3. Store source inputs in `original/` and superseded workbooks in `old/`. Both folders stay local and are excluded from Git, source archives and wheels.
