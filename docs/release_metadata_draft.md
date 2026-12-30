# Release and Zenodo Metadata Draft

[日本語版](release_metadata_draft_Japanese.md)

This document contains a draft for the next release and the historical v1.3.5 record.

## Draft description for the next release (development build `1.3.7.dev0`)

EnvGeo-Seawater is an interactive Python and Streamlit application for seawater isotope and hydrographic data. The current development build loads 2,222 records in EnvGeo Dataset, 4,245 in EnvGeo + Around Japan, and 63,931 in EnvGeo + Global. These selections share observations.

The integration adds 1,604 ship-based Tsugaru Strait records to Around Japan and Global, and 15,566 CISE-LOCEAN V6 records to Global. Global gives V6 priority in 27 reviewed pairs with the older version. The source code is MIT-licensed. Cite and distribute the data under their source-specific terms. [Wakita et al. (2023), JAMSTEC](https://doi.org/10.17596/0002745) · [CISE-LOCEAN V6, SEANOE](https://doi.org/10.17882/71186) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Redistribution audit](dataset_redistribution_audit.md)

Record the stable version, tag, commit, publication date and version DOI once the stable release is finalized.

## Published v1.3.5 record

### Core metadata

| Field | Draft value |
|---|---|
| Title | EnvGeo-Seawater: An Interactive Platform for Exploring Seawater Isotope and Hydrographic Data |
| Release label | EnvGeo-Seawater v1.3.5 |
| Version | 1.3.5 |
| Author | Toyoho Ishimura |
| ORCID | <https://orcid.org/0000-0001-9708-3743> |
| Affiliation | Graduate School of Human and Environmental Studies, Kyoto University, Japan |
| License | MIT |
| Source repository | <https://github.com/envgeo/seawater_map> |
| Release date | 2026-10-17 |
| Release commit | `193346d012e9bbae5d2e8e5f283ac4b4d512eeda` |
| Version DOI | <https://doi.org/10.5281/zenodo.23428743> |
| Concept DOI (all versions) | <https://doi.org/10.5281/zenodo.23117783> |
| Zenodo record | <https://zenodo.org/records/23428743> |

### Short description

EnvGeo-Seawater is an interactive Python and Streamlit platform for exploring
seawater isotope and hydrographic data. It integrates approximately 50,000
cited records, including NASA GISS and PAGES CoralHydro2k reference datasets,
with regional reference data and the EnvGeo Dataset [ECS–Japan Sea] core
collection (primary reference: Kodama et al. 2024). The application supports mapping, 2D–4D visualization,
salinity–isotope relationships, T–S diagrams, depth profiles, vertical
sections, and session-only comparison with user-supplied data.

### Keywords

`seawater isotopes`; `oceanography`; `hydrography`; `stable isotopes`; `data
visualization`; `Streamlit`; `Python`

### Stable-release scope

The stable public repository contains pages 03, 04, 05, 31, 32, 34, 35, 37,
53, and historical archive page 80. Development pages 90 and 91, and the
local diagnostic Page 99, are excluded from the stable release, its wheel,
GitHub Release, and Zenodo archive.

### Finalization steps

1. Create the final commit and confirm its GitHub Actions CI result.
2. Tag that exact stable commit as `v1.3.5`.
3. Build the wheel from a clean checkout of the tag and record its SHA-256.
4. Create the GitHub Release from the tag, using the title and description
   above.
5. Publish the matching Zenodo archive; then add its version DOI to
   `CITATION.cff`, README citation text, and this record.

The citation instruction remains: cite EnvGeo-Seawater **and** each original
data provider used in the analysis.
