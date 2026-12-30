# Dataset Redistribution Evidence Audit

**Status:** release-evidence audit, initially reviewed 2026-09-25,
workbook/package scope rechecked 2026-09-30, and derived-asset records
verified 2026-10-03. The development additions of Wakita and CISE-LOCEAN V6 were recorded on 2026-12-30. This is a release-planning record, not legal advice. It supplements the concise
[`provenance_inventory.md`](provenance_inventory.md).

## Purpose and release rule

EnvGeo-Seawater currently reads consolidated workbooks and CSVs from
`dataset/`.  A source being downloadable, cited, or visible in a public
repository does **not** by itself establish that the derived workbook may be
redistributed in a Git repository, Python wheel, Zenodo archive, or another
release artifact.

The project policy is to retain the current scholarly-use approach: identify
the dataset DOI or canonical source, cite it as requested, record access date
and transformations, and do not present third-party data as project-owned.
This audit does not call for removing the currently cited public workbooks. No
general enquiry is planned for the established sources below. Check the terms
and scope of distribution of each new source separately.

### Recorded current-distribution decision for NASA GISS and CoralHydro2k

The project has decided to continue the current scholarly-use distribution of
the NASA GISS and PAGES CoralHydro2k-derived workbooks through public use and
manuscript submission. This decision is based on their traceable public source
records, the documented source-to-workbook checks and transformations, and the
project's prior communication about data-quality findings. Retain the source
URL, version, DOI where applicable, access date, required citation, and
transformation record. Do not describe either dataset as project-owned.

Private correspondence, contact details, replies, and attachments are not
release metadata and must not be copied into the repository, wheel, release
notes, Zenodo archive, or public documentation. Reconsider the decision only
if an explicit restriction, a rights-holder request, or a concrete reviewer
concern arises.

### Historical package-data decision (2026-09-28)

All `dataset/*.xlsx` workbooks at that date were included in the EnvGeo-Seawater
package. This is the project's documented scholarly-use distribution decision
for the current cited, public data collection. Each workbook must retain its
source citation, DOI or canonical source where available, access date, and
known project-side schema or display transformations. Inclusion does not make
the underlying records project-owned, and does not automatically apply to a
future dataset added to the collection.

### Verified package snapshot (2026-09-30)

A read-only comparison confirmed that the five `dataset/*.xlsx` workbooks
selected by `pyproject.toml` are byte-identical in the canonical working
folder and the stable `seawater_map` clone. Their filenames, worksheet names,
row/column counts, and SHA-256 checksums are recorded in
[`provenance_inventory.md`](provenance_inventory.md). No workbook content was
modified by this audit. The tracked `local_data/user_data.xlsx` sample is a
zero-row, 22-column public template in both locations. On 2026-10-03, its
workbook metadata was regenerated without a local absolute-path field; its
headers, zero-row state, and visible template formatting were retained.

The unused legacy files `data/reference.xlsx` and
`data/seawater_data_sample.xlsx` were removed from both application trees on
2026-10-03. Byte-identical recovery copies are retained only in a local
historical archive outside the application and public-release trees; they are
not wheel, GitHub Release, or Zenodo inputs.

## Findings by resource

| Resource | Evidence confirmed | Ongoing release safeguard | Packaging decision now |
|---|---|---|---|
| `local_data/user_data.xlsx` | Project-created, zero-value template; headers, zero-row state, visible formatting, and absence of a local absolute-path metadata field were verified 2026-10-03. | Maintain its zero-value state and metadata-safe workbook form in public synchronization. | May remain tracked and bundled as a sample. |
| Natural Earth land and derived coastline CSVs | Natural Earth states that its data are public domain. Natural Earth 50m land is documented separately; 50m/110m CSV intermediates, output checksums, and numerical correspondence were verified 2026-10-03. | Retain credit, intermediate-file record, and output checksums. Original raw-download checksums were not retained. | Included under the documented public-domain source record. |
| Derived `bathymetry/GEBCO_2025_6min.nc` | GEBCO states that the Grid is public domain and allows redistribution subject to attribution, disclaimer, and non-navigation terms. NetCDF history, retained generator, grid dimensions, and output checksum were verified 2026-10-03. | Retain the GEBCO 2025 citation, disclaimer, non-navigation notice, generator, and output checksum. Original input-grid checksum was not retained. | Included under the documented GEBCO source record. |
| `01_ECS_JAPAN_SEA_Kodam_et_al_2024.xlsx` | Publication DOI/citation, analytical record, current row count, and output checksum are recorded. | Preserve the source location, version/access date when available, citation, and transformation record. | Included in the current package under the documented scholarly-use policy. |
| `11_AROUND_JAPAN_PUB_v03_20261229.xlsx` | 419 rows matching the original v01 workbook. Four regional source labels, citations, current row count, and output checksum are recorded. | Preserve the row/source mapping, citations, and transformations for contributing records. | Included in the current package under the documented scholarly-use policy. |
| `71_GLOBA_NASA_20260226.xlsx` | `data_text/NASA_references.md` records the GISS reference URL, database v1.22 citation, source URL, and access date **2026-03-01**. `external_dataset_workbook_notes.md` records the 25,514-row comparison, schema labels, and `Transect = Nasa_database`. | Retain the source/version/access record, the `Transect` convention, and the change record. Review only if an explicit restriction, reviewer concern, or rights-holder request arises. | Retain current scholarly-use distribution with citation; do not represent it as project-owned. |
| `71_GLOBAL_Atwood_et_al_2026_v02.xlsx` | `data_text/CoralHydro2_references.md` records the NCEI study URL, project DOI, cited Atwood et al. reference, and access date **2026-03-16**. `external_dataset_workbook_notes.md` records the 18,598-row comparison, source-column mapping, the 2026-10-06 short-reference completion, `Transect` field, and date-format representation. | Retain the DOI, source/access record, requested citation, and change record. Review any study-specific restriction if it is identified. | Retain current scholarly-use distribution with citation; do not represent it as project-owned. |
| `72_GLOBAL_RECENT_REPORTS_20260302.xlsx` | It is a 35-row project compilation currently labelled Sakamoto et al. (2022); its current output checksum is recorded. | Preserve its row/source mapping, citations, and transformations for report-derived records. | Included in the current package under the documented scholarly-use policy. |
| `12_Wakita_Tsugaru_20250404.csv` | Ship-based records from the JAMSTEC update of April 4, 2025. Around Japan and Global include 1,604 records. [Primary JAMSTEC dataset](https://doi.org/10.17596/0002745) | Retain the primary citation and DOI, source row numbers, quality flags and reasons for holds. | Secondary use in the visualization database is approved in principle. Confirmation of GitHub and wheel distribution scope is planned. |
| `73_CISE_LOCEAN_V6_133142.csv` | Derived from SEANOE V6 file 133142. Global includes 15,566 records. [Primary SEANOE dataset](https://doi.org/10.17882/71186) | Retain attribution, the licence link, the description of adaptations, source row numbers, reported and pre-adjustment values, quality flags and reasons for holds. | Included in the development package under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| `73_CISE_LOCEAN_V6_priority_pairs.csv` | EnvGeo crosswalk for the 27 reviewed pairs for which Global gives V6 priority. | Keep the matching evidence and source CoralHydro2k rows. Original sample IDs remain unconfirmed. | Bundled for the development Global loader. |

## Scientific-provenance consequence for T–S Stage 2

The NASA GISS database documentation cautions that temperature can be either
in-situ or potential temperature and that original references may be needed to
resolve missing information.  Therefore the current global workbook must not
be treated as a uniform, TEOS-10-ready source for automatic SA/CT conversion.
Any Stage 2 calculation needs row-level declarations for salinity type,
temperature type, pressure/depth, and latitude/longitude, with an explicit
skip/fallback for rows without verified metadata.

## Terms review result (2026-09-25)

**NASA GISS.** The database page provides a specified v1.22 citation and a
research download, while describing a collection assembled from independent
sources. The project will use the database under ordinary scholarly practice:
retain its requested citation, source URL, access date, and transformation
record. No additional contact is planned before release or manuscript
submission. If a rights-holder, reviewer, or explicit restriction raises a
concern, reassess the affected records promptly.

**Known NASA selection convention.** The source database has no transect
metadata usable by the application. For the application's sub-dataset selector,
every NASA row is assigned `Transect = Nasa_database`. This is an application
grouping label, not a source-supplied oceanographic transect and must be
described as such in future data documentation.

**PAGES / NCEI.** The collection has a public study page, a dataset DOI, and a
specified scholarly citation. NCEI's general policy distinguishes federally
produced data from external deposits, and the CC BY 4.0 on the ESSD article is
the article licence rather than a substitute dataset licence. The project will
retain the existing cited-workbook distribution with complete provenance. No
additional contact is planned before release or manuscript submission. Any
explicit study-level restriction or request will be recorded and acted on.

## Evidence package for future additions or changes

For a new source, or when replacing a currently bundled workbook, add a small
machine- and human-readable record for each source:

1. Dataset title, owner/publisher, canonical landing URL, DOI or identifier.
2. Dataset version, retrieval date, original filename/checksum, and local
   output checksum.
3. Licence or terms where stated, plus required attribution and any known
   restrictions.
4. Exact input rows/fields used and every transformation, filter, unit change,
   or manually curated correction.
5. Required scientific citation and acknowledgement text.
6. Recorded scholarly-use decision and any restriction or escalation path that
   becomes relevant.

## Development additions and distribution evidence (2026-12-30)

| Source and package scope | Distribution evidence and follow-up | Information to retain with the distribution |
|---|---|---|
| Wakita et al. (2023), *Ship-based Time-series Data at the Tsugaru Strait*, JAMSTEC. The April 4, 2025 update supplies `12_Wakita_Tsugaru_20250404.csv`, with 1,604 records in Around Japan and Global. | Secondary use in the visualization database has been approved in principle. Confirm the scope of CSV distribution on GitHub and inclusion in the wheel as a precaution. Record the scope for sdist and Zenodo if those artifacts include the data. | Primary JAMSTEC citation and DOI, source row numbers, reported values, flags and reasons for holds. Seven US476/OS1 rows with unconfirmed longitude are held out. Two salinity values and three depth values are held only for analysis of the affected fields. This addition covers ship-based observations. [JAMSTEC dataset](https://doi.org/10.17596/0002745) |
| waterisotopes-CISE-LOCEAN (2026), *Water isotopes of sea water analyzed since 1998 at LOCEAN*, SEANOE, V6 file 133142. Global includes 15,566 records in `73_CISE_LOCEAN_V6_133142.csv`. | The saved DataCite metadata records CC BY 4.0 for the dataset. Give credit, link the licence and indicate adaptations when redistributing. | Record schema normalization, pressure-to-depth conversion, preservation of source row identifiers and reported and pre-adjustment values and flags, four held rows with conflicting dates, and the hold on δ¹⁸O and d-excess only for Ovide2016 source row 1928. [SEANOE dataset](https://doi.org/10.17882/71186) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `73_CISE_LOCEAN_V6_priority_pairs.csv` | EnvGeo's reviewed crosswalk between the older source records and V6. | Global gives V6 priority in the 27 pairs with strong provenance evidence. The source workbook retains the CoralHydro2k rows for inspection in Data Overlap Check. Original sample IDs remain unconfirmed. |

**CISE-LOCEAN primary-source check (2026-12-30).** The saved DataCite record for the dataset DOI confirms the provider, 2026 citation year, SEANOE publisher and CC BY 4.0. The local copy of the original SEANOE file `133142.csv` contains **15,570 source records** (SHA-256 `98c404b703f0cbee9162ba99b64401106e1dbfcc74375292f30c30a5bf40594e`), of which 15,566 are bundled after the four date holds. The version field in the saved DataCite record is empty. The V6 label and file number follow the SEANOE distribution record. On 2026-12-28, the SEANOE download labelled `Wisotopes-V6 in CSV format (1998-2025 data)` (file 133142) matched the retained original byte for byte, and the SEANOE record displayed CC BY 4.0. The retained file still matches the SHA-256 recorded in that check. The live page could not be retrieved on 2026-12-30. Cite the dataset DOI for V6 and the 2022 article for the methods. [SEANOE primary record](https://www.seanoe.org/data/00600/71186/) · [DataCite DOI metadata](https://api.datacite.org/dois/10.17882/71186) · [Reverdin et al. (2022)](https://doi.org/10.5194/essd-14-2721-2022)

The development package explicitly lists these three CSVs and the current regional workbook, `11_AROUND_JAPAN_PUB_v03_20261229.xlsx`. A prior development wheel and sdist contained byte-identical copies of the three CSVs. Record archive contents and source permissions separately. Keep archived source and superseded files and private correspondence out of release artifacts. See the [dataset version register](../dataset/README.md) and [provenance inventory](provenance_inventory.md).

## Recommended release sequence

1. Maintain this evidence package for the project-owned and regional workbooks;
   add source-level detail when a workbook is changed or a new source is added.
2. Retain DOI/source, access-date, citation, and transformation records for
   each third-party source. Confirm any unresolved channel-specific distribution
   scope.
3. Check the explicit list of workbooks and CSVs and their source citations and
   provenance in the artifacts for each distribution channel.
4. Record this mode in `pyproject.toml` package-data declarations,
   README installation instructions, release notes, and Zenodo metadata.

## Primary sources checked

- NASA GISS, *Global Seawater Oxygen-18 Database*: <https://data.giss.nasa.gov/o18data/>.
- NASA, *Science Data Licenses*: <https://science.data.nasa.gov/about/license>.
- NOAA NCEI, *CoralHydro2k directory*: <https://www.ncei.noaa.gov/pub/data/paleo/coral/coralhydro2k/>.
- NOAA NCEI, *Open Data Policy*: <https://www.ncei.noaa.gov/sites/default/files/2023-12/NCEI%20PD-10-2-02%20-%20Open%20Data%20Policy%20Signed.pdf>.
- Atwood et al. (2026), *PAGES CoralHydro2k Seawater δ18O Database*: <https://doi.org/10.5194/essd-18-1921-2026>.
- Natural Earth, *Terms of Use*: <https://www.naturalearthdata.com/about/terms-of-use/>.
- GEBCO, *Grid terms of use*: <https://www.gebco.net/data-products/gridded-bathymetry/terms-of-use>.
