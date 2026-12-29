# Data Overlap Check

## Purpose

This utility page screens two datasets for possible repeated observations. It
supports source-level audit before combining datasets for statistics, figures,
or interpretation. It never changes a source workbook, confirms a duplicate,
or removes an observation.

## At a glance

**This utility identifies possible duplicate records only.** It does not alter
source workbooks, confirm duplicates, or remove records from analyses. Use it
to create an auditable candidate list before reviewing source provenance,
cruises, stations, and measurement metadata.

A session-only uploaded dataset can also be screened against a selected bundled
EnvGeo dataset. Use **Uploaded data overlay** in the sidebar and provide the
required columns. On analytical pages, **Data filtering → Duplicate-candidate
display** provides a reversible choice to show or hide candidate records; the
source records remain unchanged.

The Global selection gives V6 priority in 27 reviewed correspondences with older CISE-LOCEAN records in CoralHydro2k. Data Overlap Check retains access to the records from both sources. The original sample IDs remain unconfirmed.

## Basic workflow

1. Select a dataset pair.
2. Set the Strong and broader Review criteria in the two-column **Overlap criteria** section below the dataset pair.
3. Select **Run overlap screen**.
4. Inspect the exported tables and the side-by-side source-row viewer.
5. Check the cited source, cruise, station, date, and analytical metadata
   before recording a final decision outside the source workbook.

For each source, **Loaded** is the row count read, **Eligible** is the count with all required comparison fields before matching years and months, and **Excluded** is the count missing one or more required fields. The expandable per-field counts can overlap. The page distinguishes no eligible rows, no shared year/month, and no candidate pairs within the selected criteria.

The audit uses the same bundled data catalogue as the analysis pages.
**Around Japan** uses the active regional workbook. The page compares one selected pair at a time.

The standard screen compares rows with the same valid Year and Month. A sampling day can
be checked in the side-by-side source-row review when available, but is not a
matching requirement in the initial screen.

## Candidate classes

- **Strong candidate**: all strict coordinate, depth, salinity, and δ18O
  thresholds are met. The current provisional defaults are latitude ≤0.1°,
  longitude ≤0.1°, depth ≤5 m, salinity ≤0.1, and δ18O ≤0.1‰.
- **Review candidate**: the broader Review thresholds are met, but at least
  one strict threshold is exceeded. The current provisional Review defaults
  are latitude ≤0.2°, longitude ≤0.2°, depth ≤10 m, salinity ≤0.2, and
  δ18O ≤0.2‰.
- **Provisional one-to-one rounding-compatible match**: a stricter subset of
  Strong candidates. Every comparison is compatible with decimal precision
  inferred from imported numeric values, and each source row is linked at most
  once within a Year–Month group.

The provisional list remains a prioritised source-review list, not proof that
two observations are duplicates. Different source files can contain rounded
values, incomplete metadata, or nearby but genuinely distinct samples.
These defaults are transparent initial screening criteria, not universal
measurement-error thresholds; users can adjust them in the main-page audit controls and
should report the criteria used for a scientific result.

## Provenance review candidates

When comparing **NASA GISS global × CoralHydro2k global**, open **Provenance review candidates** after running the screen. The app applies the same rules across both bundled workbooks. Source row indices are displayed for tracing observations back to the workbooks.

- CoralHydro2k must identify the GISS Database as its source in the provenance notes. The study label, coordinates, year, depth and δ¹⁸O must match exactly after normalizing the study label and longitude.
- A pair must have a missing month or salinity in at least one source. When both months are recorded, they must agree. A missing month on one side can be reviewed if the other side records a month. Pairs with conflicting recorded months, days or salinities, or with multiple compatible matches, are omitted.
- Beside the source row indices, **GISS missing** and **Coral missing** show missing fields in each source, and **Match evidence** summarizes GISS origin and whether the recorded months agree or one is unknown. The full source note and observation values appear to the right.

These pairs are leads for checking original sample IDs and records. The provenance table is independent of the Strong and Review results and does not change which observations are displayed in analyses.

## Current bundled-data screening snapshot

The following reproducible snapshot was calculated on **2026-10-07** with the
stable v1.3.5, the bundled `11_AROUND_JAPAN_PUB_20260305.xlsx`,
`71_GLOBA_NASA_20260226.xlsx`, and
`71_GLOBAL_Atwood_et_al_2026_v02.xlsx` workbooks, and the provisional default
criteria listed above.

| Dataset pair | Candidate pairs | Strong | Review | Provisional one-to-one rounding-compatible |
| --- | ---: | ---: | ---: | ---: |
| Around Japan × NASA GISS global | 65 | 55 | 10 | 8 |
| Around Japan × CoralHydro2k global | 0 | 0 | 0 | 0 |
| NASA GISS global × CoralHydro2k global | 2,185 | 1,830 | 355 | 1,347 |

At these criteria, no candidate component joined all three bundled datasets.
The counts are **candidate pairs**, not confirmed duplicate observations, and
will change if source-workbook versions or audit criteria change. Future
screens should record their date, source versions, and criteria alongside any
reported count.

The separately bundled **EnvGeo Dataset [ECS–Japan Sea]** collection
(`01_ECS_JAPAN_SEA_Kodam_et_al_2024.xlsx`) was also checked on the same date
and criteria. Its primary reference is Kodama et al. (2024). It had **0 candidate pairs** with each of Around Japan, NASA
GISS global, and CoralHydro2k global (therefore 0 Strong and 0 Review
candidates in all three checks). This is a screening result, not evidence that
all possible relationships between the collections have been exhaustively
resolved.

## Optional display screen in analysis pages

The shared data-filter sidebar leaves all records visible by default. If an
analysis needs a sensitivity check, choose one of the reversible bundled-data
display modes and apply the settings:

- **Hide one-to-one rounding-compatible candidates (recommended)** hides only
  the provisional one-to-one subset. For each pair, the row with more filled
  provenance/analytical metadata remains visible; ties use a documented,
  deterministic source priority.
- **Hide Strong candidates broadly (screening use)** uses every Strong pair.
  Strong pairs can be one-to-many, so this is a deliberately broad sensitivity
  screen and must not be reported as confirmed de-duplication.

The display modes use the three existing pairs among Around Japan, NASA GISS
and CoralHydro2k. This audit runs on first use and is cached. Selecting
**Show all records (default)** restores visibility immediately. The environmental-note
filter for contour interpolation is a separate setting.

## Outputs

- Separate Strong and Review audit CSV files
- A provisional one-to-one rounding-compatible CSV
- The full Strong and Review candidate audit CSV
- English and Japanese audit-column guide CSV files

Use **Inspect one Provisional one-to-one candidate pair** to view the two
original rows side by side before making a decision.

**Record a provisional-candidate decision** is optional and is not required
for ordinary screening. It can record **Pending**, **Confirmed duplicate**, or
**Keep both**, together with source evidence or a next check. Any decision
remains only in the current browser session until the separate review-decision
CSV is downloaded. It does not alter a workbook, create a persistent manifest,
or control the reversible display screens.
This provisional tool is intended for a small number of candidates; the decision CSV cannot currently be reloaded to resume a review. A recorded display action is not applied to current displays, filters, or source data, even for a confirmed decision.

The audit includes source names, source-row IDs, citation fallbacks, absolute
and signed differences, strict-threshold flags, and rounding allowances. The
`Right_minus_Left` columns always mean the right selected dataset minus the
left selected dataset.

**Candidate pairs** count combinations of left and right source rows. They can
therefore exceed the number of unique records when one row has several nearby
matches. Before the candidate metrics, the page reports the total rows loaded
from each selected source; it also reports the number of unique source rows
represented in candidate pairs on each side.

## Uploaded data

A session-only uploaded table can be compared with one bundled reference
dataset after required columns are assigned in the sidebar. Two uploaded
tables are not compared on this page. Uploads remain in the current browser
session and are never written by the app.

## Limits and planned use

The decimal-precision check is an audit estimate based on imported numeric
values; it is not a measurement-uncertainty model. The optional display
screens are reversible sensitivity tools; the default retains all observations.
Persistent decisions or permanent exclusions are outside the current workflow
and would require a separate, source-reviewed process if they become needed.
