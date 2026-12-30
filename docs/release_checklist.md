# EnvGeo-Seawater Release Checklist

Use this checklist before uploading a test site, updating GitHub, creating a release, or archiving a version with Zenodo.

[日本語版](release_checklist_Japanese.md)

This checklist supports development and pre-release checks. Create the formal
GitHub Release and Zenodo archive from a reviewed commit of the stable
`seawater_map` repository.

## 1. Local Environment

### Next release candidate (development build `1.3.7.dev0`)

- [x] The bilingual draft describes the development counts (EnvGeo Dataset 2,222, Around Japan 4,245, Global 63,931), the scope of the 1,604 Wakita and 15,566 CISE-LOCEAN V6 records, and V6 priority in 27 Global pairs. [Metadata draft](release_metadata_draft.md)
- [x] Development commit `caa8ad0` passed the test-and-wheel jobs on Python 3.10 / Streamlit 1.55.0 and Python 3.12 / Streamlit 1.63.0. Development Cloud confirmed Mapping contour rendering, matching JSON/TXT exports and JSON restore. [CI #140](https://github.com/envgeo/envgeo-seawater/actions/runs/52699397128)
- [ ] Confirm Wakita's GitHub and wheel distribution scope as a precaution, and document the scope for other relevant channels such as sdist and Zenodo. Check V6 attribution, CC BY 4.0, version, DOI and the description of adaptations in each artifact. [Redistribution audit](dataset_redistribution_audit.md)
- [ ] Build the wheel and sdist from a clean checkout of the reviewed stable candidate. Confirm the three CSVs, citations, bilingual manual and screenshot are included, and the raw and superseded files and internal records are excluded. Repeat the stable CI, Cloud and documentation-site checks.

### Version 1.3.6 release record

- [x] Released the reviewed stable commit
  `43607fbe28cb51c32d26c9744b8a59fa38c46511` as
  [GitHub Release v1.3.6](https://github.com/envgeo/seawater_map/releases/tag/v1.3.6).
- [x] Python 3.10 and 3.12 test-and-wheel jobs passed on that commit in
  [GitHub Actions #99](https://github.com/envgeo/seawater_map/actions/runs/50795955446),
  including isolated wheel verification.
- [x] The user uploaded the reviewed wheel and sdist to
  [PyPI 1.3.6](https://pypi.org/project/envgeo-seawater/1.3.6/). The following
  SHA-256 hashes match the local release files, files downloaded from PyPI,
  and the hashes in PyPI metadata (verified 2026-12-22):
  - `envgeo_seawater-1.3.6-py3-none-any.whl`: `b9b0a6333925e88b4fdc54df618d51d2fcd2d0ff4d77b6a4d0b03ca26905d220`
  - `envgeo_seawater-1.3.6.tar.gz`: `629bb101c7467a142da550a550368aad7296540a871c31a1ab0a70463476fb38`
- [x] Zenodo published the v1.3.6 record on 2026-12-22. Its version DOI is
  <https://doi.org/10.5281/zenodo.25512099>.
- [x] On 2026-12-22, checked the published GitHub Release via a cache-bypassing
  API request: its English and Japanese citation text gives the v1.3.6 version
  DOI and the all-versions DOI, without describing the version DOI as pending.
- [x] On 2026-12-22, checked the published Zenodo record via a cache-bypassing
  API request: its English and Japanese descriptions include the correct v1.3.6
  DOI, omit the v1.3.5 DOI sentence, and use 「全バージョン共通のDOI」 in Japanese.
- [x] On 2026-12-22, the user confirmed that the v1.3.6 version DOI appeared
  on the Home and Cite screens of both the public stable and public development
  apps. This is a user-reported browser check; the automated browser in this
  environment could not load the public apps.
- [x] Preserved the v1.3.5 record and its existing metadata draft as history.

### Version 1.3.5 (2026-10-17)

- [x] Public-page scope, v1.3.5 metadata, bilingual README/manual wording,
  provenance records, and release drafts reviewed.
- [x] Python 3.10 and 3.12 CI, repository-health checks, and wheel build
  passed for the reviewed candidate.
- [x] Created the GitHub Release from reviewed `seawater_map` commit
  `193346d012e9bbae5d2e8e5f283ac4b4d512eeda` with tag `v1.3.5`.
- [x] Confirmed the matching Zenodo archive and recorded version DOI
  <https://doi.org/10.5281/zenodo.23428743> in citation and paper files.

### Release candidate 1.3.4 (2026-09-28)

- [x] Python 3.12 / Streamlit 1.63 / Plotly 5.24 environment used for the
  final test run.
- [x] `python -m pytest -q test` completed: **302 passed, 1 warning**.
  The warning is Pytest's future deprecation notice for a class-scoped fixture;
  it is not an application test failure and remains a maintenance follow-up.

### Earlier manual smoke evidence (repeat after the release commit)

The following exploratory checks were completed during the release-candidate
review. They provide useful evidence, but do **not** replace the final manual
check against the committed stable release and its deployment.

- [x] Home opened, and the local-only `99_Environment_Check.py` page was absent
      from the public sidebar.
- [x] Mapping, T–S Diagram, and Depth Profile opened without an application
      error; data selection and `Apply settings` updated the displayed result.
- [x] A Mapping background tile loaded successfully.
- [x] No application error screen was present. A static public-file and wheel
      audit separately checked for absolute local paths and credential-like
      values.

- [ ] Confirm the intended Python environment is active.
- [ ] Verify Python 3.10 with Streamlit 1.55.0 and Python 3.12 with Streamlit 1.63.0, both with Plotly 5.24.
- [ ] Confirm `requirements.txt` and the built wheel declare Streamlit >=1.55.0 and <=1.63.0.
- [ ] Run the local environment checker if needed:

```bash
streamlit run tools/env_check_streamlit.py
```

- [ ] Export the environment report as CSV or PDF when useful for release records.

## 2. Basic App Startup

- [ ] Start the app locally:

```bash
streamlit run home.py
```

- [ ] Confirm `home.py` opens successfully.
- [ ] Confirm the app version and date match the release state being checked.
- [ ] Confirm the Home tabs load: Main, About, Data Sources, Manual, Update History, and Japanese information where applicable.

## 3. Sidebar And Filtering

- [ ] Confirm `Data filtering` appears in the sidebar.
- [ ] Confirm the note about clicking `Apply settings` is visible.
- [ ] Confirm `Area filter preset` changes the initial Longitude / Latitude range.
- [ ] Confirm manual Longitude / Latitude slider adjustment still works after choosing an area preset.
- [ ] Confirm `Apply settings` updates figures after changing filters.
- [ ] Confirm `Details and statistics of filtered data` opens and exports CSV correctly.

## 4. Main Visualization Pages

Open each page and perform a light visual check.

- [ ] `03_[Interactive]_2Dplus_Visualizer.py`
- [ ] `04_[Interactive]_3D_4D_Visualizer.py`
- [ ] `05_[Utils]_User_Data_Check_Quick_Visualizer.py`
- [ ] `06_[Utils]_Data_Overlap_Check.py` — run the audit, inspect Strong and Review results, and verify all three audit CSV downloads.
- [ ] `31_Salinity-d18O_Relationship.py`
- [ ] `32_Isotope_Hydrographic_Mapping.py`
- [ ] `34_T-S_diagram.py`
- [ ] `35_Custom_Parameter_Plot.py`
- [ ] `37_Depth_Profile.py`
- [ ] `53_Vertical_Section_Visualizer.py`
- [ ] `80_Correlation_Overview.py`

For each page:

- [ ] Data source selection works.
- [ ] Filtering works after `Apply settings`.
- [ ] Main figures render without errors.
- [ ] Captions, help buttons, and labels are understandable.
- [ ] `Sampling Location Map` renders correctly where present.
- [ ] `Map controls` and `Map style` work where present.
- [ ] No obvious text overlap or layout break appears.
- [ ] On the Mapping release candidate, restore a JSON generated by v1.3.6. Confirm that the restore panel reports applying the default ON for NASA GISS `(X)` exclusion, and that a JSON with an explicit OFF restores OFF. Verify that scatter and CSV retain the observations and original notes, and that the contour CSV distinguishes interpolation eligibility and the exclusion reason from marker visibility.

## 5. Figure Export

- [ ] Confirm 2D Matplotlib figures show `Download image` below the figure.
- [ ] Confirm downloaded PNG files open correctly.
- [ ] Confirm figure titles fit within downloaded images, especially Depth Profile.
- [ ] Confirm file names are reasonable and do not contain unsafe characters.
- [ ] Decide whether Plotly figures and maps should rely on the Plotly modebar camera/export behavior for this release.

## 6. User Data Upload

- [ ] Confirm the bundled zero-value sample `local_data/user_data.xlsx` is
      labeled `User Excel data` and appended once to each reference source
      without entering browser-upload session state.
- [ ] Confirm the public sample contains no researcher measurements and that
      researcher-owned data are configured through an external path.
- [ ] Confirm the integrated beta upload workflow still works.
- [ ] Confirm uploaded data are visually distinguishable from reference data.
- [ ] Confirm uploaded data remain session-only and are not saved to disk or server storage.
- [ ] Confirm common column aliases are standardized where supported.
- [ ] Confirm uploaded-data quality summaries are visible where supported.
- [ ] Confirm the User Data Check & Quick Visualizer accepts CSV/XLSX uploads and keeps them session-only.

## 7. Local-Only And Development Pages

- [x] Exclude `pages/99_Environment_Check.py` from the public repository and deployment; retain it only in the local development working copy.
- [x] `pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py` is the public User Data Check & Quick Visualizer for upload-first quality review and 2D/3D/4D exploration.
- [ ] If reviewing the development/test deployment, separately confirm that
      `pages/90_Integrated_Visualizer_beta.py` remains clearly experimental.
      It is not a stable-release acceptance item and is excluded from the
      stable `seawater_map` application and user-facing documentation website.
- [ ] Decide whether beta pages should be shown publicly, hidden, or documented as experimental.
- [ ] Confirm public deployment files exclude private notes and unpublished or restricted EnvGeo project data. Check third-party records against their documented provenance and applicable publication and reuse conditions.

## 8. Tests

- [ ] Run the core test suite:

```bash
pytest -q test/test_envgeo_utils.py test/test_repository_health.py
```

- [ ] Run the broader test suite when preparing a GitHub release:

```bash
pytest
```

- [ ] Review any skipped or expected-failing tests.
- [ ] If a test fails because of an intentional page-list change, update the test or document the reason.

## 9. Documentation

- [x] Confirmed `README.md` reflects the current public-facing state.
- [x] Confirmed `README_Japanese.md` reflects the current public-facing state.
- [x] Added the [English](validation_summary.md) and [Japanese](validation_summary_Japanese.md) validation summaries to the local source and checked the links between them.
- [ ] Compare the release candidate with the tested source commit `c5c87f7`. If they differ, review the changes and update the stated scope and last-updated date as needed. Verify that the commit and release tag links resolve, and that the summaries identify the tested source separately from the v1.3.6 tag and published wheel.
- [ ] Verify that the absolute links in both READMEs open the corresponding summaries when the documents are available on GitHub. Check the English README link in the package description prepared for PyPI.
- [ ] Verify that the files selected for publication and distribution exclude private validation records.
- [x] Confirmed `data_text/update_log.md` includes the latest unreleased changes.
- [x] Confirmed `data_text/update_log_Japanese.md` includes the latest unreleased changes.
- [x] Confirmed beta, archive, and local-development pages are clearly described.
- [x] Confirmed citation and data-source guidance are understandable.
- [x] Created the bilingual, figure-supported static documentation website from
  the reviewed manuals. It documents the stable public scope only and contains
  no private paths, data, tokens, or internal records.
- [x] Published the documentation website through GitHub Pages and verified the
  public URLs, navigation, images, and links:
  <https://envgeo.github.io/seawater_map/>.
- [ ] Update the laboratory website after the stable URL, release version,
  public-page scope, documentation URL, and Zenodo DOI are final. Keep its
  description aligned with the stable `seawater_map` release: the verified dataset counts and sources for that release, and the
  user-data upload/plot capability. Do not retain superseded version numbers,
  draft DOI wording, or pages excluded from the stable release.

## 10. GitHub Release Preparation

- [ ] Confirm the repository destination and branch.
- [ ] Confirm no temporary files, private files, downloaded reports, or local cache files are staged.
- [ ] Review changed files before committing.
- [ ] Use a clear commit message describing the release-preparation scope.
- [ ] Tag the release only after local checks and public test deployment checks pass.

## 11. Streamlit Deployment

- [ ] Confirm the deployment repository includes required files:
  - `home.py`
  - `envgeo_utils.py`
  - `pages/`
  - `dataset/`
  - `data/`
  - `data_text/`
  - `coastline/`
  - `requirements.txt`
  - `runtime.txt` if used by the deployment platform.
- [ ] Confirm excluded local-only pages are actually excluded if needed.
- [ ] Open the deployed app and repeat a short smoke test:
  - Home opens.
  - T-S page opens.
  - Mapping page opens.
  - Depth Profile opens.
  - Integrated Visualizer beta opens if included.

## 12. Package-index publication (PyPI)

### Version 1.3.5 publication record (2026-10-17)

- [x] Published the reviewed v1.3.5 wheel and source distribution to TestPyPI
      and confirmed the project page.
- [x] Published the same reviewed v1.3.5 distributions to PyPI as
      `envgeo-seawater` and confirmed `pip show envgeo-seawater` reports
      version 1.3.5.

### Reusable checks for a future release

- [ ] Build and run `twine check` on the intended final distribution artifact.
- [ ] Inspect the TestPyPI project page for README rendering. Before the PyPI
      upload, replace README links and image references that are relative to the
      repository with durable absolute GitHub or GitHub Pages URLs as needed.
      TestPyPI files are immutable; a broken relative link found there must be
      corrected in the final source before the separate PyPI upload.
- [ ] Upload the intended artifact to TestPyPI and install it in a new macOS
      environment. Use conda-forge only for compiled geospatial prerequisites
      where required, then install this package with `pip`.
- [ ] Confirm the TestPyPI installation can launch the application and repeat
      the short smoke test.
- [ ] After the final tag is verified, publish the same reviewed artifact to
      PyPI as `envgeo-seawater`, using Trusted Publishing or a secure manual
      upload; never commit a PyPI token.
- [ ] Repeat the clean macOS `pip install envgeo-seawater` and launch check.
- [ ] A conda-forge recipe/feedstock is a useful later improvement, but is not
      a release blocker once the PyPI path is verified.

## 13. Zenodo / DOI Preparation

- [ ] Enable the `seawater_map` GitHub repository in Zenodo before creating the
      GitHub Release, so that the tagged release is automatically archived.
- [ ] Confirm the GitHub release is final before creating the Zenodo archive.
- [ ] Confirm title, authors, affiliations, license, and description.
- [ ] Confirm the archived version matches the release tag.
- [ ] Record a wheel SHA-256 only for a wheel rebuilt from the clean tagged
      checkout. CI wheel artifacts are inspection evidence, not release or
      Zenodo distribution files.
- [ ] Record the version DOI and concept DOI in the README and citation files
      after the archive is created. This follow-up documentation commit is not
      part of the immutable tagged archive unless a DOI was reserved in advance.

## 14. Post-release Follow-Up

- [ ] Confirm pytest coverage is meaningful and not only superficial.
- [ ] Confirm examples and user documentation are sufficient for reviewers.
- [ ] Confirm installation instructions are reproducible on a clean environment.
- [ ] Confirm citation instructions include both EnvGeo-Seawater and original data providers.
