# Shared Utility Module Refactoring Plan

`envgeo_utils.py` is the stable compatibility layer currently used by all
pages. It has grown to include data loading, sidebar controls, quality flags,
plot helpers, and overlap-audit logic. Do not split it while v1.3.5 behaviour
and the current stable-release baseline are being stabilised.

After that baseline, extract responsibilities into focused private modules:

1. data loading and normalization;
2. shared sidebar filters and user-data integration;
3. quality flags and metadata helpers;
4. overlap-audit criteria, screening, and annotations; and
5. shared plotting and layout helpers.

Keep `envgeo_utils.py` as a backwards-compatible facade that re-exports the
public functions used by pages and tests. Each extraction must preserve
outputs, use the existing test suite, and avoid changing source workbooks.
