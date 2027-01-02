EnvGeo-Seawater is an interactive application for exploring seawater isotope
and hydrographic data. Its current core collection is the **EnvGeo Dataset
[ECS–Japan Sea]**, comprising more than 2,000 samples. Its primary reference
is **Kodama et al. (2024)**. Maps, 3D/4D views, relationship plots, and depth profiles can
be used to explore salinity, temperature, d18O, dD, sampling period, and
location.

The EnvGeo Dataset is centered on seawater stable-isotope measurements made by
Toyoho Ishimura of the EnvGeo Laboratory, Kyoto University, using consistent
analytical procedures. The analyses were performed using a Picarro L2130-i at
the National Institute of Technology, Ibaraki College and Kyoto University.
Hydrographic variables and separate
reference datasets have their own sources; see **Data Sources** for details.

The reference collection includes observations from individual studies of waters around Japan and the North Pacific. Global includes the **NASA GISS Global Seawater Oxygen-18 Database**, **PAGES CoralHydro2k**, and **CISE-LOCEAN V6**. Before filtering, the cumulative selections contain **2,222** records in EnvGeo, **4,245** in EnvGeo + Around Japan, and **63,931** in EnvGeo + Global.

**New in version 1.3.7.** Around Japan and Global add **1,604** Tsugaru Strait ship-based records from **Wakita et al. (2023)**. Global also adds **15,566** records from **CISE-LOCEAN V6**. See the **Data Sources** tab for original source links.

The Global selection gives V6 priority in 27 reviewed correspondences with older CISE-LOCEAN records in CoralHydro2k. Data Overlap Check retains access to the records from both sources. The original sample IDs remain unconfirmed.

Cite the original dataset sources shown in **Data Sources** and **Filtered dataset** when using results.

Further laboratory datasets may be added only after their publication and
provenance records are available.

Where a page provides a download control, figures may be exported for research
and educational use. Please also cite this application using the guidance in
the repository README and release materials.

[Laboratory website](https://envgeo.h.kyoto-u.ac.jp/sw_jpn/)

Developed and released by Toyoho Ishimura, Kyoto University, using Python and
Streamlit.

**AI-assisted development:** From version 1.3 onward, development has made
substantial use of OpenAI Codex and Anthropic Claude Code for code review,
implementation drafting, refactoring, test design, bug investigation, and
documentation. AI tools are not authors or co-developers. The human author
retains responsibility for scientific and design decisions, final review,
verification, and published content.
