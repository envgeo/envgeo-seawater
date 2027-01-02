#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EnvGeo-Seawater home page and application overview.

EnvGeo-SeawaterのHome画面とアプリケーション概要を表示する。
"""

import re
from pathlib import Path

import streamlit as st

import envgeo_assets
import envgeo_utils


# =============================================================================
# Page configuration / ページ設定
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent


# =============================================================================
# Online documentation / オンライン利用ガイド
# =============================================================================
# Use the stable online guides and show provenance from the installed bundle.
# 通常の利用ガイドは正式版を参照し、来歴は同梱文書を表示する。
ONLINE_MANUAL_EN_URL = "https://envgeo.github.io/seawater_map/"
ONLINE_MANUAL_JA_URL = "https://envgeo.github.io/seawater_map/index_Japanese.html"

st.set_page_config(
    page_title="EnvGeo Seawater Isotope Database",
    initial_sidebar_state="auto",
    menu_items={
         'Get Help': 'https://envgeo.h.kyoto-u.ac.jp/sw_jpn/',
         'Report a bug': 'https://github.com/envgeo/seawater_map/issues',
         'About': """
         Interactive 3D/4D Seawater Isotope and Hydrographic Database
         – Japan Marginal Seas and Global Ocean
            by T. Ishimura
              https://envgeo.h.kyoto-u.ac.jp/sw_jpn/"""
     })


# =============================================================================
# Markdown and bundled-file rendering / Markdownと同梱ファイルの表示
# =============================================================================
def local_markdown_links_as_text(md_text: str) -> str:
    """Show local document links and heading links as bold text in Streamlit.

    Streamlitではローカル文書や見出しへのリンクを太字の文言として表示する。
    """
    return re.sub(
        r"(?<!!)\[([^]\r\n]+)\]\((?:#[^)\s]+|[\w./-]+\.md(?:#[^)\s]+)?)\)",
        r"**\1**",
        md_text,
    )


def readme_links_for_app(md_text: str) -> str:
    """Link Home’s README sections to the public installation and usage guides.

    Point readers to the bundled inventory in Data Sources.

    HomeのREADMEにあるインストールと使い方のリンクを公開ガイドに向ける。
    同梱の来歴一覧はData Sourcesタブに案内する。
    """
    public_readme_base = "https://github.com/envgeo/seawater_map/blob/main/"
    readme_sections = {
        "README.md": ("installation--requirements", "usage"),
        "README_Japanese.md": ("インストールと必要環境", "使い方"),
    }
    for filename, sections in readme_sections.items():
        for section in sections:
            md_text = md_text.replace(
                f"](#{section})", f"]({public_readme_base}{filename}#{section})"
            )

    md_text = md_text.replace(
        "[Bundled Asset and Data Provenance Inventory](docs/provenance_inventory.md)",
        "**Bundled Asset and Data Provenance Inventory** in **Data Sources**",
    ).replace(
        "[同梱資産・データ来歴一覧](docs/provenance_inventory_Japanese.md)",
        "**Data Sources** タブの **同梱資産・データ来歴一覧**",
    )
    return local_markdown_links_as_text(md_text)


def render_markdown_streamlit(md_text: str, base_dir: Path | None = None) -> None:
    """Render Markdown, resolving standalone local-image lines when available.

    単独行のローカル画像を解決できる場合は画像として、それ以外はMarkdownとして表示する。
    """
    image_pattern = re.compile(r'!\[(.*?)\]\((.*?)\)')
    buffer = []

    for line in md_text.splitlines():
        match = image_pattern.fullmatch(line.strip())

        if match:
            # Render preceding Markdown before the image. / 画像の前のMarkdownを先に表示する。
            if buffer:
                st.markdown("\n".join(buffer), unsafe_allow_html=True)
                buffer = []

            caption, image_path = match.groups()
            if image_path.startswith(("http://", "https://", "data:")):
                st.image(image_path, caption=caption if caption else None)
                continue

            if base_dir:
                resolved_path = (base_dir / image_path).resolve()
                if resolved_path.exists() and resolved_path.is_file():
                    st.image(str(resolved_path), caption=caption if caption else None)
                    continue

            buffer.append(line)
        else:
            buffer.append(line)

    # Render the remaining Markdown. / 残りのMarkdownを表示する。
    if buffer:
        st.markdown("\n".join(buffer), unsafe_allow_html=True)


def render_testing_guide(language_key: str, default_index: int) -> None:
    """Choose the language of the locally bundled testing guide in the app."""
    language = st.radio("Language / 言語", ["English", "日本語"], index=default_index,
                        horizontal=True, key=language_key)
    filename = "testing.md" if language == "English" else "testing_Japanese.md"
    path = resolve_path("docs", filename)
    if not path.exists():
        st.info(f"{filename} is unavailable.")
        return
    content = read_text_file(path)
    content = re.sub(r"^\[(?:日本語版|English version)\]\(testing(?:_Japanese)?\.md\)\s*$", "", content, flags=re.MULTILINE)
    render_markdown_streamlit(content, base_dir=path.parent)


def resolve_path(*parts: str) -> Path:
    """Resolve a path relative to the application root via ``envgeo_assets``.

    ``envgeo_assets``を通じてアプリケーションrootからのパスを解決する。
    """
    return envgeo_assets.asset_path(*parts, required=False)


def read_text_file(path: Path) -> str:
    """Read a bundled UTF-8 text file. / 同梱UTF-8テキストを読む。"""
    return path.read_text(encoding="utf-8")


def render_markdown_file(
    file_path: Path, not_found_message: str | None = None, *, local_links_as_text: bool = False
) -> None:
    """Render a bundled Markdown file with a safe user-facing failure message.

    同梱Markdownを表示し、読込失敗時は安全な利用者向けメッセージを出す。
    """
    if not file_path.exists():
        st.info(not_found_message or f"Error: {file_path.name} not found.")
        return

    try:
        content = read_text_file(file_path)
        if local_links_as_text:
            content = local_markdown_links_as_text(content)
        render_markdown_streamlit(content, base_dir=file_path.parent)
    except Exception:
        st.error(f"Could not load {file_path.name}.")


def render_external_link(label: str, url: str) -> None:
    """Render an external link with a Streamlit-version fallback.

    Streamlitの版によるfallbackを備えて外部リンクを表示する。
    """
    if hasattr(st, "link_button"):
        st.link_button(label, url)
    else:
        st.markdown(f"[{label}]({url})")


# =============================================================================
# Home display styles and update history / Home表示スタイルと更新履歴
# =============================================================================
def render_tab_style() -> None:
    """
    Render compact, readable tabs for the Home page.

    Home画面のタブを、境界と選択状態が分かりやすい表示に整えます。
    """
    st.markdown(
        """
        <style>
        div[data-baseweb="tab-list"] {
            gap: 0.25rem;
            flex-wrap: wrap;
            border-bottom: 1px solid rgba(49, 51, 63, 0.18);
            padding-bottom: 0;
        }
        div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(248, 249, 250, 0.95);
            color: #1f2937;
            border: 1px solid rgba(49, 51, 63, 0.20);
            border-bottom-color: rgba(49, 51, 63, 0.12);
            border-radius: 6px 6px 0 0;
            padding: 0.38rem 0.72rem;
            min-height: 2.15rem;
            white-space: nowrap;
            font-weight: 600;
        }
        div[data-baseweb="tab-list"] button[role="tab"] p {
            margin: 0;
            color: inherit;
        }
        div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #e8f2ff 0%, #ddeaff 100%);
            border-color: #4a90e2;
            border-bottom-color: #ddeaff;
            color: #0b3e75;
            box-shadow: inset 0 0 0 1px rgba(74, 144, 226, 0.35);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] {
            border-bottom-color: rgba(240, 244, 250, 0.18);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"] {
            background: rgba(44, 49, 61, 0.96);
            color: rgba(245, 247, 250, 0.95);
            border-color: rgba(240, 244, 250, 0.26);
        }
        html[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"],
        body[data-theme="dark"] div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
            color: #e9f2ff;
            border-color: #76adff;
            box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
        }
        @media (prefers-color-scheme: dark) {
            div[data-baseweb="tab-list"] {
                border-bottom-color: rgba(240, 244, 250, 0.18);
            }
            div[data-baseweb="tab-list"] button[role="tab"] {
                background: rgba(44, 49, 61, 0.96);
                color: rgba(245, 247, 250, 0.95);
                border-color: rgba(240, 244, 250, 0.26);
            }
            div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
                background: linear-gradient(180deg, #204061 0%, #1a314a 100%);
                color: #e9f2ff;
                border-color: #76adff;
                box-shadow: inset 0 0 0 1px rgba(118, 173, 255, 0.42);
            }
        }
        @media (max-width: 900px) {
            div[data-baseweb="tab-list"] button[role="tab"] {
                font-size: 0.86rem;
                padding: 0.32rem 0.54rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_update_history() -> None:
    """Render the concise public update history. / 簡潔な公開更新履歴を表示する。"""
    st.markdown(
        """
### Changes after the 1.3.6 release

- **Expanded the bundled datasets.** Added **1,604** Wakita et al. (2023) ship-based observations from the Tsugaru Strait to Around Japan and Global, and **15,566** [CISE-LOCEAN V6 records](https://doi.org/10.17882/71186) to Global. [Wakita et al. (2023), JAMSTEC, DOI 10.17596/0002745](https://doi.org/10.17596/0002745)
- **Mapping performance and CSV export.** Observation tables, CSV preparation, and the sampling-location map run on demand. CSV exports reflect the current data source and filters.
- **Contour maps and vertical sections.** Horizontal contours start at 0–10 m, exclude land-crossing interpolation by default, and offer separate marker controls. Vertical-section smoothing preserves the valid interpolation area, and available seafloor depths mask cells below the seabed.
- **Plots, filters, and settings.** Interactive 2D+ lists the selected axes and color above custom scatter plots and leaves room for the colorbar label in PNGs. Supported pages group the missing-value controls and offer JSON and TXT settings exports. Data Overlap Check lists provenance-based candidates separately with their matching evidence.
- Use **Prepare** to export CSV, HTML, and PNG with the current settings on supported pages. Vertical Section PNGs retain the figure’s aspect ratio, and image filenames include a timestamp.
- The interactive 2D and 3D pages include a note about points or lines that may be missing from PNGs saved in macOS Safari. Try Chrome if this occurs.
- **Report a bug** opens GitHub Issues. The citation information includes the version-specific DOI for 1.3.6.
- The next version requires Streamlit 1.55.0 through 1.63.0.
- Mapping excludes NASA GISS observations with the `(X)` source note from contour interpolation by default. When an older settings JSON lacks this option, the restore panel reports that the default ON was applied.
- Mapping adds an optional environmental-note filter for open-ocean contours. The surface δ¹⁸O check excluded 1,446 observations and showed substantial changes near Peru and the Río de la Plata. See the detailed update log for the conditions and results.

### 1.3.6

- Consolidated data upload and filtering in the shared sidebar and moved page-specific figure, map and section settings into the main page to make the workflow easier to follow.
- Improved uploaded-data coloring and missing-value handling, and clarified figure, map and CSV counts.
- Added an interactive sampling-location extraction view, improved geographic and vertical-section views, and added settings save and restore on major pages.
- Improved Quick Visualizer and Data Overlap Check guidance, output and controls; added responsive, timestamped HTML exports and updated the English and Japanese manuals.
- Checked representative workflows and exports using synthetic data; these checks do not cover every dataset or setting. Some interactive selection display and large-data checks remain open.
"""
    )
    with st.expander("簡易更新履歴（日本語）"):
        st.markdown("""
### 1.3.6公開後の変更

- **同梱データを大幅に拡充しました。** 津軽海峡のWakita et al. (2023) の船舶観測 **1,604件** をAround JapanとGlobalに、[CISE-LOCEAN V6](https://doi.org/10.17882/71186) の **15,566件** をGlobalに追加しました。 [Wakita et al. (2023)、JAMSTEC、DOI 10.17596/0002745](https://doi.org/10.17596/0002745)
- **Mappingの軽量化とCSV保存。** 観測表・CSV・採水地点地図は必要時に生成します。保存するCSVには現在のデータソースと絞り込みを反映します。
- **水平コンターと鉛直断面。** 水平コンターの初期水深は0〜10 mで、陸横断除外は既定でオンです。同梱・アップロード観測点の表示を個別に切り替えられます。鉛直断面では平滑化の際に有効な補間範囲を保ち、海底深度がある箇所では海底下をマスクします。
- **散布図・絞り込み・設定保存。** 2D+のカスタム散布図では軸と色分けの項目を図の上に表示し、PNGのカラーバーラベルに余白を設けました。対応ページでは欠測値設定をまとめ、設定をJSON・TXTで保存できます。Data Overlap Checkでは来歴に基づく補助候補と照合根拠を別に表示します。
- 対応ページでは、現在の設定でCSV・HTML・PNGを保存するために **Prepare** を使います。Vertical SectionのPNGは元の図の縦横比を保ち、画像のファイル名には日時が入ります。
- インタラクティブ2D・3Dページに、macOSのSafariで保存したPNGの点や線が抜ける場合があることを記載しました。この現象が起きたらChromeでの保存をお試しください。
- **Report a bug** のリンク先をGitHub Issuesに変更しました。引用情報に1.3.6の固定版DOIを掲載しています。
- 次版の対応範囲はStreamlit 1.55.0以上・1.63.0以下です。
- Mappingでは、NASA GISSの `(X)` 注記付き観測を既定でコンター補間から除外します。この設定がない旧JSONを復元すると、既定のオンを適用したことを案内します。
- Mappingに、外洋コンター向けの環境注記フィルターを追加しました。表層δ¹⁸Oの確認では1,446件が補間から外れ、ペルー沖とラプラタ周辺の格子値が大きく変わりました。条件と結果は詳細更新履歴に記載しています。

### 1.3.6

- データのアップロードとフィルタリングを各ページ共通のサイドバーにまとめ、図・地図・測線などの設定をメイン画面に配置して、操作の流れを分かりやすくしました。
- アップロードデータの色分け・欠損値の扱いと、図・地図・CSVの件数案内を改善しました。
- 対話的な地点抽出図を追加し、地理表示と断面図を改善しました。主要ページでは設定の保存・復元にも対応しました。
- Quick VisualizerとData Overlap Checkの操作・案内・出力を改善し、画面サイズに追従するHTML出力と日時付きファイル名に対応しました。日英マニュアルも更新しました。
- 架空データなどを使って代表的な操作と出力を確認しました。全データ・全設定の網羅確認ではなく、対話的な選択表示や大量データでの確認には残課題があります。
""")
    st.markdown(
        """

### Version 1.3.5 (2026-10-17)

- Added the read-only **Data Overlap Check** utility for auditing possible repeated observations across bundled datasets or one session-only uploaded table. Strong and Review candidate tables are exportable; no source workbook or observation is changed.
- Added optional, reversible duplicate-candidate display modes and a shared **Reference / Citation** filter. The default continues to display all records, and uploads without a reference field remain supported.
- Grouped User Data Check & Quick Visualizer and Data Overlap Check under **[Utils]** in the sidebar. Updated bilingual manuals, provenance notes, and citation guidance for analyses, figures, publications, and presentations.
- The v1.3.5 overlap workflow is limited to candidate screening, source-row inspection, audit exports, and reversible sensitivity displays. It does not require candidate-by-candidate decisions, create a persistent duplicate manifest, or permanently exclude records.
- Added a Sampling Location Map to Custom Parameter Plot and improved its session-upload overlay, colourbar, and parameter-selection behaviour.
- Released the reviewed stable version through the v1.3.5 GitHub Release and Zenodo archive: <https://doi.org/10.5281/zenodo.23428743>. CI and wheel checks passed on Python 3.10 and 3.12.

### Version 1.3.4 (2026-10-03)

- Released the installable stable version through PyPI and the v1.3.4 GitHub Release; the archived version DOI is <https://doi.org/10.5281/zenodo.23117784>.
- Verified the test suite, wheel build, and isolated wheel installation on Python 3.10 and 3.12 in CI.
- Retained the complete current cited dataset collection with documented provenance and source-to-workbook transformations.
- Published figure-supported English and Japanese user guides through GitHub Pages; the Manual and Japanese tabs link to the stable guide.

### Post-v1.3.3 maintenance updates (2026-09-24)

- Clarified that T–S density contours are approximate σ0 reference contours, and added selectable contour intervals. A full TEOS-10 (SA–CT) calculation mode remains planned work.
- Added an optional approximate σ0 contour overlay pilot to the interactive T–S view on page 03, without changing its existing point colour, hover, or selection workflow.

### Version 1.3.3 (2026-09-23)

- Added offline-safe Plotly map behaviour: local coastline overlays remain visible when web tiles are unavailable, while `Coastline (offline)` provides a tile-free white-background map.
- Bundled Natural Earth 50m land polygons for page 32 static Cartopy maps, avoiding first-run Natural Earth downloads while retaining correct land masking.
- Added self-contained interactive HTML downloads for the main Plotly figures on pages 03, 04, and 05. Saved figures embed Plotly.js and retain zoom, mode-bar controls, and responsive sizing; online basemap tiles are not bundled.
- Completed the persistent `User Excel data` workflow and clarified data origin in Quick Visualizer hover information.
- Kept Vertical Section as a beta workflow with documented scientific and offline-input limitations.

### Version 1.3.2 (2026-09-22)

- Added shared, in-memory CSV/XLSX user-data upload and filtering for User Data Check and compatible specialist workflows. `Uploaded data` can be selected in Data filtering on supported pages; selected uploads are used in compatible plotting and calculation workflows and are drawn in the foreground.
- Added `User Data Check & Quick Visualizer` as the public upload-first page for quality review, missing-value checks, shared filtering, 2D/3D/4D exploration, 2D maps, geographic 3D, and filtered CSV export.
- Improved Vertical Section Visualizer with shared upload filtering, uploaded-data section inputs, target-parameter availability summaries, and configurable readable colorbars. Its interpolation outputs remain experimental.
- Updated tab styling for Streamlit 1.63, kept the Plotly 5.24 baseline, and expanded targeted regression and AppTest coverage.
- Replaced the fixed legacy workbook with a configurable always-loaded table labeled `User Excel data`; the bundled zero-value public sample is used by default, while researcher-owned data are selected from an external path. Browser uploads remain separate.

### Version 1.3.1 (2026-09-19)

- Added compatibility handling for Python 3.10-3.12 and Streamlit 1.42-1.63 migration testing.
- Preserved the Plotly 5.24 baseline while preparing a staged Mapbox-to-MapLibre migration for Plotly 7.
- Began the shared, memory-only user-data upload rollout for individual visualization pages.

### Version 1.3.0 (2026-09-11)

- Cleaner interface wording, page titles, and figure controls.
- Expanded parameter plotting for d18O, dD, d-excess, salinity, temperature, depth, latitude, and longitude.
- Improved map display with region presets, API-key-free basemaps, and cmocean/EnvGeo colormap options.
- Added user-data upload support in the integrated beta workflow, including overlay styling and quality summaries.
- Added shared quality checks, d-excess calculation, filename handling, and filtered-data summaries.
- Expanded pytest coverage for core utilities, data loading, and public app structure.

### Earlier Versions

- `1.0.1` (2026-03-24): Improved the stable public Streamlit app structure and documentation.
- `1.0.0` (2026-03-18): Updated the main seawater isotope and hydrographic visualization workflows.
- `0.2.0` (2026-02-18): Improved the pre-1.0 integrated app structure.
- `b20` (2024-12-14): Added Excel upload support, custom plotting, and additional datasets.
- `b03` (2023-05-22): Initial pre-release version.
        """
    )



# =============================================================================
# Home-page interface / Home画面
# =============================================================================
def main() -> None:
    """Render the EnvGeo-Seawater Home page. / EnvGeo-SeawaterのHome画面を表示する。"""
    st.title('EnvGeo Seawater')
    st.subheader("An Interactive Platform for Exploring Seawater Isotope and Hydrographic Data")
    st.markdown("**2D, 3D, and 4D visualization of data from the marginal seas around Japan and the global ocean**")
    st.write(":blue[Seawater d18O, dD, temperature, salinity, d-excess, and seasonal to interannual variations]")
    st.markdown(
        f"**Version {envgeo_utils.APP_VERSION_LABEL}** · "
        "[Stable v1.3.6 DOI: 10.5281/zenodo.25512099](https://doi.org/10.5281/zenodo.25512099)"
        " · "
        "[All versions: 10.5281/zenodo.23117783](https://doi.org/10.5281/zenodo.23117783)"
    )
    render_tab_style()
    envgeo_utils.render_card_tab_style()
    tab_main, tab_about, tab_citation, tab_sources, tab_manual, tab_updates, tab_japanese = st.tabs(
        [
            "🏠 Main",
            "ℹ️ About",
            "✍️ Cite",
            "📚 Data Sources",
            "📖 Manual",
            "📝 Updates",
            "🇯🇵 日本語",
        ]
    )
    
    
    # -------------------------------------------------------------------------
    # Main tab / メインタブ
    # -------------------------------------------------------------------------
    with tab_main:
        def display_autoplay_video(video_path_or_url):
            """Render a bundled or remote looping video. / 同梱または外部のループ動画を表示する。"""
            import base64

            # Resolve a bundled path unless the value is a URL. / URL以外は同梱パスとして解決する。
            if not video_path_or_url.startswith(('http://', 'https://')):
                video_path = resolve_path(video_path_or_url)

                if not video_path.exists():
                    st.error(f"動画ファイルが見つかりません: {video_path_or_url}")
                    return
                
                with open(video_path, "rb") as f:
                    data = f.read()
                    bin_str = base64.b64encode(data).decode()
                    video_url = f"data:video/mp4;base64,{bin_str}"
            else:
                video_url = video_path_or_url
        
            # Use HTML to request muted autoplay. / muted自動再生を指定するためHTMLを使う。
            video_html = f'''
                <video width="100%" autoplay loop muted playsinline>
                    <source src="{video_url}" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
            '''
            st.markdown(video_html, unsafe_allow_html=True)


        target_video = "data/d18O_all.mp4"
        display_autoplay_video(target_video)

        st.markdown("<h6 style='text-align: center; color: grey;'>Animation created with GMT (The Generic Mapping Tools)</h6>", unsafe_allow_html=True)

        st.markdown(
            """
### Start exploring

- **EnvGeo Dataset:** explore the EnvGeo [ECS–Japan Sea] core collection. Its primary reference is **Kodama et al. (2024)**.
- **Reference datasets:** explore 4,245 bundled records in EnvGeo + Around Japan or 63,931 in EnvGeo + Global before filtering. The collection includes individual studies of waters around Japan and the North Pacific. Global also includes **NASA GISS**, **PAGES CoralHydro2k**, and **CISE-LOCEAN V6**. Open **Data Sources** for the original sources and individual references.
- **Visualisation:** use the sidebar to open maps, 3D/4D views, T–S diagrams, depth profiles, and other specialist tools.
- **Compare contours across sampling periods:** select years or months, then view the contours alongside sampling locations to see where observations are dense or sparse. Save a contour ZIP to trace the figure back to the observations and settings used.
- **Browser uploads:** use **User Data Check Quick Visualizer** to inspect and plot an uploaded CSV/XLSX/XLS file for the current browser session. Uploads are also available in 2Dplus, 3D/4D, salinity–d18O, mapping, T–S, custom-parameter, depth-profile, and vertical-section views.
- **Detailed guidance:** open the **Manual** tab for a quick guide and links to the page-by-page English and Japanese manuals.

**Sites / サイト案内**

- [Public app / 公開アプリ（正式版）](https://envgeo-seawater-map.streamlit.app/)
- [Public development app / 公開開発版](https://envgeo-seawater-pre.streamlit.app/)
- [Laboratory introduction / 研究室の紹介ページ](https://envgeo.h.kyoto-u.ac.jp/sw_jpn/)

The development app may change; the laboratory page provides project background and may show older version details.

開発版は動作が変わることがあります。研究室ページは紹介用で、バージョン情報が古い場合があります。
            """
        )

    


    # -------------------------------------------------------------------------
    # About tab / Aboutタブ
    # -------------------------------------------------------------------------
    with tab_about:
        st.header("About")
        about_file = resolve_path('data_text', 'about.md')
        render_markdown_file(about_file)
        st.header("README")
        with st.expander("Testing guide / テストガイド"):
            render_testing_guide("testing_guide_language", 0)

        readme_file = resolve_path("README.md")
        japanese_readme_file = resolve_path("README_Japanese.md")
        
        if readme_file.exists():
            readme_content = read_text_file(readme_file)
            # Streamlit treats relative links as browser URLs; render the bundled Japanese README below.
            # Streamlitは相対linkをbrowser URLとして扱うため、同梱の日本語READMEを下に表示する。
            readme_content = readme_content.replace(
                "[日本語版 README](README_Japanese.md)",
                "日本語版は下の「日本語版 README」を開いてください。",
            )
        
            with st.expander("Show README"):
                render_markdown_streamlit(readme_links_for_app(readme_content), base_dir=BASE_DIR)
                st.caption("The Data Overlap Check manual is available below; the testing guide is above the README.")
                with st.expander("Data Overlap Check manual"):
                    render_markdown_file(resolve_path("docs", "manual", "06_data_overlap_check.md"))

        if japanese_readme_file.exists():
            with st.expander("日本語版 README"):
                render_markdown_streamlit(
                    readme_links_for_app(read_text_file(japanese_readme_file)), base_dir=BASE_DIR
                )
                st.caption("Data Overlap Checkマニュアルは以下、テストガイドはREADMEの上から確認できます。")
                with st.expander("Data Overlap Check マニュアル"):
                    render_markdown_file(resolve_path("docs", "manual_Japanese", "06_data_overlap_check.md"))
        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")
    
    

    # -------------------------------------------------------------------------
    # Citation tab / 引用タブ
    # -------------------------------------------------------------------------
    with tab_citation:
        citation_file = resolve_path("data_text", "citation.md")
        render_markdown_file(
            citation_file,
            f"Information: {citation_file.name} was not found.",
        )
        with st.expander("日本語版 / Japanese", expanded=True):
            citation_japanese_file = resolve_path("data_text", "citation_Japanese.md")
            render_markdown_file(
                citation_japanese_file,
                f"情報: {citation_japanese_file.name} が見つかりません。",
            )
        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")


    # -------------------------------------------------------------------------
    # Data-sources tab / データソースタブ
    # -------------------------------------------------------------------------
    with tab_sources:
        st.header("Data Sources")
        with st.expander("Bundled Asset and Data Provenance Inventory"):
            render_markdown_file(
                resolve_path("docs", "provenance_inventory.md"),
                local_links_as_text=True,
            )
        with st.expander("同梱資産・データ来歴一覧"):
            render_markdown_file(
                resolve_path("docs", "provenance_inventory_Japanese.md"),
                local_links_as_text=True,
            )
        ref_file_main = resolve_path('data_text', 'main_references.md')
        render_markdown_file(ref_file_main)
        ref_file_others = resolve_path('data_text', 'other_references.md')
        render_markdown_file(ref_file_others)
        with st.expander("Wakita et al. (2023) — sampling and processing notes", expanded=False):
            render_markdown_file(
                resolve_path('data_text', 'Wakita_references.md'),
                "Dataset details are unavailable. Please visit https://doi.org/10.17596/0002745",
            )
        render_markdown_file(resolve_path('data_text', 'global_references.md'))
        st.subheader("External reference databases")
        with st.expander("**PAGES CoralHydro2k Seawater δ¹⁸O Database**", expanded=False):
            render_markdown_file(
                resolve_path('data_text', 'CoralHydro2_references.md'),
                "The reference list file cannot be found. Please visit https://doi.org/10.25921/ap7d-2k16",
            )


        with st.expander("**NASA GISS Global Seawater Oxygen-18 Database**", expanded=False):
            render_markdown_file(
                resolve_path('data_text', 'NASA_references.md'),
                "The reference list file cannot be found. Please visit https://data.giss.nasa.gov/o18data/ref.html",
            )
        with st.expander("**CISE-LOCEAN Seawater Isotopic Database (V6)**", expanded=False):
            render_markdown_file(
                resolve_path('data_text', 'CISE_LOCEAN_references.md'),
                "The reference list file cannot be found. Please visit https://doi.org/10.17882/71186",
            )
        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")
    
    
        
    # -------------------------------------------------------------------------
    # Manual tab / マニュアルタブ
    # -------------------------------------------------------------------------
    with tab_manual:
        st.header("User Manual")
        st.markdown(
            "**For a detailed, figure-based, page-by-page guide, visit the "
            f"[English user guide]({ONLINE_MANUAL_EN_URL}) or the "
            f"[日本語利用ガイド]({ONLINE_MANUAL_JA_URL}).**"
        )
        st.divider()
        st.subheader("Quick guide / 簡易ガイド")
        manual_file = resolve_path("data_text", "manual.md")
        render_markdown_file(manual_file, f"Information: {manual_file.name} was not found.")
        manual_japanese_file = resolve_path("data_text", "manual_Japanese.md")
        with st.expander("日本語版マニュアル"):
            render_markdown_file(
                manual_japanese_file,
                f"情報: {manual_japanese_file.name} が見つかりません。",
            )
        st.video(
            'https://envgeo.h.kyoto-u.ac.jp/wp-content/uploads/2024/10/envgeo20241016-HD-720p.mp4',
            format="video/mp4",
            start_time=0,
            end_time=None,
            loop=True,
        )
        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")
    

        
    # -------------------------------------------------------------------------
    # Updates tab / 更新履歴タブ
    # -------------------------------------------------------------------------
    with tab_updates:
        st.header("Update History")
        render_update_history()

        update_log_file = resolve_path('data_text', 'update_log.md')
        update_log_ja_file = resolve_path('data_text', 'update_log_Japanese.md')
        with st.expander("Detailed update log (English)"):
            render_markdown_file(update_log_file, f"Information: {update_log_file.name} was not found.")
        with st.expander("Detailed update log (Japanese)"):
            render_markdown_file(update_log_ja_file, f"Information: {update_log_ja_file.name} was not found.")

        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")
    

    



    # -------------------------------------------------------------------------
    # Japanese tab / 日本語タブ
    # -------------------------------------------------------------------------
    with tab_japanese:
        st.header("EnvGeo-Seawaterについて")
        st.markdown(
            "観測年や月を変えて、水平コンターや鉛直断面を見比べられます。"
            "図に観測点を重ねると、観測が集中する海域や、まばらな海域が分かります。"
            "図をZIPで保存すると、どの観測を使い、どんな条件で描いたかを後から確認できます。"
        )
        st.markdown(
            "**図付きの詳細なページ別操作手順は、"
            f"[オンライン日本語利用ガイド]({ONLINE_MANUAL_JA_URL})をご覧ください。**"
        )
        st.divider()
        japanese_file = resolve_path("data_text", "japanese.md")
        render_markdown_file(japanese_file, f"情報: {japanese_file.name} が見つかりません。")
        st.divider()
        render_external_link("Go to Lab.", "https://envgeo.h.kyoto-u.ac.jp/sw_jpn/")
    


    

    
if __name__ == "__main__":
    main()
    
