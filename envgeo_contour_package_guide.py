"""Shared file guide for contour ZIP downloads and their save controls."""
import streamlit as st

from envgeo_assets import asset_path


def contour_package_readmes():
    """Return the same bilingual guide for both contour packages."""
    return {
        "README.md": asset_path("docs", "contour_zip_contents.md").read_bytes(),
        "README_Japanese.md": asset_path("docs", "contour_zip_contents_Japanese.md").read_bytes(),
    }


def show_contour_package_guide(manual_page):
    """Show the included guide next to the package preparation controls."""
    readmes = contour_package_readmes()
    manuals = "https://github.com/envgeo/envgeo-seawater/blob/main/docs"
    with st.expander("What's in the ZIP? / ZIPの内容"):
        en, ja = st.tabs(["English", "日本語"])
        with en:
            st.markdown(readmes["README.md"].decode("utf-8"))
            st.markdown(f"[Development manual]({manuals}/manual/{manual_page}#contour-zip)")
        with ja:
            st.markdown(readmes["README_Japanese.md"].decode("utf-8"))
            st.markdown(f"[開発版マニュアル]({manuals}/manual_Japanese/{manual_page}#contour-zip)")
