"""Focused checks for the installable EnvGeo-Seawater package configuration.

The tests preserve declared runtime dependencies, package data, public launch
commands, and exclusions for development-only or generated files.
実行時依存関係、package data、公開用起動command、開発専用・生成物の除外設定を
確認する。
"""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
import envgeo_launcher
import envgeo_diagnostic_launcher
import envgeo_utils


def _pyproject():
    with (ROOT / "pyproject.toml").open("rb") as file_obj:
        return tomllib.load(file_obj)


def test_launcher_targets_home_beside_pages_directory():
    app_script = envgeo_launcher.application_script()

    assert app_script == ROOT / "home.py"
    assert app_script.is_file()
    assert (app_script.parent / "pages").is_dir()


def test_package_derives_wheel_dependencies_from_requirements():
    project = _pyproject()["project"]
    dynamic = _pyproject()["tool"]["setuptools"]["dynamic"]

    assert project["name"] == "envgeo-seawater"
    assert project["version"] == run_path(str(ROOT / "__init__.py"))["__version__"] == envgeo_utils.APP_VERSION
    assert "dependencies" not in project
    assert "dependencies" in project["dynamic"]
    assert dynamic["dependencies"] == {"file": ["requirements.txt"]}
    assert (ROOT / "requirements.txt").is_file()
    assert (ROOT / "runtime.txt").is_file()


def test_wheel_proof_uses_current_root_without_src_migration():
    setuptools_config = _pyproject()["tool"]["setuptools"]

    assert setuptools_config["packages"] == ["envgeo_seawater"]
    assert setuptools_config["package-dir"] == {"envgeo_seawater": "."}
    assert not (ROOT / "src").exists()


def test_package_declares_required_asset_families():
    package_data = _pyproject()["tool"]["setuptools"]["package-data"]
    patterns = set(package_data["envgeo_seawater"])

    assert {
        "CITATION.cff",
        "pages/*.py",
        "png_export/index.html",
        "coastline/*.csv",
        "coastline/natural_earth_50m_land/*",
        "data/d18O_all.mp4",
        "data/sites_20230515.gif",
        "data/year_20230517.gif",
        "bathymetry/*.nc",
        "data_text/*.md",
        "dataset/README.md",
        "dataset/README_Japanese.md",
        "dataset/01_ECS_JAPAN_SEA_Kodam_et_al_2024.xlsx",
        "dataset/11_AROUND_JAPAN_PUB_v03_20261229.xlsx",
        "dataset/12_Wakita_Tsugaru_20250404.csv",
        "dataset/71_GLOBAL_Atwood_et_al_2026_v02.xlsx",
        "dataset/71_GLOBA_NASA_20260226.xlsx",
        "dataset/72_GLOBAL_RECENT_REPORTS_20260302.xlsx",
        "dataset/73_CISE_LOCEAN_V6_133142.csv",
        "dataset/73_CISE_LOCEAN_V6_priority_pairs.csv",
        "images/*",
        "local_data/user_data.xlsx",
        "tools/*.py",
    } <= patterns


def test_local_dataset_archives_are_excluded_from_git_and_distribution():
    """Keep local dataset inputs and old versions private / 原資料と旧版を配布対象から外す。"""
    package_data = _pyproject()["tool"]["setuptools"]["package-data"]["envgeo_seawater"]
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for folder in ("dataset/original", "dataset/old"):
        assert f"/{folder}/" in ignored
        assert f"prune {folder}" in manifest
        assert not any(pattern.startswith(f"{folder}/") for pattern in package_data)
    assert "dataset/11_AROUND_JAPAN_PUB_20260305.xlsx" not in package_data
    assert "dataset/11_AROUND_JAPAN_PUB_20261228.xlsx" not in package_data
    assert "dataset/13_Kubota_2022.csv" not in package_data


def test_package_excludes_local_and_generated_files():
    exclude_data = _pyproject()["tool"]["setuptools"]["exclude-package-data"]
    patterns = set(exclude_data["envgeo_seawater"])

    assert {
        "pages/90_Integrated_Visualizer_beta.py",
        "pages/91_EnvGeo_Earthquake.py",
        "pages/99_Environment_Check.py",
    } <= patterns
    assert "bathymetry/*.py" in patterns
    assert "docs/wheel_proof_report*.md" in patterns
    assert "docs/post_release_maintenance_log*.md" in patterns
    assert {"TODO.md", "TODO_Japanese.md"} <= patterns
    assert "**/.DS_Store" in patterns
    assert "**/__pycache__/*" in patterns


def test_internal_records_are_ignored_and_excluded_from_source_archive():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    paths = (
        "TODO.md", "TODO_Japanese.md", "docs/post_release_maintenance_log.md",
        "docs/post_release_maintenance_log_Japanese.md",
    )
    assert all(f"/{path}" in ignored for path in paths)
    assert all(f"exclude {path}" in manifest for path in paths)


def test_source_archive_includes_shared_pytest_configuration():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "include test/conftest.py" in manifest
    assert (ROOT / "test" / "conftest.py").is_file()


def test_installed_launcher_name_is_explicit():
    scripts = _pyproject()["project"]["scripts"]

    assert scripts == {
        "envgeo-seawater": "envgeo_seawater.envgeo_launcher:main",
        "envgeo-seawater-check": "envgeo_seawater.envgeo_diagnostic_launcher:main",
    }


def test_diagnostic_launcher_targets_tool_outside_page_navigation():
    diagnostic = envgeo_diagnostic_launcher.diagnostic_script()

    assert diagnostic == ROOT / "tools" / "env_check_streamlit.py"
    assert diagnostic.is_file()
    assert diagnostic != ROOT / "pages" / "99_Environment_Check.py"
