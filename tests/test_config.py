from pathlib import Path

import pytest

from idle_land_detection.config import BoundingBox, ConfigurationError, load_settings


@pytest.fixture(autouse=True)
def clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GEE_PROJECT_ID", "STUDY_REGION_NAME", "STUDY_REGION_BBOX"):
        monkeypatch.delenv(key, raising=False)


def test_nashik_defaults(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEE_PROJECT_ID=test-project\n", encoding="utf-8")
    settings = load_settings(env_file)
    assert settings.region_name == "Nashik, Maharashtra, India"
    assert settings.bounds == BoundingBox(73.5, 19.8, 74.1, 20.2)
    assert settings.collection == "COPERNICUS/S2_SR_HARMONIZED"
    assert settings.bands == ("B2", "B3", "B4", "B8")


def test_environment_overrides_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEE_PROJECT_ID=file-project\nSTUDY_REGION_BBOX=73,19,74,20\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEE_PROJECT_ID", "environment-project")
    settings = load_settings(env_file)
    assert settings.gee_project_id == "environment-project"
    assert settings.bounds == BoundingBox(73, 19, 74, 20)


@pytest.mark.parametrize("value", ["73,19,74", "73,north,74,20", "74,19,73,20", "73,19,74,91", "nan,19,74,20"])
def test_invalid_bounds(value: str) -> None:
    with pytest.raises(ConfigurationError, match="STUDY_REGION_BBOX"):
        BoundingBox.parse(value)


def test_missing_project(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="GEE_PROJECT_ID"):
        load_settings(tmp_path / ".env")
