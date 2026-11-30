"""Project settings with environment overrides."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


class ConfigurationError(ValueError):
    """A project or region setting is invalid."""


@dataclass(frozen=True)
class BoundingBox:
    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        if not (
            -180 <= self.west < self.east <= 180
            and -90 <= self.south < self.north <= 90
        ):
            raise ConfigurationError(
                "STUDY_REGION_BBOX must have increasing longitude and latitude "
                "within WGS84 ranges."
            )

    @classmethod
    def parse(cls, value: str) -> "BoundingBox":
        try:
            west, south, east, north = map(float, value.split(","))
        except ValueError as exc:
            raise ConfigurationError(
                "STUDY_REGION_BBOX must contain four numbers: west,south,east,north."
            ) from exc
        return cls(west, south, east, north)


@dataclass(frozen=True)
class Settings:
    gee_project_id: str
    region_name: str
    bounds: BoundingBox
    collection: str = "COPERNICUS/S2_SR_HARMONIZED"
    bands: tuple[str, ...] = ("B2", "B3", "B4", "B8")


def load_settings(env_file: Path = Path(".env")) -> Settings:
    """Load a local dotenv file with process environment taking precedence."""
    values = {**dotenv_values(env_file, encoding="utf-8-sig", interpolate=False), **os.environ}
    project_id = (values.get("GEE_PROJECT_ID") or "").strip()
    if not project_id or any(char.isspace() for char in project_id):
        raise ConfigurationError(
            "Set GEE_PROJECT_ID in .env or the environment to your Google Cloud project ID."
        )

    region_name = (values.get("STUDY_REGION_NAME", "Nashik, Maharashtra, India") or "").strip()
    if not region_name:
        raise ConfigurationError("STUDY_REGION_NAME must be non-empty.")

    return Settings(
        gee_project_id=project_id,
        region_name=region_name,
        bounds=BoundingBox.parse(values.get("STUDY_REGION_BBOX", "73.5,19.8,74.1,20.2") or ""),
    )
