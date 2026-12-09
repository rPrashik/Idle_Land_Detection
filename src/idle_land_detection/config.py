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
class StacSettings:
    region_name: str
    bounds: BoundingBox
    cache_dir: Path
    minimum_clear_fraction: float = 0.8


def _region(values: dict[str, str | None]) -> tuple[str, BoundingBox]:
    region_name = (values.get("STUDY_REGION_NAME", "Nashik, Maharashtra, India") or "").strip()
    if not region_name:
        raise ConfigurationError("STUDY_REGION_NAME must be non-empty.")
    return region_name, BoundingBox.parse(
        values.get("STUDY_REGION_BBOX", "73.5,19.8,74.1,20.2") or ""
    )


def load_stac_settings(env_file: Path = Path(".env")) -> StacSettings:
    values = {**dotenv_values(env_file, encoding="utf-8-sig", interpolate=False), **os.environ}
    region, bounds = _region(values)
    try:
        minimum = float(values.get("SATELLITE_MIN_USABLE_PERCENT") or "80")
    except ValueError as exc:
        raise ConfigurationError("SATELLITE_MIN_USABLE_PERCENT must be a number.") from exc
    if not 0 < minimum <= 100:
        raise ConfigurationError("SATELLITE_MIN_USABLE_PERCENT must be in (0, 100].")
    cache_dir = env_file.resolve().parent / (values.get("SATELLITE_CACHE_DIR") or "data/stac-cache")
    return StacSettings(region, bounds, cache_dir, minimum / 100)
