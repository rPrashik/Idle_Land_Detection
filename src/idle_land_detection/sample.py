"""Shared Sentinel-2 tile and model preprocessing contract."""
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

TILE_SIZE = 256
PIXEL_SIZE = 10
CLEAR_SCL = (4, 5, 6)
CLOUD_SCL = (3, 8, 9, 10)
FloatArray = NDArray[np.float32]


class SampleGrid(Protocol):
    @property
    def crs(self) -> str: ...

    @property
    def west(self) -> float: ...

    @property
    def north(self) -> float: ...


@dataclass(frozen=True)
class Observation:
    image_id: str
    acquired_at: datetime


@dataclass(frozen=True)
class SatelliteSample:
    observation: Observation
    available_observations: tuple[Observation, ...]
    grid: SampleGrid
    bands: tuple[str, ...]
    pixels: FloatArray
    valid: NDArray[np.bool_]
    scl: NDArray[np.uint8]

    cache_hit: bool = False

    @property
    def clear_fraction(self) -> float:
        return float(self.valid.mean())

    def model_input(self) -> FloatArray:
        """Apply the notebook's scaling and return one float32 NCHW tile.

        Invalid pixels are zero-filled after scaling. Keep the validity mask
        alongside the tensor so downstream code can exclude these pixels.
        """
        tile = self.pixels.copy()
        tile[..., :4] /= 10000.0
        tile[..., 4] = (tile[..., 4] + 1.0) / 2.0
        tile[~self.valid] = 0
        return np.ascontiguousarray(tile.transpose(2, 0, 1)[None])

    def summary(self) -> dict:
        ndvi = self.pixels[..., 4][self.valid]
        return {
            "image_id": self.observation.image_id,
            "acquired_at_utc": self.observation.acquired_at.isoformat(),
            "latest_available_acquisition_utc": max(
                (obs.acquired_at for obs in self.available_observations),
                default=self.observation.acquired_at,
            ).isoformat(),
            "available_dates_utc": sorted({
                obs.acquired_at.date().isoformat() for obs in self.available_observations
            }, reverse=True),
            "bands": self.bands,
            "image_shape": self.pixels.shape,
            "model_input_shape": (1, len(self.bands), *self.valid.shape),
            "crs": self.grid.crs,
            "pixel_size_m": PIXEL_SIZE,
            "upper_left": [self.grid.west, self.grid.north],
            "clear_fraction": self.clear_fraction,
            "masked_fraction": 1.0 - self.clear_fraction,
            "cloud_or_shadow_fraction": float(np.isin(self.scl, CLOUD_SCL).mean()),
            "cache_hit": self.cache_hit,
            "valid_pixels": int(self.valid.sum()),
            "masked_pixels": int((~self.valid).sum()),
            "cloud_or_shadow_pixels": int(np.isin(self.scl, CLOUD_SCL).sum()),
            "snow_or_ice_pixels": int((self.scl == 11).sum()),
            "ndvi_range": [float(ndvi.min()), float(ndvi.max())],
        }
