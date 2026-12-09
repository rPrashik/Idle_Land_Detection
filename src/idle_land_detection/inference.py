"""Checkpoint-compatible inference for a calibrated Sentinel-2 tile."""
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import rasterio
import torch
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from torch import nn

from .model import UNet
from .sample import CLEAR_SCL, PIXEL_SIZE, TILE_SIZE, FloatArray, Observation, SatelliteSample

MODEL_BANDS = ("B2", "B3", "B4", "B8", "NDVI")
CLASS_NODATA = 255
CHECKPOINT_NAME = "idle_land_unet.pth"


class CheckpointError(RuntimeError):
    """A checkpoint could not be loaded as the original notebook's U-Net."""


def select_device() -> torch.device:
    """Use CUDA when the installed PyTorch runtime can access a GPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path: Path, device: torch.device | None = None) -> UNet:
    """Load the notebook's plain state_dict without unpickling model objects."""
    if not path.is_file():
        raise CheckpointError(f"Checkpoint file not found: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            raise TypeError("Expected a state dictionary")
        model = UNet()
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise ValueError("Checkpoint contains non-finite weights or buffers")
    except (OSError, RuntimeError, TypeError, ValueError, EOFError, UnpicklingError) as exc:
        raise CheckpointError(f"Checkpoint is unreadable or incompatible with the original U-Net: {path}") from exc
    return model.to(device if device is not None else select_device()).eval()


def validate_model_input(sample: SatelliteSample) -> FloatArray:
    """Validate the calibrated HWC sample and normalize it once to float32 NCHW."""
    if sample.bands != MODEL_BANDS:
        raise ValueError(f"Expected channels in order {MODEL_BANDS}.")
    if sample.pixels.shape != (TILE_SIZE, TILE_SIZE, 5) or sample.pixels.dtype != np.float32:
        raise ValueError("Expected the collector's float32 HWC tile before model normalization.")
    shape = (TILE_SIZE, TILE_SIZE)
    if sample.valid.shape != shape or sample.valid.dtype != np.bool_ or sample.scl.shape != shape:
        raise ValueError("Expected aligned 256 × 256 validity and SCL rasters.")
    if not sample.valid.any():
        raise ValueError("The tile has no valid pixels.")
    values = sample.pixels[sample.valid]
    if (
        not np.isfinite(values).all()
        or not np.isnan(sample.pixels[~sample.valid]).all()
        or not np.isin(sample.scl[sample.valid], CLEAR_SCL).all()
    ):
        raise ValueError("Pixel values, NoData, and SCL disagree with the validity mask.")
    red, nir, ndvi = values[:, 2], values[:, 3], values[:, 4]
    denominator = red + nir
    if (denominator <= 0).any() or (np.abs(ndvi) > 1).any():
        raise ValueError("Valid pixels must have a positive NDVI denominator and NDVI in [-1, 1].")
    if not np.allclose(ndvi, (nir - red) / denominator, rtol=1e-5, atol=2e-6):
        raise ValueError("NDVI does not match the calibrated red and NIR bands.")
    return sample.model_input()


@dataclass(frozen=True)
class SegmentationResult:
    probability: FloatArray
    classes: NDArray[np.uint8]
    valid: NDArray[np.bool_]
    crs: CRS
    transform: Affine
    observation: Observation
    threshold: float
    device: str

    def summary(self) -> dict:
        probability = self.probability[self.valid]
        pixel_area_m2 = abs(self.transform.determinant)
        class_0 = int((self.classes == 0).sum())
        class_1 = int((self.classes == 1).sum())
        masked = int((~self.valid).sum())
        return {
            "image_id": self.observation.image_id,
            "acquired_at_utc": self.observation.acquired_at.isoformat(),
            "device": self.device,
            "threshold": self.threshold,
            "probability_min": float(probability.min()),
            "probability_mean": float(probability.mean()),
            "probability_max": float(probability.max()),
            "prediction_shape": self.probability.shape,
            "pixel_area_m2": pixel_area_m2,
            "class_0_pixels": class_0,
            "class_1_pixels": class_1,
            "class_0_area_ha": class_0 * pixel_area_m2 / 10000,
            "class_1_area_ha": class_1 * pixel_area_m2 / 10000,
            "valid_pixels": int(self.valid.sum()),
            "nodata_pixels": masked,
            "nodata_area_ha": masked * pixel_area_m2 / 10000,
        }


def export_geotiffs(result: SegmentationResult, directory: Path) -> tuple[Path, Path]:
    """Write aligned probability and class GeoTIFFs with their native NoData values."""
    directory.mkdir(parents=True, exist_ok=True)
    probability_path = directory / "class_1_probability.tif"
    classes_path = directory / "binary_classes.tif"
    for path, values, nodata, description in (
        (probability_path, result.probability, np.nan, "Class 1 probability"),
        (classes_path, result.classes, CLASS_NODATA, "Numeric classes 0 and 1"),
    ):
        height, width = values.shape
        with rasterio.open(
            path, "w", driver="GTiff", width=width, height=height, count=1,
            dtype=values.dtype, crs=result.crs, transform=result.transform,
            nodata=nodata, compress="deflate",
        ) as raster:
            raster.write(values, 1)
            raster.set_band_description(1, description)
            raster.update_tags(
                image_id=result.observation.image_id,
                acquired_at_utc=result.observation.acquired_at.isoformat(),
                probability_threshold=str(result.threshold),
            )
    return probability_path, classes_path


def segment_sample(
    sample: SatelliteSample, model: nn.Module, *,
    threshold: float = 0.5, device: torch.device | None = None,
) -> SegmentationResult:
    """Predict the original binary class IDs on one aligned Sentinel-2 tile."""
    if not 0 <= threshold <= 1:
        raise ValueError("The probability threshold must be in [0, 1].")
    crs = CRS.from_user_input(sample.grid.crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("The sample requires a projected CRS with metre units.")
    if not (isfinite(sample.grid.west) and isfinite(sample.grid.north)):
        raise ValueError("The sample requires a finite upper-left grid origin.")
    transform = from_origin(sample.grid.west, sample.grid.north, PIXEL_SIZE, PIXEL_SIZE)
    tensor = torch.from_numpy(validate_model_input(sample))
    device = device if device is not None else select_device()
    model.to(device).eval()
    with torch.inference_mode():
        logits = model(tensor.to(device))
        if logits.shape != (1, 1, TILE_SIZE, TILE_SIZE):
            raise ValueError("Expected model logits with shape (1, 1, 256, 256).")
        if not torch.isfinite(logits).all().item():
            raise ValueError("The model returned non-finite logits.")
        probability = torch.sigmoid(logits)[0, 0].to(device="cpu", dtype=torch.float32).numpy().copy()
    valid = sample.valid.copy()
    classes = np.full(valid.shape, CLASS_NODATA, dtype=np.uint8)
    classes[valid] = probability[valid] > threshold
    probability[~valid] = np.nan
    return SegmentationResult(probability, classes, valid, crs, transform, sample.observation,
                              threshold, str(device))


def predict(
    sample: SatelliteSample, checkpoint: Path, *, threshold: float = 0.5,
    device: torch.device | None = None,
) -> SegmentationResult:
    """Load trained checkpoint weights and segment one collector sample."""
    device = device if device is not None else select_device()
    return segment_sample(sample, load_checkpoint(checkpoint, device), threshold=threshold, device=device)
