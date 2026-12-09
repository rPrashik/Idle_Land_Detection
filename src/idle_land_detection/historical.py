"""Windowed verification of historical training imagery and masks."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

from .sample import PIXEL_SIZE, SatelliteSample

BANDS = ("B2", "B3", "B4", "B8", "NDVI")
NDVI_EDGES = np.linspace(-1, 1, 41)


@dataclass
class Moments:
    count: int = 0
    zeros: int = 0
    total: float = 0.0
    squares: float = 0.0
    minimum: float = np.inf
    maximum: float = -np.inf

    def add(self, values: np.ndarray) -> None:
        if not values.size:
            return
        values = values.astype(np.float64, copy=False)
        self.count += values.size
        self.zeros += int(np.count_nonzero(values == 0))
        self.total += float(values.sum())
        self.squares += float(np.einsum("i,i->", values, values))
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def summary(self) -> dict:
        mean = self.total / self.count if self.count else None
        return {
            "valid_pixels": self.count, "min": self.minimum if self.count else None,
            "max": self.maximum if self.count else None, "mean": mean,
            "std": (max(self.squares / self.count - mean ** 2, 0) ** 0.5
                    if mean is not None else None),
            "zero_percent_of_valid": 100 * self.zeros / self.count if self.count else None,
        }


class Agreement:
    def __init__(self) -> None:
        self.calculated = Moments()
        self.stored = Moments()
        self.absolute_error = Moments()
        self.cross_product = 0.0

    def add(self, calculated: np.ndarray, stored: np.ndarray) -> None:
        self.calculated.add(calculated)
        self.stored.add(stored)
        self.absolute_error.add(np.abs(calculated - stored))
        self.cross_product += float(np.einsum("i,i->", calculated, stored))

    def summary(self) -> dict:
        x, y = self.calculated, self.stored
        n = x.count
        correlation = None
        if n:
            variance_product = max(x.squares - x.total ** 2 / n, 0) * max(y.squares - y.total ** 2 / n, 0)
            if variance_product > 0:
                correlation = (self.cross_product - x.total * y.total / n) / variance_product ** 0.5
        errors = self.absolute_error.summary()
        return {"valid_comparison_pixels": n, "mae": errors["mean"],
                "max_absolute_error": errors["max"], "correlation": correlation}


def _describe(dataset) -> dict:
    return {
        "width": dataset.width, "height": dataset.height, "crs": str(dataset.crs),
        "transform": tuple(dataset.transform)[:6], "resolution": dataset.res,
        "bounds": tuple(dataset.bounds), "dtype": dataset.dtypes, "nodata": dataset.nodatavals,
        "band_descriptions": dataset.descriptions, "scales": dataset.scales,
        "offsets": dataset.offsets, "units": dataset.units, "tags": dataset.tags(),
        "band_tags": [dataset.tags(i) for i in dataset.indexes],
        "mask_flags": [[flag.name for flag in flags] for flags in dataset.mask_flag_enums],
    }


def _identity(path: Path) -> dict:
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": checksum}


def _read(dataset, window) -> tuple[np.ndarray, np.ndarray]:
    data = dataset.read(window=window, masked=True)
    return data.data, ~np.ma.getmaskarray(data) & np.isfinite(data.data)


def audit_training_data(image_path: Path, mask_path: Path) -> dict:
    """Compare the original pair using one pass of image-aligned raster windows."""
    band_stats = [Moments() for _ in BANDS]
    class_stats = [Moments(), Moments()]
    histograms = np.zeros((2, len(NDVI_EDGES) - 1), dtype=np.int64)
    direct, paired_direct, paired_offset = Agreement(), Agreement(), Agreement()
    nonfinite = np.zeros(5, dtype=np.int64)
    invalid_ndvi_by_class = np.zeros(2, dtype=np.int64)
    cutoff_mismatches = cutoff_ties = invalid_ndvi_in_full_tile_area = 0

    with rasterio.open(image_path) as image, rasterio.open(mask_path) as mask:
        image_metadata, mask_metadata = _describe(image), _describe(mask)
        fields = ("width", "height", "crs", "transform", "resolution", "bounds")
        checks = {field: image_metadata[field] == mask_metadata[field] for field in fields}
        if image.crs is None or not all(checks.values()):
            raise ValueError(f"Image and mask must have a known, identical grid: {checks}")
        if image.count != 5 or mask.count != 1:
            raise ValueError("Expected five imagery bands and a single mask band.")
        if image.descriptions[:4] != BANDS[:4] or image.descriptions[4] not in ("NDVI", "Mean_NDVI"):
            raise ValueError(f"Unexpected band descriptions: {image.descriptions}")
        full_rows, full_cols = image.height // 256 * 256, image.width // 256 * 256
        for _, window in image.block_windows(1):
            pixels, valid = _read(image, window)
            labels, label_valid = _read(mask, window)
            if not np.isin(labels[label_valid], (0, 1)).all():
                raise ValueError("Valid labels must be 0 or 1.")
            for channel, stats in enumerate(band_stats):
                stats.add(pixels[channel][valid[channel]])
            nonfinite += (~np.isfinite(pixels)).sum(axis=(1, 2))
            rows = max(0, full_rows - int(window.row_off))
            cols = max(0, full_cols - int(window.col_off))
            invalid_ndvi_in_full_tile_area += int((~valid[4, :rows, :cols]).sum())

            comparison = valid[[2, 3, 4]].all(axis=0)
            red, nir, stored = pixels[[2, 3, 4]][:, comparison].astype(np.float64)
            red = red * image.scales[2] + image.offsets[2]
            nir = nir * image.scales[3] + image.offsets[3]
            stored = stored * image.scales[4] + image.offsets[4]
            usable = red + nir > 0
            direct.add((nir[usable] - red[usable]) / (nir[usable] + red[usable]), stored[usable])

            # Test a hypothetical -1000 DN offset only where both candidate
            # calibrations yield nonnegative signals. Compare on the same pixels.
            if image.scales[2:4] == (1.0, 1.0) and image.offsets[2:4] == (0.0, 0.0):
                paired = (red >= 1000) & (nir >= 1000) & (red + nir > 2000)
                difference = nir[paired] - red[paired]
                total = nir[paired] + red[paired]
                paired_direct.add(difference / total, stored[paired])
                paired_offset.add(difference / (total - 2000), stored[paired])

            ndvi = pixels[4] * image.scales[4] + image.offsets[4]
            shared = valid[4] & label_valid[0]
            cutoff_mismatches += int(np.count_nonzero((ndvi[shared] <= 0.25) != labels[0][shared]))
            cutoff_ties += int(np.count_nonzero(ndvi[shared] == 0.25))
            for code, stats in enumerate(class_stats):
                class_mask = label_valid[0] & (labels[0] == code)
                invalid_ndvi_by_class[code] += int(np.count_nonzero(class_mask & ~valid[4]))
                values = ndvi[shared & class_mask]
                stats.add(values)
                histograms[code] += np.histogram(values, bins=NDVI_EDGES)[0]

        total_pixels = image.width * image.height
    return {
        "image": {**_identity(image_path), **image_metadata},
        "mask": {**_identity(mask_path), **mask_metadata},
        "alignment": checks,
        "bands": {
            band: {**stats.summary(), "invalid_percent": 100 * (total_pixels - stats.count) / total_pixels,
                   "nonfinite_pixels": int(nonfinite[index])}
            for index, (band, stats) in enumerate(zip(BANDS, band_stats, strict=True))
        },
        "ndvi_vs_stored": direct.summary(),
        "offset_sensitivity_same_pixels": {
            "declared_calibration": paired_direct.summary(),
            "hypothetical_minus_1000_dn": paired_offset.summary(),
        },
        "class_ndvi": {str(code): stats.summary() for code, stats in enumerate(class_stats)},
        "stored_ndvi_cutoff": {
            "threshold": 0.25,
            "finite_labeled_pixels": sum(stats.count for stats in class_stats),
            "mismatches_for_class_1_if_ndvi_at_most_threshold": cutoff_mismatches,
            "pixels_equal_to_threshold": cutoff_ties,
            "invalid_ndvi_pixels_by_class": invalid_ndvi_by_class.tolist(),
            "invalid_ndvi_pixels_in_complete_tile_area": invalid_ndvi_in_full_tile_area,
        },
        "ndvi_histogram_edges": NDVI_EDGES.tolist(),
        "class_ndvi_histograms": histograms.tolist(),
    }


def read_training_preview(image_path: Path, mask_path: Path) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    """Decimate the audited rasters to a common display grid without interpolating labels."""
    with rasterio.open(image_path) as image, rasterio.open(mask_path) as mask:
        scale = min(1, 1200 / max(image.shape))
        shape = (max(1, round(image.height * scale)), max(1, round(image.width * scale)))
        pixels = image.read((3, 2, 1, 5), out_shape=(4, *shape), masked=True,
                            resampling=Resampling.nearest)
        labels = mask.read(1, out_shape=shape, masked=True, resampling=Resampling.nearest)
    return np.ma.masked_invalid(pixels), labels


def compare_current_preprocessing(audit: dict, sample: SatelliteSample) -> dict:
    """Check the documented notebook transform on the current, calibrated tile."""
    if not sample.valid.any():
        raise ValueError("The current sample has no valid pixels.")
    raw = sample.pixels[sample.valid]
    normalized = sample.model_input()
    valid_model_values = normalized[0].transpose(1, 2, 0)[sample.valid]
    expected = np.column_stack((raw[:, :4] / 10000, (raw[:, 4] + 1) / 2))
    red, nir = raw[:, 2], raw[:, 3]
    return {
        "band_order_matches": sample.bands == BANDS,
        "training_ndvi_description": audit["image"]["band_descriptions"][-1],
        "training_crs": audit["image"]["crs"],
        "training_pixel_size_in_crs_units": audit["image"]["resolution"],
        "training_nodata": audit["image"]["nodata"],
        "current_scene": sample.observation.image_id,
        "current_acquired_at_utc": sample.observation.acquired_at.isoformat(),
        "current_crs": sample.grid.crs,
        "current_pixel_size_m": PIXEL_SIZE,
        "current_valid_pixels": int(sample.valid.sum()),
        "current_masked_pixels": int((~sample.valid).sum()),
        "current_dtype": str(normalized.dtype),
        "current_shape": normalized.shape,
        "current_normalization_matches_single_notebook_transform": bool(
            np.array_equal(valid_model_values, expected)
        ),
        "current_ndvi_matches_calibrated_bands": bool(
            np.allclose(raw[:, 4], (nir - red) / (nir + red), rtol=1e-5, atol=2e-6)
        ),
        "current_invalid_tensor_values_are_zero": bool(not normalized[0][:, ~sample.valid].any()),
    }
