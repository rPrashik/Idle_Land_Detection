"""Diagnose saved predictions and evaluate only aligned reference labels."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin

from .sample import PIXEL_SIZE, SatelliteSample


@dataclass(frozen=True)
class SavedPrediction:
    probability: np.ndarray
    classes: np.ndarray
    valid: np.ndarray
    crs: CRS
    transform: Affine
    threshold: float

    @property
    def pixel_area_ha(self) -> float:
        return abs(self.transform.determinant) / 10000


def load_prediction(directory: Path, sample: SatelliteSample) -> SavedPrediction:
    """Read both GeoTIFFs and verify they describe the selected input tile."""
    transform = from_origin(sample.grid.west, sample.grid.north, PIXEL_SIZE, PIXEL_SIZE)
    crs = CRS.from_user_input(sample.grid.crs)
    acquired_at = sample.observation.acquired_at.isoformat()
    with (
        rasterio.open(directory / "class_1_probability.tif") as probability_raster,
        rasterio.open(directory / "binary_classes.tif") as class_raster,
    ):
        for raster in (probability_raster, class_raster):
            if (raster.count != 1 or raster.shape != sample.valid.shape
                    or raster.crs != crs or raster.transform != transform):
                raise ValueError("Prediction rasters must match the sample CRS, transform and dimensions.")
            tags = raster.tags()
            if (tags.get("image_id") != sample.observation.image_id
                    or tags.get("acquired_at_utc") != acquired_at):
                raise ValueError("Prediction rasters must identify the selected satellite acquisition.")
            if not np.array_equal(raster.read_masks(1) != 0, sample.valid):
                raise ValueError("Prediction raster validity must match the original satellite mask.")
        probability = probability_raster.read(1)
        classes = class_raster.read(1)
        threshold = float(probability_raster.tags().get("probability_threshold", "nan"))
        class_threshold = float(class_raster.tags().get("probability_threshold", "nan"))
    valid = sample.valid.copy()
    values = probability[valid]
    if not values.size or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("Valid prediction probabilities must be finite and in [0, 1].")
    if not np.isnan(probability[~valid]).all() or not (classes[~valid] == 255).all():
        raise ValueError("Expected NaN probability and class 255 for masked pixels.")
    if (not 0 <= threshold <= 1 or threshold != class_threshold
            or not np.array_equal(classes[valid], values > threshold)):
        raise ValueError("The class raster does not match the saved probability threshold.")
    return SavedPrediction(probability, classes, valid, crs, transform, threshold)


def diagnose(prediction: SavedPrediction) -> dict:
    """Summarize the saved map and simulate thresholds on exactly the valid pixels."""
    probabilities = prediction.probability[prediction.valid]
    labels = prediction.classes[prediction.valid]
    per_class = {}
    for code in (0, 1):
        group = probabilities[labels == code]
        per_class[str(code)] = {
            "pixels": int(group.size),
            "fraction_of_valid": float(group.size / probabilities.size),
            "area_ha": group.size * prediction.pixel_area_ha,
            "probability_quantiles_05_50_95": (
                np.quantile(group, [0.05, 0.5, 0.95]).tolist() if group.size else None
            ),
        }

    sensitivity = []
    for threshold in (0.3, 0.5, 0.7):
        positive = probabilities > threshold
        n1 = int(positive.sum())
        n0 = int(probabilities.size - n1)
        sensitivity.append({
            "threshold": threshold, "class_0_pixels": n0, "class_1_pixels": n1,
            "class_0_area_ha": n0 * prediction.pixel_area_ha,
            "class_1_area_ha": n1 * prediction.pixel_area_ha,
            "changed_from_saved_pixels": int(np.count_nonzero(positive != labels)),
        })

    masked = int((~prediction.valid).sum())
    return {
        "saved_threshold": prediction.threshold,
        "valid_pixels": int(probabilities.size),
        "masked_pixels": masked,
        "masked_area_ha": masked * prediction.pixel_area_ha,
        "pixel_area_ha": prediction.pixel_area_ha,
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_std": float(probabilities.std()),
        "probability_below_0_05_fraction": float((probabilities < 0.05).mean()),
        "probability_above_0_95_fraction": float((probabilities > 0.95).mean()),
        "classes": per_class,
        "threshold_sensitivity": sensitivity,
    }


def evaluate_reference(prediction: SavedPrediction, path: Path) -> dict:
    """Score a trusted, aligned 0/1 GeoTIFF using the same numeric class encoding."""
    with rasterio.open(path) as reference_raster:
        if (reference_raster.count != 1 or reference_raster.crs != prediction.crs
                or reference_raster.transform != prediction.transform
                or reference_raster.shape != prediction.valid.shape):
            raise ValueError("Reference must be a single-band raster on the exact prediction grid.")
        if reference_raster.nodata in (0, 1):
            raise ValueError("Reference NoData must be distinct from class IDs 0 and 1.")
        reference = reference_raster.read(1)
        reference_valid = reference_raster.read_masks(1) != 0

    if not np.isin(reference[reference_valid], (0, 1)).all():
        raise ValueError("Valid reference labels must be encoded as 0 or 1.")
    overlap = prediction.valid & reference_valid
    if not overlap.any():
        raise ValueError("Prediction and reference have no overlapping valid pixels.")
    indices = reference[overlap].astype(np.intp) * 2 + prediction.classes[overlap].astype(np.intp)
    matrix = np.bincount(indices, minlength=4).reshape((2, 2))

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    per_class = {}
    for code in (0, 1):
        tp = int(matrix[code, code])
        fp = int(matrix[1 - code, code])
        fn = int(matrix[code, 1 - code])
        per_class[str(code)] = {
            "support_pixels": tp + fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1_dice": ratio(2 * tp, 2 * tp + fp + fn),
            "iou": ratio(tp, tp + fp + fn),
        }
    return {
        "confusion_matrix_rows_reference_columns_prediction": matrix.tolist(),
        "evaluated_pixels": int(overlap.sum()),
        "prediction_valid_pixels_excluded_without_reference": int((prediction.valid & ~reference_valid).sum()),
        "per_class": per_class,
    }
