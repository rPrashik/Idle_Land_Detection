"""Single-tile inference for trusted local or future remote workers."""

from dataclasses import asdict, dataclass, replace
from math import isclose, isfinite
from pathlib import Path
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.nn import Module

from .config import BoundingBox, load_stac_settings


@dataclass(frozen=True)
class PredictionRequest:
    latitude: float
    longitude: float
    margin: float | None = None
    bounds: BoundingBox | None = None
    threshold: float = 0.5
    cropland: bool = False

    def checked_bounds(self) -> BoundingBox:
        for name, value, lower, upper in (
            ("latitude", self.latitude, -80, 84),
            ("longitude", self.longitude, -180, 180),
            ("threshold", self.threshold, 0, 1),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not lower <= value <= upper):
                raise ValueError(f"{name} must be a number in [{lower}, {upper}].")
        if self.bounds is not None:
            if self.margin is not None or not isinstance(self.bounds, BoundingBox):
                raise ValueError("Provide either a margin or a BoundingBox.")
            bounds = self.bounds
        else:
            margin = 0.018 if self.margin is None else self.margin
            if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                    or not isfinite(margin) or not 0 < margin <= 0.1):
                raise ValueError("Margin must be in (0, 0.1] degrees.")
            bounds = BoundingBox(self.longitude - margin, self.latitude - margin,
                                 self.longitude + margin, self.latitude + margin)
        if (bounds.east - bounds.west > 0.200000001
                or bounds.north - bounds.south > 0.200000001):
            raise ValueError("The bounding box may span at most 0.2 degrees on each axis.")
        if not (isclose(self.longitude, (bounds.west + bounds.east) / 2, abs_tol=1e-8, rel_tol=0)
                and isclose(self.latitude, (bounds.south + bounds.north) / 2, abs_tol=1e-8, rel_tol=0)):
            raise ValueError("Latitude and longitude must be the center of the bounding box.")
        if not isinstance(self.cropland, bool):
            raise ValueError("cropland must be a boolean.")
        return bounds


def run_prediction(
    request: PredictionRequest, output_dir: Path, *,
    checkpoint: Path = Path("checkpoints/idle_land_unet.pth"),
    env_file: Path = Path(".env"), device: str = "auto", model: "Module | None" = None,
    cache_dir: Path | None = None, deadline: float | None = None,
) -> dict:
    """Run one 256 × 256 tile. Paths and device are trusted worker configuration."""
    started = perf_counter()
    bounds = request.checked_bounds()
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Device must be auto, cpu, or cuda.")
    if output_dir.exists():
        raise FileExistsError("Choose a new output directory.")
    settings = replace(load_stac_settings(env_file), bounds=bounds, region_name="Prediction tile")
    if cache_dir is not None:
        settings = replace(settings, cache_dir=cache_dir)

    def check_deadline() -> None:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Prediction time budget exhausted.")

    import numpy as np
    import rasterio
    import torch

    from . import inference, stac

    grid = stac._grid(settings)
    if model is None and not checkpoint.is_file():
        raise inference.CheckpointError("The trained checkpoint is missing.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment.")
    selected = inference.select_device() if device == "auto" else torch.device(device)
    if model is None:
        model = inference.load_checkpoint(checkpoint, selected)
    check_deadline()
    timing = {"deadline": deadline} if deadline is not None else {}
    sample = stac.collect_sample(settings, max_items=16, **timing)
    check_deadline()
    prediction = inference.segment_sample(sample, model, threshold=request.threshold, device=selected)
    check_deadline()

    def write_raster(name, values, nodata, descriptions):
        with rasterio.open(
            output_dir / name, "w", driver="GTiff", height=values.shape[1],
            width=values.shape[2], count=values.shape[0], dtype=values.dtype,
            crs=prediction.crs, transform=prediction.transform, nodata=nodata,
            compress="deflate",
        ) as dst:
            dst.write(values)
            dst.descriptions = descriptions
            dst.update_tags(image_id=sample.observation.image_id,
                            acquired_at_utc=sample.observation.acquired_at.isoformat(),
                            probability_threshold=str(request.threshold))
        return name

    filtered = None
    if request.cropland:
        from .temporal import load_cropland

        cropland = load_cropland(settings, grid=sample.grid, max_items=8, **timing)
        check_deadline()
        covered = prediction.valid & cropland.valid & cropland.eligible
        candidate = covered & (prediction.classes == 1)
        filtered = {
            "candidate_pixels": int(candidate.sum()),
            "candidate_area_ha": float(candidate.sum()) * abs(prediction.transform.determinant) / 10_000,
            "valid_cropland_pixels": int(covered.sum()),
            "worldcover_scene_ids": list(cropland.source_ids),
        }

    output_dir.mkdir(parents=True, exist_ok=False)
    probability, segmentation = inference.export_geotiffs(prediction, output_dir)
    layers = sample.pixels[..., [2, 1, 0, 4]].transpose(2, 0, 1).copy()
    layers[:3] = np.clip(layers[:3] / 3000, 0, 1)
    layers[:, ~prediction.valid] = np.nan
    visualization = write_raster("rgb_ndvi.tif", layers, np.nan, ("Red", "Green", "Blue", "NDVI"))
    if filtered is not None:
        values = np.full(covered.shape, inference.CLASS_NODATA, dtype=np.uint8)
        values[covered] = candidate[covered]
        filtered["raster"] = write_raster(
            "cropland_candidates.tif", values[None], inference.CLASS_NODATA,
            ("Class 1 candidates within mapped cropland",),
        )
    return {
        **prediction.summary(),
        "latitude": request.latitude, "longitude": request.longitude,
        "requested_bounds": asdict(bounds), "tile_bounds_wgs84": list(grid.bbox()),
        "crs": prediction.crs.to_string(), "affine": list(prediction.transform)[:6],
        "masked_pixels": int((~prediction.valid).sum()),
        "artifacts": {"probability": probability.name, "segmentation": segmentation.name,
                      "rgb_ndvi": visualization},
        "cropland_filter": filtered,
        "processing_seconds": round(perf_counter() - started, 3),
    }


def main() -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    area = parser.add_mutually_exclusive_group()
    area.add_argument("--margin", type=float)
    area.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cropland", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/idle_land_unet.pth"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        request = PredictionRequest(args.latitude, args.longitude, args.margin,
                                    BoundingBox(*args.bbox) if args.bbox else None,
                                    args.threshold, args.cropland)
        result = run_prediction(request, args.output, checkpoint=args.checkpoint, device=args.device)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        (args.output / "summary.json").write_text(payload, encoding="utf-8")
        print(payload, end="")
    except (ValueError, FileExistsError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except ImportError:
        print(json.dumps({"error": "Inference dependencies could not load in this Python environment."}),
              file=sys.stderr)
        return 1
    except Exception as exc:
        from .inference import CheckpointError
        from .stac import NoSuitableScene, StacError

        message = str(exc) if isinstance(exc, (CheckpointError, NoSuitableScene, StacError)) else (
            "Inference failed during processing or output. Check runtime and public network access."
        )
        print(json.dumps({"error": message, "type": type(exc).__name__}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
