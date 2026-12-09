"""Projected non-overlapping tile planning, resumable processing, and regional mosaics."""
import json
import logging
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from math import ceil, floor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from . import stac, temporal
from .config import BoundingBox
from .sample import Observation, PIXEL_SIZE, SatelliteSample, TILE_SIZE

SPAN = PIXEL_SIZE * TILE_SIZE
LOGGER = logging.getLogger(__name__)
STATUS = {"pending": 1, "running": 1, "failed": 2, "completed": 3, "completed_with_gaps": 4}
FINISHED = {"completed", "completed_with_gaps"}


@dataclass(frozen=True)
class Tile:
    grid: stac.Grid

    @property
    def tile_id(self) -> str:
        return f"{self.grid.crs.replace(':', '-')}_{int(self.grid.west)}_{int(self.grid.north)}"


@dataclass(frozen=True)
class Plan:
    bounds: BoundingBox
    tiles: tuple[Tile, ...]

    @property
    def crs(self) -> str:
        return self.tiles[0].grid.crs


def ownership(grid: stac.Grid, bounds: BoundingBox) -> np.ndarray:
    """Use WGS84 pixel-centre inclusion for partial boundary tiles."""
    x, y = np.meshgrid(grid.west + (np.arange(TILE_SIZE) + 0.5) * PIXEL_SIZE,
                       grid.north - (np.arange(TILE_SIZE) + 0.5) * PIXEL_SIZE)
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(x, y)
    return ((bounds.west <= lon) & (lon < bounds.east)
            & (bounds.south < lat) & (lat <= bounds.north))


def make_plan(bounds: BoundingBox, origin: tuple[int, int] = (0, 0)) -> Plan:
    lon, lat = (bounds.west + bounds.east) / 2, (bounds.south + bounds.north) / 2
    if bounds.south < -80 or bounds.north > 84:
        raise ValueError("Regional UTM tiling requires latitudes between -80 and 84.")
    if any(value % PIXEL_SIZE for value in origin):
        raise ValueError("Tile origin must be on the 10 metre grid.")
    zone = min(60, floor((lon + 180) / 6) + 1)
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"
    west, south, east, north = transform_bounds(
        "EPSG:4326", crs, bounds.west, bounds.south, bounds.east, bounds.north, densify_pts=41,
    )
    ox, oy = origin
    tiles = []
    for row in range(floor((oy - north) / SPAN), ceil((oy - south) / SPAN)):
        for col in range(floor((west - ox) / SPAN), ceil((east - ox) / SPAN)):
            grid = stac.Grid(crs, ox + col * SPAN, oy - row * SPAN)
            if ownership(grid, bounds).any():
                tiles.append(Tile(grid))
    if not tiles:
        raise ValueError("The region contains no 10 m pixel centres.")
    return Plan(bounds, tuple(tiles))


def pilot_plan(grid: stac.Grid) -> Plan:
    """Use two adjacent tiles, inset so the WGS84 rectangle fits their union."""
    bbox = transform_bounds(grid.crs, "EPSG:4326", grid.west + 80, grid.north - SPAN + 80,
                            grid.west + 2 * SPAN - 80, grid.north - 80)
    plan = make_plan(BoundingBox(*bbox), (int(grid.west), int(grid.north)))
    if len(plan.tiles) != 2 or plan.tiles[0].grid != grid:
        raise ValueError("The pilot must contain the cached western tile and one eastern neighbour.")
    return plan


def _atomic_json(path: Path, data: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _region_feature(plan: Plan) -> dict:
    b = plan.bounds
    ring = [(b.west, b.south), (b.east, b.south), (b.east, b.north),
            (b.west, b.north), (b.west, b.south)]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"kind": "region", "crs": plan.crs}}


def export_grid(plan: Plan, manifest: dict, path: Path) -> None:
    features = [_region_feature(plan)]
    project = Transformer.from_crs(plan.crs, "EPSG:4326", always_xy=True)
    for tile in plan.tiles:
        grid = tile.grid
        x, y = grid.west, grid.north
        ring = [project.transform(a, b) for a, b in
                ((x,y), (x,y-SPAN), (x+SPAN,y-SPAN), (x+SPAN,y), (x,y))]
        entry = manifest["tiles"][tile.tile_id]
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                         "properties": {"kind": "tile", "tile_id": tile.tile_id, "status": entry["status"],
                                        "crs": grid.crs, "transform": tuple(grid.transform)[:6],
                                        "owned_pixels": int(ownership(grid, plan.bounds).sum())}})
    _atomic_json(path, {"type": "FeatureCollection", "features": features})


def _tile_path(directory: Path, tile: Tile) -> Path:
    return directory / f"{tile.tile_id}.npz"


def _ready(path: Path, counts: dict | None) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                all(data[name].shape == stac.SHAPE and data[name].dtype == np.uint8
                    for name in ("classes", "months", "crop"))
                and _area_counts(data["classes"]) == counts
            )
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def _area_counts(classes: np.ndarray) -> dict:
    return {str(code): int(np.count_nonzero(classes == code)) for code in temporal.LEGEND}


def _overlaps(item, bbox) -> bool:
    if item.bbox is None or len(item.bbox) != 4:
        return True
    a, b, c, d = item.bbox
    x, y, z, w = bbox
    return a < z and c > x and b < w and d > y


def _query_once(plan, anchor, *, start=None):
    bbox = transform_bounds(
        plan.crs, "EPSG:4326", min(t.grid.west for t in plan.tiles),
        min(t.grid.north - SPAN for t in plan.tiles), max(t.grid.west + SPAN for t in plan.tiles),
        max(t.grid.north for t in plan.tiles),
    )
    if start is None:
        start = anchor.replace(year=anchor.year - 1, day=28 if anchor.month == 2 and anchor.day == 29 else anchor.day)
    catalog = stac.open_catalog()
    scenes = list(catalog.search(collections=[stac.COLLECTION], bbox=bbox,
                                 datetime=(start, anchor)).items())
    land = list(catalog.search(collections=[temporal.WORLDCOVER], bbox=bbox,
                               datetime="2021-01-01/2021-12-31").items())
    return scenes, land


def _compare_unet(settings, grid, items, signer, checkpoint, result, owned):
    from .inference import predict
    with temporal._session() as session:
        for item in stac._unique_scenes(items):
            if not {*stac.ASSETS, "SCL"}.issubset(item.assets):
                continue
            pixels, valid, scl, hit = stac._cached_tile(
                session, item, grid, settings.cache_dir, settings.minimum_clear_fraction,
            )
            if valid.mean() < settings.minimum_clear_fraction:
                continue
            observation = Observation(item.id, stac._timestamp(item))
            sample = SatelliteSample(observation, (observation,), grid, stac.BANDS, pixels, valid, scl, hit)
            prediction = predict(sample, checkpoint)
            shared = result.coverage & prediction.valid & owned
            return {
                "scene": item.id, "utc": observation.acquired_at.isoformat(), "device": prediction.device,
                "cache_hit": hit, "shared_pixels": int(shared.sum()),
                "counts_temporal_1_2_by_unet_0_1": [
                    [int((shared & (result.categories == a) & (prediction.classes == b)).sum()) for b in (0, 1)]
                    for a in (1, 2)
                ],
            }
    return {"status": "No suitable recent observation for U-Net comparison."}


def run_regional(settings, plan: Plan, anchor: datetime, directory: Path, *, workers: int = 3,
                 seed_archive: Path | None = None, checkpoint: Path | None = None,
                 retries: int = 1, retry_gaps: bool = False,
                 rules: temporal.Rules = temporal.Rules(), start: datetime | None = None,
                 inputs: tuple | None = None, progress=None) -> dict:
    """Run tiles sequentially, with bounded asset workers and a durable tile manifest."""
    if anchor.utcoffset() is None or workers < 1 or retries < 0:
        raise ValueError("Use a timezone-aware anchor, positive workers, and nonnegative retries.")
    directory.mkdir(parents=True, exist_ok=True)
    tile_directory = directory / "tiles"
    tile_directory.mkdir(exist_ok=True)
    manifest_path = directory / "manifest.json"
    signature = {
        "bounds": asdict(plan.bounds), "anchor_utc": anchor.isoformat(),
        "rules": asdict(rules), "tile_ids": [tile.tile_id for tile in plan.tiles],
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
    }
    if start is not None:
        signature["start_utc"] = start.isoformat()
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["job"] != signature:
            raise ValueError("This job directory belongs to a different grid, date, rules or checkpoint.")
    else:
        manifest = {"job": signature, "tiles": {tile.tile_id: {"status": "pending", "attempts": 0}
                                                for tile in plan.tiles}}
        _atomic_json(manifest_path, manifest)

    cached_series, cached_crop = temporal.load_inputs(seed_archive) if seed_archive else (None, None)
    regional_inputs = inputs
    catalog_query_pairs = 0
    signer = temporal._ContainerSigner()
    reused = []
    started = perf_counter()
    report = progress or (lambda **event: None)
    for index, tile in enumerate(plan.tiles, 1):
        entry = manifest["tiles"][tile.tile_id]
        path = _tile_path(tile_directory, tile)
        if (entry["status"] in FINISHED and _ready(path, entry.get("counts"))
                and not (retry_gaps and entry["status"] == "completed_with_gaps")):
            reused.append(tile.tile_id)
            report(stage="tile_reused", tile=tile.tile_id, index=index, total=len(plan.tiles))
            continue
        grid = tile.grid
        mask = ownership(grid, plan.bounds)
        started_tile = perf_counter()
        for _ in range(retries + 1):
            entry.update(status="running", attempts=entry["attempts"] + 1)
            _atomic_json(manifest_path, manifest)
            LOGGER.info("Processing %s (attempt %s)", tile.tile_id, entry["attempts"])
            report(stage="tile_processing", tile=tile.tile_id, index=index, total=len(plan.tiles))
            try:
                use_archive = (cached_series is not None and cached_series.grid == grid
                               and cached_series.anchor == anchor
                               and (start is None or cached_series.start == start))
                if not use_archive:
                    if regional_inputs is None:
                        regional_inputs = _query_once(plan, anchor, start=start)
                        catalog_query_pairs += 1
                    all_scenes, all_land = regional_inputs
                    scene_items = [item for item in all_scenes if _overlaps(item, grid.bbox())]
                if use_archive:
                    series, crop = cached_series, cached_crop
                    crop_seconds = scene_seconds = 0.0
                else:
                    land_items = [item for item in all_land if _overlaps(item, grid.bbox())]
                    mark = perf_counter()
                    crop = temporal.load_cropland(settings, grid=grid, items=land_items)
                    crop_seconds = perf_counter() - mark
                    mark = perf_counter()
                    series = temporal.collect_timeseries(settings, anchor=anchor, workers=workers,
                                                        grid=grid, items=scene_items, signer=signer, start=start)
                    scene_seconds = perf_counter() - mark
                valid_days = sum(bool(np.isfinite(row.ndvi[mask]).any()) for row in series.observations)
                if not series.observations or (not valid_days and series.failures):
                    raise stac.StacError("No usable NDVI was recovered; tile remains retryable.")
                mark = perf_counter()
                result = temporal.analyze_series(series, crop, rules)
                screening_seconds = perf_counter() - mark
                classes = np.where(mask, result.categories, 0).astype(np.uint8)
                months = np.where(mask, result.valid_months, 255).astype(np.uint8)
                cropland = np.where(mask & crop.valid, crop.eligible, 255).astype(np.uint8)
                # Commit tile data before publishing completed status in the manifest.
                with NamedTemporaryFile(dir=tile_directory, delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, classes=classes, months=months, crop=cropland)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                unet = None
                if checkpoint is not None:
                    try:
                        if regional_inputs is None:
                            regional_inputs = _query_once(plan, anchor, start=start)
                            catalog_query_pairs += 1
                        scene_items = [item for item in regional_inputs[0] if _overlaps(item, grid.bbox())]
                        latest = [item for item in scene_items if stac._timestamp(item) >= anchor - timedelta(days=30)]
                        unet = _compare_unet(settings, grid, latest, signer, checkpoint, result, mask)
                    except Exception as exc:
                        unet = {"status": "failed", "error": str(exc)}
                entry.update(
                    status="completed_with_gaps" if series.failures else "completed",
                    elapsed_seconds=round(perf_counter() - started_tile, 3), error=None,
                    timings_seconds={"worldcover": round(crop_seconds, 3),
                                     "scene_windows_calibration_and_ndvi": round(scene_seconds, 3),
                                     "temporal_screening": round(screening_seconds, 3)},
                    archive_reused=bool(use_archive), scene_cache_hits=len(series.cache_hits),
                    archived_scene_windows=(len(series.catalog_scenes) - len(series.failures) if use_archive else 0),
                    catalog_scenes=len(series.catalog_scenes), usable_dates=valid_days,
                    scene_ids=[obs.image_id for obs in series.catalog_scenes],
                    acquisitions_utc=[obs.acquired_at.isoformat() for obs in series.catalog_scenes],
                    scene_failures=series.failures, land_cover_sources=crop.source_ids,
                    owned_pixels=int(mask.sum()), counts=_area_counts(classes), unet=unet,
                )
                _atomic_json(manifest_path, manifest)
                LOGGER.info("Finished %s: %s in %.1f seconds", tile.tile_id, entry["status"], entry["elapsed_seconds"])
                report(stage="tile_completed", tile=tile.tile_id, index=index, total=len(plan.tiles))
                break
            except Exception as exc:
                entry.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                             elapsed_seconds=round(perf_counter() - started_tile, 3))
                _atomic_json(manifest_path, manifest)
                LOGGER.warning("Tile %s failed: %s", tile.tile_id, exc)
                report(stage="tile_failed", tile=tile.tile_id, index=index, total=len(plan.tiles))
    manifest["last_run"] = {"elapsed_seconds": round(perf_counter() - started, 3),
                            "workers": workers, "resumed_tile_ids": reused,
                            "catalog_query_pairs": catalog_query_pairs}
    _atomic_json(manifest_path, manifest)
    export_grid(plan, manifest, directory / "tile_grid.geojson")
    return manifest


def merge_regional(plan: Plan, manifest: dict, directory: Path) -> dict:
    """Stream tile ownership windows into aligned rasters and verify area conservation."""
    west, north = min(t.grid.west for t in plan.tiles), max(t.grid.north for t in plan.tiles)
    width = int((max(t.grid.west for t in plan.tiles) + SPAN - west) / PIXEL_SIZE)
    height = int((north - min(t.grid.north for t in plan.tiles) + SPAN) / PIXEL_SIZE)
    origin = stac.Grid(plan.crs, west, north)
    names = ("regional_candidates", "valid_months", "cropland", "processing_status")
    nodata = (0, 255, 255, 0)
    expected = Counter()
    owned_total = unprocessed = 0
    paths = {name: directory / f"{name}.tif" for name in names}
    with ExitStack() as stack:
        outputs = [stack.enter_context(rasterio.open(
            paths[name], "w", driver="GTiff", count=1, width=width, height=height,
            crs=plan.crs, transform=origin.transform, dtype="uint8", nodata=missing,
            tiled=True, blockxsize=256, blockysize=256, compress="deflate",
        )) for name, missing in zip(names, nodata, strict=True)]
        outputs[0].write_colormap(1, temporal.PALETTE)
        outputs[0].update_tags(**{f"class_{key}": value for key, value in temporal.LEGEND.items()},
                               nodata_meaning="Outside pilot or tile not processed")
        outputs[1].set_band_description(1, "Qualifying monthly composites; 255 means unavailable")
        outputs[2].update_tags(class_0="Non-cropland", class_1="WorldCover cropland")
        outputs[3].update_tags(class_1="Pending", class_2="Failed",
                               class_3="Completed", class_4="Completed with gaps")
        seen = set()
        for tile in plan.tiles:
            grid = tile.grid
            if (grid.crs != plan.crs or (grid.west - west) % SPAN or (north - grid.north) % SPAN):
                raise ValueError("Misaligned tile grid.")
            col, row = int((grid.west - west) / PIXEL_SIZE), int((north - grid.north) / PIXEL_SIZE)
            if (col, row) in seen:
                raise ValueError("Duplicate tile ownership.")
            seen.add((col, row))
            window = Window(col, row, TILE_SIZE, TILE_SIZE)
            record = manifest["tiles"][tile.tile_id]
            mask = ownership(grid, plan.bounds)
            owned_total += int(mask.sum())
            status = np.where(mask, STATUS[record["status"]], 0).astype(np.uint8)
            outputs[3].write(status, 1, window=window)
            if record["status"] in FINISHED:
                with np.load(_tile_path(directory / "tiles", tile), allow_pickle=False) as data:
                    classes = data["classes"]
                    if not np.array_equal(classes != 0, mask) or not np.isin(classes[mask], (1, 2, 3, 4)).all():
                        raise ValueError(f"Tile ownership mismatch: {tile.tile_id}")
                    actual = _area_counts(classes)
                    if actual != record["counts"]:
                        raise ValueError(f"Tile count mismatch: {tile.tile_id}")
                    expected.update(actual)
                    for output, name in zip(outputs[:3], ("classes", "months", "crop"), strict=True):
                        output.write(data[name], 1, window=window)
            else:
                unprocessed += int(mask.sum())
    counts = Counter()
    with rasterio.open(paths["regional_candidates"]) as source:
        for _, window in source.block_windows(1):
            counts.update(_area_counts(source.read(1, window=window)))
    if counts != expected or sum(counts.values()) + unprocessed != owned_total:
        raise ValueError("Regional area failed conservation against tile counts.")
    area = abs(origin.transform.determinant) / 10000
    summary = {"owned_pixels": owned_total, "unprocessed_pixels": unprocessed,
               "unprocessed_ha": unprocessed * area, "pixel_area_m2": area * 10000,
               "areas": {code: {"pixels": counts[code], "area_ha": round(counts[code] * area, 8)}
                         for code in map(str, temporal.LEGEND)},
               "files": {key: path.name for key, path in paths.items()}, "area_conserved": True}
    _atomic_json(directory / "regional_summary.json", summary)
    return summary
