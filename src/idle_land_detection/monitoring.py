"""Bounded STAC monitoring with resumable jobs and immutable regional snapshots."""
import hashlib
import json
import logging
import os
import re
import shutil
from calendar import monthrange
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio

from . import regional, stac, temporal
from .config import BoundingBox

LOGGER = logging.getLogger(__name__)
MAX_TILES = 4
MAX_SPAN_DEGREES = 0.13
SNAPSHOT_PATTERN = re.compile(r"\d{8}T\d{12}Z")
LATTICE_ORIGIN = (373180, 2213210)
CHANGE_CODES = {
    1: "New candidate with previous classification",
    2: "Previous candidate no longer flagged with current classification",
    3: "Unchanged candidate",
    4: "Became unknown",
    5: "Resolved from unknown",
    6: "Other or unchanged",
}


@dataclass(frozen=True)
class MonitorConfig:
    bounds: BoundingBox
    months: int = 12
    workers: int = 3
    rules: temporal.Rules = temporal.Rules()

    def plan(self) -> regional.Plan:
        b = self.bounds
        if (b.east - b.west > MAX_SPAN_DEGREES or b.north - b.south > MAX_SPAN_DEGREES
                or b.south < -80 or b.north > 84):
            raise ValueError("Use a small region within UTM latitudes, at most 0.13° on each axis.")
        if (type(self.months) is not int or type(self.workers) is not int
                or not 1 <= self.months <= 12 or not 1 <= self.workers <= 3):
            raise ValueError("Choose 1–12 analysis months and 1–3 workers.")
        r = self.rules
        if (type(r.min_months) is not int or type(r.min_observations_per_month) is not int
                or not 1 <= r.min_months <= self.months or not 1 <= r.min_observations_per_month <= 15
                or not -1 <= r.low_median < r.active_ndvi <= 1
                or not 0 <= r.max_active_fraction <= 1 or not 0 <= r.max_seasonal_range <= 2
                or not all(isfinite(v) for v in vars(r).values())):
            raise ValueError("Check the qualifying months, observations per month, and NDVI thresholds.")
        plan = regional.make_plan(b, LATTICE_ORIGIN)
        if len(plan.tiles) > MAX_TILES:
            raise ValueError(f"The monitoring limit is {MAX_TILES} tiles. Shrink or reposition the bounds.")
        return plan


def default_config(phase8: Path) -> MonitorConfig:
    manifest = _json(phase8 / "manifest.json")
    return MonitorConfig(BoundingBox(**manifest["job"]["bounds"]),
                         rules=temporal.Rules(**manifest["job"]["rules"]))


def load_config(path: Path) -> MonitorConfig:
    spec = _json(path)
    allowed = {"bounds", "months", "workers", "rules"}
    if not isinstance(spec, dict) or not set(spec) <= allowed:
        raise ValueError("Configuration accepts bounds, months, workers, and rules.")
    try:
        config = MonitorConfig(BoundingBox(**spec["bounds"]), spec.get("months", 12),
                               spec.get("workers", 3), temporal.Rules(**spec.get("rules", {})))
        config.plan()
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid monitoring configuration fields or data types.") from exc
    return config


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _months_before(date: datetime, months: int) -> datetime:
    index = date.year * 12 + date.month - 1 - months
    year, month = divmod(index, 12)
    return date.replace(year=year, month=month + 1, day=min(date.day, monthrange(year, month + 1)[1]))


def list_snapshots(root: Path) -> list[Path]:
    directory = root / "snapshots"
    if not directory.is_dir():
        return []
    return sorted((path for path in directory.iterdir()
                   if path.is_dir() and SNAPSHOT_PATTERN.fullmatch(path.name)
                   and (path / "snapshot.json").is_file()), reverse=True)


def _snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _for_tile(tile, scenes, land) -> dict:
    bbox = tile.grid.bbox()
    matching = stac._unique_scenes([item for item in scenes if regional._overlaps(item, bbox)])
    cover_ids = sorted(item.id for item in land if regional._overlaps(item, bbox))
    return {"scene_ids": sorted(item.id for item in matching), "land_cover_ids": cover_ids}


def _reuse(previous: Path | None, directory: Path, state: dict, fingerprints: dict, config: MonitorConfig) -> list[str]:
    if previous is None:
        return []
    prior = _json(previous / "snapshot.json")
    if prior["config"]["rules"] != asdict(config.rules):
        return []
    old_status = _json(previous / "manifest.json")["tiles"]
    resumed = []
    for tile_id, inputs in fingerprints.items():
        current = state["tiles"][tile_id]
        if current.get("attempts", 0):
            continue
        old = old_status.get(tile_id, {})
        source = previous / "tiles" / f"{tile_id}.npz"
        if (prior["tile_inputs"].get(tile_id) != inputs
                or old.get("status") != "completed" or not regional._ready(source, old.get("counts"))):
            continue
        shutil.copy2(source, directory / "tiles" / source.name)
        state["tiles"][tile_id] = {**old, "reused_from_snapshot": previous.name}
        resumed.append(tile_id)
    return resumed


def _tile_changes(previous: dict | None, current: dict, config: MonitorConfig) -> dict:
    prior = {} if previous is None else previous["tile_inputs"]
    result = {}
    for key, inputs in current.items():
        old = prior.get(key, {})
        scenes = set(inputs["scene_ids"])
        previous_scenes = set(old.get("scene_ids", ()))
        result[key] = {
            "new_scene_ids": sorted(scenes - previous_scenes),
            "expired_scene_ids": sorted(previous_scenes - scenes),
            "thresholds_changed": bool(previous and previous["config"]["rules"] != asdict(config.rules)),
            "rolling_period_changed": bool(previous and previous["config"]["months"] != config.months),
            "cropland_source_changed": bool(previous and old.get("land_cover_ids") != inputs["land_cover_ids"]),
        }
    return result


@contextmanager
def _monitor_lock(root: Path):
    """Release the advisory lock on process exit, including abrupt interruption."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".monitor.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Another monitoring command is using this output directory.") from None
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("Another monitoring command is using this output directory.") from None
            yield


def _safe_error(error: object) -> str:
    return re.sub(r"https?://[^\s'\"]+", "[remote asset]", str(error))[:350]


def import_pilot(phase8: Path, root: Path) -> Path:
    """Copy the verified Phase 8 result into history once, without modifying the source."""
    config = default_config(phase8)
    with _monitor_lock(root):
        for path in list_snapshots(root):
            if _json(path / "snapshot.json").get("source") == "phase8":
                return path
        manifest = _json(phase8 / "manifest.json")
        anchor = datetime.fromisoformat(manifest["job"]["anchor_utc"])
        start = _months_before(anchor, 12)
        # Record the actual Phase 8 analysis date as the import's sort key; keep creation UTC distinct.
        snapshot_id = anchor.strftime("%Y%m%dT%H%M%S%fZ")
        end = root / "snapshots" / snapshot_id
        staging = root / "pilot-import"
        staging.mkdir(exist_ok=True)
        shutil.copytree(phase8 / "tiles", staging / "tiles", dirs_exist_ok=True)
        summary = _json(phase8 / "regional_summary.json")
        for name in (*summary["files"].values(), "regional_summary.json", "manifest.json", "tile_grid.geojson"):
            shutil.copy2(phase8 / name, staging / name)
        tile_inputs = {
            key: {"scene_ids": sorted(row["scene_ids"]), "land_cover_ids": sorted(row["land_cover_sources"])}
            for key, row in manifest["tiles"].items()
        }
        regional._atomic_json(staging / "snapshot.json", {
            "source": "phase8", "id": snapshot_id, "created_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config), "start_utc": start.isoformat(), "anchor_utc": anchor.isoformat(),
            "tile_inputs": tile_inputs, "changes": {}, "reused_tile_ids": [],
        })
        end.parent.mkdir(exist_ok=True)
        staging.replace(end)
        return end


def monitor(settings, config: MonitorConfig, root: Path, *, as_of: datetime | None = None, progress=None) -> dict:
    plan = config.plan()
    now = as_of or datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("Monitoring time must be timezone-aware.")
    now = now.astimezone(timezone.utc)
    report = progress or (lambda **event: None)
    with _monitor_lock(root):
        previous = next((path for path in list_snapshots(root)
                         if _json(path / "snapshot.json")["config"]["bounds"] == asdict(config.bounds)
                         and datetime.fromisoformat(_json(path / "snapshot.json")["anchor_utc"]) <= now), None)
        prior = _json(previous / "snapshot.json") if previous else None
        report(stage="catalog_search", index=0, total=len(plan.tiles))
        started_query = perf_counter()
        try:
            scenes, land = regional._query_once(plan, now, start=_months_before(now, config.months) - timedelta(days=31))
        except Exception:
            regional._atomic_json(root / "last_check.json", {"checked_utc": now.isoformat(), "status": "failed"})
            raise RuntimeError("Could not query the public Sentinel-2 or WorldCover catalog. Check the network and retry.") from None
        if not scenes:
            regional._atomic_json(root / "last_check.json", {"checked_utc": now.isoformat(), "status": "failed"})
            raise RuntimeError("No Sentinel-2 acquisitions intersect this region in the requested window.")
        try:
            anchor = max(stac._timestamp(item) for item in scenes)
            start = _months_before(anchor, config.months)
            if start < _months_before(now, config.months) - timedelta(days=31):
                scenes, land = regional._query_once(plan, anchor, start=start)
            scenes = [item for item in scenes if start <= stac._timestamp(item) <= anchor]
        except Exception:
            regional._atomic_json(root / "last_check.json", {
                "checked_utc": now.isoformat(), "status": "failed",
            })
            raise RuntimeError("Could not query the public Sentinel-2 or WorldCover catalog for this region.") from None
        query_seconds = perf_counter() - started_query
        fingerprints = {tile.tile_id: _for_tile(tile, scenes, land) for tile in plan.tiles}
        changes = _tile_changes(prior, fingerprints, config)
        old_records = _json(previous / "manifest.json")["tiles"] if previous else {}
        same = (prior is not None and prior["tile_inputs"] == fingerprints
                and prior["config"]["rules"] == asdict(config.rules)
                and prior["config"]["months"] == config.months
                and all(row["status"] == "completed" for row in old_records.values()))
        if same:
            regional._atomic_json(root / "last_check.json", {
                "checked_utc": now.isoformat(), "status": "unchanged", "snapshot": previous.name,
            })
            return {"status": "unchanged", "snapshot": previous.name, "anchor_utc": anchor.isoformat(),
                    "stac_search_seconds": round(query_seconds, 3)}

        job = {"bounds": asdict(config.bounds), "anchor_utc": anchor.isoformat(), "start_utc": start.isoformat(),
               "rules": asdict(config.rules), "tile_ids": [tile.tile_id for tile in plan.tiles], "checkpoint": None}
        key = hashlib.sha256(json.dumps([job, fingerprints], sort_keys=True).encode()).hexdigest()[:20]
        work = root / "work" / key
        (work / "tiles").mkdir(parents=True, exist_ok=True)
        manifest_path = work / "manifest.json"
        manifest = (_json(manifest_path) if manifest_path.is_file() else
                    {"job": job, "tiles": {tile.tile_id: {"status": "pending", "attempts": 0} for tile in plan.tiles}})
        _reuse(previous, work, manifest, fingerprints, config)
        reused = [tile_id for tile_id, row in manifest["tiles"].items() if row.get("reused_from_snapshot")]
        regional._atomic_json(manifest_path, manifest)

        manifest = regional.run_regional(settings, plan, anchor, work, workers=config.workers,
                                         rules=config.rules, start=start, inputs=(scenes, land), retry_gaps=True,
                                         progress=progress)
        for row in manifest["tiles"].values():
            if row.get("error"):
                row["error"] = _safe_error(row["error"])
            if row.get("scene_failures"):
                row["scene_failures"] = {k: _safe_error(v) for k, v in row["scene_failures"].items()}
        regional._atomic_json(manifest_path, manifest)
        report(stage="exporting", index=len(plan.tiles), total=len(plan.tiles))
        started_export = perf_counter()
        regional.merge_regional(plan, manifest, work)
        export_seconds = perf_counter() - started_export
        latest_by_id = {item.id: stac._timestamp(item).isoformat() for item in scenes}
        snapshot_id = _snapshot_id()
        info = {
            "source": "monitoring", "id": snapshot_id, "created_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config), "start_utc": start.isoformat(), "anchor_utc": anchor.isoformat(),
            "tile_inputs": fingerprints, "scene_acquisitions_utc": latest_by_id,
            "changes": changes, "previous_snapshot": previous.name if previous else None,
            "reused_tile_ids": reused,
            "timings_seconds": {"stac_search": round(query_seconds, 3),
                                "geotiff_export_and_readback": round(export_seconds, 3)},
        }
        if previous:
            info["comparison"] = compare_snapshots(previous, work, work / "screening_change.tif")
        regional._atomic_json(work / "snapshot.json", info)
        end = root / "snapshots" / snapshot_id
        end.parent.mkdir(exist_ok=True)
        work.replace(end)
        incomplete = any(row["status"] != "completed" for row in manifest["tiles"].values())
        regional._atomic_json(root / "last_check.json", {
            "checked_utc": now.isoformat(), "status": "partial" if incomplete else "completed",
            "snapshot": snapshot_id,
        })
        return {"status": "partial" if incomplete else "completed", "snapshot": snapshot_id,
                "anchor_utc": anchor.isoformat(), "reused_tiles": len(reused),
                "comparison": info.get("comparison")}


def compare_snapshots(previous: Path, current: Path, output: Path | None = None) -> dict:
    """Compare matching grids by window, separating coverage transitions from known changes."""
    counts = Counter()
    with ExitStack() as stack:
        names = ("regional_candidates", "processing_status", "valid_months", "cropland")
        old, new = [[stack.enter_context(rasterio.open(folder / f"{name}.tif")) for name in names]
                    for folder in (previous, current)]
        reference = new[0]
        signature = (reference.crs, reference.transform, reference.shape)
        if any((ds.crs, ds.transform, ds.shape) != signature for ds in old + new):
            raise ValueError("Snapshot grid, CRS or dimensions differ.")
        area = abs(reference.transform.determinant) / 10000
        dst = None
        if output is not None:
            profile = reference.profile.copy()
            dst = stack.enter_context(rasterio.open(output, "w", **profile))
            dst.update_tags(**{f"class_{code}": label for code, label in CHANGE_CODES.items()})
        for _, window in reference.block_windows(1):
            a, astatus, amonths, acrop = [ds.read(1, window=window) for ds in old]
            b, bstatus, bmonths, bcrop = [ds.read(1, window=window) for ds in new]
            owned = astatus != 0
            if not np.array_equal(owned, bstatus != 0):
                raise ValueError("Snapshots use different AOI pixel ownership.")
            unknown_a, unknown_b = np.isin(a, (0, 3)), np.isin(b, (0, 3))
            added, removed = owned & (a != 1) & (b == 1), owned & (a == 1) & (b != 1)
            stable = owned & (a == 1) & (b == 1)
            became_unknown = owned & ~unknown_a & unknown_b
            resolved = owned & unknown_a & ~unknown_b
            flags = {
                "newly_flagged": added, "no_longer_flagged": removed, "unchanged_candidate": stable,
                "became_unknown": became_unknown, "resolved_unknown": resolved,
                "newly_flagged_from_unknown": added & unknown_a,
                "lost_candidate_to_unknown": removed & unknown_b,
                "qualifying_months_changed": owned & (amonths != bmonths),
                "cropland_mask_changed": owned & (acrop != bcrop) & (acrop != 255) & (bcrop != 255),
            }
            counts.update({key: int(mask.sum()) for key, mask in flags.items()})
            if dst is not None:
                codes = np.where(owned, 6, 0).astype(np.uint8)
                for code, mask in enumerate((added, removed, stable, became_unknown, resolved), 1):
                    codes[mask] = code
                dst.write(codes, 1, window=window)
    return {"pixels": dict(counts),
            "net_candidate_area_ha": round((counts["newly_flagged"] - counts["no_longer_flagged"]) * area, 8),
            "pixel_area_m2": area * 10000}
