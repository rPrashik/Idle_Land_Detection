"""Bounded local detection jobs shared by Streamlit and the CLI."""
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import psutil

from .config import BoundingBox, load_stac_settings
from .monitoring import MonitorConfig, _safe_error, load_config, monitor
from .regional import _atomic_json

# Central Nagpur pilot. The same validator is used for drawn and entered areas.
NAGPUR = BoundingBox(79.0842, 21.1418, 79.0922, 21.1498)
ACTIVE = {"queued", "running"}


def bounds_from_rectangle(feature: dict) -> BoundingBox:
    """Accept a Leaflet rectangle GeoJSON feature in longitude/latitude order."""
    try:
        geometry = feature["geometry"]
        if geometry["type"] != "Polygon" or len(geometry["coordinates"]) != 1:
            raise ValueError
        ring = geometry["coordinates"][0]
        if len(ring) != 5 or ring[0] != ring[-1] or any(len(point) != 2 for point in ring):
            raise ValueError
        lon, lat = zip(*ring, strict=True)
        if len(set(lon)) != 2 or len(set(lat)) != 2 or len({tuple(p) for p in ring}) != 4:
            raise ValueError
        return BoundingBox(float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Draw a single rectangle on the selection map.") from exc


def job_status(directory: Path) -> dict:
    state = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if state["status"] == "running":
        try:
            worker = psutil.Process(state["pid"])
            alive = worker.is_running() and worker.create_time() == state["process_created"]
        except (KeyError, psutil.Error):
            alive = False
        if not alive:
            return {**state, "status": "interrupted", "message": "Worker stopped. Run detection again to resume."}
    if state["status"] == "queued":
        age = datetime.now(timezone.utc) - datetime.fromisoformat(state["created_utc"])
        if age.total_seconds() > 60:
            return {**state, "status": "interrupted", "message": "Worker did not start. Retry the validated configuration."}
    return state


def list_jobs(root: Path) -> list[Path]:
    parent = root / "jobs"
    if not parent.is_dir():
        return []
    return sorted((item for item in parent.iterdir() if (item / "status.json").is_file()), reverse=True)


def create_job(config: MonitorConfig, root: Path) -> Path:
    plan = config.plan()
    stamp = datetime.now(timezone.utc)
    directory = root / "jobs" / stamp.strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    _atomic_json(directory / "config.json", asdict(config))
    _atomic_json(directory / "status.json", {
        "status": "queued", "stage": "queued", "created_utc": stamp.isoformat(),
        "index": 0, "total": len(plan.tiles),
    })
    return directory


def launch_job(config: MonitorConfig, root: Path, project_root: Path) -> Path:
    if any(job_status(directory)["status"] in ACTIVE for directory in list_jobs(root)[:1]):
        raise RuntimeError("A detection job is already active. Check its progress below.")
    directory = create_job(config, root)
    try:
        subprocess.Popen([sys.executable, "-m", "idle_land_detection.jobs", str(directory.resolve())],
                         cwd=project_root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        state = job_status(directory)
        _atomic_json(directory / "status.json", {**state, "status": "failed", "message": _safe_error(exc)})
        raise RuntimeError("The local detection worker could not start.") from exc
    return directory


def run_job(directory: Path) -> dict:
    path = directory / "status.json"
    state = job_status(directory)
    config = load_config(directory / "config.json")
    proc = psutil.Process()
    state.update(status="running", pid=os.getpid(), process_created=proc.create_time())
    started = perf_counter()

    def progress(**event):
        state.update(event)
        _atomic_json(path, state)

    progress(stage="starting")
    try:
        result = monitor(load_stac_settings(), config, directory.parent.parent, progress=progress)
        state.update(status=result["status"], stage="finished", result=result,
                     index=state["total"])
    except KeyboardInterrupt:
        state.update(status="interrupted", message="Run detection again to resume the saved work.")
    except Exception as exc:
        state.update(status="failed", message=_safe_error(exc))
    memory = proc.memory_info()
    peak = getattr(memory, "peak_wset", None)
    state.update(elapsed_seconds=round(perf_counter() - started, 3),
                 peak_working_set_mib=round(peak / 2**20, 2) if peak else None,
                 final_rss_mib=round(memory.rss / 2**20, 2))
    _atomic_json(path, state)
    return state


if __name__ == "__main__":
    final = run_job(Path(sys.argv[1]))
    raise SystemExit(0 if final["status"] in ("completed", "unchanged") else 1)
