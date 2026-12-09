"""File-based request and result exchange for a single Colab worker."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from .inference_backend import PredictionRequest

STATES = ("requests", "processing", "completed", "failed")
PREVIEWS = ("rgb.png", "ndvi.png", "probability.png", "segmentation.png")
RASTERS = ("rgb_ndvi.tif", "class_1_probability.tif", "binary_classes.tif")
OVERLAY = "segmentation_web_mercator.png"
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024


def expected_artifacts(cropland: bool) -> tuple[str, ...]:
    return (*PREVIEWS, *RASTERS, OVERLAY,
            *(("cropland.png", "cropland_candidates.tif") if cropland else ()))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def write_json(path: Path, value: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp", mode="w",
                                encoding="utf-8") as file:
            temporary = Path(file.name)
            json.dump(value, file, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_bytes(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path.name)
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("Job file is empty or exceeds its size limit.")
    return data


def read_json(path: Path) -> dict:
    data = json.loads(read_bytes(path, 128 * 1024))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON job object.")
    return data


class RemoteJobs:
    def __init__(self, root: Path, expiry_seconds: int = 3600):
        if expiry_seconds <= 0:
            raise ValueError("Job expiration must be positive.")
        self.root = root.resolve()
        self.expiry_seconds = expiry_seconds

    @classmethod
    def configured(cls) -> "RemoteJobs":
        path = os.environ.get("IDLE_REMOTE_JOBS_DIR")
        if not path:
            raise ValueError("Set IDLE_REMOTE_JOBS_DIR to the shared remote_jobs folder.")
        return cls(Path(path), int(os.environ.get("IDLE_REMOTE_EXPIRY_SECONDS", "3600")))

    @classmethod
    def available(cls) -> "RemoteJobs | None":
        """Return an initialized shared queue only when usable on this server."""
        path = os.environ.get("IDLE_REMOTE_JOBS_DIR", "").strip()
        if not path or not Path(path).is_absolute():
            return None
        try:
            jobs = cls(Path(path), int(os.environ.get("IDLE_REMOTE_EXPIRY_SECONDS", "3600")))
            for name in (*STATES, "results"):
                directory = jobs.root / name
                if (directory.is_symlink() or not directory.is_dir()
                        or not os.access(directory, os.R_OK | os.X_OK)):
                    return None
            return jobs if os.access(jobs.root / "requests", os.W_OK) else None
        except (OSError, ValueError, RuntimeError):
            return None

    def initialize(self) -> None:
        if not self.root.parent.is_dir():
            raise ValueError("The configured Google Drive project folder is unavailable.")
        for name in (*STATES, "results"):
            path = self.root / name
            if path.is_symlink():
                raise ValueError("Job folders must be regular directories.")
            path.mkdir(parents=True, exist_ok=True)

    def state_path(self, state: str, job_id: str) -> Path:
        if state not in STATES or str(UUID(job_id, version=4)) != job_id:
            raise ValueError("Invalid job state or job ID.")
        directory = self.root / state
        if directory.is_symlink():
            raise ValueError("Invalid job state directory.")
        return directory / f"{job_id}.json"

    def result_path(self, job_id: str) -> Path:
        self.state_path("completed", job_id)
        directory = self.root / "results" / job_id
        if directory.is_symlink() or directory.parent.is_symlink():
            raise ValueError("Invalid result directory.")
        return directory

    def submit(self, request: PredictionRequest) -> str:
        request.checked_bounds()
        if request.bounds is not None:
            raise ValueError("Remote jobs accept a margin in degrees.")
        job_id = str(uuid4())
        write_json(self.state_path("requests", job_id), {
            "job_id": job_id, "requested_at": _now().isoformat(),
            "latitude": request.latitude, "longitude": request.longitude,
            "margin": request.margin if request.margin is not None else 0.018,
            "threshold": request.threshold, "cropland": request.cropland,
        })
        return job_id

    def expired(self, request: dict) -> bool:
        timestamp = request.get("requested_at")
        if not isinstance(timestamp, str):
            raise ValueError("Invalid request timestamp.")
        submitted = datetime.fromisoformat(timestamp)
        if submitted.tzinfo is None:
            raise ValueError("Request timestamp must include UTC offset.")
        age = (_now() - submitted).total_seconds()
        if age < -300:
            raise ValueError("Request timestamp is in the future.")
        return age >= self.expiry_seconds

    def status(self, job_id: str) -> tuple[str, dict]:
        for state in ("failed", "completed", "processing", "requests"):
            try:
                data = read_json(self.state_path(state, job_id))
            except FileNotFoundError:
                continue
            if data.get("job_id") != job_id:
                raise ValueError("Job ID does not match its filename.")
            if state in ("processing", "requests") and self.expired(data):
                return "expired", data
            if state == "completed":
                for name in expected_artifacts(data.get("cropland_filter") is not None):
                    path = self.result_path(job_id) / name
                    size = data.get("artifact_sizes", {}).get(name)
                    if (path.is_symlink() or not path.is_file()
                            or not 0 < path.stat().st_size == size <= MAX_ARTIFACT_BYTES):
                        return "syncing", data
            return state, data
        return "unknown", {}

    def artifact(self, job_id: str, name: str) -> bytes:
        if name not in expected_artifacts(True):
            raise ValueError("Unknown artifact.")
        return read_bytes(self.result_path(job_id) / name, MAX_ARTIFACT_BYTES)
