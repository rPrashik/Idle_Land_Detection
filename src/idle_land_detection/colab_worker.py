"""Manually process one Drive-backed request using the local FastAPI application."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .prediction_outputs import make_overlay
from .remote_jobs import MAX_ARTIFACT_BYTES, OVERLAY, RemoteJobs, expected_artifacts, read_json, write_json

LOGGER = logging.getLogger(__name__)


def process_one(jobs: RemoteJobs, job_id: str) -> str:
    from fastapi.testclient import TestClient

    from .api import app

    started = perf_counter()
    source = jobs.state_path("requests", job_id)
    claimed = jobs.state_path("processing", job_id)
    if claimed.exists() or any(jobs.state_path(state, job_id).exists()
                               for state in ("completed", "failed")):
        return "not pending"
    try:
        source.rename(claimed)
    except (FileNotFoundError, FileExistsError):
        return "already claimed"

    try:
        request = read_json(claimed)
        if request.get("job_id") != job_id:
            raise ValueError("Job ID does not match its filename.")
        if jobs.expired(request):
            write_json(jobs.state_path("failed", job_id), {"job_id": job_id, "error": "Request expired."})
            return "expired"
        payload = {key: value for key, value in request.items() if key not in {"job_id", "requested_at"}}
        with TestClient(app) as client:
            response = client.post("/predict", json=payload)
            if not response.is_success:
                write_json(jobs.state_path("failed", job_id), {
                    "job_id": job_id, "error": f"Prediction request failed (HTTP {response.status_code}).",
                    "worker_seconds": round(perf_counter() - started, 3),
                })
                return "failed"
            result = response.json()
            target = jobs.result_path(job_id)
            with TemporaryDirectory(prefix=".job-", dir=target.parent) as staging:
                # The nested directory can be renamed without moving the temporary root.
                directory = Path(staging) / "artifacts"
                directory.mkdir()
                for name in expected_artifacts(payload["cropland"]):
                    if name == OVERLAY:
                        continue
                    artifact = client.get(result["download_urls"][name])
                    artifact.raise_for_status()
                    if not 0 < len(artifact.content) <= MAX_ARTIFACT_BYTES:
                        raise ValueError("Artifact size outside allowed range.")
                    (directory / name).write_bytes(artifact.content)
                result.update(make_overlay(directory))
                if jobs.expired(request):
                    write_json(jobs.state_path("failed", job_id), {"job_id": job_id, "error": "Request expired."})
                    return "expired"
                directory.rename(target)
        result.pop("download_urls", None)
        result.update(job_id=job_id, worker_seconds=round(perf_counter() - started, 3),
                      artifact_sizes={name: (target / name).stat().st_size
                                      for name in expected_artifacts(payload["cropland"])})
        write_json(jobs.state_path("completed", job_id), result)
        return "completed"
    except Exception as exc:
        LOGGER.error("Job %s failed (%s)", job_id, type(exc).__name__)
        write_json(jobs.state_path("failed", job_id), {
            "job_id": job_id, "error": "Worker could not complete the request.",
            "worker_seconds": round(perf_counter() - started, 3),
        })
        return "failed"
    finally:
        claimed.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    args = parser.parse_args()
    jobs = RemoteJobs.configured()
    jobs.initialize()
    print(process_one(jobs, args.job_id))


if __name__ == "__main__":
    main()
