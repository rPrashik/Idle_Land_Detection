"""Local FastAPI interface for single-tile U-Net predictions."""

import json
import logging
import os
import shutil
import threading
from pathlib import Path
from time import perf_counter, time
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .inference_backend import PredictionRequest, run_prediction
from .prediction_outputs import CROPLAND, PROBABILITY, RGB_NDVI, SEGMENTATION
from .prediction_outputs import write_previews as _write_previews

LOGGER = logging.getLogger(__name__)
PNG_NAMES = ("rgb.png", "ndvi.png", "probability.png", "segmentation.png", "cropland.png")
ARTIFACTS = frozenset((PROBABILITY, SEGMENTATION, RGB_NDVI, CROPLAND, *PNG_NAMES))
SUMMARY = "summary.json"


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    latitude: float = Field(ge=-80, le=84)
    longitude: float = Field(ge=-180, le=180)
    margin: float = Field(default=0.018, gt=0, le=0.1)
    threshold: float = Field(default=0.5, ge=0, le=1)
    cropland: bool = False


def create_app() -> FastAPI:
    root = Path(os.environ.get("IDLE_API_OUTPUT_DIR", "artifacts/api-runs")).resolve()
    checkpoint = Path(os.environ.get("IDLE_API_CHECKPOINT", "checkpoints/idle_land_unet.pth"))
    configured_device = os.environ.get("IDLE_API_DEVICE", "auto")
    retention = int(os.environ.get("IDLE_API_RETENTION_SECONDS", "86400"))
    debug_errors = os.environ.get("IDLE_API_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    if retention <= 0 or configured_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Invalid API retention or device configuration.")

    app = FastAPI(title="IdleLandDetection inference", version="0.1.0")
    slot = threading.Lock()
    model = None
    device = None

    def delete_run(directory: Path) -> None:
        if not directory.is_symlink() and directory.resolve().parent == root and directory.is_dir():
            shutil.rmtree(directory)

    def expire_runs() -> None:
        if root.is_dir():
            for directory in root.iterdir():
                try:
                    if str(UUID(directory.name, version=4)) != directory.name:
                        continue
                    if time() - directory.stat().st_mtime >= retention:
                        delete_run(directory)
                except (ValueError, OSError):
                    continue

    def find_run(run_id: UUID) -> Path:
        directory = root / str(run_id)
        if not directory.is_symlink() and directory.resolve().parent == root:
            try:
                if (directory / SUMMARY).is_file() and time() - directory.stat().st_mtime < retention:
                    return directory
            except OSError:
                pass
        raise HTTPException(404, "Prediction run not found or expired.")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]})

    @app.get("/health")
    def health():
        return {"status": "ok", "checkpoint_present": checkpoint.is_file(), "model_loaded": model is not None}

    @app.get("/model/info")
    def model_info():
        return {"architecture": "U-Net", "input_shape": [1, 5, 256, 256],
                "bands": ["B2", "B3", "B4", "B8", "NDVI"], "pixel_size_m": 10,
                "configured_device": configured_device, "device": device,
                "model_loaded": model is not None, "checkpoint_present": checkpoint.is_file(),
                "class_ids": [0, 1], "output_scope": "One centered 256 x 256 tile"}

    @app.post("/predict")
    def predict(payload: PredictionInput):
        nonlocal model, device
        request = PredictionRequest(**payload.model_dump())
        try:
            request.checked_bounds()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if not slot.acquire(blocking=False):
            raise HTTPException(503, "Prediction worker is busy.", headers={"Retry-After": "5"})
        run_id = str(uuid4())
        directory = root / run_id
        started = perf_counter()
        LOGGER.info("Prediction started run_id=%s", run_id)
        failed = True
        stage = "runtime_import"
        try:
            try:
                import torch
                from . import inference, stac
            except ImportError:
                raise HTTPException(503, "Inference libraries are unavailable.") from None
            stage = "retention"
            expire_runs()
            try:
                if model is None:
                    stage = "checkpoint_load"
                    if configured_device == "cuda" and not torch.cuda.is_available():
                        raise HTTPException(503, "Configured CUDA device is unavailable.")
                    selected = (inference.select_device() if configured_device == "auto"
                                else torch.device(configured_device))
                    model = inference.load_checkpoint(checkpoint, selected)
                    device = str(selected)
                stage = "inference_backend"
                result = run_prediction(request, directory, model=model, device=device)
            except inference.CheckpointError:
                raise HTTPException(503, "Trained checkpoint could not be loaded.") from None
            except stac.NoSuitableScene:
                raise HTTPException(404, "No suitable Sentinel-2 scene for this tile.") from None
            except stac.StacError as exc:
                # An older collector may not define InvalidGrid. Do not hide its
                # original failure by looking up a missing exception class.
                if isinstance(exc, getattr(stac, "InvalidGrid", ())):
                    raise HTTPException(422, "The requested bounds cannot contain the centered tile.") from None
                raise HTTPException(502, "Satellite or cropland data could not be retrieved.") from None

            stage = "preview_export"
            _write_previews(directory, payload.cropland)
            stage = "summary_export"
            names = [name for name in sorted(ARTIFACTS) if (directory / name).is_file()]
            result.update(
                run_id=run_id, status="completed", tile_scope="One centered 256 x 256 tile",
                total_processed_area_ha=256 * 256 * result["pixel_area_m2"] / 10_000,
                cropland_candidate_area_ha=(result["cropland_filter"]["candidate_area_ha"]
                                            if result["cropland_filter"] is not None else None),
                api_processing_seconds=round(perf_counter() - started, 3),
                download_urls={name: f"/results/{run_id}/files/{name}" for name in names},
            )
            pending = directory / "summary.tmp"
            pending.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            pending.replace(directory / SUMMARY)
            failed = False
            LOGGER.info("Prediction completed run_id=%s", run_id)
            return result
        except HTTPException as exc:
            LOGGER.warning("Prediction rejected run_id=%s stage=%s status=%d",
                           run_id, stage, exc.status_code)
            if debug_errors and exc.__context__ is not None:
                cause = exc.__context__
                LOGGER.error("Prediction rejection cause run_id=%s stage=%s", run_id, stage,
                             exc_info=(type(cause), cause, cause.__traceback__))
            raise
        except Exception as exc:
            LOGGER.error("Prediction failed run_id=%s stage=%s error_type=%s",
                         run_id, stage, type(exc).__name__, exc_info=debug_errors)
            raise HTTPException(500, "Prediction could not be completed.") from None
        finally:
            if failed:
                try:
                    delete_run(directory)
                except OSError:
                    LOGGER.warning("Partial run cleanup failed run_id=%s", run_id)
            slot.release()

    @app.get("/results/{run_id}")
    def result(run_id: UUID):
        try:
            return json.loads((find_run(run_id) / SUMMARY).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise HTTPException(404, "Prediction run not found or expired.") from None

    @app.get("/results/{run_id}/files/{filename}")
    def download(run_id: UUID, filename: str):
        if filename not in ARTIFACTS:
            raise HTTPException(404, "Artifact not found.")
        path = find_run(run_id) / filename
        if path.is_symlink():
            raise HTTPException(404, "Artifact not found.")
        try:
            contents = path.read_bytes()
        except FileNotFoundError:
            raise HTTPException(404, "Artifact not found.") from None
        return Response(contents, media_type="image/png" if path.suffix == ".png" else "image/tiff")

    return app


app = create_app()
