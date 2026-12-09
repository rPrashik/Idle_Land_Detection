"""CPU-only direct prediction in Streamlit with bounded per-process resources."""

import logging
from collections import OrderedDict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4

import streamlit as st

from .inference_backend import PredictionRequest, run_prediction
from .prediction_outputs import make_overlay, write_previews
from .remote_dashboard import prediction_form, show_result
from .remote_jobs import expected_artifacts, read_bytes

LOGGER = logging.getLogger(__name__)
RESULT_LIMIT = 4
BYTES_PER_RESULT = 8 * 1024 * 1024
TIME_LIMIT_SECONDS = 180


class PredictionBusy(RuntimeError):
    """The direct service is already processing its single allowed request."""


class DirectPrediction:
    def __init__(self) -> None:
        self.slot = Lock()
        self.result_lock = Lock()
        self.results: OrderedDict[str, tuple[dict, dict[str, bytes]]] = OrderedDict()

    def predict(self, request: PredictionRequest, checkpoint: Path) -> str:
        request.checked_bounds()
        if not self.slot.acquire(blocking=False):
            raise PredictionBusy("Another prediction is running. Try again shortly.")
        started = monotonic()
        deadline = started + TIME_LIMIT_SECONDS
        try:
            import rasterio

            with TemporaryDirectory(prefix="idleland-") as temporary:
                root = Path(temporary)
                output = root / "prediction"
                with rasterio.Env(GDAL_CACHEMAX=32 * 1024 * 1024):
                    result = run_prediction(
                        request, output, model=_cpu_model(checkpoint), device="cpu",
                        cache_dir=root / "imagery", deadline=deadline,
                    )
                    write_previews(output, request.cropland)
                    result.update(make_overlay(output))
                budget = BYTES_PER_RESULT
                files = {}
                for name in expected_artifacts(request.cropland):
                    files[name] = read_bytes(output / name, budget)
                    budget -= len(files[name])
            elapsed = monotonic() - started
            if elapsed >= TIME_LIMIT_SECONDS:
                raise TimeoutError("The prediction exceeded its time budget.")
            result.update(worker_seconds=round(elapsed, 3),
                          total_processed_area_ha=256 * 256 * result["pixel_area_m2"] / 10_000)
            key = uuid4().hex
            with self.result_lock:
                self.results[key] = (result, files)
                if len(self.results) > RESULT_LIMIT:
                    self.results.popitem(last=False)
            return key
        finally:
            self.slot.release()

    def get(self, key: str) -> tuple[dict, dict[str, bytes]] | None:
        with self.result_lock:
            return self.results.get(key)


@st.cache_resource(show_spinner=False)
def _cpu_model(checkpoint: Path):
    import torch

    from .inference import load_checkpoint

    torch.set_num_threads(2)
    return load_checkpoint(checkpoint, torch.device("cpu"))


@st.cache_resource(show_spinner=False)
def _service() -> DirectPrediction:
    return DirectPrediction()


def show_direct_prediction(checkpoint: Path) -> None:
    st.title("Direct U-Net prediction")
    st.caption("Automatically processes one centered 256 × 256 Sentinel-2 tile at 10 m resolution.")
    if not checkpoint.is_file():
        st.error("The trained checkpoint is missing. Include checkpoints/idle_land_unet.pth.")
        return
    if any(find_spec(module) is None for module in ("rasterio", "torch", "pyproj", "pystac_client", "PIL")):
        st.error("Direct inference dependencies are missing. Install the deployment requirements or use the Colab workflow.")
        return

    request = prediction_form("direct_request")
    service = _service()
    if request is not None:
        try:
            with st.spinner("Retrieving imagery and running the trained U-Net…"):
                st.session_state["direct_result"] = service.predict(request, checkpoint)
        except PredictionBusy as exc:
            st.warning(str(exc))
        except TimeoutError:
            st.error("The prediction exceeded its time budget. Try again later.")
        except (ImportError, OSError) as exc:
            LOGGER.warning("Direct prediction runtime failure: %s", type(exc).__name__)
            st.error("Direct inference could not access its runtime or files. Check dependencies or use the Colab workflow.")
        except ValueError:
            st.error("The request or prediction data is invalid. Check the coordinates and margin.")
        except Exception as exc:
            from .inference import CheckpointError
            from .stac import InvalidGrid, NoSuitableScene, StacError

            if isinstance(exc, InvalidGrid):
                st.error("The request or prediction data is invalid. Check the coordinates and margin.")
            elif isinstance(exc, NoSuitableScene):
                st.warning("No suitable Sentinel-2 observation met the usable-pixel threshold in the last 30 days.")
            elif isinstance(exc, StacError):
                st.error("Satellite or cropland data could not be retrieved. Try again later.")
            elif isinstance(exc, CheckpointError):
                st.error("The trained checkpoint could not be loaded.")
            else:
                LOGGER.error("Direct prediction failed: %s", type(exc).__name__)
                st.error("The prediction could not be completed.")

    key = st.session_state.get("direct_result")
    if key:
        entry = service.get(key)
        if entry is None:
            st.info("This result expired from the shared cache. Run Detection again to regenerate it.")
        else:
            result, files = entry
            show_result(result, files.__getitem__)
