"""Streamlit interface for Drive-backed prediction jobs."""

from base64 import b64encode
from collections.abc import Callable

import folium
import streamlit as st

from .inference_backend import PredictionRequest
from .remote_jobs import OVERLAY, PREVIEWS, RASTERS, RemoteJobs


def prediction_form(form_id: str) -> PredictionRequest | None:
    with st.form(form_id):
        left, right = st.columns(2)
        latitude = left.number_input("Latitude", -80.0, 84.0, 21.3897, format="%.6f")
        longitude = right.number_input("Longitude", -180.0, 180.0, 78.9406, format="%.6f")
        margin = left.number_input("Margin (degrees)", 0.0001, 0.1, 0.018, format="%.4f")
        threshold = right.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.01)
        cropland = st.checkbox("Filter to mapped WorldCover cropland", value=True)
        submitted = st.form_submit_button("Run Detection")
    if submitted:
        return PredictionRequest(latitude, longitude, margin, threshold=threshold, cropland=cropland)
    return None


def show_remote_prediction() -> None:
    st.title("Remote U-Net prediction")
    st.caption("One 256 × 256 Sentinel-2 tile. Colab processes requests manually through Google Drive.")
    try:
        jobs = RemoteJobs.configured()
        jobs.initialize()
    except (OSError, ValueError) as exc:
        st.warning(str(exc) if isinstance(exc, ValueError) else "The shared job folder is unavailable.")
        return

    request = prediction_form("remote_request")
    if request is not None:
        try:
            job_id = jobs.submit(request)
        except ValueError as exc:
            st.error(str(exc))
        except OSError:
            st.error("Could not write the request to the shared folder.")
        else:
            st.session_state["remote_job_id"] = job_id
            st.success(f"Request submitted. Process this job in Colab: {job_id}")

    with st.form("remote_status"):
        job_id = st.text_input("Job ID", key="remote_job_id")
        st.form_submit_button("Refresh Results")
    if not job_id:
        return
    try:
        state, result = jobs.status(job_id.strip())
        if state == "completed":
            show_result(result, lambda name: jobs.artifact(job_id.strip(), name))
        elif state == "failed":
            st.error(result.get("error", "Prediction failed."))
        else:
            st.info({
                "requests": "Waiting for the Colab worker.",
                "processing": "Colab is processing this job.",
                "expired": "This job expired. Submit a new request.",
                "syncing": "The summary arrived. Refresh after Drive finishes syncing the artifacts.",
                "unknown": "Job not found. Check the ID and Drive sync.",
            }[state])
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Job data is unavailable or incomplete. Check the job ID and refresh after Drive sync.")


def show_result(result: dict, artifact: Callable[[str], bytes]) -> None:
    st.subheader("Completed prediction")
    st.write(f'{result["latitude"]:.6f}, {result["longitude"]:.6f} · acquired {result["acquired_at_utc"]}')
    filtered = result["cropland_filter"]
    a, b, c = st.columns(3)
    a.metric("Processed tile area", f'{result["total_processed_area_ha"]:.2f} ha')
    b.metric("Raw class 1 area", f'{result["class_1_area_ha"]:.2f} ha')
    c.metric("Cropland candidate area", f'{filtered["candidate_area_ha"]:.2f} ha' if filtered else "Disabled")
    st.caption(f'{result["valid_pixels"]:,} valid · {result["masked_pixels"]:,} masked · '
               f'{result["worker_seconds"]:.1f} seconds · {result["crs"]}')
    st.caption("Class 1 on mapped cropland flags potential low-vegetation candidates for review. "
               "Independent evidence is needed to identify idle agricultural land.")
    names = (*PREVIEWS, "cropland.png") if filtered else PREVIEWS
    labels = ("Sentinel-2 RGB", "NDVI", "Class 1 probability", "Raw segmentation", "Cropland candidates")
    for column, name, label in zip(st.columns(len(names)), names, labels):
        column.image(artifact(name), caption=label, width="stretch")

    west, south, east, north = result["overlay_bounds_wgs84"]
    bounds = [[south, west], [north, east]]
    map_ = folium.Map(tiles="OpenStreetMap")
    map_.fit_bounds(bounds)
    encoded = b64encode(artifact(OVERLAY)).decode("ascii")
    folium.raster_layers.ImageOverlay(f"data:image/png;base64,{encoded}", bounds,
                                     name="Raw segmentation", opacity=0.6).add_to(map_)
    folium.Polygon([(lat, lon) for lon, lat in result["tile_boundary_wgs84"]],
                   tooltip="Processed tile", fill=False).add_to(map_)
    st.iframe(map_.get_root().render(), height=460, alt="Prediction and processed tile boundary")
    for name in (*RASTERS, "cropland_candidates.tif") if filtered else RASTERS:
        st.download_button(f"Download {name}", artifact(name), file_name=name, mime="image/tiff")
