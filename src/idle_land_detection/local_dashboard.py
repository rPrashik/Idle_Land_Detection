"""Local presentation for the existing direct and Drive prediction services."""

import json
import logging
from base64 import b64encode
from pathlib import Path

import streamlit as st

from .direct_dashboard import PredictionBusy, _service
from .inference_backend import PredictionRequest
from .local_map import AREA_HA, MAP, SearchUnavailable, location_search, selection_footprint, valid_map_event
from .remote_jobs import OVERLAY, PREVIEWS, RASTERS, RemoteJobs

LOGGER = logging.getLogger(__name__)
LAYERS = dict(zip(
    ("Satellite RGB", "NDVI", "Class probability", "Predicted class", "Cropland candidates"),
    (*PREVIEWS, "cropland.png"), strict=True,
))
CSS = """
<style>
:root {color-scheme:dark}
[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:#101722;color:#e5edf5}
[data-testid="stSidebar"]{background:#151f2c;border-right:1px solid #2b3b4e}
[data-testid="stSidebar"] *,[data-testid="stMain"] p,[data-testid="stMain"] label,
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3{color:#e5edf5}
[data-testid="stMainBlockContainer"]{max-width:none;padding:4.2rem 1.5rem 2.5rem}
[data-testid="stSidebarContent"]{padding:0 .25rem}
[data-testid="stSidebar"] label p{font-size:.79rem}
[data-testid="stSidebar"] [data-testid="stHeading"] h3{font-size:.92rem;border-top:1px solid #2b3b4e;padding-top:.85rem}
.st-key-masthead,.st-key-map_panel,.st-key-analysis_panel,.st-key-gallery_panel{
 background:#151f2d;border:1px solid #2b3b4e;border-radius:6px;padding:1rem;
 box-shadow:0 4px 16px #0b101833}
.st-key-masthead {margin-bottom:.2rem}
.st-key-masthead h1{font-size:1.65rem;margin:0;letter-spacing:-.045em}
.st-key-map_panel iframe{border:1px solid #35485b;border-radius:4px;background:#111b26}
.st-key-gallery_panel img,.st-key-map_panel img{border:1px solid #35485b;border-radius:4px}
[data-testid="stMetric"]{padding:.45rem .65rem;background:#111923;border:1px solid #293b4d;border-radius:4px}
[data-testid="stMetricValue"]{font-size:1.12rem;color:#e6f7fb}
[data-testid="stMetricLabel"] p{font-size:.75rem}
[data-testid="stMarkdownContainer"] a{color:#61d7cd}
[data-testid^="stBaseButton-primary"]{background:#4acbbb!important;color:#092520!important;border-color:#4acbbb!important;font-weight:650}
[data-testid="stBaseButton-primary"] p{color:#092520!important}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"],
[data-testid="stBaseButton-secondaryDownload"],[data-testid="stPopoverButton"]{
 background:#1c2a3a;color:#e5edf5;border-color:#35485b;border-radius:4px}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="input"] input,
[data-baseweb="select"] >div,[data-testid="stNumberInputContainer"] button,
[data-testid="stCodeBlock"] pre{background:#172434!important;color:#e5edf5!important}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"]{color:#e5edf5!important}
.session-chip{color:#75e0d0;border:1px solid #2a5958;background:#132d34;border-radius:4px;
 padding:.45rem .7rem;display:inline-block;font-size:.76rem;white-space:nowrap}
.class-bar{display:flex;height:10px;overflow:hidden;border-radius:3px;background:#253247}
.class-zero{background:#647f9d}.class-one{background:#50c9b9}
.map-legend{position:absolute;bottom:26px;left:12px;z-index:999;background:#111b26;color:#e5edf5;
 padding:7px 10px;border:1px solid #35485b;font:12px sans-serif;border-radius:3px}
@media(max-width:850px){[data-testid="stMainBlockContainer"]{padding:4rem .7rem 1rem}}
</style>
"""


def _select(latitude: float | None, longitude: float | None, *, focus: bool = True) -> None:
    st.session_state["selection_pending"] = (latitude, longitude, focus)
    st.rerun()


def _coordinate_changed() -> None:
    st.session_state["selection_active"] = True
    st.session_state["place_choice"] = None
    st.session_state["selection_revision"] += 1
    st.session_state["selection_focus"] += 1


def _place_changed() -> None:
    place = st.session_state.get("place_choice")
    if place is not None:
        st.session_state["selection_pending"] = (place.latitude, place.longitude, True)


def _search_places() -> None:
    with st.form("map_location_search", clear_on_submit=False, border=False):
        query, action = st.columns((5, 1), vertical_alignment="bottom")
        term = query.text_input("Search places", placeholder="Search country, state, city or village")
        submitted = action.form_submit_button("Search", width="stretch")
    if submitted:
        st.session_state["place_results"] = ()
        st.session_state.pop("place_choice", None)
        try:
            st.session_state["place_results"] = location_search().find(term)
            if not st.session_state["place_results"]:
                st.info("No matching locations found.")
        except (ValueError, SearchUnavailable) as exc:
            st.warning(str(exc))
    places = st.session_state.get("place_results", ())
    if places:
        valid_places = [place for place in places if -80 <= place.latitude <= 84 and -180 <= place.longitude <= 180]
        if valid_places:
            st.selectbox("Matching locations", valid_places, format_func=lambda item: item.label,
                         index=None, placeholder="Choose a location", key="place_choice",
                         on_change=_place_changed)
        else:
            st.info("These locations are outside the supported UTM latitude range.")
    st.caption("Place search by [Photon](https://github.com/komoot/photon) · "
               "[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)")


def _workspace_map(request: PredictionRequest, corners: list, result: dict | None, read, opacity: float) -> None:
    overlay = None
    if result:
        west, south, east, north = result["overlay_bounds_wgs84"]
        overlay = {
            "id": str(result.get("run_id") or result.get("job_id") or st.session_state.get("workbench_result")),
            "image": "data:image/png;base64," + b64encode(read(OVERLAY)).decode("ascii"),
            "bounds": [[south, west], [north, east]],
            "outline": [[lat, lon] for lon, lat in result["tile_boundary_wgs84"]],
        }
    event = MAP(
        selection={"center": [request.latitude, request.longitude], "corners": corners}
        if st.session_state["selection_active"] else None,
        focus=st.session_state["selection_focus"], revision=st.session_state["selection_revision"],
        result=overlay, opacity=opacity, key="local_interactive_map", default=None,
    )
    if valid_map_event(event, st.session_state.get("selection_seen"), st.session_state["selection_revision"]):
        st.session_state["selection_seen"] = event["id"]
        if event["action"] == "clear":
            _select(None, None, focus=False)
        else:
            _select(event["latitude"], event["longitude"], focus=False)


def _analysis(result: dict | None) -> None:
    st.subheader("Analysis")
    if result is None:
        st.caption("Run Detection to inspect class distribution and image quality.")
        return
    valid = result["valid_pixels"]
    class_one = result["class_1_pixels"]
    share = 100 * class_one / valid if valid else 0
    filtered = result["cropland_filter"]
    st.metric("Valid pixels", f"{valid:,}")
    st.metric("Masked pixels", f'{result["masked_pixels"]:,}')
    st.metric("Class 1 pixels", f"{class_one:,}")
    st.write(f'**Cropland candidates** · {filtered["candidate_area_ha"]:,.2f} ha' if filtered
             else "**Cropland filter** · Disabled")
    st.markdown("#### Class distribution")
    st.html(f'<div class="class-bar" role="img" aria-label="Class 1 {share:.1f}%">'
            f'<div class="class-zero" style="width:{100-share:.2f}%"></div>'
            f'<div class="class-one" style="width:{share:.2f}%"></div></div>')
    st.caption(f'Class 0 · {result["class_0_pixels"]:,}  |  Class 1 · {class_one:,} ({share:.1f}%)')
    st.markdown("#### Performance and quality")
    st.caption(f'{result["worker_seconds"]:.1f} s · {result["device"].upper()} · Threshold {result["threshold"]:.2f}')
    st.caption(f"Cropland filter {'enabled' if filtered else 'disabled'} · {result['crs']}")
    st.markdown("#### Acquisition")
    st.caption(result["acquired_at_utc"].replace("T", " "))
    st.caption(result["image_id"])


def show_workbench(root: Path) -> None:
    st.html(CSS)
    for key, value in (
        ("selection_latitude", 21.3897), ("selection_longitude", 78.9406), ("selection_active", True),
        ("selection_revision", 0), ("selection_focus", 0),
    ):
        st.session_state.setdefault(key, value)
    pending = st.session_state.pop("selection_pending", None)
    if pending is not None:
        latitude, longitude, focus = pending
        st.session_state["selection_active"] = latitude is not None
        st.session_state["selection_revision"] += 1
        if not focus:
            st.session_state["place_choice"] = None
        if latitude is not None:
            st.session_state["selection_latitude"] = round(latitude, 6)
            st.session_state["selection_longitude"] = round(longitude, 6)
        if focus:
            st.session_state["selection_focus"] += 1
    with st.container(key="masthead"):
        title, status, help_ui, export_ui, account = st.columns((6, 2, 1, 1, 1), vertical_alignment="center")
        title.title("Idle Land Intelligence")
        status.html('<span class="session-chip">Session Status: Active</span>')
        with help_ui.popover("Help"):
            st.write("Run a single Sentinel-2 tile, then use the previews and GeoTIFFs to review the prediction.")
        export_ui.markdown("[Export](#exports)")
        with account.popover("Account"):
            st.caption("Local session")

    jobs = RemoteJobs.available()
    modes = ("Direct CPU", "Colab / Drive") if jobs is not None else ("Direct CPU",)
    if st.session_state.get("workbench_workflow") not in modes:
        st.session_state["workbench_workflow"] = modes[0]
    with st.sidebar:
        mode = st.radio("Prediction workflow", modes, key="workbench_workflow")
        st.subheader("Selected area")
        latitude = st.number_input("Latitude", -80.0, 84.0, step=0.000001, format="%.6f",
                                   key="selection_latitude", on_change=_coordinate_changed)
        longitude = st.number_input("Longitude", -180.0, 180.0, step=0.000001, format="%.6f",
                                    key="selection_longitude", on_change=_coordinate_changed)
        margin = st.number_input("Margin (degrees)", 0.0001, 0.1, 0.018, format="%.4f")
        st.subheader("Model")
        st.caption("U-Net · 10 m · 256 × 256")
        st.code("idle_land_unet.pth", language=None)
        st.subheader("Detection controls")
        threshold = st.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.01)
        cropland = st.toggle("Filter to mapped cropland", value=True)
        request = PredictionRequest(latitude, longitude, margin, threshold=threshold, cropland=cropland)
        corners, selection_error, exact = selection_footprint(request)
        if not st.session_state["selection_active"]:
            st.caption("Select a location on the map or enter coordinates.")
        elif selection_error:
            st.warning(selection_error)
        submitted = st.button("Run Detection", type="primary", width="stretch",
                              disabled=bool(selection_error or not st.session_state["selection_active"]))
        st.subheader("Layers")
        selected = st.selectbox("Preview focus", tuple(LAYERS), index=3)
        opacity = st.slider("Segmentation opacity", 0.0, 1.0, 0.65, 0.05)

    result = None
    read = None
    try:
        if mode == "Direct CPU":
            service = _service()
            if submitted:
                checkpoint = root / "checkpoints" / "idle_land_unet.pth"
                if not checkpoint.is_file():
                    raise FileNotFoundError("Checkpoint is unavailable.")
                with st.spinner("Collecting Sentinel-2 imagery and running U-Net…"):
                    st.session_state["workbench_result"] = service.predict(request, checkpoint)
            key = st.session_state.get("workbench_result")
            if key:
                entry = service.get(key)
                if entry is None:
                    st.info("The cached result expired. Run Detection again.")
                else:
                    result, files = entry
                    read = files.__getitem__
        elif jobs is not None:
            if submitted:
                st.session_state["workbench_job"] = jobs.submit(request)
                st.success("Request queued. Process the job in the Colab notebook.")
            job_id = st.sidebar.text_input("Drive job ID", key="workbench_job").strip()
            if job_id:
                state, data = jobs.status(job_id)
                if state == "completed":
                    result = data
                    read = lambda name: jobs.artifact(job_id, name)
                elif state == "failed":
                    st.warning(data.get("error", "Prediction failed."))
                else:
                    st.info(f"Drive job status: {state}. Refresh after the Colab worker runs.")
    except (PredictionBusy, ValueError) as exc:
        st.warning(str(exc))
    except TimeoutError:
        st.warning("Prediction exceeded its time budget.")
    except ImportError:
        st.error("Local inference libraries could not load. The Colab / Drive workflow is available.")
    except Exception as exc:
        LOGGER.warning("Local workbench request failed: %s", type(exc).__name__)
        if type(exc).__name__ == "NoSuitableScene":
            st.warning("No suitable Sentinel-2 scene had enough usable pixels.")
        else:
            st.error("The request could not be completed. Check imagery access, the model, or the Drive folder.")

    with st.sidebar:
        st.subheader("Quick results")
        if result:
            filtered = result["cropland_filter"]
            st.caption(f'Processed · {result["total_processed_area_ha"]:,.2f} ha')
            st.caption(f'Raw class 1 · {result["class_1_area_ha"]:,.2f} ha')
            if filtered:
                area = filtered["candidate_area_ha"]
                share = area / result["total_processed_area_ha"]
                st.caption(f"Cropland candidates · {area:,.2f} ha · {share:.1%} of tile")
            st.caption(f'Processing · {result["worker_seconds"]:.1f} s')

            def clear_result():
                st.session_state.pop("workbench_result", None)
                st.session_state.pop("workbench_job", None)

            st.button("Clear", on_click=clear_result, width="stretch")
        st.button("Refresh", width="stretch")
        st.markdown("[Export results](#exports)")

    center, right = st.columns((3.2, 1), gap="medium")
    with center, st.container(key="map_panel"):
        st.subheader("Satellite map")
        _search_places()
        if st.session_state["selection_active"]:
            st.caption(f"Selected center · {latitude:.6f}, {longitude:.6f} · "
                       f"{AREA_HA:.2f} ha · 256 × 256 · 10 m"
                       + (" · projected tile selection" if exact else " · approximate footprint"))
        if result:
            st.caption(f"Previous prediction · {result['latitude']:.6f}, {result['longitude']:.6f} "
                       "· dashed boundary marks the processed raster")
        try:
            _workspace_map(request, corners, result, read, opacity)
        except (OSError, ValueError, KeyError):
            st.warning("The map artifact is still unavailable. Refresh when the result has synced.")
        if result and read and (selected != "Cropland candidates" or result["cropland_filter"]):
            st.image(read(LAYERS[selected]), caption=selected, width=210)
    with right, st.container(key="analysis_panel"):
        _analysis(result)

    if result and read:
        with st.container(key="gallery_panel"):
            st.subheader("Prediction previews")
            st.caption("Cropland candidates highlight potential low vegetation and require independent land-use validation.")
            layers = list(LAYERS.items()) if result["cropland_filter"] else list(LAYERS.items())[:-1]
            for column, (label, name) in zip(st.columns(len(layers)), layers, strict=True):
                column.image(read(name), caption=label, width="stretch")
            st.subheader("Exports", anchor="exports")
            rasters = (*RASTERS, "cropland_candidates.tif") if result["cropland_filter"] else RASTERS
            for column, name in zip(st.columns(len(rasters)), rasters, strict=True):
                column.download_button(name, read(name), file_name=name, mime="image/tiff", on_click="ignore")
            st.download_button("Prediction summary", json.dumps(result, indent=2), "prediction-summary.json",
                               mime="application/json", on_click="ignore")
