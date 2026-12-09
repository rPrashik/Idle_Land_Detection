"""Local Streamlit entry point. Run with python -m streamlit run dashboard_app.py."""
import json
from dataclasses import asdict
from html import escape
from pathlib import Path

import folium
import streamlit as st

from idle_land_detection.remote_jobs import RemoteJobs

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "artifacts" / "phase8"
HISTORY = ROOT / "artifacts" / "phase9"

st.set_page_config(page_title="Satellite land monitoring", layout="wide")
jobs = RemoteJobs.available()
workflows = ["Direct U-Net prediction"]
if jobs is not None:
    workflows.append("Remote U-Net prediction")
workflows.append("Saved monitoring")
if st.session_state.get("legacy_workflow") not in workflows:
    st.session_state["legacy_workflow"] = workflows[0]
mode = st.sidebar.radio("Workflow", workflows, key="legacy_workflow")
if mode == "Direct U-Net prediction":
    from idle_land_detection.direct_dashboard import show_direct_prediction

    show_direct_prediction(ROOT / "checkpoints" / "idle_land_unet.pth")
    st.stop()

if mode == "Remote U-Net prediction" and jobs is not None:
    from idle_land_detection.remote_dashboard import show_remote_prediction

    show_remote_prediction(jobs)
    st.stop()

try:
    import rasterio

    from idle_land_detection.config import BoundingBox
    from idle_land_detection.dashboard import load_dashboard, optional_unet, raster_overlay
    from idle_land_detection.monitoring import MonitorConfig, _safe_error, list_snapshots
    from idle_land_detection.temporal import LEGEND, PALETTE, Rules
except ImportError:
    st.error("Saved monitoring requires a local environment that can load Rasterio. Remote prediction is available.")
    st.stop()
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1440px; padding-top: 2.2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #d4ded9;}
[data-testid="stMetric"] {border: 1px solid #acbdb4; border-radius: .65rem; padding: .7rem 1rem;}
h1 {letter-spacing: -.04em;}
.monitor-table {max-height: 310px; overflow: auto; border: 1px solid #acbdb4; border-radius: .5rem;}
.monitor-table table {border-collapse: collapse; width: 100%;}
.monitor-table td, .monitor-table th {text-align: left; padding: .45rem .65rem; border-bottom: 1px solid #acbdb4;}
</style>
""", unsafe_allow_html=True)

st.title("Satellite land monitoring")
st.caption("Sentinel-2 observations and experimental cropland screening")
paths = list_snapshots(HISTORY) or [BASELINE]
try:
    datasets = [load_dashboard(path) for path in paths]
except (OSError, ValueError, KeyError):
    st.error("The monitoring history could not be loaded. Check the local Phase 8 or Phase 9 files.")
    st.stop()

index = st.sidebar.selectbox("Saved snapshot", range(len(datasets)),
    format_func=lambda i: (
        datasets[i].info["anchor_utc"][:10]
        + (" · Phase 8 baseline" if datasets[i].info["source"] == "phase8"
           else " · " + datasets[i].info["created_utc"][:19].replace("T", " ") + " UTC")
    ))
data = datasets[index]
check_path = HISTORY / "last_check.json"
if check_path.is_file():
    try:
        last_check = json.loads(check_path.read_text(encoding="utf-8"))
        if last_check["status"] == "failed":
            st.warning(f'Latest catalog check failed at {last_check["checked_utc"]}. Saved results remain available.')
    except (OSError, ValueError, KeyError):
        pass
config = data.info["config"]
bounds = config["bounds"]
tiles = data.manifest["tiles"]
completed = sum(row["status"].startswith("completed") for row in tiles.values())
incomplete = [tile for tile, row in tiles.items() if row["status"] != "completed"]
latest = data.dates[0] if data.dates else data.info["anchor_utc"]
metrics = st.columns(4)
metrics[0].metric("Potential candidates", f'{data.summary["areas"]["1"]["area_ha"]:,.2f} ha')
metrics[1].metric("Latest acquisition in snapshot", latest[:10])
metrics[2].metric("Tiles processed", f"{completed} / {len(tiles)}")
metrics[3].metric("Insufficient evidence", f'{data.summary["areas"]["3"]["area_ha"]:,.2f} ha')
st.caption("Candidate and change maps support review. They do not establish idle land or land-use change.")
if incomplete:
    st.warning(f"{len(incomplete)} tile(s) are incomplete or have missing scenes. See Acquisitions for details.")

with st.sidebar.expander("Monitoring configuration"):
    st.caption("Download settings for the monitoring CLI.")
    form = st.container()
    box = {
        name: form.number_input(name.title(), value=float(bounds[name]), format="%.10f",
                                min_value=-180.0 if name in ("west", "east") else -80.0,
                                max_value=180.0 if name in ("west", "east") else 84.0)
        for name in ("west", "south", "east", "north")
    }
    months = form.slider("Rolling analysis months", 1, 12, value=int(config["months"]))
    r = config["rules"]
    if months == 1:
        qualifying = 1
        form.caption("Minimum qualifying months · 1")
    else:
        qualifying = form.slider("Minimum qualifying months", 1, months,
                                 min(months, r["min_months"]))
    days = form.slider("Valid days required per month", 1, 15, r["min_observations_per_month"])
    median = form.number_input("Maximum median NDVI", -1.0, 1.0, r["low_median"], 0.01)
    active = form.number_input("Active-month NDVI threshold", -1.0, 1.0, r["active_ndvi"], 0.01)
    frequency = form.number_input("Maximum active-month fraction", 0.0, 1.0, r["max_active_fraction"], 0.01)
    seasonal = form.number_input("Maximum seasonal NDVI range", 0.0, 2.0, r["max_seasonal_range"], 0.01)
    try:
        proposed = MonitorConfig(BoundingBox(**box), months, config["workers"],
                                 Rules(days, qualifying, median, active, frequency, seasonal))
        plan = proposed.plan()
        st.caption(f"{len(plan.tiles)} processing tile(s) · maximum 4")
        st.download_button("Download monitoring config", json.dumps(asdict(proposed), indent=2),
                           file_name="monitoring.json", mime="application/json")
    except ValueError as exc:
        st.error(str(exc))


@st.cache_data(max_entries=36, show_spinner=False)
def overlay(path, colors, clip=None):
    return raster_overlay(path, colors, clip)


def add_raster(map_, filename, palette, name, show=False, clip=None):
    if filename.is_file():
        image, extent = overlay(filename, palette, clip)
        folium.raster_layers.ImageOverlay(image, extent, name=name, show=show,
                                         opacity=0.78, interactive=False, pixelated=True).add_to(map_)


def table(rows):
    if not rows:
        st.caption("No records in this snapshot.")
        return
    columns = tuple(rows[0])
    header = "".join(f'<th scope="col">{escape(column)}</th>' for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(row[column]))}</td>" for column in columns)
                   + "</tr>" for row in rows)
    st.html(f'<div class="monitor-table"><table><thead><tr>{header}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


map_tab, acquisitions, changes_tab = st.tabs(["Regional map", "Acquisitions & processing", "Screening changes"])
with map_tab:
    map_ = folium.Map(tiles="OpenStreetMap", control_scale=True, zoom_control=True)
    map_.fit_bounds([[bounds["south"], bounds["west"]], [bounds["north"], bounds["east"]]])
    candidate = data.directory / "regional_candidates.tif"
    for code in LEGEND:
        add_raster(map_, candidate, {code: (*PALETTE[code], 255)}, LEGEND[code], show=code in (1, 2))
    add_raster(map_, data.directory / "cropland.tif", {1: (51, 131, 121, 255)},
               "WorldCover cropland eligibility")
    coverage = {month: (int(220 - month * 13), int(226 - month * 8), int(247 - month * 3), 255)
                for month in range(14)}
    add_raster(map_, data.directory / "valid_months.tif", coverage, "Qualifying monthly coverage")
    add_raster(map_, data.directory / "processing_status.tif",
               {1: (209, 152, 64, 255), 2: (153, 61, 52, 255), 3: (49, 132, 104, 255),
                4: (115, 90, 157, 255)}, "Processing status")
    unet = optional_unet(ROOT / "artifacts" / "phase4", bounds)
    if unet:
        with rasterio.open(unet) as raster:
            unet_date = raster.tags().get("acquired_at_utc", "")[:10]
        add_raster(map_, unet, {0: (115, 120, 155, 255), 1: (125, 73, 163, 255)},
                   f"Saved U-Net numeric classes 0 and 1 · {unet_date}", clip=bounds)
    add_raster(map_, data.directory / "screening_change.tif",
               {1: (207, 139, 61, 255), 2: (69, 129, 107, 255), 4: (147, 148, 158, 255),
                5: (109, 128, 165, 255)}, "Changes from previous snapshot")
    tile_data = {"type": "FeatureCollection",
                 "features": [feature for feature in data.features["features"]
                              if feature["properties"]["kind"] == "tile"]}
    folium.GeoJson(tile_data, name="Processing tile boundaries",
                   style_function=lambda _: {"color": "#303d48", "weight": 2,
                                              "fillOpacity": 0, "dashArray": "6 4"},
                   tooltip=folium.GeoJsonTooltip(fields=["tile_id", "status"],
                                                aliases=["Tile", "Status"])).add_to(map_)
    region_data = {"type": "FeatureCollection",
                   "features": [feature for feature in data.features["features"]
                                if feature["properties"]["kind"] == "region"]}
    folium.GeoJson(region_data, name="Monitoring region",
                   style_function=lambda _: {"color": "#24362a", "weight": 2, "fillOpacity": 0}).add_to(map_)
    folium.LayerControl(collapsed=False).add_to(map_)
    st.iframe(map_.get_root().render(), height=630, alt="Interactive regional monitoring map")
    st.markdown(" · ".join(f"**{LEGEND[code]}** `#{''.join(f'{v:02x}' for v in PALETTE[code])}`"
                           for code in LEGEND))
    st.caption("Optional overlays · Cropland teal · Coverage pale to blue as months increase · "
               "Processing amber pending, red failed, green complete, purple gaps · U-Net 0 slate, 1 purple")
    if (data.directory / "screening_change.tif").is_file():
        st.caption("Changes · Orange newly flagged · Green no longer flagged · Gray became unknown · Blue resolved")
    st.caption(f'WGS84 bounds [west, south, east, north] · {bounds["west"]:.6f}, '
               f'{bounds["south"]:.6f}, {bounds["east"]:.6f}, {bounds["north"]:.6f}')

with acquisitions:
    st.subheader("Acquisition history")
    st.caption(f'Analysis window · {data.info.get("start_utc", "Recorded in the Phase 8 manifest")[:10]}'
               f' through {data.info["anchor_utc"][:10]} UTC')
    table([{"Acquisition (UTC)": date} for date in data.dates])
    st.subheader("Processing records")
    table([{"Tile": key, "Status": row["status"], "Usable dates": row.get("usable_dates", 0),
                   "Scene cache hits": row.get("scene_cache_hits", 0),
                   "Archived windows reused": row.get("archived_scene_windows", 0),
                   "Prior snapshot reused": bool(row.get("reused_from_snapshot")),
                   "Failed scenes": len(row.get("scene_failures", {}))}
           for key, row in tiles.items()])
    for key in incomplete:
        row = tiles[key]
        st.text(f"{key}: {_safe_error(row.get('error') or next(iter(row.get('scene_failures', {}).values()), 'Pending'))}")

with changes_tab:
    st.subheader("Change from previous matching snapshot")
    comparison = data.info.get("comparison")
    if comparison is None:
        st.info("A previous comparable monitoring snapshot is unavailable.")
    else:
        st.metric("Net candidate area change", f'{comparison["net_candidate_area_ha"]:+.2f} ha')
        table([{"Transition": code.replace("_", " ").capitalize(), "Pixels": count}
               for code, count in comparison["pixels"].items()])
        table([{"Tile": key, "New scenes": len(row["new_scene_ids"]),
                       "Expired scenes": len(row["expired_scene_ids"]),
                       "Rule changes": row["thresholds_changed"],
                       "Rolling period change": row.get("rolling_period_changed", False),
                       "Cropland source change": row["cropland_source_changed"]}
               for key, row in data.info.get("changes", {}).items()])
        st.caption("Input changes and coverage changes can occur together. The counts do not isolate their effects.")
