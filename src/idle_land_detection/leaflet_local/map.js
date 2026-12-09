"use strict";

const send = (type, data = {}) => parent.postMessage(
  { isStreamlitMessage: true, type: `streamlit:${type}`, ...data }, "*"
);
const hint = document.getElementById("map-hint");
const button = id => document.getElementById(id);
let map, layers, marker, footprint, prediction, outline;
let state, focus, predictionId, mode = "select", sequence = 0;
const instance = crypto.randomUUID();

function emit(action, point = {}) {
  send("setComponentValue", {
    dataType: "json",
    value: {
      action, id: `${instance}-${++sequence}`, revision: state.revision,
      latitude: point.lat, longitude: point.lng
    }
  });
}

function setMode(next) {
  mode = next;
  button("select").setAttribute("aria-pressed", String(next === "select"));
  button("move").setAttribute("aria-pressed", String(next === "move"));
  if (marker) marker.dragging[next === "move" ? "enable" : "disable"]();
  hint.textContent = next === "move"
    ? "Drag the teal center marker to move the entire tile."
    : "Click the map to select a prediction center.";
}

function initialize() {
  map = L.map("map", { zoomControl: false, worldCopyJump: true }).setView([21.3897, 78.9406], 14);
  const imagery = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19, attribution: "Tiles © Esri, Maxar, Earthstar Geographics and contributors" }
  ).addTo(map);
  const streets = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: "&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a>"
  });
  layers = L.control.layers({ "Satellite imagery": imagery, "Street map": streets }, {}).addTo(map);
  L.control.scale({ imperial: false, position: "bottomright" }).addTo(map);
  map.on("click", event => {
    if (mode === "select") emit("select", event.latlng.wrap());
  });
  button("zoom-in").onclick = () => map.zoomIn();
  button("zoom-out").onclick = () => map.zoomOut();
  button("select").onclick = () => setMode("select");
  button("move").onclick = () => setMode("move");
  button("center").onclick = () => {
    if (marker) map.panTo(marker.getLatLng());
  };
  button("clear").onclick = () => emit("clear");
  if (document.fullscreenEnabled) {
    button("fullscreen").hidden = false;
    button("fullscreen").onclick = () => {
      const change = document.fullscreenElement ? document.exitFullscreen() : document.body.requestFullscreen();
      change.catch(() => { hint.textContent = "Fullscreen is unavailable in this browser."; });
    };
    document.addEventListener("fullscreenchange", () => map.invalidateSize());
  }
}

function updateSelection() {
  button("center").disabled = button("clear").disabled = !state.selection;
  if (!state.selection) {
    if (marker) marker.remove();
    if (footprint) footprint.remove();
    marker = footprint = null;
    return;
  }
  const location = state.selection.center;
  if (!marker) {
    marker = L.marker(location, {
      draggable: true, title: "Selection center",
      icon: L.divIcon({ className: "selection-marker", html: "+", iconSize: [20, 20] })
    }).addTo(map);
    marker.on("drag", () => {
      if (!footprint || !state.selection.corners.length) return;
      const point = marker.getLatLng();
      const [lat, lon] = state.selection.center;
      footprint.setLatLngs(state.selection.corners.map(([y, x]) => [y + point.lat - lat, x + point.lng - lon]));
    });
    marker.on("dragend", () => emit("select", marker.getLatLng().wrap()));
    setMode(mode);
  } else {
    marker.setLatLng(location);
  }
  if (!state.selection.corners.length) {
    if (footprint) footprint.remove();
    footprint = null;
  } else if (!footprint) {
    footprint = L.polygon(state.selection.corners, {
      color: "#61d7cd", weight: 2, fillOpacity: .10, interactive: false
    }).addTo(map).bindTooltip("655.36 ha", {
      permanent: true, direction: "center", offset: [0, -30], className: "tile-label"
    });
  } else {
    footprint.setLatLngs(state.selection.corners);
  }
}

function updatePrediction() {
  const current = state.result;
  if (predictionId !== current?.id) {
    for (const layer of [prediction, outline]) {
      if (layer) { layers.removeLayer(layer); layer.remove(); }
    }
    prediction = outline = null;
    if (current) {
      prediction = L.imageOverlay(current.image, current.bounds, { opacity: state.opacity }).addTo(map);
      outline = L.polygon(current.outline, { color: "#f3ae64", weight: 2, fill: false,
                                           dashArray: "5 4", interactive: false }).addTo(map);
      layers.addOverlay(prediction, "Previous prediction");
      layers.addOverlay(outline, "Processed raster boundary");
    }
    predictionId = current?.id;
  }
  if (prediction) prediction.setOpacity(state.opacity);
}

window.addEventListener("message", event => {
  if (event.source !== parent || event.data.type !== "streamlit:render") return;
  if (!window.L) {
    hint.textContent = "Leaflet could not load. Coordinate inputs remain available.";
    return;
  }
  if (!map) initialize();
  state = event.data.args;
  updateSelection();
  updatePrediction();
  if (focus !== state.focus && state.selection) map.panTo(state.selection.center, { animate: false });
  focus = state.focus;
  send("setFrameHeight", { height: 620 });
});
send("componentReady", { apiVersion: 1 });
send("setFrameHeight", { height: 620 });
