"""Geocoding, selection geometry, and the local Leaflet component."""

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from math import cos, floor, isfinite, radians
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import streamlit as st
import streamlit.components.v1 as components

from .inference_backend import PredictionRequest

AREA_HA = 655.36
HALF_TILE_M = 1280
MAP = components.declare_component("idleland_local_map", path=str(Path(__file__).with_name("leaflet_local")))


@dataclass(frozen=True)
class Place:
    name: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        return f"{self.name} · {self.latitude:.6f}, {self.longitude:.6f}"


class SearchUnavailable(RuntimeError):
    """Location search is temporarily unavailable."""


class LocationSearch:
    """Occasional explicit Photon queries, cached across dashboard sessions."""

    def __init__(self) -> None:
        self.cache: OrderedDict[str, tuple[Place, ...]] = OrderedDict()
        self.lock = Lock()
        self.last_attempt = float("-inf")

    def find(self, query: str) -> tuple[Place, ...]:
        cleaned = " ".join(query.split())
        if not 2 <= len(cleaned) <= 120:
            raise ValueError("Enter a location name of 2 to 120 characters.")
        key = cleaned.casefold()
        if not self.lock.acquire(blocking=False):
            raise SearchUnavailable("A search is already in progress. Try again shortly.")
        try:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            if monotonic() - self.last_attempt < 2:
                raise SearchUnavailable("Wait two seconds before sending another search.")
            self.last_attempt = monotonic()
            endpoint = os.getenv("IDLE_LOCAL_GEOCODER", "https://photon.komoot.io/api/")
            params = urlencode({"q": cleaned, "limit": 8, "layer": (
                "country", "state", "county", "city", "district", "locality",
            )}, doseq=True)
            try:
                request = Request(f"{endpoint}?{params}", headers={"User-Agent": "IdleLandIntelligence/1.0"})
                with urlopen(request, timeout=6) as response:
                    payload = json.loads(response.read(256 * 1024))
                places = tuple(_places(payload["features"]))
            except (OSError, URLError, ValueError, KeyError, TypeError):
                raise SearchUnavailable("Location search is unavailable. Use the map or enter coordinates.") from None
            self.cache[key] = places
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
            return places
        finally:
            self.lock.release()


def _places(features: list) -> list[Place]:
    places = []
    for feature in features:
        try:
            lon, lat = map(float, feature["geometry"]["coordinates"][:2])
            properties = feature["properties"]
            labels = dict.fromkeys(
                properties[key] for key in ("name", "district", "county", "city", "state", "country")
                if isinstance(properties.get(key), str) and properties[key]
            )
            if labels and isfinite(lon) and isfinite(lat):
                places.append(Place(", ".join(labels), lat, lon))
        except (KeyError, TypeError, ValueError):
            continue
    return places


@st.cache_resource
def location_search() -> LocationSearch:
    return LocationSearch()


def selection_footprint(request: PredictionRequest) -> tuple[list, str | None, bool]:
    """Return Leaflet lat/lon corners and validation state for the fixed tile."""
    try:
        outer = request.checked_bounds()
    except ValueError as exc:
        return [], str(exc), False
    lat, lon = request.latitude, request.longitude
    try:
        from pyproj import Transformer
    except ImportError:
        north_span = HALF_TILE_M / 111_132
        east_span = HALF_TILE_M / (111_320 * cos(radians(lat)))
        corners = [(lat + north_span, lon - east_span), (lat + north_span, lon + east_span),
                   (lat - north_span, lon + east_span), (lat - north_span, lon - east_span)]
        exact = False
    else:
        # Same UTM zone, snapped upper-left origin and pixel dimensions as stac._grid.
        zone = min(60, floor((lon + 180) / 6) + 1)
        crs = 32600 + zone if lat >= 0 else 32700 + zone
        forward = Transformer.from_crs(4326, crs, always_xy=True)
        reverse = Transformer.from_crs(crs, 4326, always_xy=True)
        x, y = forward.transform(lon, lat)
        west, north = floor((x - HALF_TILE_M) / 10) * 10, floor((y + HALF_TILE_M) / 10) * 10
        east, south = west + 2 * HALF_TILE_M, north - 2 * HALF_TILE_M
        longitudes, latitudes = reverse.transform([west, east, east, west], [north, north, south, south])
        corners = list(zip(latitudes, longitudes, strict=True))
        tile_west, tile_south, tile_east, tile_north = reverse.transform_bounds(west, south, east, north)
        exact = True
    if not exact:
        lats, lons = zip(*corners, strict=True)
        tile_west, tile_south, tile_east, tile_north = min(lons), min(lats), max(lons), max(lats)
    error = None
    if not (outer.west <= tile_west < tile_east <= outer.east
            and outer.south <= tile_south < tile_north <= outer.north):
        error = "Increase the margin so it contains the full centered tile."
    return corners, error, exact


def valid_map_event(event, seen: str | None, revision: int) -> bool:
    if (not isinstance(event, dict) or not isinstance(event.get("id"), str)
            or event["id"] == seen or event.get("revision") != revision):
        return False
    if event.get("action") == "clear":
        return True
    if event.get("action") != "select":
        return False
    return all(
        type(event.get(key)) in (int, float) and isfinite(event[key]) and lower <= event[key] <= upper
        for key, lower, upper in (("latitude", -80, 84), ("longitude", -180, 180))
    )
