"""Public Planetary Computer Sentinel-2 search and windowed COG reads."""
import hashlib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from xml.etree import ElementTree
from zipfile import BadZipFile

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from pystac import Item
from pystac_client import Client
from pystac_client.exceptions import APIError
from pystac_client.stac_api_io import StacApiIO
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import StacSettings
from .sample import CLEAR_SCL, PIXEL_SIZE, TILE_SIZE, Observation, SatelliteSample

ENDPOINT = "https://planetarycomputer.microsoft.com/api/stac/v1"
SIGN_ENDPOINT = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
COLLECTION = "sentinel-2-l2a"
ASSETS = ("B02", "B03", "B04", "B08")
BANDS = ("B2", "B3", "B4", "B8", "NDVI")
OFFSETS = dict(zip(ASSETS, (1, 2, 3, 7), strict=True))
SHAPE = (TILE_SIZE, TILE_SIZE)
LOGGER = logging.getLogger(__name__)


class StacError(RuntimeError):
    """A public STAC query or asset read failed."""


class NoSuitableScene(StacError):
    """No recent candidate meets the sample requirements."""


class InvalidGrid(StacError):
    """The requested bounds cannot support the centered sample grid."""


@dataclass(frozen=True)
class Grid:
    crs: str
    west: float
    north: float

    @property
    def transform(self) -> Affine:
        return from_origin(self.west, self.north, PIXEL_SIZE, PIXEL_SIZE)

    def bbox(self) -> tuple[float, float, float, float]:
        span = TILE_SIZE * PIXEL_SIZE
        return transform_bounds(
            self.crs, "EPSG:4326", self.west, self.north - span,
            self.west + span, self.north,
        )


def _grid(settings: StacSettings) -> Grid:
    bounds = settings.bounds
    lon = (bounds.west + bounds.east) / 2
    lat = (bounds.south + bounds.north) / 2
    if not -80 <= lat <= 84:
        raise InvalidGrid("The sample center must be within UTM latitudes.")
    zone = min(60, floor((lon + 180) / 6) + 1)
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    half = TILE_SIZE * PIXEL_SIZE / 2
    grid = Grid(crs, floor((x - half) / PIXEL_SIZE) * PIXEL_SIZE,
                floor((y + half) / PIXEL_SIZE) * PIXEL_SIZE)
    west, south, east, north = grid.bbox()
    if not (bounds.west <= west < east <= bounds.east
            and bounds.south <= south < north <= bounds.north):
        raise InvalidGrid("The study bounds must contain a centered 256 × 256 tile at 10 m.")
    return grid


def _retry() -> Retry:
    return Retry(
        total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}), respect_retry_after_header=False,
    )


def open_catalog() -> Client:
    """Open the public STAC catalog without signing or credentials."""
    try:
        return Client.open(ENDPOINT, stac_io=StacApiIO(timeout=20, max_retries=_retry()))
    except (APIError, requests.RequestException, OSError, ValueError):
        raise StacError("Could not open Planetary Computer STAC. Check public network access.") from None


def _timestamp(item: Item) -> datetime:
    if item.datetime is None or item.datetime.utcoffset() is None:
        raise StacError("A STAC item is missing a timezone-aware acquisition timestamp.")
    return item.datetime.astimezone(timezone.utc)


def _unique_scenes(items: list[Item]) -> list[Item]:
    # If a tile was reprocessed, prefer the newest generation for the acquisition.
    ordered = sorted(items, key=lambda i: (_timestamp(i), i.id), reverse=True)
    ids: set[str] = set()
    acquisitions: set[tuple[datetime, str]] = set()
    unique = []
    for item in ordered:
        tile = item.properties.get("s2:mgrs_tile") or item.properties.get("mgrs:tile")
        key = (_timestamp(item), tile) if tile else None
        if item.id in ids or (key is not None and key in acquisitions):
            continue
        ids.add(item.id)
        if key is not None:
            acquisitions.add(key)
        unique.append(item)
    return unique


def _search(
    catalog: Client, grid: Grid, now: datetime, *, start: datetime | None = None,
    max_items: int | None = None,
) -> list[Item]:
    try:
        options = (
            {"max_items": max_items, "sortby": "-datetime"} if max_items is not None else {}
        )
        search = catalog.search(
            collections=[COLLECTION], bbox=grid.bbox(),
            datetime=(start if start is not None else now - timedelta(days=30), now),
            **options,
        )
        return _unique_scenes(list(search.items()))
    except (APIError, requests.RequestException, OSError, ValueError, KeyError):
        raise StacError("Planetary Computer Sentinel-2 search failed. Retry the STAC request.") from None


def _signed(session: requests.Session, href: str) -> str:
    response = session.get(SIGN_ENDPOINT, params={"href": href}, timeout=(10, 20))
    response.raise_for_status()
    return response.json()["href"]


def _read_asset(
    session: requests.Session, href: str, grid: Grid, *,
    signer: Callable[[requests.Session, str], str] | None = None,
) -> np.ndarray:
    for attempt in range(2):
        try:
            # Sign again on failure so a stale signed URL is never reused.
            url = (signer if signer is not None and attempt == 0 else _signed)(session, href)
            with rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20",
                GDAL_HTTP_CONNECTTIMEOUT="10", GDAL_HTTP_MAX_RETRY="2",
                GDAL_HTTP_RETRY_DELAY="1",
            ), rasterio.open(url) as src, WarpedVRT(
                src, crs=grid.crs, transform=grid.transform,
                width=TILE_SIZE, height=TILE_SIZE, dtype="float32",
                src_nodata=0, nodata=np.nan, resampling=Resampling.nearest,
            ) as aligned:
                return aligned.read(1, masked=True).filled(np.nan)
        except (requests.RequestException, RasterioIOError, KeyError, ValueError) as exc:
            if attempt == 1:
                http = re.search(r"HTTP(?: response code:| Error)?\s+([1-5]\d{2})", str(exc))
                status = f" (HTTP {http[1]})" if http else ""
                asset_name = href.partition("?")[0].rsplit("/", 1)[-1]
                raise StacError(
                    f"Sentinel-2 COG {asset_name} could not be read after re-signing{status}. "
                    "Check Azure Blob access, service limits, and network connectivity."
                ) from None
    raise AssertionError("Unreachable asset retry state.")


def _calibration(
    item: Item, session: requests.Session, *,
    signer: Callable[[requests.Session, str], str] | None = None,
) -> list[tuple[float, float]]:
    metadata = [item.assets[band].extra_fields.get("raster:bands", [{}])[0] for band in ASSETS]
    if all("scale" in band and "offset" in band for band in metadata):
        return [(float(band["scale"]), float(band["offset"])) for band in metadata]

    # Planetary Computer COGs may omit scale and offset. Read the product's
    # quantification and band-specific BOA offsets from its SAFE metadata.
    try:
        href = (signer or _signed)(session, item.assets["product-metadata"].href)
        response = session.get(href, timeout=(10, 20))
        if signer is not None and response.status_code in (401, 403):
            response = session.get(_signed(session, item.assets["product-metadata"].href), timeout=(10, 20))
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        quantification = float(root.findtext(".//{*}BOA_QUANTIFICATION_VALUE") or "")
        offsets = {int(e.attrib["band_id"]): float(e.text or "")
                   for e in root.findall(".//{*}BOA_ADD_OFFSET")}
        baseline = float(item.properties["s2:processing_baseline"])
        if not np.isfinite(quantification) or quantification <= 0:
            raise ValueError("Invalid quantification")
        return [
            (1.0 / quantification,
             (offsets[OFFSETS[band]] if baseline >= 4 else offsets.get(OFFSETS[band], 0))
             / quantification)
            for band in ASSETS
        ]
    except (requests.RequestException, ElementTree.ParseError, KeyError, TypeError, ValueError):
        raise StacError("Could not read Sentinel-2 product reflectance calibration.") from None


def _preprocess(
    digital_numbers: np.ndarray, scl_values: np.ndarray, calibration: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scl = np.where(np.isin(scl_values, np.arange(12)), scl_values, 0).astype(np.uint8)
    valid = np.isin(scl, CLEAR_SCL) & np.isfinite(digital_numbers).all(axis=-1)
    valid &= (digital_numbers > 0).all(axis=-1)
    scale, offset = np.asarray(calibration, dtype=np.float32).T
    reflectance = digital_numbers * scale + offset
    red, nir = reflectance[..., 2], reflectance[..., 3]
    denominator = nir + red
    valid &= np.isfinite(reflectance).all(axis=-1) & (denominator > 0)
    ndvi = np.full(SHAPE, np.nan, dtype=np.float32)
    np.divide(nir - red, denominator, out=ndvi, where=valid)
    valid &= np.abs(ndvi) <= np.float32(1 + 1e-6)
    # Store calibrated reflectance in the original notebook's 10,000-scaled
    # units. model_input() applies the existing normalization exactly once.
    pixels = np.concatenate((reflectance * 10000, np.clip(ndvi, -1, 1)[..., None]), axis=-1)
    pixels[~valid] = np.nan
    return pixels.astype(np.float32, copy=False), valid, scl


def _cache_path(directory: Path, image_id: str, grid: Grid) -> Path:
    key = hashlib.sha256(json.dumps(
        ["pc-s2-v2", image_id, grid.crs, grid.west, grid.north],
    ).encode()).hexdigest()
    return directory / f"{key}.npz"


def _read_cache(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None:
    try:
        with np.load(path, allow_pickle=False) as cache:
            pixels, valid, scl = cache["pixels"], cache["valid"], cache["scl"]
            if (pixels.shape == (*SHAPE, 5) and pixels.dtype == np.float32
                    and valid.shape == SHAPE and valid.dtype == np.bool_
                    and scl.shape == SHAPE and scl.dtype == np.uint8):
                return pixels, valid, scl, bool(cache["complete"])
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass
    return None


def load_cached_sample(settings: StacSettings, observation: Observation) -> SatelliteSample:
    """Read a previously collected scene on the configured grid without network access."""
    grid = _grid(settings)
    cached = _read_cache(_cache_path(settings.cache_dir, observation.image_id, grid))
    if cached is None or not cached[3]:
        raise NoSuitableScene(f"No complete cached tile for {observation.image_id} on this grid.")
    pixels, valid, scl, _ = cached
    return SatelliteSample(observation, (observation,), grid, BANDS, pixels, valid, scl, True)


def _cached_tile(
    session: requests.Session, item: Item, grid: Grid, directory: Path, minimum: float,
    *, deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    def read_band(name: str) -> np.ndarray:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Sentinel-2 asset processing exceeded the time budget.")
        return _read_asset(session, item.assets[name].href, grid)

    path = _cache_path(directory, item.id, grid)
    cached = _read_cache(path)
    cached_scl = None
    if cached is not None:
        pixels, valid, scl, complete = cached
        if complete or np.isin(scl, CLEAR_SCL).mean() < minimum:
            return pixels, valid, scl, True
        cached_scl = scl
    scl_values = cached_scl if cached_scl is not None else read_band("SCL")
    complete = np.isin(scl_values, CLEAR_SCL).mean() >= minimum
    if complete:
        calibration = _calibration(item, session)
        numbers = np.stack([read_band(band) for band in ASSETS], axis=-1)
        pixels, valid, scl = _preprocess(numbers, scl_values, calibration)
    else:
        scl = np.where(np.isin(scl_values, np.arange(12)), scl_values, 0).astype(np.uint8)
        pixels = np.full((*SHAPE, 5), np.nan, dtype=np.float32)
        valid = np.zeros(SHAPE, dtype=bool)
    temp_path = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            temp_path = Path(temp.name)
            np.savez_compressed(temp, pixels=pixels, valid=valid, scl=scl, complete=complete)
        temp_path.replace(path)
    except OSError:
        LOGGER.warning("Could not write the local Sentinel-2 tile cache.")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return pixels, valid, scl, False


def collect_sample(
    settings: StacSettings, *, now: datetime | None = None, catalog: Client | None = None,
    max_items: int | None = None,
    deadline: float | None = None,
) -> SatelliteSample:
    """Return the most recent suitable, calibrated 256 × 256 Sentinel-2 tile."""
    now = now or datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("The search time must be timezone-aware.")
    grid = _grid(settings)
    catalog = catalog if catalog is not None else open_catalog()
    items = (_search(catalog, grid, now) if max_items is None
             else _search(catalog, grid, now, max_items=max_items))
    if not items:
        raise NoSuitableScene("No Sentinel-2 scenes intersect the tile in the last 30 days.")
    observations = tuple(Observation(item.id, _timestamp(item)) for item in items)
    best = 0.0
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=_retry()))
        timing = {"deadline": deadline} if deadline is not None else {}
        for item, observation in zip(items, observations, strict=True):
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Sentinel-2 search exceeded the prediction time budget.")
            if not {*ASSETS, "SCL"}.issubset(item.assets):
                continue
            pixels, valid, scl, cache_hit = _cached_tile(
                session, item, grid, settings.cache_dir, settings.minimum_clear_fraction,
                **timing,
            )
            sample = SatelliteSample(observation, observations, grid, BANDS, pixels, valid, scl, cache_hit)
            best = max(best, sample.clear_fraction)
            if sample.clear_fraction >= settings.minimum_clear_fraction:
                return sample
    raise NoSuitableScene(
        f"No scene met the usable-pixel threshold of {settings.minimum_clear_fraction:.0%} "
        f"(best {best:.1%}, {len(items)} unique scenes)."
    )
