"""Small-area Sentinel-2 NDVI time series and experimental cropland screening."""
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from warnings import catch_warnings, filterwarnings

import numpy as np
import rasterio
import requests
from pystac import Item
from requests.adapters import HTTPAdapter

from . import stac
from .config import StacSettings
from .sample import CLEAR_SCL, Observation

WORLDCOVER = "esa-worldcover"
CROPLAND = 40
LEGEND = {
    1: "Potential idle agricultural land",
    2: "Vegetation activity detected",
    3: "Insufficient data",
    4: "Non-agricultural land",
}
PALETTE = {1: (213, 149, 60), 2: (35, 137, 86), 3: (156, 158, 168), 4: (55, 77, 99)}
WORLDCOVER_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NdviObservation:
    observations: tuple[Observation, ...]
    ndvi: np.ndarray

    @property
    def day(self) -> date:
        return self.observations[0].acquired_at.astimezone(timezone.utc).date()


@dataclass(frozen=True)
class TimeSeries:
    grid: stac.Grid
    start: datetime
    anchor: datetime
    observations: tuple[NdviObservation, ...]
    failures: dict[str, str]
    catalog_scenes: tuple[Observation, ...]
    cache_hits: tuple[str, ...] = ()


@dataclass(frozen=True)
class Cropland:
    grid: stac.Grid
    valid: np.ndarray
    eligible: np.ndarray
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Rules:
    min_observations_per_month: int = 2
    min_months: int = 8
    low_median: float = 0.30
    active_ndvi: float = 0.45
    max_active_fraction: float = 0.15
    max_seasonal_range: float = 0.30


@dataclass(frozen=True)
class TemporalResult:
    months: tuple[str, ...]
    monthly_ndvi: np.ndarray
    monthly_counts: np.ndarray
    valid_counts: np.ndarray
    valid_months: np.ndarray
    median_ndvi: np.ndarray
    max_ndvi: np.ndarray
    activity_frequency: np.ndarray
    seasonal_range: np.ndarray
    categories: np.ndarray
    coverage: np.ndarray
    rules: Rules
    grid: stac.Grid
    start: datetime
    anchor: datetime
    land_cover_source_ids: tuple[str, ...]


def _session() -> requests.Session:
    session = requests.Session()
    session.mount("https://planetarycomputer.microsoft.com/", HTTPAdapter(max_retries=stac._retry()))
    return session


class _ContainerSigner:
    """Reuse public container-scoped Azure SAS URLs until just before expiry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._tokens: dict[tuple[str, str], tuple[datetime, str]] = {}

    def __call__(self, session: requests.Session, href: str) -> str:
        source = urlsplit(href)
        if (source.scheme != "https" or source.query or not source.path.strip("/")
                or not source.netloc.endswith(".blob.core.windows.net")):
            return stac._signed(session, href)
        key = (source.netloc, source.path.split("/")[1])
        with self._lock:
            cached = self._tokens.get(key)
            if cached is not None and cached[0] > datetime.now(timezone.utc) + timedelta(minutes=2):
                return source._replace(query=cached[1]).geturl()
            signed = stac._signed(session, href)
            parts = urlsplit(signed)
            token = parse_qs(parts.query)
            if (token.get("sr") == ["c"] and parts.netloc == source.netloc
                    and parts.path == source.path and token.get("se")):
                expiry = datetime.fromisoformat(token["se"][0])
                if expiry.utcoffset() is not None:
                    self._tokens[key] = (expiry, parts.query)
            return signed


def _tile_ndvi(item: Item, grid: stac.Grid, cache: Path,
               signer: _ContainerSigner | None = None, on_cache_hit=None) -> np.ndarray:
    # Use the full four-band cache when available, otherwise read only NDVI inputs.
    existing = stac._read_cache(stac._cache_path(cache, item.id, grid))
    if existing is not None and existing[3]:
        if on_cache_hit is not None:
            on_cache_hit(item.id)
        return np.where(existing[1], existing[0][..., 4], np.nan)
    path = stac._cache_path(cache / "temporal-ndvi", item.id, grid).with_suffix(".npy")
    try:
        values = np.load(path, allow_pickle=False)
        if values.shape == stac.SHAPE and values.dtype == np.float32:
            if on_cache_hit is not None:
                on_cache_hit(item.id)
            return values
    except (OSError, ValueError, EOFError):
        pass
    result = np.full(stac.SHAPE, np.nan, dtype=np.float32)
    with _session() as session:
        kwargs = {"signer": signer} if signer is not None else {}
        # A partial cache already contains the aligned SCL window.
        scl = (existing[2] if existing is not None else
               stac._read_asset(session, item.assets["SCL"].href, grid, **kwargs))
        clear = np.isin(scl, CLEAR_SCL)
        if clear.any():
            calibration = stac._calibration(item, session, **kwargs)
            red_dn = stac._read_asset(session, item.assets["B04"].href, grid, **kwargs)
            nir_dn = stac._read_asset(session, item.assets["B08"].href, grid, **kwargs)
            red = red_dn * calibration[2][0] + calibration[2][1]
            nir = nir_dn * calibration[3][0] + calibration[3][1]
            total = red + nir
            valid = clear & (red_dn > 0) & (nir_dn > 0) & np.isfinite(total) & (total > 0)
            np.divide(nir - red, total, out=result, where=valid)
            result[np.abs(result) > 1 + 1e-6] = np.nan
            np.clip(result, -1, 1, out=result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.save(tmp, result, allow_pickle=False)
        except Exception:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def mosaic_days(scenes: list[tuple[Observation, np.ndarray]]) -> tuple[NdviObservation, ...]:
    """Use the clearest tile first, fill gaps, and count each UTC day only once."""
    groups = defaultdict(list)
    seen = set()
    for observation, ndvi in scenes:
        if observation.image_id not in seen:
            groups[observation.acquired_at.astimezone(timezone.utc).date()].append((observation, ndvi))
            seen.add(observation.image_id)
    days = []
    for _, group in sorted(groups.items()):
        group.sort(key=lambda row: (-np.count_nonzero(np.isfinite(row[1])), row[0].image_id))
        merged = np.full(group[0][1].shape, np.nan, dtype=np.float32)
        for _, tile in group:
            fill = ~np.isfinite(merged) & np.isfinite(tile) & (np.abs(tile) <= 1)
            merged[fill] = tile[fill]
        days.append(NdviObservation(tuple(row[0] for row in group), merged))
    return tuple(days)


def collect_timeseries(settings: StacSettings, *, now: datetime | None = None,
                       workers: int = 3, anchor: datetime | None = None,
                       grid: stac.Grid | None = None,
                       items: list[Item] | None = None,
                       signer: _ContainerSigner | None = None,
                       start: datetime | None = None) -> TimeSeries:
    """Query the 12 calendar months ending at the latest suitable tile acquisition."""
    catalog = stac.open_catalog() if anchor is None or items is None else None
    if anchor is None:
        anchor = stac.collect_sample(settings, now=now, catalog=catalog).observation.acquired_at
    if anchor.utcoffset() is None:
        raise ValueError("Anchor must be timezone-aware.")
    anchor = anchor.astimezone(timezone.utc)
    day = 28 if anchor.month == 2 and anchor.day == 29 else anchor.day
    start = start.astimezone(timezone.utc) if start is not None else anchor.replace(year=anchor.year - 1, day=day)
    grid = grid if grid is not None else stac._grid(settings)
    items = (
        stac._search(catalog, grid, anchor, start=start) if items is None else
        stac._unique_scenes([item for item in items if start <= stac._timestamp(item) <= anchor])
    )
    signer = signer if signer is not None else _ContainerSigner()
    cache_hits = []
    by_month = defaultdict(list)
    for item in items:
        by_month[stac._timestamp(item).strftime("%Y-%m")].append(item)
    # Try dates from different months early so an interruption leaves useful windows cached.
    scheduled = [
        group[index] for index in range(max(map(len, by_month.values()), default=0))
        for group in by_month.values() if index < len(group)
    ]

    def fetch(item: Item):
        observation = Observation(item.id, stac._timestamp(item))
        try:
            ndvi = _tile_ndvi(item, grid, settings.cache_dir, signer, cache_hits.append)
            LOGGER.info("Processed %s", item.id)
            return observation, ndvi, None
        except (stac.StacError, KeyError, OSError, ValueError) as exc:
            LOGGER.warning("Could not process %s: %s", item.id, exc)
            return observation, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch, scheduled))
    scenes = [(obs, ndvi) for obs, ndvi, error in results if error is None]
    failures = {obs.image_id: error for obs, _, error in results if error is not None}
    return TimeSeries(grid, start, anchor, mosaic_days(scenes), failures,
                      tuple(Observation(item.id, stac._timestamp(item)) for item in items),
                      tuple(sorted(cache_hits)))


def load_cropland(settings: StacSettings, *, grid: stac.Grid | None = None,
                  items: list[Item] | None = None, max_items: int | None = None,
                  deadline: float | None = None) -> Cropland:
    """Read the 2021 ESA WorldCover crop class via nearest-neighbor alignment."""
    grid = grid if grid is not None else stac._grid(settings)
    if items is None:
        catalog = stac.open_catalog()
        options = {"max_items": max_items} if max_items is not None else {}
        items = list(catalog.search(collections=[WORLDCOVER], bbox=grid.bbox(),
                                    datetime="2021-01-01/2021-12-31", **options).items())
    codes = np.full(stac.SHAPE, np.nan, dtype=np.float32)
    ids = []
    with _session() as session:
        for item in sorted(items, key=lambda item: item.id):
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("WorldCover exceeded the prediction time budget.")
            tile = stac._read_asset(session, item.assets["map"].href, grid)
            valid = np.isin(tile, WORLDCOVER_CODES)
            fill = ~np.isfinite(codes) & valid
            if fill.any():
                codes[fill] = tile[fill]
                ids.append(item.id)
    if not ids:
        raise stac.StacError("No ESA WorldCover 2021 pixels were available on the sample grid.")
    return Cropland(grid, np.isfinite(codes), codes == CROPLAND, tuple(ids))


def save_inputs(series: TimeSeries, cropland: Cropland, directory: Path) -> None:
    """Persist the aligned observations and their acquisition manifest for offline analysis."""
    if not series.observations:
        raise ValueError("No daily observations were available to save.")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "start_utc": series.start.isoformat(), "anchor_utc": series.anchor.isoformat(),
        "grid": asdict(series.grid),
        "catalog_scenes": [{"image_id": obs.image_id, "acquired_at_utc": obs.acquired_at.isoformat()}
                           for obs in series.catalog_scenes],
        "days": [{"date": row.day.isoformat(), "valid_pixels": int(np.isfinite(row.ndvi).sum()),
                  "source_ids": [obs.image_id for obs in row.observations]}
                 for row in series.observations],
        "failed_scenes": series.failures, "land_cover_source_ids": cropland.source_ids,
        "cache_hits": series.cache_hits,
    }
    np.savez_compressed(directory / "aligned_inputs.npz",
                        ndvi=np.stack([row.ndvi for row in series.observations]),
                        cropland=cropland.eligible, landcover_valid=cropland.valid)
    (directory / "observations.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_inputs(directory: Path) -> tuple[TimeSeries, Cropland]:
    """Restore the previously prepared tile archive without using external services."""
    manifest = json.loads((directory / "observations.json").read_text(encoding="utf-8"))
    grid = stac.Grid(**manifest["grid"])
    scenes = {
        row["image_id"]: Observation(row["image_id"], datetime.fromisoformat(row["acquired_at_utc"]))
        for row in manifest["catalog_scenes"]
    }
    with np.load(directory / "aligned_inputs.npz", allow_pickle=False) as arrays:
        observations = tuple(
            NdviObservation(tuple(scenes[key] for key in row["source_ids"]), ndvi)
            for row, ndvi in zip(manifest["days"], arrays["ndvi"], strict=True)
        )
        cropland = Cropland(grid, arrays["landcover_valid"], arrays["cropland"],
                            tuple(manifest["land_cover_source_ids"]))
    return TimeSeries(grid, datetime.fromisoformat(manifest["start_utc"]),
                      datetime.fromisoformat(manifest["anchor_utc"]), observations,
                      manifest["failed_scenes"], tuple(scenes.values()),
                      tuple(manifest.get("cache_hits", ()))), cropland


def analyze_series(series: TimeSeries, cropland: Cropland, rules: Rules = Rules()) -> TemporalResult:
    if (series.grid != cropland.grid or cropland.valid.shape != stac.SHAPE
            or cropland.eligible.shape != stac.SHAPE or (cropland.eligible & ~cropland.valid).any()):
        raise ValueError("The land-cover mask must match the temporal grid and validity.")
    if (rules.min_observations_per_month < 1 or rules.min_months < 1
            or not -1 <= rules.low_median < rules.active_ndvi <= 1
            or not 0 <= rules.max_active_fraction <= 1 or not 0 <= rules.max_seasonal_range <= 2):
        raise ValueError("Invalid temporal screening thresholds.")
    start = np.datetime64(series.start.date(), "M")
    end = np.datetime64(series.anchor.date(), "M")
    months = tuple(str(value) for value in np.arange(
        start, end + np.timedelta64(1, "M"), dtype="datetime64[M]",
    ))
    monthly = np.full((len(months), *stac.SHAPE), np.nan, dtype=np.float32)
    monthly_counts = np.zeros(monthly.shape, dtype=np.uint16)
    groups = defaultdict(list)
    for observation in series.observations:
        if observation.ndvi.shape != stac.SHAPE:
            raise ValueError("Each NDVI observation must match the temporal grid shape.")
        if series.start.date() <= observation.day <= series.anchor.date():
            ndvi = observation.ndvi
            groups[observation.day.strftime("%Y-%m")].append(
                np.where(np.isfinite(ndvi) & (np.abs(ndvi) <= 1), ndvi, np.nan)
            )
    with catch_warnings():
        filterwarnings("ignore", message="All-NaN slice encountered")
        for index, month in enumerate(months):
            if groups[month]:
                stack = np.stack(groups[month])
                monthly_counts[index] = np.isfinite(stack).sum(axis=0)
                keep = monthly_counts[index] >= rules.min_observations_per_month
                monthly[index, keep] = np.nanmedian(stack[:, keep], axis=0)
        usable = np.isfinite(monthly)
        valid_months = usable.sum(axis=0)
        median = np.nanmedian(monthly, axis=0)
        maximum = np.nanmax(monthly, axis=0)
        seasonality = maximum - np.nanmin(monthly, axis=0)
    frequency = np.full(stac.SHAPE, np.nan, dtype=np.float32)
    np.divide((monthly >= rules.active_ndvi).sum(axis=0), valid_months,
              out=frequency, where=valid_months > 0)
    categories = classify_features(cropland, rules, valid_months, median, frequency, seasonality)
    coverage = np.isin(categories, (1, 2))
    return TemporalResult(months, monthly, monthly_counts, monthly_counts.sum(axis=0),
                          valid_months, median, maximum, frequency, seasonality,
                          categories, coverage, rules, series.grid, series.start, series.anchor,
                          cropland.source_ids)


def classify_features(cropland: Cropland, rules: Rules, valid_months: np.ndarray,
                      median: np.ndarray, frequency: np.ndarray, seasonality: np.ndarray) -> np.ndarray:
    """Apply screening rules to features already calculated with a fixed monthly definition."""
    categories = np.full(cropland.eligible.shape, 3, dtype=np.uint8)
    categories[cropland.valid & ~cropland.eligible] = 4
    coverage = cropland.eligible & (valid_months >= rules.min_months)
    low = ((median <= rules.low_median) & (frequency <= rules.max_active_fraction)
           & (seasonality <= rules.max_seasonal_range))
    categories[coverage & low] = 1
    categories[coverage & ~low] = 2
    return categories


def category_areas(result: TemporalResult) -> dict:
    hectares = abs(result.grid.transform.determinant) / 10000
    return {code: {"name": name, "pixels": int((result.categories == code).sum()),
                   "area_ha": int((result.categories == code).sum()) * hectares}
            for code, name in LEGEND.items()}


def export_categories(result: TemporalResult, path: Path) -> Path:
    """Write numeric categories, including explicit insufficient coverage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
        path, "w", driver="GTiff", count=1, height=result.categories.shape[0],
        width=result.categories.shape[1], dtype="uint8", crs=result.grid.crs,
        transform=result.grid.transform, nodata=0, compress="deflate",
    ) as dst:
        dst.write(result.categories, 1)
        dst.write_mask((result.categories != 0).astype(np.uint8) * 255)
        dst.write_colormap(1, PALETTE)
        dst.set_band_description(1, "Experimental multi-temporal cropland screening")
        dst.update_tags(**{f"class_{code}": name for code, name in LEGEND.items()},
                        **{name: str(value) for name, value in asdict(result.rules).items()},
                        insufficient_data_code="3", coverage_mask_file=coverage_path(path).name,
                        pixel_area_m2=str(abs(result.grid.transform.determinant)),
                        start_utc=result.start.isoformat(), anchor_utc=result.anchor.isoformat(),
                        land_cover_source_ids=",".join(result.land_cover_source_ids))
    with rasterio.open(
        coverage_path(path), "w", driver="GTiff", count=1, height=result.categories.shape[0],
        width=result.categories.shape[1], dtype="uint8", crs=result.grid.crs,
        transform=result.grid.transform, compress="deflate",
    ) as dst:
        dst.write(result.coverage.astype(np.uint8), 1)
        dst.set_band_description(1, "Cropland eligibility and sufficient temporal coverage")
        dst.update_tags(class_0="Excluded or insufficient coverage", class_1="Evaluated cropland")
    return path


def coverage_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_coverage.tif")
