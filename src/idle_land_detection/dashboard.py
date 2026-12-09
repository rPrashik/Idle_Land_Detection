"""Read-only helpers for the local monitoring dashboard."""
import base64
import io
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds


@dataclass(frozen=True)
class DashboardData:
    directory: Path
    info: dict
    summary: dict
    manifest: dict
    features: dict

    @property
    def dates(self) -> tuple[str, ...]:
        dates = set(self.info.get("scene_acquisitions_utc", {}).values())
        for row in self.manifest["tiles"].values():
            dates.update(row.get("acquisitions_utc", ()))
        return tuple(sorted(dates, reverse=True))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_dashboard(directory: Path) -> DashboardData:
    manifest = _json(directory / "manifest.json")
    info_path = directory / "snapshot.json"
    if info_path.is_file():
        info = _json(info_path)
    else:
        info = {"source": "phase8", "anchor_utc": manifest["job"]["anchor_utc"],
                "config": {"bounds": manifest["job"]["bounds"], "months": 12,
                           "rules": manifest["job"]["rules"], "workers": 3}}
    return DashboardData(directory, info, _json(directory / "regional_summary.json"), manifest,
                         _json(directory / "tile_grid.geojson"))


def raster_overlay(path: Path, palette: dict[int, tuple[int, ...]], bounds: dict | None = None,
                   max_side: int = 720) -> tuple[str, list]:
    """Create a capped, nearest-neighbour Web Mercator PNG for Leaflet."""
    if not 1 <= max_side <= 1024:
        raise ValueError("Map previews must be sized between 1 and 1024 pixels.")
    with rasterio.open(path) as src:
        affine, width, height = calculate_default_transform(
            src.crs, "EPSG:3857", src.width, src.height, *src.bounds,
        )
        extent = array_bounds(height, width, affine)
        scale = min(1.0, max_side / max(width, height))
        width, height = max(1, ceil(width * scale)), max(1, ceil(height * scale))
        affine = from_bounds(*extent, width, height)
        with WarpedVRT(src, crs="EPSG:3857", transform=affine, width=width, height=height,
                       resampling=Resampling.nearest) as vrt:
            data = vrt.read(1, masked=True)
        valid = ~np.ma.getmaskarray(data)
        if bounds:
            x, y = np.meshgrid(affine.c + (np.arange(width) + .5) * affine.a,
                               affine.f + (np.arange(height) + .5) * affine.e)
            lon, lat = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform(x, y)
            valid &= ((bounds["west"] <= lon) & (lon < bounds["east"])
                      & (bounds["south"] < lat) & (lat <= bounds["north"]))
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for code, color in palette.items():
        rgba[valid & (data.data == code)] = color
    stream = io.BytesIO()
    Image.fromarray(rgba).save(stream, format="PNG")
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", *extent)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii"), [[south, west], [north, east]]


def optional_unet(phase4: Path, bounds: dict) -> Path | None:
    """Locate an existing U-Net tile that overlaps this snapshot's bounds."""
    for path in sorted(phase4.glob("*/binary_classes.tif"), reverse=True):
        with rasterio.open(path) as src:
            west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        if west < bounds["east"] and east > bounds["west"] and south < bounds["north"] and north > bounds["south"]:
            return path
    return None
