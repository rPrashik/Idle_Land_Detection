"""Shared prediction previews and map overlay generation."""

from pathlib import Path

from .remote_jobs import OVERLAY

PROBABILITY = "class_1_probability.tif"
SEGMENTATION = "binary_classes.tif"
RGB_NDVI = "rgb_ndvi.tif"
CROPLAND = "cropland_candidates.tif"


def write_previews(directory: Path, include_cropland: bool) -> None:
    import numpy as np
    import rasterio
    from PIL import Image

    with rasterio.open(directory / RGB_NDVI) as dataset:
        layers = dataset.read(masked=True)

    def write(name, rgb, visible):
        alpha = np.where(visible, 255, 0).astype(np.uint8)
        Image.fromarray(np.dstack((rgb, alpha))).save(directory / name)

    rgb = (np.clip(layers[:3].filled(0), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
    write("rgb.png", rgb, ~np.ma.getmaskarray(layers[:3]).any(axis=0))
    ndvi = np.clip((layers[3].filled(0) + 1) / 2, 0, 1)
    ndvi_rgb = np.stack((190 * (1 - ndvi), 60 + 160 * ndvi, 55 * (1 - ndvi)), axis=-1)
    write("ndvi.png", ndvi_rgb.astype(np.uint8), ~np.ma.getmaskarray(layers[3]))
    previews = [
        (PROBABILITY, "probability.png"), (SEGMENTATION, "segmentation.png"),
    ]
    if include_cropland:
        previews.append((CROPLAND, "cropland.png"))
    for source, name in previews:
        with rasterio.open(directory / source) as dataset:
            layer = dataset.read(1, masked=True)
        values = layer.filled(0)
        if source == PROBABILITY:
            rgb = np.stack((240 * values, 180 * values, 70 + 110 * (1 - values)), axis=-1)
        else:
            rgb = np.where(values[..., None] == 1, [237, 152, 40], [46, 83, 144])
        write(name, rgb.astype(np.uint8), ~np.ma.getmaskarray(layer))


def make_overlay(directory: Path) -> dict:
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import array_bounds
    from rasterio.warp import calculate_default_transform, reproject, transform, transform_bounds

    with rasterio.open(directory / "binary_classes.tif") as raster:
        if not raster.crs or not raster.crs.is_projected or raster.shape != (256, 256):
            raise ValueError("Expected a projected 256 × 256 segmentation tile.")
        with Image.open(directory / "segmentation.png") as image:
            pixels = np.asarray(image.convert("RGBA")).transpose(2, 0, 1)
        if pixels.shape[1:] != raster.shape:
            raise ValueError("Preview and segmentation grids differ.")
        mercator = "EPSG:3857"
        affine, width, height = calculate_default_transform(
            raster.crs, mercator, raster.width, raster.height, *raster.bounds,
        )
        destination = np.zeros((4, height, width), dtype=np.uint8)
        reproject(pixels, destination, src_transform=raster.transform, src_crs=raster.crs,
                  dst_transform=affine, dst_crs=mercator)
        Image.fromarray(destination.transpose(1, 2, 0)).save(directory / OVERLAY)
        bounds = transform_bounds(mercator, "EPSG:4326", *array_bounds(height, width, affine))
        corners = [(0, 0), (raster.width, 0), (raster.width, raster.height),
                   (0, raster.height), (0, 0)]
        xs, ys = zip(*(raster.transform * corner for corner in corners), strict=True)
        lon, lat = transform(raster.crs, "EPSG:4326", xs, ys)
    return {"overlay_bounds_wgs84": list(bounds), "tile_boundary_wgs84": list(zip(lon, lat))}
