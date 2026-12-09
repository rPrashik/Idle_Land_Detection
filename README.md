# IdleLandDetection

IdleLandDetection is a research prototype for screening potential low-vegetation agricultural land from Sentinel-2 imagery. Enter geographic coordinates in Streamlit to collect a recent usable observation, run the trained PyTorch U-Net on a single tile, and inspect the probabilities, numeric classes, and optional cropland candidates on a map.

The default **Direct U-Net prediction** workflow runs on CPU without a separate API server, Google Drive, or Colab. The project also supports manual Colab/Drive prediction and local review of saved temporal-monitoring snapshots.

## Architecture

| Stage | Implementation |
| --- | --- |
| Request | Streamlit validates WGS84 coordinates, geographic margin, threshold, and cropland preference. |
| Satellite input | Microsoft Planetary Computer STAC provides Sentinel-2 Level-2A observations. Rasterio and PyProj align a centered 256 ? 256 tile at 10 m resolution. The collector uses the Sentinel-2 scene classification layer to mask clouds and other invalid pixels. |
| Model | A cached PyTorch U-Net consumes the calibrated B2, B3, B4, B8 and NDVI channels. Inference uses the original weights in `checkpoints/idle_land_unet.pth`. |
| Cropland screening | Optional ESA WorldCover 2021 filtering reports class-1 predictions within mapped cropland separately from the raw model output. |
| Outputs | Streamlit and Folium display RGB, NDVI, probabilities, numeric classes, and the optional filtered layer. GeoTIFFs preserve CRS, grid, and NoData. A Web Mercator preview is used for the map. |

The input tensor has shape `(1, 5, 256, 256)`. The original U-Net uses encoder widths of 32, 64, and 128 and a 256-channel bridge. The model outputs one logit per pixel. Inference applies sigmoid and assigns class 1 above the selected threshold, which defaults to 0.5. The four spectral inputs are divided by 10,000 and the NDVI channel is mapped with `(NDVI + 1) / 2`. The original training used an 80/20 random tile split, five epochs, Adam at 0.0001, batch size four, and a BCE-with-logits plus Dice loss.

## Run direct prediction

Use Python **3.12** on Linux x86-64. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run dashboard_app.py --server.address 127.0.0.1 --server.port 8502
```

On Debian-based systems, the Rasterio wheel may require the `libexpat1` system package. Open `http://127.0.0.1:8502` and submit the prefilled Saoner coordinates (21.3897, 78.9406). The application uses the current suitable observation, so acquisition dates and results can change. On Windows, direct mode requires a compatible CPU PyTorch installation and access to Rasterio's native extensions. The lightweight remote dashboard workflow remains available when Windows Application Control blocks Rasterio.

The repository also provides standalone inference and an optional FastAPI interface. For a development environment with the API and test dependencies, install `.[inference,api]` into a compatible Python 3.12 environment. Original training resources are maintained locally under `model_training/`.

## Streamlit Community Cloud

1. Choose the GitHub repository and the branch containing the reviewed deployment files.
2. Set the main file to `dashboard_app.py` and select **Python 3.12** in Advanced settings.
3. Leave `IDLE_REMOTE_JOBS_DIR` unset for direct prediction. The public satellite catalog requires no application secrets.
4. Verify a Saoner prediction, the preview overlays, and GeoTIFF downloads after deployment.

Community Cloud reads the root `requirements.txt` and `packages.txt`. The Linux dependency set uses the official CPU-only PyTorch wheel. The original checkpoint must be present at its expected path. Historical imagery, reference masks, generated outputs, and local credentials are excluded from the deployment files. The app caches the model, admits one prediction at a time per process, and removes temporary source and output files after each run. A cooperative time budget limits further work between operations. Deployment capacity and cold-start performance should be checked on the hosted service.

## Scientific limitations

The original notebook reported **82.67% historical validation IoU against NDVI-derived labels** at epoch five. That measures agreement with its proxy labels on one historical split. Adjacent tiles and the difference between historical stored Mean_NDVI and newly computed NDVI limit what this result tells us about generalization.

**Class 1 and the cropland-filtered area are screening candidates.** Independent land-use reference labels are needed to identify confirmed idle land and measure real-world accuracy. WorldCover represents mapped land cover in 2021 and can miss later changes. Cloud masking, acquisition delays, seasonality, and the fixed one-tile footprint also limit interpretation.
