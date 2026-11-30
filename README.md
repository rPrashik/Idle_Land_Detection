# Idle Land Detection using Deep Learning

This project aims to detect idle or uncultivated agricultural land in Nashik, Maharashtra, India, using Sentinel-2 imagery and a PyTorch U-Net. Phase 1 provides the Python package, study-region configuration, and a Google Earth Engine (GEE) connectivity check.

## Original notebook

Open [Idle_Land_Detection.ipynb](notebooks/Idle_Land_Detection.ipynb) in VS Code with the Jupyter extension (`ms-toolsai.jupyter`). The notebook contains the original Colab workflow and U-Net. You can browse its cells and saved outputs in VS Code. Some cells use Google Colab and `/content/` paths, and full local execution requires adapting that setup and installing the notebook's dependencies.

The original first cell contains a bare `pip install` command that Python cannot run as written. For local execution, install the notebook dependencies from a terminal instead. The Phase 1 package and tests below can run independently of the notebook.

## Phase 1 defaults

| Setting | Value |
| --- | --- |
| Study region | Nashik, Maharashtra, India |
| WGS84 bounding box (west, south, east, north) | `73.5,19.8,74.1,20.2` |
| Earth Engine collection | `COPERNICUS/S2_SR_HARMONIZED` |
| Sentinel-2 band order | `B2, B3, B4, B8` |

The target model design uses 256 × 256 tiles with five channels (the four bands plus NDVI), a PyTorch U-Net with binary masks, BCEWithLogits plus Dice loss, and IoU and Dice evaluation. The previous project's approximately 88% IoU is a historical report and has not been verified in this rebuild.

A later phase will retrieve the latest available observations, record acquisition dates, and account for cloud cover and acquisition delays. Sentinel-2 observations arrive as discrete acquisitions. Phase 1 checks access to collection metadata.

## Installation on Windows PowerShell

Install Python 3.12 and confirm that the selected executable reports version 3.12. Run these commands from the repository root. If the Windows Python launcher is unavailable, replace `py -3.12` with the path to your Python 3.12 executable.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[test]'
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\python.exe -m idle_land_detection --help
```

These commands use the virtual environment’s Python directly, without activating it. On systems that allow generated console launchers, the package also installs the `idle-land` command. Use `-e .` for a runtime-only installation.

## Configure and authenticate Earth Engine

1. Use a Google Cloud project registered for Earth Engine with the Earth Engine API enabled. Make sure the identity you authenticate with has access to run Earth Engine requests in that project. See the [Earth Engine access guide](https://developers.google.com/earth-engine/guides/access).
2. Copy the example and set `GEE_PROJECT_ID` to the Cloud project ID in `.env`. The optional study-region fields override the defaults above. Process environment variables take precedence over `.env` values.
3. Authenticate interactively, then run the connectivity check.

```powershell
Copy-Item .env.example .env
notepad .env
& .\.venv\Scripts\python.exe -c "import ee; ee.Authenticate()"
& .\.venv\Scripts\python.exe -m idle_land_detection check-gee
$LASTEXITCODE
```

The SDK can also use existing Google Application Default Credentials. Keep any credential files outside the repository. The check uses the SDK's existing credentials and does not prompt for sign-in. If an interactive login has expired, rerun the Python authentication command with `ee.Authenticate(force=True)`. See the [Earth Engine authentication guide](https://developers.google.com/earth-engine/guides/auth).

Run `check-gee --env-file path\to\settings.env` to use another dotenv file. The CLI defaults to `.env` in the current working directory and writes JSON status messages to stderr. Exit code `0` means the configured collection metadata was read, `1` means initialization or the remote request failed, and `2` means invalid CLI arguments or configuration. For a failed request, verify sign-in, API enablement, project registration, permissions, and network access.

## Project layout

```text
.env.example
.gitignore
pyproject.toml
README.md
notebooks/
    Idle_Land_Detection.ipynb
src/idle_land_detection/
    __init__.py
    __main__.py
    cli.py
    config.py
    gee.py
tests/
    test_config.py
    test_smoke.py
```

The pytest suite exercises configuration and the CLI with mocked Earth Engine responses. Run `python -m idle_land_detection check-gee` separately for an authenticated live check.
