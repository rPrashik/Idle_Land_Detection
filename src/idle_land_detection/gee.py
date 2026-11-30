"""Google Earth Engine initialization and connectivity checks."""
import ee
from google.auth.exceptions import GoogleAuthError

from .config import Settings


class EarthEngineError(RuntimeError):
    """Earth Engine initialization or verification failed."""


def initialize_earth_engine(settings: Settings) -> None:
    """Initialize the SDK using existing Earth Engine credentials or Google ADC."""
    try:
        ee.Initialize(project=settings.gee_project_id)
    except (ee.EEException, GoogleAuthError, OSError) as exc:
        raise EarthEngineError(
            "Earth Engine initialization failed. Run earthengine authenticate and "
            "verify that the Cloud project is registered, the Earth Engine API is "
            "enabled, and your account has access."
        ) from exc


def check_connectivity(settings: Settings) -> None:
    """Read metadata for the configured public collection from Earth Engine."""
    initialize_earth_engine(settings)
    try:
        asset = ee.data.getAsset(f"projects/earthengine-public/assets/{settings.collection}")
    except (ee.EEException, GoogleAuthError, OSError) as exc:
        raise EarthEngineError(
            "Earth Engine could not read the Sentinel-2 collection. "
            "Check network access, credentials, and Cloud project permissions."
        ) from exc
    if asset.get("type") != "IMAGE_COLLECTION":
        raise EarthEngineError("Earth Engine returned an unexpected asset type.")
