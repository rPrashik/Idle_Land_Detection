"""Command-line entry point."""
import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from .config import ConfigurationError, load_settings
from .gee import EarthEngineError, check_connectivity


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idle-land")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-gee", help="Verify Earth Engine connectivity")
    check.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)
    try:
        settings = load_settings(args.env_file)
        check_connectivity(settings)
    except ConfigurationError as exc:
        logger.error(json.dumps({"event": "configuration_error", "message": str(exc)}))
        return 2
    except EarthEngineError as exc:
        logger.error(json.dumps({"event": "gee_check_failed", "message": str(exc)}))
        return 1

    logger.info(json.dumps({
        "event": "gee_check_succeeded",
        "collection": settings.collection,
        "region": settings.region_name,
    }))
    return 0
