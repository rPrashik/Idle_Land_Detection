"""Command-line entry point."""
import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from .config import ConfigurationError, load_stac_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idle-land")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-stac", help="Verify public Planetary Computer access")
    sample = commands.add_parser("sample-imagery", help="Collect one Planetary Computer Sentinel-2 tile")
    sample.add_argument("--env-file", type=Path, default=Path(".env"))
    monitor = commands.add_parser("monitor", help="Check STAC and save a regional monitoring snapshot")
    monitor.add_argument("--config", type=Path, help="Monitoring configuration JSON")
    monitor.add_argument("--output", type=Path, default=Path("artifacts/phase9"))
    monitor.add_argument("--pilot", type=Path, default=Path("artifacts/phase8"))
    monitor.add_argument("--env-file", type=Path, default=Path(".env"))
    monitor.add_argument("--import-pilot", action="store_true", help="Copy the verified Phase 8 baseline only")
    monitor.add_argument("--as-of", help="Optional ISO UTC search cutoff for reproducible runs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)
    try:
        if args.command == "monitor":
            from datetime import datetime
            from .monitoring import default_config, import_pilot, load_config, monitor as run
            try:
                if args.import_pilot:
                    result = {"status": "imported", "snapshot": import_pilot(args.pilot, args.output).name}
                else:
                    config = load_config(args.config) if args.config else default_config(args.pilot)
                    cutoff = datetime.fromisoformat(args.as_of) if args.as_of else None
                    result = run(load_stac_settings(args.env_file), config, args.output, as_of=cutoff)
            except (OSError, ValueError, KeyError) as exc:
                logger.error(json.dumps({"event": "monitor_configuration_error", "message": str(exc)}))
                return 2
            logger.info(json.dumps({"event": "monitor_result", **result}))
            return 1 if result["status"] == "partial" else 0
        if args.command == "check-stac":
            from .stac import COLLECTION, open_catalog
            open_catalog()
            logger.info(json.dumps({"event": "stac_check_succeeded", "collection": COLLECTION}))
            return 0
        if args.command == "sample-imagery":
            from .stac import collect_sample
            result = collect_sample(load_stac_settings(args.env_file))
            logger.info(json.dumps({"event": "sample_imagery_succeeded", **result.summary()}))
            return 0
    except ConfigurationError as exc:
        logger.error(json.dumps({"event": "configuration_error", "message": str(exc)}))
        return 2
    except RuntimeError as exc:
        event = {"check-stac": "stac_check_failed",
                 "sample-imagery": "sample_imagery_failed", "monitor": "monitor_failed"}[args.command]
        logger.error(json.dumps({"event": event, "message": str(exc)}))
        return 1
    except ModuleNotFoundError:
        logger.error(json.dumps({"event": "dependency_missing",
                                 "message": "Install the project dependencies before using STAC."}))
        return 1
