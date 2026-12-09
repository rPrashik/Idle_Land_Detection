"""Reliability diagnostics and independent point-reference evaluation."""
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import xy

from .temporal import LEGEND, Rules, analyze_series, classify_features

VARIATIONS = {
    "low_median": (0.20, 0.25, 0.30, 0.35),
    "max_active_fraction": (0.10, 0.15, 0.20, 0.25),
    "min_months": (6, 8, 10),
    "max_seasonal_range": (0.20, 0.30, 0.40),
}
REFERENCE_LABELS = ("confirmed_idle", "confirmed_active", "non_agricultural", "uncertain")
REVIEW_FIELDS = ("reference_label", "reviewer", "evidence_source", "evidence_notes",
                 "independently_verified")
SAMPLE_SEED = 42
SAMPLE_SPACING_M = 30
SAMPLE_FIELDS = (
    "sample_id", "stratum", "latitude", "longitude", "pixel_row", "pixel_column",
    "predicted_code", "predicted_category", "valid_acquisition_days", "qualifying_months",
    "median_ndvi", "active_month_frequency", "monthly_ndvi_range", "candidate_scenario_fraction",
    "category_changes_in_sweep", "period_start_utc", "period_end_utc",
)


def _difference(baseline, classes, eligible, pixel_area_ha) -> dict:
    old = baseline == 1
    new = classes == 1
    intersection = int((old & new).sum())
    union = int((old | new).sum())
    count = int(new.sum())
    total = int(eligible.sum())
    return {
        "candidate_pixels": count,
        "candidate_area_ha": round(count * pixel_area_ha, 8),
        "cropland_flagged_percent": 100 * count / total if total else None,
        "candidate_overlap_pixels": intersection,
        "baseline_candidates_retained_percent": 100 * intersection / int(old.sum()) if old.any() else None,
        "candidate_jaccard": intersection / union if union else None,
        "changed_pixels": int((baseline != classes).sum()),
        "new_unknown_pixels": int(((baseline != 3) & (classes == 3)).sum()),
    }


def threshold_sensitivity(result, crop):
    """Run baseline plus unique one-at-a-time settings with fixed monthly inputs."""
    if result.grid != crop.grid:
        raise ValueError("Cropland and temporal grids differ.")
    rules = result.rules
    scenarios = [("baseline", None, rules)]
    for name, values in VARIATIONS.items():
        scenarios.extend((name, value, replace(rules, **{name: value}))
                         for value in values if value != getattr(rules, name))
    area = abs(result.grid.transform.determinant) / 10000
    rows, layers = [], []
    for parameter, value, scenario in scenarios:
        classes = classify_features(crop, scenario, result.valid_months, result.median_ndvi,
                                    result.activity_frequency, result.seasonal_range)
        rows.append({
            "configuration": "baseline" if value is None else f"{parameter}={value}",
            "varied_parameter": parameter, "varied_value": value,
            **vars(scenario), **_difference(result.categories, classes, crop.eligible, area),
        })
        layers.append(classes)
    stack = np.stack(layers)
    return rows, (stack == 1).mean(axis=0), (stack != result.categories).any(axis=0)


def seasonal_reliability(series, crop, baseline, min_tile_month_coverage=0.5):
    """Leave out low-coverage months altogether and rerun the same rules."""
    if not 0 <= min_tile_month_coverage <= 1:
        raise ValueError("Minimum tile coverage must be a fraction in [0, 1].")
    rows = []
    for i, month in enumerate(baseline.months):
        finite = np.isfinite(baseline.monthly_ndvi[i])
        days = [obs for obs in series.observations if obs.day.strftime("%Y-%m") == month]
        fraction = float(finite.mean())
        row = {
            "month_utc": month, "acquisition_days": len(days),
            "days_with_any_valid_ndvi": sum(bool(np.isfinite(obs.ndvi).any()) for obs in days),
            "valid_days_median_per_tile_pixel": float(np.median(baseline.monthly_counts[i])),
            "monthly_composite_tile_fraction": fraction,
            "excluded_in_seasonal_check": fraction < min_tile_month_coverage,
        }
        for code, label in ((1, "candidate"), (2, "active")):
            group = baseline.categories == code
            values = baseline.monthly_ndvi[i][group & finite]
            row[f"{label}_coverage_fraction"] = float(finite[group].mean()) if group.any() else None
            row[f"{label}_valid_days_median"] = (
                float(np.median(baseline.monthly_counts[i][group])) if group.any() else None
            )
            row[f"{label}_median_ndvi"] = float(np.median(values)) if values.size else None
        rows.append(row)
    excluded = [row["month_utc"] for row in rows if row["excluded_in_seasonal_check"]]
    retained = tuple(row for row in series.observations if row.day.strftime("%Y-%m") not in excluded)
    seasonal = analyze_series(replace(series, observations=retained), crop, baseline.rules)
    difference = _difference(baseline.categories, seasonal.categories, crop.eligible,
                             abs(baseline.grid.transform.determinant) / 10000)
    return rows, {"min_tile_month_coverage": min_tile_month_coverage,
                  "excluded_months": excluded, **difference}


def select_samples(result, crop, votes, changed, seed=SAMPLE_SEED, per_group=12,
                   spacing_m=SAMPLE_SPACING_M):
    """Select disjoint strata, seeded and separated by projected pixel-centre distance."""
    rng = np.random.default_rng(seed)
    transformer = Transformer.from_crs(result.grid.crs, "EPSG:4326", always_xy=True)
    transform = result.grid.transform
    rows = []
    selected_xy = []
    groups = (
        ("insufficient", crop.eligible & (result.categories == 3)),
        ("threshold_sensitive", crop.eligible & changed & np.isin(result.categories, (1, 2))),
        ("candidate", (result.categories == 1) & ~changed),
        ("active", (result.categories == 2) & ~changed),
    )

    def optional(value):
        return float(value) if np.isfinite(value) else None

    for group, mask in groups:
        count = 0
        for row, col in rng.permutation(np.argwhere(mask)):
            if count >= per_group:
                break
            x, y = xy(transform, row, col)
            if any((x - xx) ** 2 + (y - yy) ** 2 < spacing_m ** 2 for xx, yy in selected_xy):
                continue
            lon, lat = transformer.transform(x, y)
            code = int(result.categories[row, col])
            rows.append({
                "sample_id": f"NASH-{len(rows) + 1:03}", "stratum": group,
                "latitude": round(lat, 9), "longitude": round(lon, 9),
                "pixel_row": int(row), "pixel_column": int(col),
                "predicted_code": code, "predicted_category": LEGEND[code],
                "valid_acquisition_days": int(result.valid_counts[row, col]),
                "qualifying_months": int(result.valid_months[row, col]),
                "median_ndvi": optional(result.median_ndvi[row, col]),
                "active_month_frequency": optional(result.activity_frequency[row, col]),
                "monthly_ndvi_range": optional(result.seasonal_range[row, col]),
                "candidate_scenario_fraction": float(votes[row, col]),
                "category_changes_in_sweep": bool(changed[row, col]),
                "period_start_utc": result.start.date().isoformat(),
                "period_end_utc": result.anchor.date().isoformat(),
            })
            selected_xy.append((x, y))
            count += 1
    return rows


def evaluate_samples(samples: list[dict], reviews: list[dict]) -> dict:
    """Score only independently attested, spatially and temporally matched binary reviews."""
    by_id = {row["sample_id"]: row for row in samples}
    seen = set()
    counts = dict(unreviewed=0, rejected=0, uncertain=0, non_agricultural=0,
                  screening_unknown=0, evaluated=0)
    matrix = np.zeros((2, 2), dtype=np.int64)
    for row in reviews:
        key = row.get("sample_id")
        if key in seen:
            raise ValueError(f"Duplicate reference sample ID: {key}")
        seen.add(key)
        label = (row.get("reference_label") or "").strip()
        if not label:
            continue
        sample = by_id.get(key)
        try:
            coordinates_match = sample is not None and all(
                abs(float(row[axis]) - sample[axis]) <= 1e-6 for axis in ("latitude", "longitude")
            )
        except (KeyError, TypeError, ValueError):
            coordinates_match = False
        if (not coordinates_match or label not in REFERENCE_LABELS
                or any(row.get(field) != sample[field] for field in ("period_start_utc", "period_end_utc"))
                or (row.get("independently_verified") or "").strip().lower() != "yes"
                or not all((row.get(field) or "").strip() for field in
                           ("reviewer", "evidence_source", "evidence_notes"))):
            counts["rejected"] += 1
        elif label == "uncertain":
            counts["uncertain"] += 1
        elif label == "non_agricultural":
            counts["non_agricultural"] += 1
        elif sample["predicted_code"] not in (1, 2):
            counts["screening_unknown"] += 1
        else:
            matrix[int(label == "confirmed_idle"), int(sample["predicted_code"] == 1)] += 1
            counts["evaluated"] += 1
    counts["unreviewed"] = len(by_id.keys() - {row.get("sample_id") for row in reviews
                                             if (row.get("reference_label") or "").strip()})
    if not counts["evaluated"]:
        return {"status": "pending", "counts": counts, "metrics": None}

    def ratio(n, d):
        return float(n / d) if d else None

    per_class = {}
    for index, name in enumerate(("active", "idle")):
        tp, fp, fn = matrix[index, index], matrix[1 - index, index], matrix[index, 1 - index]
        per_class[name] = {"support": int(tp + fn), "precision": ratio(tp, tp + fp),
                           "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
                           "iou": ratio(tp, tp + fp + fn)}
    return {"status": "evaluated", "counts": counts,
            "metrics": {"class_order": ["active", "idle"],
                        "confusion_matrix_reference_rows": matrix.tolist(),
                        "overall_accuracy_on_reviewed_binary_samples": ratio(np.trace(matrix), matrix.sum()),
                        "per_class": per_class}}


def write_csv(path: Path, rows: list[dict], fields: tuple | list | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_sample_files(directory: Path, samples: list[dict]) -> None:
    write_csv(directory / "validation_samples.csv", samples, SAMPLE_FIELDS)
    features = [{"type": "Feature", "geometry": {"type": "Point",
                 "coordinates": [row["longitude"], row["latitude"]]}, "properties": row} for row in samples]
    (directory / "validation_samples.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2), encoding="utf-8",
    )
    keys = ("sample_id", "latitude", "longitude", "period_start_utc", "period_end_utc")
    template = [{key: row[key] for key in keys} for row in samples]
    write_csv(directory / "reference_labels_template.csv", template, (*keys, *REVIEW_FIELDS))


def export_stability(path: Path, result, crop, votes, n_configurations: int) -> None:
    values = np.where(crop.eligible, votes, -9999).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", count=1, height=values.shape[0],
                       width=values.shape[1], dtype="float32", nodata=-9999, compress="deflate",
                       crs=result.grid.crs, transform=result.grid.transform) as dst:
        dst.write(values, 1)
        dst.set_band_description(1, "Fraction of tested configurations flagging candidate")
        dst.update_tags(configurations=str(n_configurations), statistic="stability, not probability",
                        extent="mapped cropland only", start_utc=result.start.isoformat(),
                        end_utc=result.anchor.isoformat())
