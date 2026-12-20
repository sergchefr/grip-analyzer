"""Build grasp features using only dataset_merged.csv."""

import json
from collections import Counter
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .dataset_storage import TRIAL_KEYS, publish_csv
else:
    from dataset_storage import TRIAL_KEYS, publish_csv


max_rotation_closing_deg = 10.0
max_rotation_lift_hold_deg = 3.0
max_sag_mm = 1.0
max_shift_closing_xy_mm = None

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
KEY_COLUMNS = TRIAL_KEYS
POSE_COLUMNS = ["grasp_x_part_mm", "grasp_y_part_mm", "grasp_axis_part_deg"]
SERVICE_COLUMNS = KEY_COLUMNS + POSE_COLUMNS
RESULT_COLUMNS = [
    "success", "reason", "sag_total_mm", "rotation_closing_deg",
    "rotation_lift_hold_max_deg", "grasp_quality_score",
]
SIDES = ("upper", "lower")
POINT_COUNT = 25
STEP_MM = 1.0
CONTACT_THRESHOLDS = (("01", 0.1), ("05", 0.5), ("10", 1.0))
CONTACT_THRESHOLD_MM = 0.5
NORMAL_WEIGHT_SCALE_MM = 1.0
GAP_TOLERANCE_MM = 1e-8
NORMAL_TOLERANCE = 1e-12
X_MM = (np.arange(POINT_COUNT) - POINT_COUNT // 2) * STEP_MM
PROFILE_FIELDS = ("surface_present", "gap_mm", "normal_x", "normal_y", "curvature_per_mm")
PROFILE_COLUMNS = [
    f"{side}_{point:02d}_{field}"
    for side in SIDES
    for point in range(1, POINT_COUNT + 1)
    for field in PROFILE_FIELDS
]
JAW_FEATURES = [
    "surface_coverage", "gap_mean_mm", "gap_std_mm",
    *(f"contact_length_{label}_mm" for label, _ in CONTACT_THRESHOLDS),
    "contact_center_mm", "contact_span_mm", "contact_segments",
    "normal_angle_weighted_deg", "normal_dispersion_weighted",
    "normal_slope_deg_per_mm", "curvature_mean_abs", "curvature_max_abs",
]
FEATURE_COLUMNS = [
    "area_mm2", "com_offset_tangent_mm", "com_offset_closing_mm",
    "com_distance_mm", "gravity_moment_proxy",
    *(f"{side}_{name}" for side in SIDES for name in JAW_FEATURES),
    "normal_opposition", "ejection_score", "contact_offset_mm",
    "force_n_per_jaw", "force_area_ratio",
]
OUTPUT_COLUMNS = SERVICE_COLUMNS + ["success_raw"] + FEATURE_COLUMNS + RESULT_COLUMNS
FORCE_COLUMN = "inputs.force_n_per_jaw"


def _jaw_features(profile, side_sign):
    features = dict.fromkeys(JAW_FEATURES, np.nan)
    present, gaps, nx, ny, curvature = np.asarray(profile, dtype=float).T
    present = present == 1
    negative = present & (gaps < -GAP_TOLERANCE_MM)
    valid_gap = present & np.isfinite(gaps) & (gaps >= -GAP_TOLERANCE_MM)
    gaps = np.maximum(gaps, 0)
    damaged = present.any() and not valid_gap.any()
    diagnostics = {
        "negative_gaps": int(negative.sum()),
        "profiles_without_valid_gaps": int(damaged),
    }
    features["surface_coverage"] = present.mean()
    if not damaged:
        for label, threshold in CONTACT_THRESHOLDS:
            features[f"contact_length_{label}_mm"] = (valid_gap & (gaps <= threshold)).sum() * STEP_MM
        indices = np.flatnonzero(valid_gap & (gaps <= CONTACT_THRESHOLD_MM))
        features["contact_segments"] = int(bool(indices.size)) + int((np.diff(indices) > 1).sum())
        if indices.size:
            features["contact_center_mm"] = X_MM[indices].mean()
            features["contact_span_mm"] = X_MM[indices[-1]] - X_MM[indices[0]]
            contact_curvature = np.abs(curvature[indices])
            contact_curvature = contact_curvature[np.isfinite(contact_curvature)]
            if contact_curvature.size:
                features["curvature_mean_abs"] = contact_curvature.mean()
                features["curvature_max_abs"] = contact_curvature.max()
    if valid_gap.any():
        features["gap_mean_mm"] = gaps[valid_gap].mean()
        features["gap_std_mm"] = gaps[valid_gap].std()

    lengths = np.hypot(nx, ny)
    valid_normal = present & np.isfinite(lengths) & (lengths > 0)
    normals = np.full((POINT_COUNT, 2), np.nan)
    normals[valid_normal] = np.column_stack((nx[valid_normal], ny[valid_normal])) / lengths[valid_normal, None]
    if valid_normal.sum() >= 2:
        x = X_MM[valid_normal]
        x = x - x.mean()
        angles = np.arctan2(normals[valid_normal, 0], side_sign * normals[valid_normal, 1])
        features["normal_slope_deg_per_mm"] = np.dot(x, np.degrees(np.unwrap(angles))) / np.dot(x, x)
    effective = np.full(2, np.nan)
    weighted = valid_normal & valid_gap
    if weighted.any():
        distances = gaps[weighted]
        weights = np.exp(-(distances - distances.min()) / NORMAL_WEIGHT_SCALE_MM)
        vector = np.average(normals[weighted], axis=0, weights=weights)
        length = np.linalg.norm(vector)
        features["normal_dispersion_weighted"] = np.clip(1 - length, 0, 1)
        if length > NORMAL_TOLERANCE:
            effective = vector / length
            features["normal_angle_weighted_deg"] = np.degrees(
                np.arctan2(effective[0], side_sign * effective[1])
            )
    return features, effective, diagnostics


def compute_features(upper, lower, *, area_mm2, center_part_mm, axis_part_deg, force_n_per_jaw,
                     effective_normals=None):
    """Return one feature row and diagnostic counts without reading files.

    Each jaw is an array of shape (25, 5) in PROFILE_FIELDS order, with
    normals in the common jaw frame and samples sorted by increasing local X.
    The centre is relative to the COM in the part frame. The closing axis
    is an unoriented line in that same frame, in degrees from part X.
    """
    profiles = [np.asarray(profile, dtype=float) for profile in (upper, lower)]
    if any(profile.shape != (POINT_COUNT, len(PROFILE_FIELDS)) for profile in profiles):
        raise ValueError(f"Expected {POINT_COUNT} samples per jaw in PROFILE_FIELDS order")
    diagnostics = Counter()
    values = dict.fromkeys(FEATURE_COLUMNS, np.nan)
    valid_area = np.isfinite(area_mm2) and area_mm2 > 0
    diagnostics["invalid_area_rows"] = int(not valid_area)
    if valid_area:
        values["area_mm2"] = area_mm2
    if np.isfinite(force_n_per_jaw):
        values["force_n_per_jaw"] = force_n_per_jaw
        if valid_area:
            values["force_area_ratio"] = force_n_per_jaw / area_mm2
    center = np.asarray(center_part_mm, dtype=float)
    if np.isfinite(center).all():
        distance = np.hypot(*center)
        values["com_distance_mm"] = distance
        if valid_area:
            values["gravity_moment_proxy"] = area_mm2 * distance
        if np.isfinite(axis_part_deg):
            angle = np.radians(axis_part_deg % 180)
            c, s = np.cos(angle), np.sin(angle)
            values["com_offset_tangent_mm"] = abs(np.dot(center, (s, -c)))
            values["com_offset_closing_mm"] = abs(np.dot(center, (c, s)))

    directions = []
    for side, profile, sign in zip(SIDES, profiles, (1, -1)):
        jaw, normal, counts = _jaw_features(profile, sign)
        values.update({f"{side}_{name}": value for name, value in jaw.items()})
        directions.append(normal)
        diagnostics.update(counts)
    u, l = directions
    if effective_normals is not None:
        effective_normals.extend(directions)
    if np.isfinite(directions).all():
        values["normal_opposition"] = np.clip(-np.dot(u, l), -1, 1)
        values["ejection_score"] = abs(u[0] + l[0]) / 2
    values["contact_offset_mm"] = abs(values["upper_contact_center_mm"] - values["lower_contact_center_mm"])
    return {name: float(value) if np.isfinite(value) else np.nan for name, value in values.items()}, diagnostics


def relabel_success(source, *, closing, lift_hold, sag, shift):
    """Return original and new trial labels plus criteria diagnostics."""
    criteria = [
        ("rotation_closing_deg", "max_rotation_closing_deg", closing),
        ("rotation_lift_hold_max_deg", "max_rotation_lift_hold_deg", lift_hold),
        ("sag_total_mm", "max_sag_mm", sag),
        ("shift_closing_xy_mm", "max_shift_closing_xy_mm", shift),
    ]
    for column, setting, limit in criteria:
        if limit is None:
            continue
        if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, Real) or not isfinite(limit) or limit < 0:
            raise ValueError(f"{setting} must be a finite nonnegative number or None")
        if column not in source:
            raise ValueError(f"{setting} requires {column} in dataset_merged.csv; column is missing")

    raw = source["success"].map(
        lambda value: value.strip().lower() if isinstance(value, str) else value
    ).map({"true": 1, "false": 0, "1": 1, "0": 0, 1: 1, 0: 0})
    invalid_raw = raw.isna()
    if invalid_raw.any():
        examples = source.loc[invalid_raw, KEY_COLUMNS + ["success"]].head().to_dict("records")
        raise ValueError(f"Unknown or empty source success: {examples}")
    held = raw.eq(1).to_numpy()
    passed = held.copy()
    missing_any = np.zeros(len(source), dtype=bool)
    diagnostics = {}
    for column, setting, limit in criteria:
        counts = {"setting": setting, "limit": limit}
        diagnostics[column] = counts
        if limit is None:
            continue
        measured = pd.to_numeric(source[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(measured)
        missing = held & ~finite
        invalid = np.zeros(len(source), dtype=bool)
        if column.startswith("rotation_"):
            measured = np.abs(measured)
        elif column == "sag_total_mm":
            measured = np.maximum(0, measured)
        else:
            invalid = held & finite & (measured < 0)
        violations = held & finite & (measured > limit)
        passed &= ~(missing | invalid | violations)
        missing_any |= missing
        counts.update(
            violations=int(violations.sum()),
            missing_measurement=int(missing.sum()),
            invalid_measurement=int(invalid.sum()),
        )
    labels = pd.DataFrame(
        {"success_raw": raw.astype("int8"), "success": passed.astype("int8")},
        index=source.index,
    )
    return labels, {
        "criteria": diagnostics,
        "missing_measurement": int(missing_any.sum()),
        "rejected": int((held & ~passed).sum()),
    }


def migrate(source):
    """Preserve the source index and recalculate success from original trials."""
    required = SERVICE_COLUMNS + RESULT_COLUMNS + ["area_mm2", FORCE_COLUMN] + PROFILE_COLUMNS
    missing = [column for column in required if column not in source]
    if missing:
        raise ValueError(f"Missing dataset_merged columns: {missing}")
    keys = source[KEY_COLUMNS]
    invalid = keys.isna().any(axis=1) | keys.eq("").any(axis=1) | keys.duplicated(keep=False)
    if invalid.any():
        raise ValueError(f"Missing or duplicate trial keys: {keys.loc[invalid].head().to_dict('records')}")
    labels, label_diagnostics = relabel_success(
        source, closing=max_rotation_closing_deg, lift_hold=max_rotation_lift_hold_deg,
        sag=max_sag_mm, shift=max_shift_closing_xy_mm,
    )

    def numeric(columns):
        return source[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    profiles = numeric(PROFILE_COLUMNS).reshape(-1, len(SIDES), POINT_COUNT, len(PROFILE_FIELDS))
    inputs = numeric(["area_mm2", *SERVICE_COLUMNS[3:], FORCE_COLUMN])
    rows = []
    diagnostics = Counter()
    for (upper, lower), (area, x, y, angle, force) in zip(profiles, inputs, strict=True):
        features, counts = compute_features(
            upper, lower, area_mm2=area, center_part_mm=(x, y),
            axis_part_deg=angle, force_n_per_jaw=force,
        )
        rows.append(features)
        diagnostics.update(counts)
    feature_frame = pd.DataFrame(rows, index=source.index, columns=FEATURE_COLUMNS, dtype=float)
    results = source[RESULT_COLUMNS].assign(success=labels["success"])
    output = pd.concat([source[SERVICE_COLUMNS], labels[["success_raw"]], feature_frame, results], axis=1)
    return output, {"features": dict(diagnostics), "labels": label_diagnostics}


def _report_labels(output, diagnostics):
    labels = ["success_raw", "success"]
    metrics = dict(
        trials=("success_raw", "size"), raw_count=("success_raw", "sum"),
        raw_rate=("success_raw", "mean"), new_count=("success", "sum"),
        new_rate=("success", "mean"),
    )
    by_part = output.groupby("part_id").agg(**metrics)
    total = output.groupby(lambda _: "TOTAL").agg(**metrics)
    summary = pd.concat([by_part, total])
    summary["lost"] = summary["raw_count"] - summary["new_count"]
    print(summary.to_string(formatters={name: "{:.4%}".format for name in ("raw_rate", "new_rate")}))
    pose_rows = output[["part_id", *POSE_COLUMNS, *labels]].copy()
    pose_rows[POSE_COLUMNS] = pose_rows[POSE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    poses = pose_rows.groupby(["part_id", *POSE_COLUMNS])[labels].max()
    viable = poses.groupby(level="part_id").sum().reindex(by_part.index, fill_value=0)
    print("Poses with at least one successful force per part:")
    print(viable.to_string())
    print(f"Total successful poses: {viable.sum().to_dict()}")
    print(f"Parts without a valid grasp: {by_part.index[by_part['new_count'].eq(0)].tolist()}")
    for column, counts in diagnostics["criteria"].items():
        if counts["limit"] is None:
            print(f"{counts['setting']} = None ({column} not evaluated)")
        else:
            print(
                f"{counts['setting']} = {counts['limit']}: violations={counts['violations']}, "
                f"missing_measurement={counts['missing_measurement']}, "
                f"invalid_measurement={counts['invalid_measurement']}"
            )
    print(f"Originally held trials with missing_measurement: {diagnostics['missing_measurement']}")
    print(f"Unique rejected held trials: {diagnostics['rejected']}")


def build_dataset(data_dir):
    source_path = data_dir / "dataset_merged.csv"
    output_path = data_dir / "dataset_engineered.csv"
    # Token-preserving read for IDs, poses and results, including empty cells.
    source = pd.read_csv(source_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    output, diagnostics = migrate(source)
    publish_csv(output, output_path, preserve_trials=True)
    with (data_dir / "engineered_features.json").open("w", encoding="utf-8") as file:
        json.dump(FEATURE_COLUMNS, file, indent=2)
        file.write("\n")
    return output_path, output, diagnostics


def main():
    output_path, output, diagnostics = build_dataset(DATA_DIR)
    print(f"{output_path}: {len(output)} rows, {len(output.columns)} columns")
    _report_labels(output, diagnostics["labels"])
    print(f"Reasons: {output['reason'].value_counts().to_dict()}")
    print(f"Feature diagnostics: {diagnostics['features']}")
    features = output[FEATURE_COLUMNS]
    print(pd.DataFrame({"missing": features.isna().sum(), "min": features.min(), "max": features.max()}).to_string())


if __name__ == "__main__":
    main()
