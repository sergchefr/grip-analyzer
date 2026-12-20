"""Reproduce the geometry and score audit without fitting any estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.engineered_dataset import DATA_DIR, FEATURE_COLUMNS, KEY_COLUMNS, POSE_COLUMNS
from src.photo_contour import photo_mask, resample_contour
from .adapters import build_batch, load_adapter, merged_batch
from .candidates import annotate_candidates, project_candidates, rank_candidates, score_batch, select_candidate
from .geometry import LEGACY_ANGLES_DEG, LEGACY_OFFSETS_MM, generate_poses
from .registry import RAW_HOLD_CLASSICS, REGISTRY
from .reference import ACTION, dataset_profiles, exact_batch, load_geometry, photo_holes, reference_trials

DEBUG = True
TOP_K = 10
REFERENCE_PART_ID = "part_04"
MODELS = [*RAW_HOLD_CLASSICS, "mlp_merged_raw_hold", "cnn1d_merged_raw_hold", "siamese_merged_raw_hold"]
ROOT = Path(__file__).resolve().parents[2]
FORCE = "force_n_per_jaw"


def feature_distribution(stats, selected, batch, model):
    results = stats.copy()
    photo = selected[FEATURE_COLUMNS].astype(float)
    results["Photo"] = photo
    results["selected_outside_train"] = (photo < results["Train min"]) | (photo > results["Train max"])
    results["selected_missing"] = photo.isna()
    finite = batch.notna().sum()
    outside = batch.lt(results["Train min"], axis="columns") | batch.gt(results["Train max"], axis="columns")
    results["outside_share_of_finite_candidates"] = outside.sum() / finite.replace(0, np.nan)
    results["missing_share_of_candidates"] = batch.isna().mean()
    return results.rename_axis("Feature").assign(Model=model).reset_index()


def train_distribution(train):
    data = train[FEATURE_COLUMNS]
    return pd.DataFrame({
        "Train min": data.min(), "Train P5": data.quantile(.05), "Train median": data.median(),
        "Train P95": data.quantile(.95), "Train max": data.max(),
    })


def geometry_comparison(directory, geometry, trials):
    comparison = geometry["comparison"]
    # Dataset stores outer area. Centroid and exact X/Y extents are reconstructed
    # from the same STEP discretization, in the shared outer-centroid frame.
    comparison["Dataset"] = [np.nan, trials.area_mm2.median(), np.nan, np.nan,
                             0. if len(trials) else np.nan, 0. if len(trials) else np.nan,
                             *np.ptp(geometry["step"], axis=0), np.nan]
    pd.DataFrame(comparison, index=[
        "material_area_mm2", "outer_area_mm2", "material_centroid_x_mm", "material_centroid_y_mm",
        "outer_centroid_x_mm", "outer_centroid_y_mm", "extent_x_mm", "extent_y_mm", "holes_measured",
    ]).rename_axis("parameter").to_csv(directory / "geometry_comparison.csv")
    (directory / "alignment.json").write_text(json.dumps(geometry["alignment"], indent=2), encoding="utf-8")


def exact_comparison(trials, geometry, adapters, directory, debug, data_dir):
    if trials.empty:
        pd.DataFrame(columns=KEY_COLUMNS + ACTION + ["success"]).to_csv(
            directory / "dataset_comparison.csv", index=False)
        return
    poses_by_source = {}
    source_tables = {}
    source_profiles = {}
    cached = {}
    include_merged = any(info["input_type"] == "merged" for _, info in adapters.values())
    matched = trials[KEY_COLUMNS + ACTION + POSE_COLUMNS + ["success_raw", "success", "reason",
                     "world_x_match"] + [col for col in FEATURE_COLUMNS if col != FORCE]].copy()
    for source, contour, photo_source, origin in (
        ("step", geometry["step"], False, None),
        ("photo", geometry["aligned"], True, None),
        ("step_physical", geometry["step"], False, geometry["simulation_origin"]),
        ("photo_physical", geometry["aligned"], True, geometry["simulation_origin"]),
    ):
        key = photo_source, origin is not None and bool(np.any(origin))
        if key not in cached:
            cached[key] = exact_batch(contour, trials, resample=photo_source, placement_origin=origin,
                                      include_merged=include_merged)
        table, poses, source_profiles[source] = cached[key]
        poses_by_source[source] = poses
        columns = {name: f"{source}_{name}" for name in table if name not in ACTION}
        matched = matched.merge(table.rename(columns=columns), on=ACTION, how="left",
                                validate="many_to_one").copy()
        matched.loc[~matched.world_x_match, list(columns.values())] = np.nan
        source_tables[source] = columns
        matched[f"{source}_exact_match"] = matched[f"{source}_pose_id"].notna()
    score_rows = []
    original_profiles = dataset_profiles(matched, data_dir) if include_merged else None
    for name, (adapter, info) in adapters.items():
        use_profiles = info["input_type"] == "merged"
        original = original_profiles if use_profiles else matched[FEATURE_COLUMNS]
        matched[f"{name}_dataset_score"] = score_batch(adapter, original, len(matched))
        reference_scores = matched[f"{name}_dataset_score"]
        threshold = info["threshold"]
        for source, columns in source_tables.items():
            available = matched[f"{source}_exact_match"]
            names = [columns.get(feature, feature) for feature in FEATURE_COLUMNS]
            if available.any():
                if use_profiles:
                    indices = matched.loc[available, f"{source}_candidate_id"].astype(int)
                    batch = tuple(values[indices] for values in source_profiles[source])
                else:
                    batch = matched.loc[available, names].set_axis(FEATURE_COLUMNS, axis=1)
                scores = score_batch(adapter, batch, int(available.sum()))
                matched.loc[available, f"{name}_{source}_score"] = scores
                delta = scores - reference_scores.loc[available]
                score_rows.append(dict(model=name, target=info["label"].get("column", "success"),
                                       source=source, matched=int(available.sum()),
                                       mae=delta.abs().mean(), max_abs_delta=delta.abs().max(),
                                       bias=delta.mean(), threshold=threshold, max_score=scores.max(),
                                       above_threshold=int((scores >= threshold).sum())
                                       if threshold is not None else None))
    pd.DataFrame(score_rows).to_csv(directory / "score_comparison.csv", index=False)
    differences = {}
    for source, columns in source_tables.items():
        for feature in FEATURE_COLUMNS:
            if feature != FORCE:
                differences[f"{source}_minus_dataset__{feature}"] = matched[columns[feature]] - matched[feature]
    matched = matched.join(pd.DataFrame(differences))
    matched.to_csv(directory / "dataset_comparison.csv", index=False)
    audit = []
    for feature in FEATURE_COLUMNS:
        record = {"feature": feature}
        for source in source_tables:
            ok = matched[f"{source}_exact_match"]
            actual = matched.loc[ok, source_tables[source].get(feature, feature)]
            reference = matched.loc[ok, feature]
            delta = (actual - reference).abs()
            record.update({f"{source}_paired": int(delta.notna().sum()),
                           f"{source}_missing_mismatch": int((actual.isna() != reference.isna()).sum()),
                           f"{source}_mae": delta.mean(), f"{source}_max_abs": delta.max()})
        audit.append(record)
    pd.DataFrame(audit).to_csv(directory / "feature_parity.csv", index=False)
    if debug:
        targets = {info["label"].get("column", "success") for _, info in adapters.values()}
        for target in sorted(targets):
            folder = "simulation_success" if len(targets) == 1 else f"simulation_success_{target}"
            simulation_examples(matched, poses_by_source, geometry, directory / folder, target)


def simulation_examples(table, poses, geometry, folder, target):
    from .diagnostic_plots import compare_images, render_action, save_bgr

    successful = table.loc[table[target].eq(1) & table.step_physical_exact_match].sort_values(
        [FORCE, "part_angle_deg", "offset_mm", *KEY_COLUMNS])
    examples = successful.drop_duplicates(ACTION[:2]).head(5)
    if examples.empty:
        return
    folder.mkdir(exist_ok=True)
    images, titles = [], []
    for i, row in enumerate(examples.to_dict("records"), 1):
        pose = poses["step_physical"][int(row["step_physical_pose_id"])]
        image = render_action(geometry["image"], geometry["aligned_projection"], pose, row[FORCE])
        images.append(image)
        titles.append(f"Simulation {target} | {row[FORCE]:g} N/jaw | CAD axis {pose.axis_deg:g}°"
                      f"\nscene offset {row['offset_mm']:g} mm | {row['trial_id']}")
        save_bgr(folder / f"{i:02d}.png", image)
    examples.to_csv(folder / "trials.csv", index=False)
    compare_images(images, titles, folder / "overview.png")


def summarize_selection(model, target, grid, policy, selected, threshold, fallback, count):
    return dict(Model=model, Target=target, Grid=grid, Policy=policy, Angle=selected.grasp_axis_part_deg,
                Angle_image=selected.angle_image_deg, Offset=selected.offset_mm, Force=selected[FORCE],
                Score=selected.score, Fallback=fallback, Threshold=threshold,
                Opening_mm=selected.opening_mm, Candidates=count, Candidate_id=int(selected.candidate_id))


def model_reports(directory, name, adapter, info, geometry, poses, table, batch, features, stats,
                  debug, top_k, grid):
    folder = directory / name
    folder.mkdir(exist_ok=True)
    ranked = rank_candidates(table, score_batch(adapter, batch, len(table)))
    threshold = info["threshold"]
    target = info["label"].get("column", "success")
    policies = ["max_score"] + (["min_force"] if threshold is not None else [])
    full_choices = {}
    summary = []
    grids = {grid: ranked}
    if grid == "dense":
        grids["legacy"] = ranked.loc[ranked.part_angle_deg.isin(LEGACY_ANGLES_DEG)
                                     & ranked.offset_mm.isin(LEGACY_OFFSETS_MM)]
    for grid_name, candidates in grids.items():
        if candidates.empty:
            continue
        for policy in policies:
            selected, fallback = select_candidate(candidates, policy, threshold)
            summary.append(summarize_selection(name, target, grid_name, policy, selected, threshold,
                                               fallback, len(candidates)))
            if grid_name == grid:
                full_choices[policy] = selected, fallback
    policy = info["policy"]
    selected, fallback = full_choices[policy]
    annotated = annotate_candidates(ranked, selected, policy, threshold, fallback)
    for rule, (row, did_fallback) in full_choices.items():
        annotated[f"selected_{rule}"] = annotated.index == row.name
        annotated[f"fallback_{rule}"] = did_fallback
    annotated.assign(target=target, input_type=info["input_type"]).to_csv(folder / "candidates.csv", index=False)
    best_forces = ranked.drop_duplicates(FORCE)[
        [FORCE, "score", "grasp_axis_part_deg", "offset_mm", "opening_mm", "candidate_id"]]
    best_forces.sort_values(FORCE).to_csv(folder / "best_by_force.csv", index=False)
    features = feature_distribution(stats, selected, features, name)
    features["used_as_model_input"] = info["input_type"] == "engineered"
    features.to_csv(folder / "feature_comparison.csv", index=False)
    if debug:
        model_images(folder, geometry, poses, ranked, full_choices, policy, threshold, top_k)
    return summary, features


def model_images(folder, geometry, poses, ranked, choices, default, threshold, top_k):
    from .diagnostic_plots import (action_title, compare_images, geometry_plot, render_action,
                                   save_bgr, score_plots)

    image, projection = geometry["image"], geometry["projection"]
    for policy, (selected, fallback) in choices.items():
        save_bgr(folder / f"{policy}.png",
                 render_action(image, projection, poses[int(selected.pose_id)], selected[FORCE], fallback))
    chosen = choices[default][0]
    geometry_plot(folder / "geometry_debug.png", image, geometry["metric"], projection,
                  poses[int(chosen.pose_id)], chosen)
    score_plots(ranked, ranked.iloc[0], chosen, threshold, folder)
    folder_top = folder / "top_poses"
    folder_top.mkdir(exist_ok=True)
    images, titles = [], []
    for i, (_, row) in enumerate(ranked.drop_duplicates("pose_id").head(top_k).iterrows(), 1):
        frame = render_action(image, projection, poses[int(row.pose_id)], row[FORCE])
        title = action_title(row)
        images.append(frame)
        titles.append(title)
        compare_images([frame], [title], folder_top / f"{i:02d}.png")
    compare_images(images, titles, folder / f"top_{top_k}.png")


def diagnose(photo, step, part, output, train, data_dir, models, *, grid, debug, top_k, device):
    geometry = load_geometry(photo, step)
    output.mkdir(parents=True, exist_ok=True)
    adapters, unavailable = {}, []
    for model in models:
        try:
            spec = REGISTRY[model]
            adapters[model] = load_adapter(spec, device)
        except (KeyError, ValueError, OSError, ImportError) as error:
            unavailable.append(dict(Model=model, Reason=str(error)))
    pd.DataFrame(unavailable, columns=["Model", "Reason"]).to_csv(output / "unavailable_models.csv", index=False)
    if not adapters:
        raise ValueError(f"No usable models. See {output / 'unavailable_models.csv'}")
    trials = reference_trials(train, data_dir, part)
    geometry_comparison(output, geometry, trials)
    exact_comparison(trials, geometry, adapters, output, debug, data_dir)
    print(f"{part}: geometry alignment {geometry['alignment']}; exact simulation rows: {len(trials)}", flush=True)
    if debug:
        import cv2
        import shutil
        from .diagnostic_plots import save_bgr

        contour = geometry["image"].copy()
        cv2.polylines(contour, [geometry["pixels"].astype(np.int32)], True, (70, 255, 75), 2)
        for hole in photo_holes(geometry["image"]):
            cv2.polylines(contour, [hole], True, (255, 100, 220), 2)
        save_bgr(output / "contour.png", contour)
        save_bgr(output / "segmentation_mask.png", photo_mask(geometry["image"]))
    area = geometry["area"]
    metric = geometry["metric"]
    poses = list(generate_poses(metric, profile_contour=resample_contour(metric), grid=grid))
    if not poses:
        raise ValueError(f"{photo}: no suitable poses")
    table, batch = build_batch(poses, area, "engineered")
    table = project_candidates(table.join(batch.drop(columns=FORCE)), geometry["projection"])
    profiles = (merged_batch(poses, batch)
                if any(info["input_type"] == "merged" for _, info in adapters.values()) else None)
    stats = train_distribution(train)
    summaries, features = [], []
    for name, (adapter, info) in adapters.items():
        print(f"{part}: {name}, {len(table)} candidates", flush=True)
        model_batch = profiles if info["input_type"] == "merged" else batch
        rows, feature_rows = model_reports(output, name, adapter, info, geometry, poses, table,
                                          model_batch, batch, stats, debug, top_k, grid)
        summaries.extend(rows)
        features.append(feature_rows)
    pd.DataFrame(summaries).to_csv(output / "models_summary.csv", index=False)
    pd.concat(features, ignore_index=True).to_csv(output / "feature_comparison.csv", index=False)
    if debug:
        shutil.copyfile(output / next(iter(adapters)) / "geometry_debug.png", output / "geometry_debug.png")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs="+", default=[REFERENCE_PART_ID])
    parser.add_argument("--image", type=Path, help="Override the image for a single reference part")
    parser.add_argument("--step", type=Path, help="Override the STEP for a single reference part")
    parser.add_argument("--model", nargs="+", default=MODELS)
    parser.add_argument("--grid", choices=("dense", "legacy"), default="dense")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=DEBUG)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "inference_debug_raw_hold")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if len(args.part) != 1 and (args.image or args.step):
        parser.error("--image and --step are available for one reference part")

    from src.grasp_model_comparison import audit_dataset

    train, _ = audit_dataset(args.data_dir)
    for part in args.part:
        if Path(part).name != part or part in (".", ".."):
            parser.error("--part must be a dataset ID without path components")
        photo = args.image or ROOT / "data" / "photo" / f"{part}.jpg"
        step = args.step or ROOT / "data" / "cad" / f"{part}.step"
        diagnose(photo, step, part, args.output / part, train, args.data_dir, args.model,
                 grid=args.grid, debug=args.debug, top_k=args.top_k, device=args.device)


if __name__ == "__main__":
    main()
