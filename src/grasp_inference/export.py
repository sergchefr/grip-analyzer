"""Fit and publish an inference artifact separately from photo prediction."""

import argparse
import json
from pathlib import Path

from src.engineered_dataset import DATA_DIR
from .publish import publish_model
from .registry import CLASSIC_EXPORTS


def export(name, data_dir, threads):
    from src.grasp_model_comparison import audit_dataset, _fit, _select_parameters, _tune_tau

    required = ("dataset_merged.csv", "dataset_engineered.csv", "grasp_trials.csv")
    missing = [str(data_dir / file) for file in required if not (data_dir / file).is_file()]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)}. See docs/grasp_dataset.md; "
                         "regenerate engineered inputs with python -m src.engineered_dataset.")
    data, _ = audit_dataset(data_dir)
    expected = {f"part_{i:02d}" for i in range(1, 7)} | {f"part_{i:03d}" for i in range(7, 57)}
    if set(data.part_id) != expected:
        raise ValueError(f"Expected all 56 complete parts. Missing: {sorted(expected - set(data.part_id))}")
    model, weighted = CLASSIC_EXPORTS[name]
    overrides, oof, _ = _select_parameters(model, weighted, data, data.part_id, 42, threads, True)
    if {block.part_id.iloc[0] for block, _ in oof} != expected:
        raise ValueError("Threshold fitting requires held-out scores for all 56 parts.")
    threshold, _ = _tune_tau(oof, [step / 20 for step in range(1, 20)] + [.99])
    estimator, _, params, _ = _fit(model, weighted, data, 42, threads, overrides)
    policy = "min_force" if threshold is not None else "max_score"
    path = publish_model(
        name, policy=policy, threshold=threshold, estimator=estimator,
        training=dict(parameters=json.loads(params), parts=56, trials=len(data),
                      threshold_source="grouped_oof_seed_42"),
    )
    return path, policy, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CLASSIC_EXPORTS, default="rf_engineered")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        path, policy, threshold = export(args.model, args.data_dir, args.threads)
    except (ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    print(path, policy, threshold)


if __name__ == "__main__":
    main()
