"""Publish models for the original hold label using the notebook reports."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.engineered_dataset import DATA_DIR
from .publish import publish_model, publish_torch_ensemble
from .registry import RAW_HOLD_CLASSICS, REGISTRY

ROOT = Path(__file__).resolve().parents[2]
CLASSIC_REPORT = ROOT / "reports/grasp_classic_raw_hold/20261220_180718_800224"
NEURAL_REPORT = ROOT / "reports/grasp_nn_raw_hold/20261220_180140_006250"


def export_classics(report, data_dir, models):
    from src.grasp_model_comparison import BASE_PARAMS, _fit, _policy_candidates, _tune_tau, audit_dataset
    from src.grasp_target_comparison import CLASSIC_OVERRIDES

    settings = json.loads((report / "settings.json").read_text(encoding="utf-8"))
    data, _ = audit_dataset(data_dir)
    if (len(data), data.part_id.nunique(), int(data.success_raw.sum())) != (
            settings["rows"], settings["parts"], settings["raw_hold"]):
        raise ValueError("Classic notebook dataset and local complete trials differ")
    keys = ["part_id", "run_id", "trial_id"]
    data = data.assign(success=data.success_raw)
    for name in models:
        family = RAW_HOLD_CLASSICS[name]
        fits = pd.read_csv(report / f"{family}_fits.csv").query("training_target == 'raw_hold'")
        if sorted(fits.fold) != list(range(1, 6)):
            raise ValueError(f"{family}: expected five fits for raw_hold")
        # Reuse the notebook settings. For RF, use its most frequent outer-fold settings.
        modes = fits.parameters.mode()
        if len(modes) != 1:
            raise ValueError(f"{family}: no unique most frequent configuration in the report")
        parameters = json.loads(modes.item())
        overrides = {key: value for key, value in parameters.items()
                     if key not in ("random_state", "n_jobs", "thread_count", "verbose", "allow_writing_files")
                     and BASE_PARAMS[family].get(key) != value}
        if family != "RandomForest" and overrides != CLASSIC_OVERRIDES[family]:
            raise ValueError(f"{family}: saved parameters differ from notebook configuration")
        predictions = pd.read_csv(report / f"{family}_predictions.csv").query("training_target == 'raw_hold'")
        trials = data.merge(predictions[keys + ["score", "y_true"]], on=keys, validate="one_to_one")
        if len(trials) != len(data) or len(predictions) != len(data) or not trials.success.eq(trials.y_true).all():
            raise ValueError(f"{family}: out-of-fold predictions do not match raw hold labels")
        blocks = [(block, _policy_candidates(block, block.score.to_numpy()))
                  for _, block in trials.groupby("part_id")]
        threshold, _ = _tune_tau(blocks, settings["thresholds"])
        print(f"{name}: fitting final inference artifact, OOF threshold {threshold}", flush=True)
        estimator, _, params, _ = _fit(family, False, data, settings["seed"], settings["threads"], overrides)
        path = publish_model(name, estimator=estimator, policy="min_force" if threshold is not None
                             else "max_score", threshold=threshold, training=dict(
                                 source=str(report), target="success_raw", parameters=json.loads(params),
                                 parts=settings["parts"], trials=len(data),
                                 threshold_source="notebook_grouped_oof_predictions"))
        print(path, flush=True)


def export_neural(report):
    import torch
    from src.grasp_nn.data import CHANNELS, SCALARS

    settings = json.loads((report / "settings.json").read_text(encoding="utf-8"))
    if settings["target"] != "success_raw" or settings["mode"] != "full" or not (report / "summary.csv").is_file():
        raise ValueError("Expected the completed raw-hold neural notebook run")
    folds = pd.read_csv(report / "folds.csv")
    if sorted(folds.fold.unique()) != list(range(1, 6)):
        raise ValueError("Expected five outer folds")
    for name, stem in (("mlp_merged_raw_hold", "mlp"), ("cnn1d_merged_raw_hold", "joint_cnn"),
                       ("siamese_merged_raw_hold", "siamese_cnn")):
        members = []
        for fold in range(1, 6):
            checkpoint = torch.load(report / "checkpoints" / f"{stem}_{fold}_outer.pt",
                                    weights_only=True, map_location="cpu")
            if (checkpoint["model"] != REGISTRY[name].architecture or checkpoint["channels"] != list(CHANNELS)
                    or checkpoint["scalars"] != list(SCALARS) or checkpoint["lower_normal_y_sign"] != -1
                    or checkpoint["positions_mm"] != list(range(-12, 13))):
                raise ValueError(f"{name}: incompatible notebook checkpoint for fold {fold}")
            members.append(dict(weights=checkpoint["weights"], preprocessor=checkpoint["preprocessor"],
                                model_kwargs=dict(dropout=checkpoint["dropout"])))
        path = publish_torch_ensemble(name, members, training=dict(
            source=str(report), target="success_raw", outer_folds=list(range(1, 6)),
            aggregation="mean_positive_score", thresholds="member thresholds are not ensemble thresholds"))
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classic-report", type=Path, default=CLASSIC_REPORT)
    parser.add_argument("--neural-report", type=Path, default=NEURAL_REPORT)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--classic", nargs="+", choices=RAW_HOLD_CLASSICS,
                        help="Fit final deployment artifacts using the saved classic report")
    parser.add_argument("--neural", action="store_true", help="Package existing neural checkpoint weights")
    args = parser.parse_args()
    if not (args.classic or args.neural):
        parser.error("Select --neural or --classic MODEL [MODEL ...]")
    if args.neural:
        export_neural(args.neural_report)
    if args.classic:
        export_classics(args.classic_report, args.data_dir, args.classic)


if __name__ == "__main__":
    main()
