"""Compare out-of-fold grasp scores after changing the training target."""

import json
from uuid import uuid4

import pandas as pd

from src import grasp_model_comparison as classic
from src.trial_dataset import part_folds


TARGETS = {"strict": "success", "raw_hold": "success_raw"}
CLASSIC_OVERRIDES = {
    "LogisticRegression": dict(C=.1, spline_knots=5),
    "CatBoost": dict(depth=6, l2_leaf_reg=8),
    "XGBoost": dict(max_depth=5, min_child_weight=5, subsample=.8, colsample_bytree=.8),
}


def build_raw_hold_dataset(data_dir):
    """Keep the engineered columns and restore the original success label."""
    data = pd.read_csv(data_dir / "dataset_engineered.csv")
    keys = classic.KEYS
    original = pd.read_csv(data_dir / "dataset_merged.csv", usecols=[*keys, "success"])
    pd.testing.assert_frame_equal(data[keys], original[keys])
    pd.testing.assert_series_equal(data.success_raw, original.success, check_names=False, check_dtype=False)
    if data.duplicated(keys).any() or not original.success.isin([0, 1]).all():
        raise ValueError("Expected unique trial keys and binary original hold labels")
    output = data_dir / "dataset_engineered_raw_hold.csv"
    temporary = output.with_suffix(f".{uuid4().hex}.tmp")
    data.assign(success=original.success).to_csv(temporary, index=False)
    temporary.replace(output)
    return output


def _policy_inputs(model, train, train_parts, seed, threads, overrides):
    inner = []
    for fit_ids, val_ids in part_folds(train_parts, seed):
        fit_data = train.loc[train.part_id.isin(fit_ids)]
        if fit_data.success.nunique() != 2:
            continue
        pipeline, *_ = classic._fit(model, False, fit_data, seed, threads, overrides)
        validation = train.loc[train.part_id.isin(val_ids)]
        for _, part in validation.groupby("part_id"):
            scores = pipeline.predict_proba(part[classic.FEATURES])[:, 1]
            inner.append((part, classic._policy_candidates(part, scores)))
    return inner


def train_classic(data, seed, threads, thresholds, report):
    """Train both labels with the previously selected settings on shared outer folds."""
    for model in classic.MODELS:
        fitted, predictions, actions = [], [], []
        for fold, (train_parts, test_parts) in enumerate(part_folds(data.part_id, seed), 1):
            strict_train = data.loc[data.part_id.isin(train_parts)]
            test = data.loc[data.part_id.isin(test_parts)]
            if model == "RandomForest":
                overrides, strict_inner, _ = classic._select_parameters(
                    model, False, strict_train, train_parts, seed, threads, True,
                )
            else:
                overrides, strict_inner = CLASSIC_OVERRIDES[model], None

            for name, column in TARGETS.items():
                train = strict_train.assign(success=strict_train[column])
                inner = strict_inner if name == "strict" else None
                if inner is None:
                    inner = _policy_inputs(model, train, train_parts, seed, threads, overrides)
                tau, _ = classic._tune_tau(inner, thresholds)
                pipe, fit_s, params, warning = classic._fit(model, False, train, seed, threads, overrides)
                fitted.append(dict(model=model, training_target=name, fold=fold, parameters=params,
                                   threshold=tau, fit_s=fit_s, convergence_warning=warning))
                for _, part in test.groupby("part_id"):
                    scores = pipe.predict_proba(part[classic.FEATURES])[:, 1]
                    candidates = classic._policy_candidates(part, scores)
                    chosen, _ = classic._choose(candidates, tau)
                    predictions.append(part[classic.KEYS].assign(fold=fold, model=model, score=scores,
                                                                 y_true=part[column], training_target=name))
                    actions.append(chosen[classic.KEYS].to_dict() | dict(model=model, training_target=name,
                                                                       rule="min_force"))
            print(f"{model}: фолд {fold}, параметры {json.dumps(overrides, sort_keys=True)}", flush=True)

        pd.DataFrame(fitted).to_csv(report / f"{model}_fits.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(report / f"{model}_predictions.csv", index=False)
        pd.DataFrame(actions).to_csv(report / f"{model}_actions.csv", index=False)


def compare_targets(predictions, actions, labels):
    """Evaluate every training target against both labels on identical trials and folds."""
    keys = classic.KEYS
    labels = labels[[*keys, *TARGETS.values()]]
    indices = ["training_target", "model", *keys]
    if predictions.duplicated(indices).any():
        raise ValueError("Duplicate out-of-fold predictions")
    predictions = predictions.merge(labels, on=keys, how="left", validate="many_to_one")
    if predictions[list(TARGETS.values())].isna().any().any():
        raise ValueError("Out-of-fold predictions do not match dataset trial keys")

    metrics, outcomes = [], []
    for model, runs in predictions.groupby("model"):
        strict, raw = (runs.loc[runs.training_target.eq(name)].set_index(keys).sort_index() for name in TARGETS)
        pd.testing.assert_index_equal(strict.index, raw.index)
        pd.testing.assert_series_equal(strict.fold, raw.fold)
        for name, column in TARGETS.items():
            trained = runs.loc[runs.training_target.eq(name)]
            if not trained.y_true.eq(trained[column]).all():
                raise ValueError(f"{model}: saved labels do not match {name}")
            chosen = actions.loc[actions.model.eq(model) & actions.training_target.eq(name)
                                 & actions.rule.eq("min_force"), keys]
            if chosen.part_id.duplicated().any() or set(chosen.part_id) != set(trained.part_id):
                raise ValueError(f"{model}: expected one action per held-out part")
            chosen = chosen.merge(labels, on=keys, how="left", validate="one_to_one")
            if chosen[list(TARGETS.values())].isna().any().any():
                raise ValueError(f"{model}: selected action missing from dataset")
            for evaluated, label in TARGETS.items():
                for part_id, part in trained.groupby("part_id"):
                    scores = classic._probability_metrics(part[label], part.score)
                    outcomes.append(dict(model=model, training_target=name, evaluation_target=evaluated,
                                         part_id=part_id, **scores))
                metrics.append(dict(model=model, training_target=name, evaluation_target=evaluated,
                                    successful_parts=int(chosen[label].sum()), parts=len(chosen)))

    groups = ["model", "training_target", "evaluation_target"]
    by_part = pd.DataFrame(outcomes)
    overview = (by_part.groupby(groups, as_index=False)[["AP", "LogLoss", "Brier"]].mean()
                .merge(pd.DataFrame(metrics), on=groups, validate="one_to_one"))
    metrics_columns = ["AP", "LogLoss", "Brier", "successful_parts"]
    paired = overview.set_index(["training_target", "model", "evaluation_target"])[metrics_columns]
    delta = paired.loc["raw_hold"].subtract(paired.loc["strict"]).reset_index()
    return overview, delta, by_part
