"""Grouped grasp classification, policy evaluation and learning diagnostics."""

import json
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from src import engineered_dataset as migration
from src.grasp_policy import choose as _choose, ranking as _ranking
from src.trial_dataset import complete_run_trials, load_trial_dataset, part_folds

FEATURES = migration.FEATURE_COLUMNS
KEYS = migration.KEY_COLUMNS
POSE = migration.POSE_COLUMNS
FORCE = "force_n_per_jaw"
MEASURES = ["rotation_closing_deg", "rotation_lift_hold_max_deg", "sag_total_mm"]
CANDIDATE = [*KEYS, *POSE, FORCE]
AUDIT = ["success_raw", "success", "reason", *MEASURES]
MODELS = {
    "LogisticRegression": LogisticRegression,
    "RandomForest": RandomForestClassifier,
    "CatBoost": CatBoostClassifier,
    "XGBoost": XGBClassifier,
}
BASE_PARAMS = {
    "LogisticRegression": dict(C=1, max_iter=3000),
    "RandomForest": dict(n_estimators=300, min_samples_leaf=2, max_features="sqrt"),
    "CatBoost": dict(iterations=300, depth=5, learning_rate=.05, loss_function="Logloss"),
    "XGBoost": dict(n_estimators=300, max_depth=4, learning_rate=.05, objective="binary:logistic"),
}
TUNING_CANDIDATES = {
    "LogisticRegression": ({}, dict(C=.01), dict(C=.1, spline_knots=5)),
    "RandomForest": ({}, dict(max_depth=16, min_samples_leaf=10),
                     dict(max_depth=10, min_samples_leaf=20)),
    "CatBoost": ({}, dict(depth=4, l2_leaf_reg=10), dict(depth=6, l2_leaf_reg=8)),
    "XGBoost": ({}, dict(max_depth=3, min_child_weight=5, reg_lambda=5),
                dict(max_depth=5, min_child_weight=5, subsample=.8, colsample_bytree=.8)),
}
COMPLEXITY = {
    "LogisticRegression": ("C", [.001, .01, .1, 1, 10, 100]),
    "RandomForest": ("max_depth", [2, 4, 8, 16, None]),
}
METRICS = ["AP", "LogLoss", "Brier"]
HISTORICAL_PARTS = {f"part_{number:02d}" for number in range(1, 7)}


def audit_dataset(data_dir, batches=None):
    limits = dict(closing=migration.max_rotation_closing_deg,
                  lift_hold=migration.max_rotation_lift_hold_deg,
                  sag=migration.max_sag_mm, shift=migration.max_shift_closing_xy_mm)
    if limits != dict(closing=10, lift_hold=3, sag=1, shift=None):
        raise ValueError(f"Expected limits 10° / 3° / 1 mm, got {limits}")
    raw = pd.read_csv(data_dir / "dataset_merged.csv", usecols=[*KEYS, "success", *MEASURES])
    data = pd.read_csv(data_dir / "dataset_engineered.csv")
    labels, _ = migration.relabel_success(raw, **limits)
    pd.testing.assert_frame_equal(data[KEYS], raw[KEYS])
    pd.testing.assert_frame_equal(data[labels.columns], labels, check_dtype=False)
    assert data["success"].le(data["success_raw"]).all()
    assert not data[KEYS].duplicated().any()
    assert not (set(FEATURES) & set(KEYS + POSE + AUDIT))
    assert data[FEATURES].shape[1] == len(set(FEATURES)) == 38
    print(f"Полный файл: {len(data):,} опытов, {data.success_raw.sum()} удержаний, "
          f"{data.success.sum()} успехов")
    trials = load_trial_dataset(data_dir / "grasp_trials.csv")
    if batches is not None:
        batches = [batches] if isinstance(batches, str) else list(batches)
        unknown = set(batches) - set(trials.batch_id)
        if unknown:
            raise ValueError(f"Unknown batches: {sorted(unknown)}")
        trials = trials.loc[trials.batch_id.isin(batches)]
    keys, incomplete = complete_run_trials(trials)
    if incomplete:
        print(f"Неполные серии сохранены в CSV и пропущены при оценке: {', '.join(incomplete)}")
    data = keys.merge(data, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not data.pop("_merge").eq("both").all():
        raise ValueError("Rebuild merged and engineered for all complete simulation runs")
    if data.part_id.nunique() < 3 or not data[[*POSE, FORCE]].notna().all().all() or not data[FORCE].gt(0).all():
        raise ValueError("Evaluation needs at least three parts, valid poses and positive forces")
    poses = data.groupby(["part_id", *POSE]).success.max().groupby(level=0).sum()
    balance = data.groupby("part_id").success.agg(trials="size", successes="sum", rate="mean")
    balance["failures"] = balance.trials - balance.successes
    balance["successful_poses"] = poses
    return data, balance


def _fit(model, weighted, train, seed, threads, overrides=None):
    params = BASE_PARAMS[model] | dict(random_state=seed) | (overrides or {})
    y = train.success
    if y.nunique() != 2:
        raise ValueError(f"Training set needs both classes: {train.part_id.unique()}")
    if model in ("RandomForest", "XGBoost"):
        params["n_jobs"] = threads
    if model == "CatBoost":
        params.update(thread_count=threads, verbose=False, allow_writing_files=False)
    if weighted:
        if model == "XGBoost":
            params["scale_pos_weight"] = float(y.eq(0).sum() / y.eq(1).sum())
        elif model == "CatBoost":
            params["auto_class_weights"] = "Balanced"
        else:
            params["class_weight"] = "balanced_subsample" if model == "RandomForest" else "balanced"
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    estimator_params = params.copy()
    if model == "LogisticRegression":
        knots = estimator_params.pop("spline_knots", None)
        if knots:
            steps.append(SplineTransformer(n_knots=knots, degree=2, include_bias=False))
        steps.append(StandardScaler())
    estimator = MODELS[model](**estimator_params)
    pipe = make_pipeline(*steps, estimator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        pipe.fit(train[FEATURES], y)
        elapsed = perf_counter() - start
    messages = " | ".join(str(item.message) for item in caught
                          if issubclass(item.category, ConvergenceWarning))
    return pipe, elapsed, json.dumps(params, sort_keys=True), messages


def _probability_metrics(y, score):
    return {
        "AP": average_precision_score(y, score) if y.nunique() == 2 else np.nan,
        "LogLoss": log_loss(y, score, labels=[0, 1]),
        "Brier": brier_score_loss(y, score),
    }


def _macro_train(train, score):
    frame = train[["part_id", "success"]].assign(score=score)
    return pd.DataFrame([_probability_metrics(part.success, part.score)
                         for _, part in frame.groupby("part_id")]).mean().to_dict()


def _policy_candidates(test, score):
    frame = test[CANDIDATE].assign(score=score)
    return _ranking(frame), _ranking(frame, "force")


def _evaluate_action(test, choice):
    trial = test.loc[choice.name]
    minimum = test.loc[test.success.eq(1), FORCE].min()
    reason = ""
    if not trial.success:
        if not trial.success_raw:
            reason = trial.reason
        else:
            values = [abs(trial[MEASURES[0]]), abs(trial[MEASURES[1]]), max(0, trial[MEASURES[2]])
                      if pd.notna(trial[MEASURES[2]]) else np.nan]
            failures = [name for name, value, limit in zip(MEASURES, values, (10, 3, 1))
                        if pd.isna(value) or value > limit]
            reason = ", ".join(failures)
    return dict(success=int(trial.success), F_min_n=minimum, failure_reason=reason,
                excess_pct=100 * (choice[FORCE] - minimum) / minimum if trial.success else np.nan)


def _tune_tau(inner, thresholds):
    scores = []
    for tau in thresholds:
        evaluated = [_evaluate_action(part, _choose(candidates, tau)[0])
                     for part, candidates in inner]
        successes = sum(item["success"] for item in evaluated)
        excess = [item["excess_pct"] for item in evaluated if item["success"]]
        scores.append((successes, -np.mean(excess) if excess else -np.inf, tau))
    successes, _, tau = max(scores)
    return (tau, "") if successes else (None, "no_inner_success")


def _external_metrics(test, score):
    y = test.success
    hard = score >= .5
    tn, fp, fn, tp = confusion_matrix(y, hard, labels=[0, 1]).ravel()
    ranked = test.loc[_ranking(test[CANDIDATE].assign(score=score)).index, "success"]
    return {
        **_probability_metrics(y, score),
        "ROC_AUC": roc_auc_score(y, score) if y.nunique() == 2 else np.nan,
        "undefined_reason": "" if y.nunique() == 2 else "test_has_one_class",
        "Precision": precision_score(y, hard, zero_division=0),
        "Recall": recall_score(y, hard, zero_division=0),
        "F1": fbeta_score(y, hard, beta=1, zero_division=0),
        "F0_5": fbeta_score(y, hard, beta=.5, zero_division=0),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "predicted_positive": int(hard.sum()),
        **{f"Precision_at_{k}": ranked.iloc[:k].mean() for k in (1, 5, 10)},
        **{f"Hit_at_{k}": int(ranked.iloc[:k].any()) for k in (5, 10)},
    }


def _curve_row(train, test, train_score, test_score):
    metrics_train = _macro_train(train, train_score)
    metrics_test = _probability_metrics(test.success, test_score)
    return dict(
        train_parts=",".join(sorted(train.part_id.unique())),
        test_part=test.part_id.iloc[0], train_rows=len(train), test_rows=len(test),
        train_positive=int(train.success.sum()), test_positive=int(test.success.sum()),
        train_prevalence=train.groupby("part_id").success.mean().mean(),
        test_prevalence=test.success.mean(),
        **{f"train_{key}": val for key, val in metrics_train.items()},
        **{f"test_{key}": val for key, val in metrics_test.items()},
        AP_gap=metrics_train["AP"] - metrics_test["AP"],
        LogLoss_gap=metrics_train["LogLoss"] - metrics_test["LogLoss"],
    )


def _select_parameters(model, weighted, train, train_parts, seed, threads, tune):
    partitions = []
    for fit_ids, validation_ids in part_folds(train_parts, seed):
        fit_data = train.loc[train.part_id.isin(fit_ids)]
        if fit_data.success.nunique() == 2:
            partitions.append((fit_data, train.loc[train.part_id.isin(validation_ids)]))
    if not partitions:
        return {}, [], []

    candidates = TUNING_CANDIDATES[model] if tune else ({},)
    evaluations, best_key = [], (-np.inf, -np.inf)
    for overrides in candidates:
        predictions, metrics = [], []
        for fit_data, validation in partitions:
            pipe, *_ = _fit(model, weighted, fit_data, seed, threads, overrides)
            scores = pd.Series(pipe.predict_proba(validation[FEATURES])[:, 1], index=validation.index)
            for _, block in validation.groupby("part_id"):
                score = scores.loc[block.index].to_numpy()
                predictions.append((block, score))
                metrics.append(_probability_metrics(block.success, score))
        mean = pd.DataFrame(metrics).mean()
        key = (mean.AP if pd.notna(mean.AP) else -np.inf, -mean.LogLoss)
        evaluations.append(dict(parameters=json.dumps(BASE_PARAMS[model] | overrides, sort_keys=True),
                                validation_AP=mean.AP, validation_LogLoss=mean.LogLoss))
        if key > best_key:
            best_key = key
            selected = overrides
            selected_index = len(evaluations) - 1
            inner = predictions

    for index, row in enumerate(evaluations):
        row["selected"] = index == selected_index
    policy_predictions = [(block, _policy_candidates(block, score)) for block, score in inner]
    return selected, policy_predictions, evaluations


def run_variant(data, model, weighted, seed, threads, thresholds, iteration_points, *, tune=True):
    """Evaluate entire held-out parts with bounded outer and inner splits."""
    meta = dict(model=model, weighted=weighted, variant=f"{model} {'balanced' if weighted else 'plain'}")
    folds = list(part_folds(data.part_id, seed))
    smallest_train = min(len(train) for train, _ in folds)
    sizes = sorted({1, smallest_train // 2, smallest_train - 1} - {0})
    learning, complexity, fits, metrics, predictions, actions, tuning = [], [], [], [], [], [], []

    for fold, (train_parts, test_parts) in enumerate(folds, 1):
        train = data.loc[data.part_id.isin(train_parts)]
        test = data.loc[data.part_id.isin(test_parts)]
        overrides, inner, evaluations = _select_parameters(model, weighted, train, train_parts, seed, threads, tune)
        tuning.extend(meta | dict(fold=fold) | row for row in evaluations)
        pipe, fit_s, params, warning = _fit(model, weighted, train, seed, threads, overrides)
        fits.append(meta | dict(fold=fold, train_parts=",".join(train_parts), fit_s=fit_s,
                                parameters=params, convergence_warning=warning))
        train_score = pipe.predict_proba(train[FEATURES])[:, 1]
        train_metrics = _probability_metrics(train.success, train_score)
        tau, tau_reason = _tune_tau(inner, thresholds) if inner else (None, "no_inner_fits")

        learning_models = []
        shuffled = np.random.default_rng(seed + fold).permutation(train_parts)
        for size in sizes:
            subset = train.loc[train.part_id.isin(shuffled[:size])]
            if subset.success.nunique() == 2:
                small, *_ = _fit(model, weighted, subset, seed, threads, overrides)
                learning_models.append((subset, small, small.predict_proba(subset[FEATURES])[:, 1]))

        for part, block in test.groupby("part_id"):
            start = perf_counter()
            score = pipe.predict_proba(block[FEATURES])[:, 1]
            predict_s = perf_counter() - start
            candidates = _policy_candidates(block, score)
            primary, fallback = _choose(candidates, tau)
            for rule, chosen, used_fallback in (("max_score", candidates[0].iloc[0], False),
                                                ("min_force", primary, fallback)):
                actions.append(
                    meta | dict(fold=fold, rule=rule, tau=tau, fallback=used_fallback,
                                fallback_reason=(tau_reason or "no_candidate_above_tau") if used_fallback else "")
                    | chosen.to_dict() | _evaluate_action(block, chosen)
                )
            ranked = candidates[0].assign(rank=np.arange(1, len(block) + 1))
            prediction = ranked.join(block[AUDIT]).rename(columns={"success": "y_true"})
            predictions.append(prediction.assign(**meta, fold=fold, tau=tau,
                                                 label_at_05=prediction.score.ge(.5).astype(int)))
            metrics.append(meta | dict(fold=fold, part_id=part, train_rows=len(train), test_rows=len(block),
                                       train_prevalence=train.success.mean(), test_prevalence=block.success.mean(),
                                       parameters=params, convergence_warning=warning, fit_s=fit_s, predict_s=predict_s)
                           | {f"train_{k}": v for k, v in train_metrics.items()}
                           | _external_metrics(block, score))
            curve = _curve_row(train, block, train_score, score)
            learning.append(meta | curve | dict(train_part_count=len(train_parts), full_train=True))
            for subset, small, small_train_score in learning_models:
                small_score = small.predict_proba(block[FEATURES])[:, 1]
                learning.append(meta | _curve_row(subset, block, small_train_score, small_score)
                                | dict(train_part_count=subset.part_id.nunique(), full_train=False))

        if iteration_points:
            # Complexity diagnostics use one fixed illustrative part.
            demo = test.loc[test.part_id.eq("part_01")]
            if not demo.empty:
                curve = _curve_row(train, demo, train_score, pipe.predict_proba(demo[FEATURES])[:, 1])
                complexity.extend(_complexity(model, weighted, train, demo, pipe, curve, params, warning,
                                              seed, threads, iteration_points, meta, overrides))

    return {"fits": pd.DataFrame(fits), "learning": pd.DataFrame(learning),
            "complexity": pd.DataFrame(complexity), "fold_metrics": pd.DataFrame(metrics),
            "predictions": pd.concat(predictions, ignore_index=True), "actions": pd.DataFrame(actions),
            "tuning": pd.DataFrame(tuning)}


def _complexity(model, weighted, train, test, base, curve, params, warning, seed, threads, iterations, meta, overrides):
    rows = []
    if model in COMPLEXITY:
        param, values = COMPLEXITY[model]
        for index, value in enumerate(values):
            if (BASE_PARAMS[model] | overrides).get(param) == value:
                row, fitted, settings, message = curve, base, params, warning
            else:
                settings_override = overrides | {param: value}
                fitted, _, settings, message = _fit(model, weighted, train, seed, threads, settings_override)
                row = _curve_row(train, test, fitted.predict_proba(train[FEATURES])[:, 1],
                                 fitted.predict_proba(test[FEATURES])[:, 1])
            n_iter = fitted[-1].n_iter_.max() if model == "LogisticRegression" else np.nan
            x = value if model == "LogisticRegression" else index
            rows.append(meta | row | dict(axis=param, point=x, setting=str(value), n_iter=n_iter,
                                          parameters=settings, convergence_warning=message))
    else:
        x_train, x_test = base[:-1].transform(train[FEATURES]), base[:-1].transform(test[FEATURES])
        argument = (lambda t: {"ntree_end": t}) if model == "CatBoost" else (lambda t: {"iteration_range": (0, t)})
        for t in iterations:
            row = _curve_row(train, test, base[-1].predict_proba(x_train, **argument(t))[:, 1],
                             base[-1].predict_proba(x_test, **argument(t))[:, 1])
            rows.append(meta | row | dict(axis="iterations", point=t, setting=str(t),
                                          parameters=params, convergence_warning=warning))
    return rows


def combine_reports(data, variants):
    report = {name: pd.concat([variant[name] for variant in variants], ignore_index=True)
              for name in variants[0]}
    predictions, actions = report["predictions"], report["actions"]
    assert not predictions.duplicated(["variant", *KEYS]).any()
    assert predictions.groupby("variant").size().eq(len(data)).all()
    assert predictions.score.between(0, 1).all()
    assert predictions[KEYS].merge(data[KEYS], on=KEYS, how="left", indicator=True)._merge.eq("both").all()
    assert actions.groupby(["variant", "rule"]).part_id.nunique().eq(data.part_id.nunique()).all()
    assert actions.groupby(["variant", "rule", "part_id"]).size().eq(1).all()
    folds = report["fold_metrics"]
    metrics = ["AP", "Precision_at_5", "LogLoss", "Brier", "fit_s", "predict_s"]
    summary = folds.groupby("variant")[metrics].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    score_columns = [*METRICS, "ROC_AUC", "Precision", "Recall", "F1", "F0_5",
                     "Precision_at_1", "Precision_at_5", "Precision_at_10", "Hit_at_5", "Hit_at_10",
                     "fit_s", "predict_s"]
    fold_summary = folds.groupby("variant")[score_columns].agg(["mean", "std"])
    fold_summary.columns = [f"{name}_{stat}" for name, stat in fold_summary.columns]
    report["fold_summary"] = fold_summary.reset_index()
    selections = actions.groupby(["variant", "rule"]).agg(
        successes=("success", "sum"), excess_pct=("excess_pct", "mean"),
        mean_force_n=(FORCE, "mean"), fallbacks=("fallback", "sum"),
    )
    summary = summary.join(selections.xs("min_force", level="rule"))
    learning = report["learning"]
    summary = summary.join(learning.loc[learning.full_train].groupby("variant")[
        ["train_AP", "test_AP", "AP_gap"]
    ].mean())
    pooled = pd.DataFrame.from_dict({
        variant: _probability_metrics(block.y_true, block.score)
        for variant, block in predictions.groupby("variant")
    }, orient="index").add_prefix("pooled_")
    summary = summary.join(pooled)
    report["comparison"] = summary.sort_values(["successes", "excess_pct", "AP_mean"],
                                               ascending=[False, True, False]).reset_index()
    report["policy_summary"] = selections.reset_index()
    cohorts = actions.assign(cohort=np.where(actions.part_id.isin(HISTORICAL_PARTS),
                                             "historical_parts", "new_parts"))
    report["policy_by_cohort"] = cohorts.groupby(["variant", "rule", "cohort"], as_index=False).agg(
        parts=("part_id", "size"), successes=("success", "sum"),
        success_rate=("success", "mean"), excess_pct=("excess_pct", "mean"),
    )
    baseline = []
    for row in folds.drop_duplicates("part_id").itertuples():
        test = data.loc[data.part_id.eq(row.part_id)]
        probability = row.train_prevalence
        baseline.append(dict(part_id=row.part_id, train_probability=probability,
                             random_expected_success=test.success.mean(),
                             **_probability_metrics(test.success, np.full(len(test), probability))))
    report["baselines"] = pd.DataFrame(baseline)
    return report
