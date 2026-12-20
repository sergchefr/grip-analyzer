"""Grouped grasp classification, policy evaluation and learning diagnostics."""

import json
import warnings
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import engineered_dataset as migration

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
    "ExtraTrees": ExtraTreesClassifier,
    "CatBoost": CatBoostClassifier,
    "XGBoost": XGBClassifier,
}
BASE_PARAMS = {
    "LogisticRegression": dict(C=1, max_iter=3000),
    "RandomForest": dict(n_estimators=300, min_samples_leaf=2, max_features="sqrt"),
    "ExtraTrees": dict(n_estimators=300, min_samples_leaf=2, max_features="sqrt"),
    "CatBoost": dict(iterations=300, depth=5, learning_rate=.05, loss_function="Logloss"),
    "XGBoost": dict(n_estimators=300, max_depth=4, learning_rate=.05, objective="binary:logistic"),
}
COMPLEXITY = {
    "LogisticRegression": ("C", [.001, .01, .1, 1, 10, 100]),
    "RandomForest": ("max_depth", [2, 4, 8, 16, None]),
    "ExtraTrees": ("max_depth", [2, 4, 8, 16, None]),
}
METRICS = ["AP", "LogLoss", "Brier"]


def audit_dataset(data_dir, batch):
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
    data = data.loc[data.run_id.str.split("/").str[0].eq(batch)].reset_index(drop=True)
    assert len(data) == 12096 and data.part_id.nunique() == 6
    assert data[[*POSE, FORCE]].notna().all().all() and data[FORCE].gt(0).all()
    assert not data.duplicated(["part_id", *POSE, FORCE]).any()
    assert data.groupby(["part_id", *POSE])[FORCE].size().eq(14).all()
    assert data.groupby("part_id")[FORCE].nunique().eq(14).all()
    assert data.groupby("part_id").size().eq(2016).all()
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
    empty = train[FEATURES].columns[train[FEATURES].isna().all()].tolist()
    if empty:
        raise ValueError(f"Training features entirely missing: {empty}")
    if model in ("RandomForest", "ExtraTrees", "XGBoost"):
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
    steps = [SimpleImputer(strategy="median")]
    if model == "LogisticRegression":
        steps.append(StandardScaler())
    estimator = MODELS[model](**params)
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


def _ranking(features, mode="score"):
    order = ["score", FORCE] if mode == "score" else [FORCE, "score"]
    return features.sort_values(
        [*order, *POSE, "trial_id"],
        ascending=([False, True] if mode == "score" else [True, False]) + [True] * 4,
    )


def _policy_candidates(test, score):
    frame = test[CANDIDATE].assign(score=score)
    return _ranking(frame), _ranking(frame, "force")


def _choose(candidates, tau):
    ranking, by_force = candidates
    if tau is not None:
        eligible = by_force.loc[by_force.score.ge(tau)]
        if not eligible.empty:
            return eligible.iloc[0], False
    return ranking.iloc[0], True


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


def run_variant(data, model, weighted, seed, threads, thresholds, iteration_points):
    """Fit each of the 62 unique training subsets and reuse its predictions."""
    meta = dict(model=model, weighted=weighted, variant=f"{model} {'balanced' if weighted else 'plain'}")
    parts = sorted(data.part_id.unique())
    folds = {}
    for n, (train_idx, test_idx) in enumerate(LeaveOneGroupOut().split(data, groups=data.part_id), 1):
        train_parts = tuple(sorted(data.iloc[train_idx].part_id.unique()))
        test_part, = data.iloc[test_idx].part_id.unique()
        assert test_part not in train_parts and len(train_parts) == 5
        folds[test_part] = (n, train_parts)

    learning, complexity, fits, metrics, predictions, actions = [], [], [], [], [], []
    inner_scores = {}
    for size in range(1, len(parts)):
        for subset in combinations(parts, size):
            train = data.loc[data.part_id.isin(subset)]
            pipe, fit_s, params, warning = _fit(model, weighted, train, seed, threads)
            fits.append(meta | dict(train_parts=",".join(subset), fit_s=fit_s,
                                    parameters=params, convergence_warning=warning))
            train_score = pipe.predict_proba(train[FEATURES])[:, 1]
            for other in (part for part in parts if part not in subset):
                test = data.loc[data.part_id.eq(other)]
                start = perf_counter()
                score = pipe.predict_proba(test[FEATURES])[:, 1]
                predict_s = perf_counter() - start
                if size == 4:
                    inner_scores[subset, other] = score
                if size != 5:
                    learning.append(meta | _curve_row(train, test, train_score, score)
                                    | dict(train_part_count=size))
                    continue
                fold, expected = folds[other]
                assert subset == expected
                inner = []
                for held_out in subset:
                    combination = tuple(part for part in subset if part != held_out)
                    block = data.loc[data.part_id.eq(held_out)]
                    inner.append((block, _policy_candidates(block, inner_scores[combination, held_out])))
                tau, tau_reason = _tune_tau(inner, thresholds)
                candidates = _policy_candidates(test, score)
                primary, fallback = _choose(candidates, tau)
                control = candidates[0].iloc[0]
                for rule, chosen, used_fallback in (("max_score", control, False),
                                                    ("min_force", primary, fallback)):
                    actions.append(
                        meta | dict(fold=fold, rule=rule, tau=tau, fallback=used_fallback,
                                    fallback_reason=(tau_reason or "no_candidate_above_tau") if used_fallback else "")
                        | chosen.to_dict() | _evaluate_action(test, chosen)
                    )
                ranked = candidates[0].assign(rank=np.arange(1, len(test) + 1))
                prediction = ranked.join(test[AUDIT]).rename(columns={"success": "y_true"})
                predictions.append(prediction.assign(**meta, fold=fold, tau=tau,
                                                     label_at_05=prediction.score.ge(.5).astype(int)))
                train_metrics = _probability_metrics(train.success, train_score)
                metrics.append(meta | dict(fold=fold, part_id=other, train_rows=len(train), test_rows=len(test),
                                           train_prevalence=train.success.mean(), test_prevalence=test.success.mean(),
                                           parameters=params, convergence_warning=warning, fit_s=fit_s, predict_s=predict_s)
                               | {f"train_{k}": v for k, v in train_metrics.items()}
                               | _external_metrics(test, score))
                curve = _curve_row(train, test, train_score, score)
                learning.append(meta | curve | dict(train_part_count=size))
                complexity.extend(_complexity(model, weighted, train, test, pipe, curve, params, warning,
                                              seed, threads, iteration_points, meta))
    assert len(fits) == 62
    return {"fits": pd.DataFrame(fits), "learning": pd.DataFrame(learning),
            "complexity": pd.DataFrame(complexity), "fold_metrics": pd.DataFrame(metrics),
            "predictions": pd.concat(predictions, ignore_index=True), "actions": pd.DataFrame(actions)}


def _complexity(model, weighted, train, test, base, curve, params, warning, seed, threads, iterations, meta):
    rows = []
    if model in COMPLEXITY:
        param, values = COMPLEXITY[model]
        for index, value in enumerate(values):
            if BASE_PARAMS[model].get(param) == value:
                row, fitted, settings, message = curve, base, params, warning
            else:
                fitted, _, settings, message = _fit(model, weighted, train, seed, threads, {param: value})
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
    assert predictions.groupby(["variant", "part_id"]).size().eq(2016).all()
    assert predictions.score.between(0, 1).all()
    assert predictions[KEYS].merge(data[KEYS], on=KEYS, how="left", indicator=True)._merge.eq("both").all()
    assert actions.groupby(["variant", "rule"]).part_id.nunique().eq(6).all()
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
    learning = report["learning"].groupby(["variant", "train_part_count", "test_part"])[
        ["train_AP", "test_AP", "AP_gap"]
    ].mean().groupby(level=[0, 1]).mean()
    summary = summary.join(selections.xs("min_force", level="rule"))
    summary = summary.join(learning.xs(5, level="train_part_count"))
    summary["test_AP_delta_4_to_5"] = (learning.xs(5, level="train_part_count").test_AP
                                      - learning.xs(4, level="train_part_count").test_AP)
    pooled = pd.DataFrame.from_dict({
        variant: _probability_metrics(block.y_true, block.score)
        for variant, block in predictions.groupby("variant")
    }, orient="index").add_prefix("pooled_")
    summary = summary.join(pooled)
    summary["curve_reading_ru"] = [
        ("AP на новых формах растёт" if delta > .005 else
         "AP на новых формах снижается" if delta < -.005 else "AP на новых формах близка к плато")
        for delta in summary["test_AP_delta_4_to_5"]
    ]
    report["comparison"] = summary.sort_values(["successes", "excess_pct", "AP_mean"],
                                               ascending=[False, True, False]).reset_index()
    report["policy_summary"] = selections.reset_index()
    baseline = []
    for part, test in data.groupby("part_id"):
        probability = data.loc[data.part_id.ne(part), "success"].mean()
        baseline.append(dict(part_id=part, train_probability=probability,
                             random_expected_success=test.success.mean(),
                             **_probability_metrics(test.success, np.full(len(test), probability))))
    report["baselines"] = pd.DataFrame(baseline)
    return report
