"""Use the classical ranking and force policies for neural out-of-fold scores."""

import numpy as np
import pandas as pd

from src import grasp_model_comparison as classic
from .data import KEY_DTYPES, KEYS, POSE, keyed

THRESHOLDS = [value / 100 for value in range(5, 100, 5)] + [.99]
RANK_METRICS = ["AP", "LogLoss", "Brier", "Precision_at_5", "Hit_at_1", "Hit_at_5", "Hit_at_10"]


def load_reference(path):
    if path is None:
        return None
    columns = [*classic.CANDIDATE, "y_true", "score", "fold", "variant"]
    return pd.read_csv(path, usecols=columns, dtype=KEY_DTYPES, float_precision="round_trip")


def blocks(meta, scores):
    for _, part in meta.assign(score=np.asarray(scores, dtype=np.float64)).groupby("part_id"):
        yield part, part.score.to_numpy()


def evaluate_fold(meta, scores, model, fold, tau, tau_reason):
    predictions, actions, metrics = [], [], []
    tag = dict(model=model, fold=fold)
    for part, score in blocks(meta, scores):
        candidates = classic._policy_candidates(part, score)
        ranked = candidates[0].assign(rank=np.arange(1, len(part) + 1))
        predictions.append(ranked.join(part[classic.AUDIT]).rename(columns={"success": "y_true"})
                           .assign(**tag, tau=tau, label_at_05=ranked.score.ge(.5).astype(int)))
        for rule, chosen, fallback in [
                ("max_score", ranked.iloc[0].drop("rank"), False),
                ("min_force", *classic._choose(candidates, tau))]:
            actions.append(tag | dict(rule=rule, tau=tau, fallback=fallback,
                                      fallback_reason=(tau_reason or "no_candidate_above_tau")
                                      if fallback else "")
                           | chosen.to_dict() | classic._evaluate_action(part, chosen))
        values = classic._external_metrics(part, score)
        metrics.append(tag | dict(part_id=part.part_id.iloc[0], prevalence=part.success.mean(),
                                  Hit_at_1=int(values["Precision_at_1"]))
                       | {metric: values[metric] for metric in RANK_METRICS if metric in values})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(actions), pd.DataFrame(metrics)


def summary(metrics, actions, resources=None):
    ranking = metrics.groupby("model")[RANK_METRICS].agg(["mean", "std"])
    ranking.columns = ["_".join(column) for column in ranking.columns]
    policies = actions.groupby(["model", "rule"]).agg(
        successes=("success", "sum"), parts=("part_id", "size"),
        chosen_force_mean_n=(classic.FORCE, "mean"), excess_success_mean_pct=("excess_pct", "mean"),
        fallback_count=("fallback", "sum"),
    ).reset_index()
    result = policies.merge(ranking, on="model")
    if resources is not None:
        result = result.merge(resources, on="model", how="left")
    return result.sort_values(["successes", "excess_success_mean_pct"], ascending=[False, True])


def compare_reference(reference, directory, predictions, actions, network_summary, output):
    if reference is None:
        return "Справочно: CatBoost plain AP 0,365 и Precision@5 54,6%. RandomForest plain min_force: 32/56, превышение 188,4%."
    actions_path = directory / "actions.csv"
    if not actions_path.is_file():
        return "В исходном отчёте отсутствует actions.csv. Внешние фолды взяты из predictions.csv."
    reference_actions = pd.read_csv(actions_path, dtype=KEY_DTYPES)
    base = keyed(predictions.loc[predictions.model.eq("MLP")], "MLP")
    classic_metrics, classic_actions, skipped = [], [], []
    for variant, frame in reference.groupby("variant"):
        aligned = keyed(frame, str(variant))
        if len(aligned) != len(base) or len(base.index.difference(aligned.index)):
            skipped.append(str(variant))
            continue
        columns = ["fold", "y_true", *POSE, classic.FORCE]
        if not np.allclose(base[columns], aligned.reindex(base.index)[columns], rtol=1e-10, atol=1e-10):
            skipped.append(str(variant))
            continue
        variant_actions = reference_actions.loc[reference_actions.variant.eq(variant)].copy()
        if (variant_actions.duplicated(["part_id", "rule"]).any()
                or set(variant_actions.rule) != {"max_score", "min_force"}
                or len(variant_actions) != 2 * len(base.groupby(level="part_id"))):
            skipped.append(str(variant))
            continue
        choices = variant_actions.merge(base.reset_index()[[*KEYS, "fold", "y_true"]],
                                        on=KEYS, how="left", suffixes=("", "_source"))
        if not (choices.fold.eq(choices.fold_source) & choices.success.eq(choices.y_true)).all():
            skipped.append(str(variant))
            continue
        variant_actions["model"] = variant
        classic_actions.append(variant_actions)
        for part, score in blocks(frame.rename(columns={"y_true": "success"}), frame.score):
            values = classic._external_metrics(part, score)
            classic_metrics.append(dict(model=variant, Hit_at_1=int(values["Precision_at_1"]))
                                   | {key: values[key] for key in RANK_METRICS if key in values})

    if not classic_actions:
        return "Классические прогнозы и действия не прошли сверку ключей, меток или фолдов."
    baseline = pd.concat(classic_actions, ignore_index=True)
    combined = pd.concat([network_summary, summary(pd.DataFrame(classic_metrics), baseline)],
                         ignore_index=True)
    combined.sort_values(["successes", "excess_success_mean_pct"], ascending=[False, True]).to_csv(
        output / "comparison.csv", index=False)
    rf = baseline.loc[baseline.variant.eq("RandomForest plain") & baseline.rule.eq("min_force")]
    if not rf.empty:
        changes = actions.merge(rf[["part_id", "success"]], on="part_id", suffixes=("", "_rf"))
        changes["fixed_rf"] = changes.success.gt(changes.success_rf)
        changes["lost_rf_success"] = changes.success.lt(changes.success_rf)
        changes.groupby(["model", "rule"])[["fixed_rf", "lost_rf_success"]].sum().to_csv(
            output / "random_forest_delta.csv")
    return ("Сравнение прошло сверку по ключам, меткам и внешним фолдам."
            + (f" Варианты пропущены при сверке: {', '.join(skipped)}." if skipped else ""))
