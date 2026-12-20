"""Render PNGs from completed runs without fitting any estimators."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")


def render(directory):
    directory = Path(directory)
    history = pd.read_csv(directory / "history.csv")
    predictions = pd.read_csv(directory / "predictions.csv")
    metrics = pd.read_csv(directory / "metrics_by_part.csv")
    actions = pd.read_csv(directory / "actions.csv")
    comparison = directory / "comparison.csv"
    overview = pd.read_csv(comparison if comparison.is_file() else directory / "summary.csv")

    inner = history.loc[history.inner_fold.gt(0)]
    models = list(inner.model.unique())
    fig = Figure(figsize=(12, 3 * len(models)))
    axes = fig.subplots(len(models), 2, squeeze=False)
    for model, (bce_axis, ap_axis) in zip(models, axes, strict=True):
        for axis, metric, ylabel in ((bce_axis, "BCE", "BCE"), (ap_axis, "AP", "Макро-AP")):
            for number, (_, curve) in enumerate(inner.loc[inner.model.eq(model)].groupby(["fold", "inner_fold"])):
                for split, color, label in (("train", "tab:blue", "Обучение"),
                                            ("validation", "tab:orange", "Валидация")):
                    axis.plot(curve.epoch, curve[f"{split}_{metric}"], color=color, alpha=.25,
                              label=label if number == 0 else None)
                best = curve.loc[curve.epoch.eq(curve.best_epoch)]
                axis.scatter(best.epoch, best[f"validation_{metric}"], color="black", s=10,
                             alpha=.6, label="Лучшая эпоха" if number == 0 else None)
            axis.set(title=model, xlabel="Эпоха", ylabel=ylabel)
            axis.legend()
    fig.tight_layout()
    save(fig, directory, "learning")

    fig = Figure(figsize=(12, 4))
    pr, ranking = fig.subplots(1, 2)
    for model, frame in predictions.groupby("model"):
        precision, recall, _ = precision_recall_curve(frame.y_true, frame.score)
        pr.plot(recall, precision, label=model)
    pr.set(xlabel="Полнота", ylabel="Точность", title="Precision–Recall на внешних прогнозах")
    pr.legend()
    for model, part in metrics.groupby("model"):
        ranking.plot([1, 5, 10], [part[f"Hit_at_{k}"].mean() for k in (1, 5, 10)], "o-", label=model)
    ranking.set(xlabel="K", ylabel="Доля деталей", title="Hit@K", xticks=[1, 5, 10], ylim=(0, 1))
    ranking.legend()
    save(fig, directory, "pr_hit")

    fig = Figure(figsize=(14, max(4, overview.model.nunique() * .45)))
    ap, success = fig.subplots(1, 2)
    ap_values = overview.drop_duplicates("model").set_index("model").AP_mean.sort_values()
    ap.barh(ap_values.index, ap_values, color="tab:blue")
    ap.set_title("Макро-AP по деталям")
    success_values = overview.pivot(index="model", columns="rule", values="successes").reindex(ap_values.index)
    positions = np.arange(len(success_values))
    success.barh(positions - .18, success_values["max_score"], height=.34, label="max_score")
    success.barh(positions + .18, success_values["min_force"], height=.34, label="min_force")
    success.set_yticks(positions, success_values.index)
    success.set_title("Успешные действия")
    success.legend()
    fig.tight_layout()
    save(fig, directory, "comparison")

    matrix = actions.pivot(index="part_id", columns=["model", "rule"], values="success")
    fig = Figure(figsize=(10, max(5, len(matrix) * .22)))
    ax = fig.subplots()
    ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_xticks(range(len(matrix.columns)), [f"{model}\n{rule}" for model, rule in matrix.columns])
    ax.set_title("Исход выбранного захвата по деталям")
    save(fig, directory, "part_heatmap")

    fig = Figure(figsize=(12, 5))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    limit = actions[["F_min_n", "force_n_per_jaw"]].max().max()
    for rule, axis in zip(("max_score", "min_force"), axes, strict=True):
        for model, frame in actions.loc[actions.rule.eq(rule)].groupby("model"):
            axis.scatter(frame.F_min_n, frame.force_n_per_jaw, label=model, alpha=.55,
                         c=np.where(frame.success, "tab:green", "tab:red"), marker={"MLP": "o",
                         "Joint CNN": "^", "Siamese CNN": "s"}[model])
        axis.plot([0, limit], [0, limit], "--", color="0.5")
        axis.set(title=rule, xlabel="Минимальное успешное усилие, Н")
        axis.legend(title="Зелёный — успех, красный — отказ")
    axes[0].set_ylabel("Выбранное усилие, Н")
    save(fig, directory, "force")
