"""Russian-language figures and tabular export for the grasp notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.grasp_model_comparison import FORCE, MODELS


def _show(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_balance(balance, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    balance[["failures", "successes"]].rename(columns={
        "failures": "Неуспешные", "successes": "Успешные",
    }).plot.bar(stacked=True, ax=axes[0], rot=0, color=["#a8b8c0", "#166d62"])
    balance.successful_poses.plot.bar(ax=axes[1], rot=0, color="#166d62")
    for ax, title in zip(axes, ("Число опытов", "Позы с успешным усилием")):
        ax.set(title=title, xlabel="Деталь", ylabel="Количество")
    _show(fig, directory, "balance")


def plot_learning(learning, directory):
    values = ["train_AP", "test_AP", "train_LogLoss", "test_LogLoss", "test_prevalence"]
    grouped = learning.groupby(["variant", "train_part_count", "test_part"])[values].mean()
    means = grouped.groupby(level=[0, 1]).mean()
    spreads = grouped.groupby(level=[0, 1]).std(ddof=0)
    for metric in ("AP", "LogLoss"):
        fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 7), squeeze=False, layout="constrained")
        for i, weighted in enumerate((False, True)):
            for ax, model in zip(axes[i], MODELS):
                variant = f"{model} {'balanced' if weighted else 'plain'}"
                mean, std = means.loc[variant], spreads.loc[variant]
                _curves(ax, mean, std, metric)
                if metric == "AP":
                    ax.plot(mean.index, mean.test_prevalence, ":", color="grey", label="Доля успехов")
                ax.set(title=f"{model} · {'веса' if weighted else 'без весов'}",
                       xlabel="Число деталей в обучении", ylabel=metric, xticks=mean.index)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Размер обучения. Полоса показывает ±1 SD между отложенными деталями")
        _show(fig, directory, f"learning_{metric}")


def _curves(ax, means, spreads, metric):
    for group, color, label in (("train", "#30558c", "Обучение"), ("test", "#b25348", "Новая деталь")):
        key = f"{group}_{metric}"
        ax.plot(means.index, means[key], color=color, label=label)
        ax.fill_between(means.index, means[key] - spreads[key], means[key] + spreads[key],
                        color=color, alpha=.16)


def plot_complexity(points, directory):
    for metric in ("AP", "LogLoss"):
        fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 7), squeeze=False, layout="constrained")
        for i, weighted in enumerate((False, True)):
            for ax, model in zip(axes[i], MODELS):
                block = points.loc[points.model.eq(model) & points.weighted.eq(weighted)]
                grouped = block.groupby("point")[[f"train_{metric}", f"test_{metric}"]]
                _curves(ax, grouped.mean(), grouped.std(ddof=0), metric)
                axis = block.axis.iloc[0]
                if axis == "max_depth":
                    positions = block.drop_duplicates("point").sort_values("point")
                    ax.set_xticks(positions.point, positions.setting.replace({"None": "∞"}))
                if axis == "C":
                    ax.set_xscale("log")
                caption = "Сложность: " + axis if axis != "iterations" else "Число итераций бустинга"
                ax.set(title=f"{model} · {'веса' if weighted else 'без весов'}",
                       xlabel=caption, ylabel=metric)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Диагностика сложности и итераций для part_01")
        _show(fig, directory, f"complexity_{metric}")


def plot_pr_and_calibration(predictions, directory):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    bins = []
    for i, weighted in enumerate((False, True)):
        for model, frame in predictions.loc[predictions.weighted.eq(weighted)].groupby("model"):
            precision, recall, _ = precision_recall_curve(frame.y_true, frame.score)
            axes[i, 0].plot(recall, precision, label=model)
            quantiles = pd.qcut(frame.score, q=10, duplicates="drop")
            grouped = frame.groupby(quantiles, observed=True).agg(
                mean_score=("score", "mean"), rate=("y_true", "mean"), count=("y_true", "size")
            )
            axes[i, 1].plot(grouped.mean_score, grouped.rate, marker=".", label=model)
            axes[i, 2].plot(range(1, len(grouped) + 1), grouped["count"], marker=".", label=model)
            bins.append(grouped.reset_index(drop=True).assign(model=model, weighted=weighted,
                                                             quantile_bin=np.arange(1, len(grouped) + 1)))
        prevalence = predictions.y_true.mean()
        axes[i, 0].axhline(prevalence, ls=":", color="grey", label="Доля успехов")
        axes[i, 1].plot([0, 1], [0, 1], ":", color="grey")
        mode = "С весами" if weighted else "Без весов"
        axes[i, 0].set(title=f"{mode} · объединённая PR", xlabel="Полнота", ylabel="Точность")
        axes[i, 1].set(title=f"{mode} · калибровка", xlabel="Средний score", ylabel="Доля успехов")
        axes[i, 2].set(title=f"{mode} · объём интервалов", xlabel="Квантильный интервал", ylabel="Опытов")
    axes[0, 0].legend(fontsize=8)
    _show(fig, directory, "pr_calibration")
    return pd.concat(bins, ignore_index=True)


def plot_actions(actions, directory):
    primary = actions.loc[actions.rule.eq("min_force")]
    hits = primary.pivot(index="variant", columns="part_id", values="success")
    force = primary.pivot(index="variant", columns="part_id", values=FORCE)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    image = ax.imshow(hits, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(hits.shape):
        ax.text(j, i, f"{force.iloc[i, j]:g} Н", ha="center", va="center")
    ax.set(title="Основное правило · выбранное усилие", xlabel="Отложенная деталь",
           xticks=range(len(hits.columns)), xticklabels=hits.columns,
           yticks=range(len(hits)), yticklabels=hits.index)
    fig.colorbar(image, ax=ax, ticks=[0, 1], label="0 — отказ, 1 — успех")
    _show(fig, directory, "actions")


def plot_confusion(folds, directory):
    total = folds.groupby(["weighted", "model"])[["TN", "FP", "FN", "TP"]].sum()
    fig, axes = plt.subplots(2, len(MODELS), figsize=(13, 6), layout="constrained")
    for i, weighted in enumerate((False, True)):
        for ax, model in zip(axes[i], MODELS):
            counts = total.loc[weighted, model].to_numpy().reshape(2, 2)
            rates = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", alpha=.55)
            for row, col in np.ndindex(2, 2):
                ax.text(col, row, f"{counts[row, col]}\n{rates[row, col]:.1%}", ha="center", va="center")
            ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Прогноз", ylabel="Факт",
                   title=f"{model} · {'веса' if weighted else 'без весов'}")
    fig.suptitle("Матрицы ошибок при пороге 0,5 · объединённые внешние прогнозы")
    _show(fig, directory, "confusion")


def plot_ranking_and_time(folds, directory):
    means = folds.groupby("variant").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    means[["Precision_at_1", "Precision_at_5", "Precision_at_10"]].plot.barh(ax=axes[0])
    means[["Hit_at_5", "Hit_at_10"]].plot.barh(ax=axes[1], legend=True)
    means[["fit_s", "predict_s"]].rename(columns={"fit_s": "Обучение", "predict_s": "Прогноз"}).plot.barh(ax=axes[2])
    for ax, title, label in zip(axes, ("Точность в первых K", "Успех среди первых K", "Время на разбиение"),
                                ("Доля", "Доля деталей", "Секунды (логарифмическая шкала)")):
        ax.set(title=title, xlabel=label, ylabel="")
    axes[2].set_xscale("log")
    _show(fig, directory, "ranking_time")
