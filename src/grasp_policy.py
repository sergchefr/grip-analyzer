"""Deterministic grasp action ranking shared with training reports."""

from src.engineered_dataset import POSE_COLUMNS as POSE

FORCE = "force_n_per_jaw"


def ranking(features, mode="score"):
    order = ["score", FORCE] if mode == "score" else [FORCE, "score"]
    return features.sort_values(
        [*order, *POSE, "run_id", "trial_id"],
        ascending=([False, True] if mode == "score" else [True, False]) + [True] * 5,
    )


def choose(candidates, tau):
    ranking, by_force = candidates
    if tau is not None:
        eligible = by_force.loc[by_force.score.ge(tau)]
        if not eligible.empty:
            return eligible.iloc[0], False
    return ranking.iloc[0], True
