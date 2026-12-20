"""Batch scoring, deterministic selection and candidate coordinates."""

import numpy as np

from src.grasp_policy import choose, ranking


def score_batch(adapter, batch, count):
    scores = np.asarray(adapter.score_candidates(batch))
    if scores.shape != (count,) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate")
    return scores


def project_candidates(table, projection):
    table = table.copy()
    poses = table.drop_duplicates("pose_id").set_index("pose_id")
    projected = {}
    for label in ("com", "touch_center", "upper_jaw", "lower_jaw", "upper_contact", "lower_contact"):
        xy = projection.to_px(poses[[f"{label}_x_mm", f"{label}_y_mm"]].to_numpy())
        projected[label] = xy
        for axis, values in zip(("x", "y"), xy.T):
            table[f"{label}_{axis}_px"] = table.pose_id.map(dict(zip(poses.index, values)))
    direction = projected["upper_jaw"] - projected["lower_jaw"]
    angles = np.rad2deg(np.arctan2(direction[:, 1], direction[:, 0])) % 180
    table["angle_image_deg"] = table.pose_id.map(dict(zip(poses.index, angles)))
    return table


def rank_candidates(table, scores):
    return ranking(table.assign(score=scores)).assign(rank=np.arange(1, len(table) + 1))


def select_candidate(ranked, policy, threshold):
    if policy == "min_force":
        if threshold is None:
            raise ValueError("min_force requires a verified threshold")
        return choose((ranked, ranking(ranked, "force")), threshold)
    return ranked.iloc[0], False


def annotate_candidates(table, selected, policy, threshold, fallback):
    return table.assign(policy=policy, threshold=threshold, fallback=fallback,
                        selected=table.index == selected.name).drop(columns=["run_id", "trial_id"])
