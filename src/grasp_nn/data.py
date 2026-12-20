"""Trial alignment and train-only preprocessing of paired jaw profiles."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import engineered_dataset as migration
from src.trial_dataset import complete_run_trials

KEYS = migration.KEY_COLUMNS
POSE = migration.POSE_COLUMNS
CHANNELS = migration.PROFILE_FIELDS
SCALARS = ("area_mm2", "com_offset_tangent_mm", "com_offset_closing_mm",
           "force_n_per_jaw", "force_area_ratio")
KEY_DTYPES = dict.fromkeys(KEYS, str)
LABELS = ["success_raw", "success"]
LIMITS = dict(closing=10, lift_hold=3, sag=1, shift=None)


def read_required(path, columns, numeric_dtype=None):
    header = pd.read_csv(path, nrows=0)
    missing = sorted(set(columns) - set(header))
    if missing:
        raise ValueError(f"{path.name}: отсутствуют столбцы {missing}")
    return pd.read_csv(path, usecols=columns, dtype=KEY_DTYPES | (numeric_dtype or {}),
                       float_precision="round_trip")


def keyed(frame, source):
    if frame[KEYS].isna().any().any() or frame[KEYS].eq("").any().any():
        raise ValueError(f"{source}: пустой ключ опыта")
    return frame.set_index(KEYS, verify_integrity=True)


def read_side(frame, side):
    columns = [f"{side}_{i:02d}_{channel}" for channel in CHANNELS
               for i in range(1, migration.POINT_COUNT + 1)]
    return pack_side(frame[columns].to_numpy(dtype=np.float32).reshape(-1, 5, 25), side)


def pack_side(profile, side):
    profile = np.array(profile, dtype=np.float32, copy=True)
    if not np.isin(profile[:, 0], [0, 1]).all():
        raise ValueError(f"{side}: маска поверхности должна быть бинарной")
    # Both profiles run along +X. Curvature is signed by contour orientation.
    if side == "lower":
        profile[:, 3] *= -1
    return profile


def load(data_dir, *, raw_hold_engineered_path=None):
    import json

    data_dir = Path(data_dir)
    packed = {column: np.float32 for column in migration.PROFILE_COLUMNS}
    raw = read_required(data_dir / "dataset_merged.csv",
                        [*migration.SERVICE_COLUMNS,
                         *migration.RESULT_COLUMNS, "area_mm2", migration.FORCE_COLUMN,
                         *migration.PROFILE_COLUMNS], packed)
    raw = raw.rename(columns={migration.FORCE_COLUMN: "force_n_per_jaw"})
    raw = keyed(raw, "merged").copy()
    if raw_hold_engineered_path is None:
        labels, _ = migration.relabel_success(raw.reset_index(), **LIMITS)
        labels.index = raw.index
        raw[LABELS] = labels
    else:
        if not raw["success"].isin([0, 1]).all():
            raise ValueError("Expected binary original hold labels in dataset_merged.csv")
        raw["success_raw"] = raw["success"]
    area, force = raw["area_mm2"], raw["force_n_per_jaw"]
    x, y, angle = (raw[name] for name in POSE)
    angle = np.deg2rad(angle % 180)
    raw[SCALARS[1]] = abs(-x * np.sin(angle) + y * np.cos(angle))
    raw[SCALARS[2]] = abs(x * np.cos(angle) + y * np.sin(angle))
    raw[SCALARS[4]] = force / area
    if not np.isfinite(raw[[*POSE, *SCALARS]]).all().all() or not (area.gt(0) & force.gt(0)).all():
        raise ValueError("Ожидаются конечные входы, положительные площадь и сила")

    engineered_path = (data_dir / "dataset_engineered.csv" if raw_hold_engineered_path is None
                       else Path(raw_hold_engineered_path))
    same_order = None
    if raw_hold_engineered_path is not None or engineered_path.is_file():
        engineered = keyed(read_required(engineered_path, [*KEYS, *POSE, *SCALARS, *LABELS]),
                           "engineered")
        if len(raw.index.difference(engineered.index)) or len(engineered.index.difference(raw.index)):
            raise ValueError("Наборы ключей merged и engineered различаются")
        same_order = raw.index.equals(engineered.index)
        engineered = engineered.reindex(raw.index)
        np.testing.assert_allclose(raw[[*POSE, *SCALARS]], engineered[[*POSE, *SCALARS]],
                                   rtol=1e-10, atol=1e-10, err_msg="Поза или скаляры различаются")
        np.testing.assert_array_equal(raw[LABELS], engineered[LABELS],
                                      err_msg="Метки engineered расходятся с исходами merged")
        raw[LABELS] = engineered[LABELS]

    grid = ["manifest.offsets_mm", "manifest.angles_deg", "manifest.forces_n"]
    inputs = ["inputs.offset_x_m", "inputs.angle_deg", migration.FORCE_COLUMN]
    trials = read_required(data_dir / "grasp_trials.csv", [*KEYS, *grid, *inputs],
                           dict.fromkeys(inputs, str))
    keyed(trials, "grasp_trials")
    for column in grid:
        trials[column] = trials[column].map(lambda value: json.loads(value) if pd.notna(value) else None)
    trials[inputs] = trials[inputs].astype(float)
    keys, incomplete = complete_run_trials(trials)
    selected = pd.MultiIndex.from_frame(keys)
    if len(selected.difference(raw.index)):
        raise ValueError("В merged нет опытов из полных серий")
    before = len(raw)
    raw = raw.loc[selected].reset_index()
    metadata = raw.drop(columns=migration.PROFILE_COLUMNS)
    poses = metadata.groupby([KEYS[0], *POSE]).success.max()
    audit = dict(before=before, rows=len(raw), parts=metadata.part_id.nunique(),
                 poses=len(poses), positives=int(metadata.success.sum()),
                 successful_poses=int(poses.sum()), incomplete=incomplete,
                 engineered_same_order=same_order,
                 rows_by_part=metadata.groupby("part_id").size().to_dict())
    return metadata, (read_side(raw, "upper"), read_side(raw, "lower"),
                      raw[list(SCALARS)].to_numpy(dtype=np.float32)), audit


@dataclass
class Preprocessor:
    profile_mean: np.ndarray
    profile_scale: np.ndarray
    scalar_mean: np.ndarray
    scalar_scale: np.ndarray

    @classmethod
    def fit(cls, arrays, indices):
        upper, lower, scalars = arrays
        means, scales = [], []
        u, l = upper[indices], lower[indices]
        for channel in range(1, 5):
            values = np.concatenate([jaw[:, channel][jaw[:, 0] == 1] for jaw in (u, l)])
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError(f"В train нет измерений канала {CHANNELS[channel]}")
            means.append(values.mean(dtype=np.float64))
            scales.append(values.std(dtype=np.float64) or 1)
        g = scalars[indices].astype(np.float64)
        scalar_scale = g.std(axis=0)
        scalar_scale[scalar_scale == 0] = 1
        return cls(np.array(means), np.array(scales), g.mean(axis=0), scalar_scale)

    def transform(self, arrays, indices):
        prepared, replacements = [], []
        for source in arrays[:2]:
            jaw = source[indices].copy()
            present = jaw[:, :1] == 1
            finite = np.isfinite(jaw[:, 1:])
            replacements.append((present & ~finite).sum(axis=(0, 2)).tolist())
            valid = present & finite
            values = np.where(valid, jaw[:, 1:], self.profile_mean[:, None])
            jaw[:, 1:] = (values - self.profile_mean[:, None]) / self.profile_scale[:, None]
            prepared.append(jaw)
        g = (arrays[2][indices] - self.scalar_mean) / self.scalar_scale
        prepared.append(g.astype(np.float32))
        if not all(np.isfinite(array).all() for array in prepared):
            raise ValueError("После стандартизации остались NaN или Inf")
        return tuple(prepared), replacements

    def state(self):
        return {name: value.tolist() for name, value in vars(self).items()}
