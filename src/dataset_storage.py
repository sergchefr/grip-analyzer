"""Publish CSV snapshots without dropping previously published trials."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


TRIAL_KEYS = ["part_id", "run_id", "trial_id"]


def trial_index(frame):
    keys = frame[TRIAL_KEYS].astype("string")
    if keys.isna().any().any() or keys.eq("").any().any() or keys.duplicated().any():
        raise ValueError(f"Trial keys must be complete and unique: {TRIAL_KEYS}")
    return pd.MultiIndex.from_frame(keys)


def publish_csv(frame, path, *, encoding="utf-8", preserve_trials=False, append_trials=False):
    if preserve_trials or append_trials:
        current = trial_index(frame)
        if path.is_file():
            saved = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                                usecols=None if append_trials else TRIAL_KEYS)
            historical = trial_index(saved)
            if preserve_trials:
                missing = historical.difference(current)
                if len(missing):
                    raise ValueError(f"{path.name} would lose {len(missing)} trials: {list(missing[:3])}")
            if append_trials:
                added = ~current.isin(historical)
                if not added.any():
                    return path
                frame = pd.concat([saved, frame.loc[added]], ignore_index=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stage:
        temporary = Path(stage.name)
    try:
        frame.to_csv(temporary, index=False, encoding=encoding)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
