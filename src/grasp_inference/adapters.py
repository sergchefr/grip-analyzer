"""Convert one candidate batch to the exact inputs expected by each model."""

import json

import numpy as np
import pandas as pd

from src.engineered_dataset import POSE_COLUMNS, compute_features
from src.grasp_nn.data import Preprocessor, SCALARS, pack_side
from .geometry import FORCES_N_PER_JAW
from .registry import input_columns, validate_metadata


def build_batch(poses, area_mm2, kind, *, forces=FORCES_N_PER_JAW):
    features, rows = [], []
    for pose_id, pose in enumerate(poses):
        x_mm, y_mm = (pose.upper + pose.lower) / 2
        normals = []
        baseline = compute_features(
            *pose.profiles, area_mm2=area_mm2, center_part_mm=pose.model_center,
            axis_part_deg=pose.axis_deg, force_n_per_jaw=forces[0], effective_normals=normals,
        )[0]
        coordinates = {}
        for label, point in (
            ("com", pose.centroid), ("upper_jaw", pose.upper), ("lower_jaw", pose.lower),
            ("upper_contact", pose.contacts[0]), ("lower_contact", pose.contacts[1]),
        ):
            coordinates.update(zip((f"{label}_x_mm", f"{label}_y_mm"), point))
        for side, normal in zip(("upper", "lower"), normals):
            coordinates.update(zip((f"{side}_effective_normal_t", f"{side}_effective_normal_n"), normal))
        for force in forces:
            row = baseline | dict(force_n_per_jaw=force, force_area_ratio=force / area_mm2)
            features.append(row)
            rows.append(dict(zip(POSE_COLUMNS, (*pose.model_center, pose.axis_deg))) |
                        dict(candidate_id=len(rows), pose_id=pose_id, part_angle_deg=pose.phi,
                             offset_mm=pose.offset, force_n_per_jaw=force, opening_mm=pose.opening,
                             touch_center_x_mm=x_mm, touch_center_y_mm=y_mm,
                             run_id="", trial_id=len(rows)) | coordinates)
    frame = pd.DataFrame(rows)
    if kind == "engineered":
        return frame, pd.DataFrame(features, columns=input_columns(kind))
    return frame, merged_batch(poses, pd.DataFrame(features, columns=SCALARS), forces)


def merged_batch(poses, features, forces=FORCES_N_PER_JAW):
    sides = [pack_side(np.stack([pose.profiles[i].T for pose in poses]), side)
             for i, side in enumerate(("upper", "lower"))]
    return (*[np.repeat(side, len(forces), axis=0) for side in sides],
            features[list(SCALARS)].to_numpy(dtype=np.float32))


class SklearnAdapter:
    def __init__(self, spec, bundle):
        self.estimator = bundle["estimator"]
        self.kind = spec.input_type
        columns = input_columns(self.kind)
        if (self.estimator.n_features_in_ != len(columns)
                or list(self.estimator.feature_names_in_) != columns):
            raise ValueError("Estimator feature schema does not match the manifest")
        classes = np.asarray(self.estimator.classes_)
        if classes.shape != (2,) or not np.isin(classes, [0, 1]).all() or len(set(classes)) != 2:
            raise ValueError("Expected binary classes 0 and 1")
        self.positive = np.flatnonzero(classes == 1).item()

    def score_candidates(self, batch):
        if self.kind == "merged":
            batch = pd.DataFrame(
                np.concatenate([array.reshape(len(array), -1) for array in batch], axis=1),
                columns=input_columns(self.kind),
            )
        return self.estimator.predict_proba(batch)[:, self.positive]


class TorchAdapter:
    def __init__(self, spec, bundle, device):
        import torch
        from src.grasp_nn.models import MODELS

        self.torch = torch
        self.device = torch.device(device)
        self.model = MODELS[spec.architecture](**bundle.get("model_kwargs", {}))
        self.model.load_state_dict(bundle["weights"])
        self.model.to(self.device).eval()
        state = bundle["preprocessor"]
        shapes = dict(profile_mean=(4,), profile_scale=(4,), scalar_mean=(5,), scalar_scale=(5,))
        if set(state) != set(shapes):
            raise ValueError("Incomplete profile preprocessor")
        state = {name: np.asarray(value, dtype=float) for name, value in state.items()}
        for name, shape in shapes.items():
            values = state[name]
            if (values.shape != shape or not np.isfinite(values).all()
                    or (name.endswith("_scale") and (values <= 0).any())):
                raise ValueError(f"Invalid preprocessor field {name}")
        self.preprocessor = Preprocessor(**state)

    def score_candidates(self, batch):
        torch = self.torch
        output = []
        with torch.inference_mode():
            for start in range(0, len(batch[2]), 1024):
                prepared, _ = self.preprocessor.transform(batch, slice(start, start + 1024))
                logits = self.model(*(torch.from_numpy(a).to(self.device) for a in prepared))
                output.append(logits.sigmoid().cpu().numpy())
        return np.concatenate(output)


class TorchEnsembleAdapter:
    def __init__(self, spec, bundle, device):
        members = bundle["members"]
        if len(members) != 5:
            raise ValueError("Expected five outer-fold checkpoints")
        self.members = [TorchAdapter(spec, member, device) for member in members]

    def score_candidates(self, batch):
        return np.mean([model.score_candidates(batch) for model in self.members], axis=0,
                       dtype=np.float64)


def load_adapter(spec, device):
    if not spec.path.is_file() or not spec.manifest.is_file():
        raise FileNotFoundError(f"Missing registered artifact or manifest: {spec.path}")
    info = json.loads(spec.manifest.read_text(encoding="utf-8"))
    validate_metadata(spec, info)
    if spec.backend.startswith("torch"):
        import torch

        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        bundle = torch.load(spec.path, map_location="cpu", weights_only=True)
    else:
        import joblib

        bundle = joblib.load(spec.path)
    if bundle["metadata"] != info:
        raise ValueError("Bundle metadata and manifest differ")
    if spec.backend == "torch_ensemble":
        adapter = TorchEnsembleAdapter(spec, bundle, device)
    elif spec.backend == "torch":
        adapter = TorchAdapter(spec, bundle, device)
    else:
        adapter = SklearnAdapter(spec, bundle)
    return adapter, info
