"""Compare the merged-feature models on the same held-out parts."""

import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .trial_dataset import part_folds


MODEL_REPORTS = {
    "Logistic Regression": "merged_baseline.json",
    "Random Forest": "random_forest.json",
    "MLP": "mlp.json",
    "XGBoost": "xgboost.json",
}
FORCE = "inputs.force_n_per_jaw"
SEED = 42
THRESHOLD = 0.5
PROTOCOL = "merged_features_grouped_by_part_v1"
METRICS = ("precision", "recall", "approval_rate", "accuracy")
COUNTS = ("tp", "fp", "fn", "tn")


def _read_dataset(path):
    columns = pd.read_csv(path, nrows=0).columns
    geometry = [
        column for column in columns if re.fullmatch(
            r"(upper|lower)_\d{2}_(surface_present|gap_mm|normal_x|normal_y|curvature_per_mm)",
            column,
        )
    ]
    if len(geometry) != 250:
        raise ValueError(f"Expected 250 geometry features, found {len(geometry)}")

    features = ["area_mm2", FORCE, "grasp_x_part_mm", "grasp_y_part_mm", *geometry]
    data = pd.read_csv(path, usecols=[*features, "grasp_axis_part_deg", "part_id", "success"])
    target = data["success"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if target.isna().any() or data["part_id"].isna().any():
        raise ValueError("Missing or invalid success label or part ID")
    if not (np.isfinite(data[FORCE]) & data[FORCE].gt(0)).all():
        raise ValueError("Expected finite, positive grip forces")

    angle = np.deg2rad(2 * data["grasp_axis_part_deg"])
    axes = pd.DataFrame({"axis_cos": np.cos(angle), "axis_sin": np.sin(angle)}, index=data.index)
    data = pd.concat([data, axes], axis=1)
    features[4:4] = ["axis_cos", "axis_sin"]
    groups = data["part_id"].to_numpy()
    if len(set(groups)) < 2:
        raise ValueError("Evaluation requires at least two parts")
    values = data[features].replace([np.inf, -np.inf], np.nan)
    return values, target.to_numpy(dtype=bool), groups


def _sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def _logistic_probability(train, target, test):
    weights = np.zeros(train.shape[1])
    intercept = 0.0
    with threadpool_limits(limits=4, user_api="blas"):
        for _ in range(200):
            residuals = _sigmoid(train @ weights + intercept) - target
            weights -= 0.05 * (train.T @ residuals) / len(train)
            intercept -= 0.05 * residuals.mean()
    return _sigmoid(test @ weights + intercept)


def _mlp_probability(train, target, test):
    import torch
    from torch import nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(SEED)
        x = torch.as_tensor(train, dtype=torch.float32, device=device)
        y = torch.as_tensor(target, dtype=torch.float32, device=device).reshape(-1, 1)
        model = nn.Sequential(
            nn.Linear(train.shape[1], 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCEWithLogitsLoss()
        for _ in range(30):
            for batch in torch.randperm(len(x), device=device).split(512):
                optimizer.zero_grad()
                loss = criterion(model(x[batch]), y[batch])
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.inference_mode():
            samples = torch.as_tensor(test, dtype=torch.float32, device=device)
            return model(samples).sigmoid().cpu().numpy().ravel()


def _predict(name, train, target, test):
    if name in ("Logistic Regression", "MLP"):
        scaler = StandardScaler()
        train, test = scaler.fit_transform(train), scaler.transform(test)
        predict = _logistic_probability if name == "Logistic Regression" else _mlp_probability
        return predict(train, target, test)

    if name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=150, max_depth=20, min_samples_leaf=2, random_state=SEED, n_jobs=-1,
        )
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, objective="binary:logistic",
            eval_metric="logloss", random_state=SEED, n_jobs=8,
        )
    model.fit(train, target.astype(int))
    return model.predict_proba(test)[:, 1]


def _evaluate(name, values, target, groups, dataset_sha256):
    folds = list(part_folds(groups, seed=SEED))
    predicted = np.zeros(len(target), dtype=bool)
    for number, (train_parts, test_parts) in enumerate(folds, 1):
        print(f"{name} · fold {number}/{len(folds)}", flush=True)
        train_rows = np.isin(groups, train_parts)
        test_rows = np.isin(groups, test_parts)
        train = values.loc[train_rows]
        medians = train.median().fillna(0)
        test = values.loc[test_rows].fillna(medians).to_numpy()
        scores = _predict(name, train.fillna(medians).to_numpy(), target[train_rows], test)
        predicted[test_rows] = scores >= THRESHOLD

    tp = int((target & predicted).sum())
    fp = int((~target & predicted).sum())
    fn = int((target & ~predicted).sum())
    tn = int((~target & ~predicted).sum())
    return {
        "model": name,
        "protocol": PROTOCOL,
        "dataset_sha256": dataset_sha256,
        "split": "cv",
        "folds": len(folds),
        "seed": SEED,
        "threshold": THRESHOLD,
        "parts": len(set(groups)),
        "trials": len(target),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "approval_rate": (tp + fp) / len(target),
        "accuracy": (tp + tn) / len(target),
    }


def _cached_report(path, name, dataset_sha256):
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    required = {*METRICS, *COUNTS, "parts", "trials", "folds"}
    if not isinstance(report, dict) or not required.issubset(report):
        return None
    if report.get("model") != name or report.get("protocol") != PROTOCOL:
        return None
    if not report.get("dataset_sha256"):
        return None
    if dataset_sha256 is not None and report["dataset_sha256"] != dataset_sha256:
        return None
    return report


def _save_report(path, report):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_or_train(project_root):
    """Load compatible reports or train missing models on the complete local CSV."""
    data_path = project_root / "data" / "processed" / "dataset_merged.csv"
    results_dir = project_root / "results"
    dataset_sha256 = None
    if data_path.is_file():
        with data_path.open("rb") as file:
            dataset_sha256 = hashlib.file_digest(file, "sha256").hexdigest()

    results = {
        name: _cached_report(results_dir / filename, name, dataset_sha256)
        for name, filename in MODEL_REPORTS.items()
    }
    if all(report is not None for report in results.values()):
        signatures = {report["dataset_sha256"] for report in results.values()}
        if len(signatures) == 1:
            return results

    if dataset_sha256 is None:
        raise FileNotFoundError(f"Для расчёта недостающих метрик нужен датасет: {data_path}")

    results_dir.mkdir(parents=True, exist_ok=True)
    values, target, groups = _read_dataset(data_path)
    for name, filename in MODEL_REPORTS.items():
        if results[name] is None:
            report = _evaluate(name, values, target, groups, dataset_sha256)
            _save_report(results_dir / filename, report)
            results[name] = report
    return results
