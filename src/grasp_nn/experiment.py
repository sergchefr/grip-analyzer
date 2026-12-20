"""Reproduce the classical group splits and run the neural comparison."""

import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src import grasp_model_comparison as classic
from src.trial_dataset import part_folds
from .data import KEYS, load
from .models import MODELS
from .reports import (THRESHOLDS, blocks, compare_reference, evaluate_fold,
                      load_reference, summary)
from .training import Config, fit

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reports/grasp_models/20261220_123646_682486/predictions.csv"


def make_folds(meta, reference, split_seed):
    parts = sorted(meta.part_id.unique())
    generated = list(part_folds(parts, split_seed))
    if reference is not None:
        mapping = reference[["part_id", "fold"]].drop_duplicates()
        if (mapping.part_id.duplicated().any() or set(mapping.part_id) != set(parts)
                or set(mapping.fold) != set(range(1, 6))):
            raise ValueError("Классический отчёт не задаёт пять однозначных фолдов для этих деталей")
        generated = [(np.array(sorted(set(parts) - set(test))), np.sort(test.to_numpy()))
                     for _, test in mapping.groupby("fold").part_id]
    if len(generated) != 5:
        raise ValueError("Ожидается пять внешних групповых фолдов")
    plan, rows = [], []
    for outer, (train, test) in enumerate(generated, 1):
        inner = list(part_folds(train, split_seed))
        for number, (fit_ids, val_ids) in enumerate(inner, 1):
            for role, ids in (("train", fit_ids), ("validation", val_ids), ("test", test)):
                rows.extend(dict(fold=outer, inner_fold=number, part_id=part, role=role) for part in ids)
        plan.append((train, test, inner))
    return plan, pd.DataFrame(rows)


def index(meta, parts):
    return np.flatnonzero(meta.part_id.isin(parts).to_numpy())


def checkpoint(path, factory):
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    result = factory()
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    torch.save(result, temporary)
    temporary.replace(path)
    return result


def fingerprint(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(mode, config=Config(), *, data_dir=ROOT / "data/processed", reference_path=REFERENCE,
        output_root=ROOT / "reports/grasp_nn", run_id=None, resume=False, allow_cpu=False,
        raw_hold_engineered_path=None):
    if mode not in ("smoke", "pilot", "full"):
        raise ValueError(f"Unknown mode: {mode}")
    if resume and not run_id:
        raise ValueError("Для возобновления укажите run_id")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if not cuda and mode == "full" and not allow_cpu:
        raise RuntimeError("CUDA недоступна. Полный цикл на CPU требует явного --allow-cpu.")
    if not cuda:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        print("CUDA недоступна. Запуск на CPU может занять больше времени.", flush=True)
    print(f"PyTorch {torch.__version__}, устройство: {torch.cuda.get_device_name() if cuda else device}",
          flush=True)
    if cuda:
        probe = MODELS["MLP"]().to(device)
        probe(torch.zeros(2, 5, 25, device=device), torch.zeros(2, 5, 25, device=device),
              torch.zeros(2, 5, device=device)).sum().backward()
        del probe
    data_dir = Path(data_dir)
    meta, arrays, audit = load(data_dir, raw_hold_engineered_path=raw_hold_engineered_path)
    expected = (151057, 150696, 56, 10764, 8271, 2590)
    actual = tuple(audit[key] for key in ("before", "rows", "parts", "poses", "positives", "successful_poses"))
    print(f"Контроль снимка (до, после, детали, позы, успехи, успешные позы): {actual}", flush=True)
    comparable_values = 4 if raw_hold_engineered_path is not None else len(expected)
    if actual[:comparable_values] != expected[:comparable_values]:
        print(f"Снимок отличается от контрольного {expected}. Исключённые серии: {audit['incomplete']}.",
              flush=True)
    reference = load_reference(reference_path)
    settings = Path(reference_path).with_name("settings.json") if reference_path else None
    split_seed = 42
    if settings and settings.is_file():
        classic_config = json.loads(settings.read_text(encoding="utf-8"))
        split_seed = classic_config["seed"]
        if classic_config.get("batches") is not None:
            raise ValueError("Нужен классический отчёт со всеми сериями (batches=None)")
    elif reference is not None:
        print("Настройки классического отчёта отсутствуют. Для внутренних фолдов принят seed=42.",
              flush=True)
    plan, folds = make_folds(meta, reference, split_seed)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("run_id должен быть именем одной папки")
    directory = Path(output_root) / run_id
    engineered_path = (data_dir / "dataset_engineered.csv" if raw_hold_engineered_path is None
                       else Path(raw_hold_engineered_path))
    files = [data_dir / "dataset_merged.csv", engineered_path, data_dir / "grasp_trials.csv"]
    files += sorted(Path(__file__).parent.glob("*.py"))
    files += [ROOT / "src" / name for name in
              ("engineered_dataset.py", "grasp_model_comparison.py", "trial_dataset.py")]
    manifest = dict(mode=mode, config=asdict(config), split_seed=split_seed,
                    torch=str(torch.__version__), device=str(device),
                    folds=sha256(folds.to_csv(index=False).encode()).hexdigest(),
                    fingerprints={path.name: fingerprint(path) for path in files if path.is_file()},
                    audit=audit, external_source=str(reference_path) if reference_path else None,
                    inner_source_verified=bool(settings and settings.is_file()))
    if raw_hold_engineered_path is not None:
        manifest.update(target="success_raw", engineered_dataset=str(engineered_path))
    manifest_path = directory / "settings.json"
    if resume:
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Для resume должны совпадать настройки, устройство, код, данные и разбиения")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        (directory / "checkpoints").mkdir()
        folds.to_csv(directory / "folds.csv", index=False)
    print(f"Отчёт: {directory}", flush=True)

    history, resources, output, pilot = [], [], [], []
    for name in MODELS:
        for outer, (train, test, inner) in enumerate(plan if mode == "full" else plan[:1], 1):
            outer_train, outer_test = index(meta, train), index(meta, test)
            stem = f"{name.lower().replace(' ', '_')}_{outer}"
            if mode == "smoke":
                smoke_train, smoke_val = outer_train[:2 * config.batch_size], outer_test[:5]
                path = directory / "checkpoints" / f"{stem}_smoke.pt"
                checkpoint(path, lambda: fit(name, arrays, meta, smoke_train, smoke_val, config,
                                             device, epochs=1, early_stop=True, smoke=True))
                result = torch.load(path, weights_only=True, map_location="cpu")
                verify_reload(result, arrays, smoke_val, device)
                history.extend(dict(model=name, **row) for row in result["history"])
                continue
            best_epochs, candidates, fit_details = [], [], []
            for number, (fit_parts, val_parts) in enumerate(inner if mode == "full" else inner[:1], 1):
                train_idx, val_idx = index(meta, fit_parts), index(meta, val_parts)
                cap = config.max_epochs if mode == "full" else min(config.max_epochs, 5)
                result = checkpoint(directory / "checkpoints" / f"{stem}_inner_{number}.pt",
                                    lambda: fit(name, arrays, meta, train_idx, val_idx, config,
                                                device, epochs=cap, early_stop=True)
                                    | {"validation_indices": val_idx.tolist()})
                record(history, name, outer, number, result)
                fit_details.append({key: result[key] for key in ("fit_s", "memory_mib")})
                best_epochs.append(result["best_epoch"])
                for part, score in blocks(meta.iloc[val_idx], result["scores"].numpy()):
                    candidates.append((part, classic._policy_candidates(part, score)))
                print(f"{name}, внешний {outer}, внутренний {number}: лучшая эпоха {best_epochs[-1]}",
                      flush=True)
            if mode == "pilot":
                seconds = float(np.mean([row["seconds"] for row in result["history"]]))
                inner_runs = sum(len(item[2]) for item in plan)
                ratio = np.mean([len(train_ids) / len(fit_ids)
                                 for train_ids, _, partitions in plan for fit_ids, _ in partitions])
                pilot.append(dict(model=name, epoch_s=seconds, memory_mib=result["memory_mib"],
                                  batch_size=result["batch_size"], full_inner_runs=inner_runs,
                                  full_outer_runs=len(plan),
                                  conservative_full_s=seconds * config.max_epochs
                                  * (inner_runs + len(plan) * ratio)))
                continue
            tau, tau_reason = classic._tune_tau(candidates, THRESHOLDS)
            epochs = int(np.floor(np.median(best_epochs) + .5))
            result = checkpoint(directory / "checkpoints" / f"{stem}_outer.pt",
                                lambda: fit(name, arrays, meta, outer_train, outer_test, config,
                                            device, epochs=epochs, early_stop=False)
                                | dict(tau=tau, tau_reason=tau_reason, epochs=epochs))
            record(history, name, outer, 0, result)
            fit_details.append({key: result[key] for key in ("fit_s", "memory_mib")})
            resources.append(dict(model=name, parameters=result["parameters"],
                                  peak_memory_mib=pd.Series([row["memory_mib"] for row in fit_details],
                                                            dtype=float).max(),
                                  training_s=sum(row["fit_s"] for row in fit_details),
                                  inference_s_mean=result["inference_s"],
                                  inference_candidates=result["timed_rows"]))
            output.append(evaluate_fold(meta.iloc[outer_test], result["scores"].numpy(),
                                        name, outer, tau, tau_reason))
            print(f"{name}, внешний {outer}: {epochs} эпох, порог {tau}", flush=True)

    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    if mode == "pilot":
        pd.DataFrame(pilot).to_csv(directory / "pilot.csv", index=False)
    if mode == "full":
        comparison_reference = reference if raw_hold_engineered_path is None else None
        save_full(output, meta, resources, comparison_reference, reference_path, directory)
    return directory


def record(history, name, outer, inner, result):
    history.extend(dict(model=name, fold=outer, inner_fold=inner, best_epoch=result["best_epoch"],
                        batch_size=result["batch_size"], storage=result["storage"], **row)
                   for row in result["history"])


def verify_reload(result, arrays, indices, device):
    from .data import Preprocessor

    preprocessor = Preprocessor(**{key: np.array(value) for key, value in result["preprocessor"].items()})
    inputs, _ = preprocessor.transform(arrays, indices)
    model = MODELS[result["model"]](result["dropout"]).to(device).eval()
    model.load_state_dict(result["weights"])
    with torch.inference_mode():
        scores = model(*(torch.from_numpy(array).to(device) for array in inputs)).sigmoid().cpu()
        torch.testing.assert_close(scores, result["scores"])
        single = model(*(torch.from_numpy(array[:1]).to(device) for array in inputs))
        assert single.shape == (1,)


def save_full(output, meta, resources, reference, reference_path, directory):
    from .plots import render

    predictions, actions, metrics = [pd.concat(frames, ignore_index=True) for frames in zip(*output)]
    if (len(predictions) != len(meta) * len(MODELS) or predictions.duplicated(["model", *KEYS]).any()
            or len(actions) != 2 * meta.part_id.nunique() * len(MODELS)
            or actions.duplicated(["model", "part_id", "rule"]).any()):
        raise ValueError("Неполный или повторяющийся внешний прогноз либо действие")
    resource_table = pd.DataFrame(resources).groupby("model", as_index=False).agg(
        parameters=("parameters", "first"), peak_memory_mib=("peak_memory_mib", "max"),
        training_s=("training_s", "sum"), inference_s_mean=("inference_s_mean", "mean"),
        inference_candidates=("inference_candidates", "min"),
    )
    overview = summary(metrics, actions, resource_table)
    tables = {"predictions": predictions, "actions": actions, "metrics_by_part": metrics,
              "summary": overview}
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    note = compare_reference(reference, Path(reference_path).parent if reference_path else None,
                             predictions, actions, overview, directory)
    (directory / "comparison_status.txt").write_text(note, encoding="utf-8")
    render(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    arguments = parser.parse_args()
    path = None if arguments.no_reference or not arguments.reference.is_file() else arguments.reference
    run(arguments.mode, data_dir=arguments.data_dir, reference_path=path,
        run_id=arguments.run_id, resume=arguments.resume, allow_cpu=arguments.allow_cpu)


if __name__ == "__main__":
    main()
