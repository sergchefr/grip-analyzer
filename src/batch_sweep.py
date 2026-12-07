"""Сохраняемый перебор одной детали; вызывается последовательно для списка деталей."""
from contextlib import closing
from itertools import product
import json
from pathlib import Path

from .parallel_sweep import DEFAULT_MAX_WORKERS, iter_parallel_results
from .simulation import GraspSimulation


def experiment_key(result):
    inputs = result['inputs']
    return (round(inputs['offset_x_m'] * 1000, 6), inputs['angle_deg'],
            inputs['force_n_per_jaw'])


def read_completed(run_dir):
    path = Path(run_dir) / 'results.jsonl'
    results = {}
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        result = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f'Invalid JSON at {path}:{line_number}') from error
                    results[experiment_key(result)] = result
    return results


def run_part_sweep(part_name, *, model_path, run_dir, offsets_mm, angles_deg,
                   forces_n, settings=None, max_workers=DEFAULT_MAX_WORKERS,
                   on_progress=None):
    """Одна деталь, отдельная папка. on_progress(done, total, last_result) — в родителе."""
    settings = dict(settings or {}, model_path=Path(model_path).resolve())
    GraspSimulation(**settings)
    experiments = list(product(offsets_mm, angles_deg, forces_n))
    if not experiments or len(experiments) != len(set(experiments)):
        raise ValueError('Experiment grid must be nonempty and contain no duplicates')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / 'manifest.json'
    results_path = run_dir / 'results.jsonl'
    manifest = json.loads(json.dumps(dict(
        part=part_name, offsets_mm=offsets_mm, angles_deg=angles_deg,
        forces_n=forces_n, simulation_settings=settings), default=str))
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError(f'Настройки {part_name} отличаются от сохранённых: {run_dir}')
    else:
        if results_path.exists():
            raise ValueError(f'Results exist without manifest: {run_dir}')
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    completed = read_completed(run_dir)
    if not set(completed).issubset(set(experiments)):
        raise ValueError(f'Results outside the requested grid: {run_dir}')
    total = len(experiments)
    if on_progress:
        on_progress(len(completed), total, None)
    pending = [item for item in experiments if item not in completed]
    if pending:
        with results_path.open('a', encoding='utf-8') as output, closing(iter_parallel_results(
            pending, settings=settings, max_workers=max_workers,
        )) as results:
            for result in results:
                output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                output.flush()
                completed[experiment_key(result)] = result
                if on_progress:
                    on_progress(len(completed), total, result)
    return dict(part=part_name, completed=len(completed), total=total, run_dir=str(run_dir))
