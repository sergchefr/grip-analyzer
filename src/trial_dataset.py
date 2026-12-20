"""Чтение единственного аналитического датасета grasp_trials.csv без обращения к исходным сериям."""
from dataclasses import fields
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset_storage import TRIAL_KEYS


LEGACY_BATCHES = {
    'batch_20261207_180016_259223',
    'batch_20261207_180230_725618',
    'batch_20261207_180313_261615',
    'batch_20261207_180548_592420',
}


def keep_trial_angle(trials):
    """Keep the original legacy selection and every requested angle in new runs."""
    endpoint = np.isclose(trials['inputs.angle_deg'] % 360, 180, atol=1e-8, rtol=0)
    return ~(endpoint & trials['run_id'].str.split('/').str[0].isin(LEGACY_BATCHES))


def load_trial_dataset(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Основной датасет не найден: {path}')
    exact_columns = ['inputs.angle_deg', 'inputs.force_n_per_jaw']
    data = pd.read_csv(path, encoding='utf-8-sig', low_memory=False,
                       dtype=dict.fromkeys(exact_columns, str))
    required = ['part_id', 'run_id', 'inputs.offset_x_m', 'inputs.angle_deg',
                'inputs.force_n_per_jaw', 'success']
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f'В датасете отсутствуют колонки: {sorted(missing)}')
    if data.empty:
        raise ValueError('Основной датасет пуст')
    if data[['part_id', 'run_id']].isna().any().any():
        raise ValueError('В датасете отсутствуют идентификаторы детали или серии')
    text_columns = [column for column in data
                    if pd.api.types.is_object_dtype(data[column].dtype)
                    or pd.api.types.is_string_dtype(data[column].dtype)]
    for column in text_columns:
        data[column] = data[column].map(
            lambda value: json.loads(value) if isinstance(value, str)
            and value.lstrip().startswith(('[', '{')) else value)
    success = data['success'].astype(str).str.lower()
    if not success.isin(['true', 'false']).all():
        raise ValueError('Колонка success должна содержать True/False')
    data['success'] = success.eq('true')
    for column in required[2:5]:
        data[column] = (data[column].map(float) if column in exact_columns
                        else pd.to_numeric(data[column], errors='raise'))
        if not np.isfinite(data[column]).all():
            raise ValueError(f'Некорректные числа в {column}')
    data['batch_id'] = data['run_id'].map(lambda value: str(value).rsplit('/', 1)[0])
    return data


def plot_frame(trials):
    """Подготовить производную таблицу графиков, сохранив исходный датасет неизменным."""
    data = trials.copy()
    data['offset_mm'] = (data['inputs.offset_x_m'] * 1000).round(6)
    data['angle_deg'] = data['inputs.angle_deg']
    data['force_n'] = data['inputs.force_n_per_jaw'].round(6)
    for index, axis in enumerate('xyz'):
        data[f'rotation_max_{axis}_deg'] = data['final.rotation_max_abs_xyz_deg'].map(
            lambda value, i=index: value[i] if isinstance(value, list) else np.nan)
    return data.drop_duplicates(['offset_mm', 'angle_deg', 'force_n'], keep='last')


def trial_grid(trials):
    """Плановые диапазоны берутся из колонок CSV, без чтения manifest.json."""
    result = []
    for metadata, observed, scale in [('manifest.offsets_mm', 'inputs.offset_x_m', 1000),
                                      ('manifest.angles_deg', 'inputs.angle_deg', 1),
                                      ('manifest.forces_n', 'inputs.force_n_per_jaw', 1)]:
        values = [tuple(value) for value in trials.get(metadata, []) if isinstance(value, list)]
        if values and any(value != values[0] for value in values):
            raise ValueError(f'В выбранной серии конфликтуют диапазоны {metadata}')
        result.append(sorted(map(float, values[0])) if values else
                      sorted((pd.to_numeric(trials[observed]) * scale).round(6).unique().tolist()))
    return tuple(result)


def complete_run_trials(trials):
    """Validate each run against its own grid and return keys for complete runs."""
    complete = []
    incomplete = []
    columns = ['inputs.offset_x_m', 'inputs.angle_deg', 'inputs.force_n_per_jaw']
    grid_columns = ['manifest.offsets_mm', 'manifest.angles_deg', 'manifest.forces_n']
    for run_id, run in trials.groupby('run_id', sort=False):
        if run.part_id.nunique() != 1:
            raise ValueError(f'В серии {run_id} смешаны идентификаторы деталей')
        if not all(any(isinstance(value, list) for value in run.get(column, []))
                   for column in grid_columns):
            raise ValueError(f'В серии {run_id} отсутствует сетка манифеста')
        offsets, angles, forces = trial_grid(run)
        if any(len(values) != len(set(values)) for values in (offsets, angles, forces)):
            raise ValueError(f'В сетке манифеста {run_id} есть дубликаты')
        expected = set(product(np.round(offsets, 6), angles, forces))
        observed = run[columns].copy()
        observed[columns[0]] = (observed[columns[0]] * 1000).round(6)
        actual = set(observed.itertuples(index=False, name=None))
        if len(actual) != len(run) or not actual.issubset(expected):
            raise ValueError(f'В серии {run_id} есть повторы или опыты вне сетки манифеста')
        if actual == expected:
            complete.append(run.loc[keep_trial_angle(run), TRIAL_KEYS])
        else:
            incomplete.append(run_id)
    if not complete:
        raise ValueError('В датасете нет полных серий симуляции')
    return pd.concat(complete, ignore_index=True), incomplete


def part_folds(parts, seed=42):
    """Split unique part IDs so trial counts cannot split or reorder a group."""
    from sklearn.model_selection import KFold

    parts = np.array(sorted(set(parts)))
    folds = len(parts) if len(parts) <= 6 else 5
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(parts):
        yield parts[train], parts[test]


def settings_from_trials(trials, root):
    """Настройки для проверки координат — из CSV; внешние файлы результатов не читаются."""
    from .simulation import SimulationSettings

    settings = {}
    for field in fields(SimulationSettings):
        column = f'settings.{field.name}'
        if column not in trials:
            continue
        values = trials[column].dropna()
        if len(values):
            value = values.iloc[0]
            if isinstance(value, np.generic):
                value = value.item()
            settings[field.name] = value
    part = trials['part_id'].iloc[0]
    settings['model_path'] = Path(root) / 'data/models_pla50' / part / 'model.urdf'
    settings['jaw_path'] = Path(root) / 'data/gripper/jaw_25x20x4'
    if 'solver_iterations' in settings:
        settings['solver_iterations'] = int(settings['solver_iterations'])
    return SimulationSettings(**settings)
