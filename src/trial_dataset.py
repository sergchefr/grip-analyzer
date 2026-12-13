"""Чтение единственного аналитического датасета grasp_trials.csv без обращения к исходным сериям."""
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_trial_dataset(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Основной датасет не найден: {path}')
    data = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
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
        data[column] = pd.to_numeric(data[column], errors='raise')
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
