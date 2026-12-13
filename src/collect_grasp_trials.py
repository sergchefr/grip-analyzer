"""Collect raw JSONL trials without deduplication or simulation dependencies.

``root`` is either the project directory or its results/grasp_sweep directory.
Rows follow sorted relative source paths, then physical JSONL line numbers.
Nested dictionaries use dotted column names; arrays remain intact (JSON in CSV).
"""
import json
import math
import os
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


# Names from XY projections of data/models_pla50/part_*/visual.obj.
PART_NAMES = {
    'part_01': 'Подкова',
    'part_02': 'Пластина с вогнутым краем',
    'part_03': 'Удлинённая деталь с круглым концом',
    'part_04': 'Пластина с продольным пазом',
    'part_05': 'Крюк',
    'part_06': 'Пластина с круглым отверстием',
}
POSE_COLUMNS = ['grasp_x_part_mm', 'grasp_y_part_mm', 'grasp_axis_part_deg']
IDENTITY_COLUMNS = ['part_id', 'part_name', 'run_id', 'source_file', 'trial_id']


def _model_path(settings, project, part):
    raw = settings.get('model_path')
    if raw and Path(raw).is_file():
        return Path(raw)
    local = project / 'data/models_pla50' / part / 'model.urdf'
    if local.is_file():
        return local
    raise ValueError('model URDF unavailable; cannot verify centre of mass')


def _com_offset(model):
    robot = ET.parse(model).getroot()
    links = robot.findall('link')
    if len(links) != 1 or robot.findall('joint'):
        raise ValueError('only a rigid single-link model is supported')
    origin = links[0].find('inertial/origin')
    return np.array([float(v) for v in
                     (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()])


def _pose(record, settings, com):
    pose = record.get('initial_pose')
    if pose is not None:
        if pose.get('frame') != 'urdf_link_com_centered' or not np.allclose(com, 0):
            raise ValueError('unverified saved pose frame')
        q = np.asarray(pose['part_orientation_xyzw'], dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
            raise ValueError('invalid initial quaternion')
        x, y, z, w = q / np.linalg.norm(q)
        rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        center = rotation.T @ (np.array(pose['gripper_midpoint_m']) - pose['part_position_m'])
        axis = rotation.T @ np.array(pose['closing_axis_world'])
        source = 'saved_initial_pose'
    else:
        # Historical simulator: loadURDF([offset_x,0,z], yaw(angle)).
        # Translation is in WORLD X, not in the rotated model frame.
        # Mesh preparation subtracts CAD COM, with no extra mesh rotation.
        inputs = record['inputs']
        theta = math.radians(float(inputs['angle_deg']))
        d = float(inputs['offset_x_m'])
        c, s = math.cos(theta), math.sin(theta)
        mode = settings.get('placement_mode', 'world_x')
        if mode == 'world_x':
            center = np.array([-d*c, d*s, 0.]) - com
        elif mode == 'part_point':
            center = np.array([d, 0., 0.]) - com
        else:
            raise ValueError(f'unknown placement_mode: {mode}')
        axis = np.array([s, c, 0.])  # jaws translate along world Y
        source = 'restored_inputs'
    if not np.isfinite(center).all() or not np.isfinite(axis).all() or np.linalg.norm(axis[:2]) < 1e-12:
        raise ValueError('non-finite pose or undefined projected closing axis')
    angle = math.degrees(math.atan2(axis[1], axis[0])) % 180
    return (*[0. if abs(v*1000) < 1e-10 else v*1000 for v in center[:2]],
            0. if min(angle, 180-angle) < 1e-10 else angle, source)


def collect_trials(root):
    """Return every complete raw trial, including failures and repeated inputs.

    A missing legacy placement_mode means world_x, as in the historical writer.
    Missing/unsupported pose information produces NA and one warning per source.
    A truncated final JSONL line is skipped with a warning; other corrupt JSON fails.
    """
    root = Path(root).resolve()
    sweep = root / 'results/grasp_sweep' if (root / 'results/grasp_sweep').is_dir() else root
    project = sweep.parent.parent if sweep.name == 'grasp_sweep' else root
    rows = []
    for path in sorted(sweep.rglob('results.jsonl'), key=lambda p: p.relative_to(sweep).as_posix()):
        if 'plots' in path.relative_to(sweep).parts:
            continue
        manifest_path = path.with_name('manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig')) if manifest_path.exists() else {}
        lines = path.read_text(encoding='utf-8-sig').splitlines(keepends=True)
        failures = []
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if line_number == len(lines) and not line.endswith('\n'):
                    warnings.warn(f'{path}:{line_number}: skipped incomplete final trial', stacklevel=2)
                    continue
                raise ValueError(f'{path}:{line_number}: invalid JSON') from error
            settings = {**manifest.get('simulation_settings', {}), **record.get('settings', {})}
            model_name = PureWindowsPath(settings.get('model_path', '')).parent.name
            part = model_name or manifest.get('part') or path.parent.name
            row = pd.json_normalize(record, sep='.').iloc[0].to_dict()
            row.update(pd.json_normalize({'manifest': manifest}, sep='.').iloc[0].to_dict() if manifest else {})
            row.update(part_id=part, part_name=PART_NAMES.get(part, part),
                       run_id=path.parent.relative_to(sweep).as_posix(),
                       source_file=path.relative_to(project).as_posix(), trial_id=line_number)
            try:
                values = _pose(record, settings, _com_offset(_model_path(settings, project, part)))
            except (ValueError, KeyError, TypeError, OSError, ET.ParseError) as error:
                values = (pd.NA, pd.NA, pd.NA, pd.NA)
                failures.append(f'line {line_number}: {error}')
            row.update(zip(POSE_COLUMNS + ['pose_source'], values))
            rows.append(row)
        if failures:
            warnings.warn(f'{path}: {len(failures)} trials with unavailable pose; {failures[0]}', stacklevel=2)
    df = pd.DataFrame(rows)
    columns = IDENTITY_COLUMNS + POSE_COLUMNS + ['pose_source']
    df = df.reindex(columns=columns + sorted(set(df.columns) - set(columns)))
    return df.convert_dtypes()


def summarize_trials(trials):
    """Одна строка на деталь: число испытаний и процент удержаний, включая повторы."""
    if trials.empty:
        return pd.DataFrame(columns=['part_id', 'part_name', 'trials', 'retained_percent'])
    success = trials['success'].astype(str).str.lower()
    if not success.isin(['true', 'false']).all():
        raise ValueError('success must contain True/False')
    values = trials[['part_id', 'part_name']].copy()
    values['held'] = success.eq('true').astype(int)
    summary = values.groupby(['part_id', 'part_name'], as_index=False, dropna=False).agg(
        trials=('held', 'size'), retained_percent=('held', 'mean'))
    summary['retained_percent'] = (summary['retained_percent'] * 100).round(2)
    return summary


def export_trials_dataset(root, *, output=None, trials=None):
    """Конвертировать служебные JSONL в основной CSV; вернуть Path готового датасета.

    root — корень проекта или results/grasp_sweep. Если trials передан, сохраняется
    именно этот снимок collect_trials без повторного чтения исходных файлов.
    CSV заменяется атомарно после завершения записи; исходные файлы не меняются.
    """
    project = Path(root).resolve()
    if project.name == 'grasp_sweep':
        project = project.parent.parent
    data = collect_trials(root) if trials is None else trials
    if data.empty:
        raise ValueError('Нет завершённых опытов для экспорта в основной датасет')
    output = Path(output) if output is not None else project / 'data/processed/grasp_trials.csv'
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    export = data.copy()
    for column in export:
        export[column] = export[column].map(lambda v: json.dumps(v, ensure_ascii=False)
                                           if isinstance(v, (list, dict)) else v)
    with NamedTemporaryFile(dir=output.parent, suffix='.tmp', delete=False) as stage:
        temporary = Path(stage.name)
    try:
        export.to_csv(temporary, index=False, encoding='utf-8-sig')
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main():
    project = Path(__file__).resolve().parents[1]
    df = collect_trials(project)
    print(summarize_trials(df).to_string(index=False))
    output = export_trials_dataset(project, trials=df)
    print(f'\nCSV: {output}\nTotal: {len(df)}')


if __name__ == '__main__':
    main()
