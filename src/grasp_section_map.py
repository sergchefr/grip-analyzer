"""Кольцевая карта начальных поз захвата в системе центрированной URDF-сетки."""
import ast
import csv
from dataclasses import replace
from itertools import combinations
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.path import Path as PlotPath
from matplotlib.patches import Circle, Patch, PathPatch, Wedge
import numpy as np
import pandas as pd
import pybullet as p

from .simulation import ROOT, SimulationSettings, initial_scene_pose


def settings_from_manifest(manifest):
    raw = dict(manifest['simulation_settings'])
    raw.setdefault('placement_mode', 'world_x')  # Старые серии — только старый режим.
    if not Path(raw.get('model_path', '')).is_file():
        raw['model_path'] = ROOT / 'data/models_pla50' / manifest['part'] / 'model.urdf'
    return SimulationSettings(**raw)


def pose_in_part(pose):
    """Обратное преобразование именно link/mesh-позы, не инерциальной системы Bullet."""
    rotation = np.asarray(p.getMatrixFromQuaternion(pose['part_orientation_xyzw'])).reshape(3, 3)
    center = rotation.T @ (np.array(pose['gripper_midpoint_m']) - pose['part_position_m'])
    direction = rotation.T @ np.array(pose['closing_axis_world'])
    angle = math.degrees(math.atan2(direction[1], direction[0])) % 360
    return center, angle


def coordinate_demo(model_path, offset_mm=20, angles=(0, 90), placement_mode='world_x', settings=None):
    settings = (replace(settings, model_path=model_path, placement_mode=placement_mode) if settings else
                SimulationSettings(model_path=model_path, placement_mode=placement_mode))
    records = []
    for angle in angles:
        pose = initial_scene_pose(angle, offset_mm / 1000, settings)
        center, direction = pose_in_part(pose)
        records.append(dict(mode=placement_mode, offset_mm=offset_mm, angle_deg=angle,
                            center_x_mm=center[0] * 1000, center_y_mm=center[1] * 1000,
                            section_z_mm=center[2] * 1000,
                            closing_line_deg=direction % 180))
    return pd.DataFrame(records)


def _array(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _read_records(run_dir):
    path = run_dir / 'results.jsonl'
    if path.exists():
        lines = path.read_text(encoding='utf-8').splitlines(keepends=True)
        records = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1 and not line.endswith('\n'):
                    break
                raise
        return records
    with (run_dir / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _record_pose(record, angle, offset, settings):
    if isinstance(record.get('initial_pose'), dict):
        pose = record['initial_pose']
    elif record.get('initial_pose.frame') == 'urdf_link_com_centered':
        pose = {name: _array(record[f'initial_pose.{name}']) for name in (
            'part_position_m', 'part_orientation_xyzw', 'gripper_midpoint_m', 'closing_axis_world')}
        pose['frame'] = 'urdf_link_com_centered'
    else:
        # Исторические CSV/JSONL содержат финальную позу: использовать её здесь нельзя.
        pose = initial_scene_pose(angle, offset / 1000, settings)
    if pose.get('frame') != 'urdf_link_com_centered':
        raise ValueError('Unknown initial pose frame; expected urdf_link_com_centered')
    return pose


def _success(record):
    value = record.get('success', record.get('reason') == 'held')
    if isinstance(value, str):
        if value.lower() not in ('true', 'false'):
            raise ValueError(f'Invalid success: {value}')
        return value.lower() == 'true'
    return bool(value)


def build_pose_table(run_dir, center_tolerance_mm=1e-5):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    settings = settings_from_manifest(manifest)
    tested = {}
    for record in _read_records(run_dir):
        inputs = record.get('inputs', record)
        offset = round(float(inputs.get('offset_x_m', inputs.get('inputs.offset_x_m'))) * 1000, 6)
        angle = float(inputs.get('angle_deg', inputs.get('inputs.angle_deg')))
        force = float(inputs.get('force_n_per_jaw', inputs.get('inputs.force_n_per_jaw')))
        tested.setdefault((offset, angle), {})[force] = record
    expected_forces = set(map(float, manifest['forces_n']))
    rows = []
    centers = []
    for offset in manifest['offsets_mm']:
        for angle in manifest['angles_deg']:
            samples = tested.get((offset, angle), {})
            poses = [_record_pose(record, angle, offset, settings) for record in samples.values()]
            pose = poses[0] if poses else initial_scene_pose(angle, offset / 1000, settings)
            center, direction = pose_in_part(pose)
            center_mm = center * 1000
            if any(not np.allclose(pose_in_part(other)[0] * 1000, center_mm,
                                   atol=center_tolerance_mm, rtol=0) for other in poses):
                raise ValueError('Initial positions differ across forces of the same pose')
            center_id = next((i for i, c in enumerate(centers)
                              if np.linalg.norm(center_mm - c) <= center_tolerance_mm), None)
            if center_id is None:
                center_id = len(centers)
                centers.append(center_mm)
            outcomes = {force: _success(record) for force, record in samples.items()
                        if force in expected_forces}
            successful = [force for force, success in outcomes.items() if success]
            line = direction % 180
            if min(abs(line), abs(line - 180)) < 1e-6:
                line = 0.0
            rows.append(dict(offset_mm=offset, angle_deg=angle, center_id=center_id,
                center_x_mm=center_mm[0], center_y_mm=center_mm[1], section_z_mm=center_mm[2],
                closing_direction_deg=direction, closing_line_deg=round(line, 6),
                minimum_force_n=min(successful) if successful else np.nan,
                tested_forces=len(outcomes), expected_forces=len(expected_forces),
                complete=set(outcomes) == expected_forces, outcomes=outcomes,
                pose_source='saved' if poses and ('initial_pose' in next(iter(samples.values()))
                           or 'initial_pose.frame' in next(iter(samples.values()))) else 'restored',
                opposite_disagreement=False))
    table = pd.DataFrame(rows)
    for offset, group in table.groupby('offset_mm'):
        xy = group[['center_x_mm', 'center_y_mm']].to_numpy()
        invariant = bool(np.all(np.linalg.norm(xy - xy[0], axis=1) <= center_tolerance_mm))
        table.loc[group.index, 'center_invariant_for_offset'] = invariant
    comparisons = []
    for _, group in table.groupby('offset_mm'):
        for i, j in combinations(group.index, 2):
            a, b = table.loc[i], table.loc[j]
            if not math.isclose((b.angle_deg - a.angle_deg) % 360, 180, abs_tol=1e-6):
                continue
            if not a.tested_forces or not b.tested_forces:
                continue
            common = set(a.outcomes) & set(b.outcomes)
            differing = sorted(f for f in common if a.outcomes[f] != b.outcomes[f])
            min_diff = (pd.isna(a.minimum_force_n) != pd.isna(b.minimum_force_n) or
                        (pd.notna(a.minimum_force_n) and pd.notna(b.minimum_force_n) and
                         not math.isclose(a.minimum_force_n, b.minimum_force_n, abs_tol=1e-9)))
            disagreement = bool(differing or min_diff)
            if disagreement:
                table.loc[[i, j], 'opposite_disagreement'] = True
            comparisons.append(dict(offset_mm=a.offset_mm, angle_a_deg=a.angle_deg,
                angle_b_deg=b.angle_deg, same_center=a.center_id == b.center_id,
                minimum_a_n=a.minimum_force_n, minimum_b_n=b.minimum_force_n,
                complete_a=a.complete, complete_b=b.complete,
                common_forces=len(common), differing_forces_n=differing,
                disagreement=disagreement))
    return table, pd.DataFrame(comparisons), manifest, settings


def section_loops(model_path, z_m, tolerance_m=1e-8):
    """Сечение визуальной URDF-сетки; координаты OBJ уже центрированы конвертером."""
    model_path = Path(model_path)
    visual = ET.parse(model_path).getroot().find('link/visual')
    mesh = visual.find('geometry/mesh')
    scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
    origin = visual.find('origin')
    xyz = np.zeros(3) if origin is None else np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    rpy = np.zeros(3) if origin is None else np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
    rotation = np.array(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(rpy))).reshape(3, 3)
    vertices, triangles = [], []
    for line in (model_path.parent / mesh.get('filename')).read_text(encoding='utf-8').splitlines():
        words = line.split()
        if words and words[0] == 'v':
            vertices.append(rotation @ (np.array(list(map(float, words[1:4]))) * scale) + xyz)
        elif words and words[0] == 'f':
            ids = [int(value.split('/')[0]) for value in words[1:]]
            ids = [value - 1 if value > 0 else len(vertices) + value for value in ids]
            triangles.extend((ids[0], ids[i], ids[i + 1]) for i in range(1, len(ids) - 1))
    vertices = np.asarray(vertices)
    segments = set()
    points = {}
    for triangle in triangles:
        tri = vertices[list(triangle)]
        distances = tri[:, 2] - z_m
        if np.all(distances > tolerance_m) or np.all(distances < -tolerance_m):
            continue
        if np.all(np.abs(distances) <= tolerance_m):
            raise ValueError('Section coincides with a face; use the middle of the jaw pad')
        hits = {}
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if abs(distances[i]) <= tolerance_m:
                point = tri[i, :2]
            elif distances[i] * distances[j] < 0:
                point = (tri[i] + (tri[j] - tri[i]) * (-distances[i]) /
                         (distances[j] - distances[i]))[:2]
            else:
                continue
            key = tuple(np.round(point / tolerance_m).astype(int))
            hits[key] = point
        if len(hits) == 2:
            keys = sorted(hits)
            segments.add(tuple(keys))
            points.update(hits)
    if not segments:
        raise ValueError(f'No section at Z={z_m * 1000:g} mm in {model_path}')
    neighbors = {}
    for a, b in segments:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    if any(len(values) != 2 for values in neighbors.values()):
        raise ValueError('Section is not a set of closed contours')
    loops, remaining = [], set(neighbors)
    while remaining:
        start = min(remaining)
        chain, previous, current = [], None, start
        while True:
            chain.append(points[current] * 1000)
            remaining.discard(current)
            following = next(value for value in sorted(neighbors[current]) if value != previous)
            previous, current = current, following
            if current == start:
                break
        loops.append(np.array(chain))
    return loops


def _section_patch(loops):
    vertices, codes = [], []
    for loop in loops:
        depth = sum(PlotPath(other).contains_point(loop[0]) for other in loops if other is not loop)
        area = np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - loop[:, 1] * np.roll(loop[:, 0], -1))
        if (area > 0) != (depth % 2 == 0):
            loop = loop[::-1]
        vertices.extend([*loop, loop[0]])
        codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(loop) - 1) + [PlotPath.CLOSEPOLY])
    return PathPatch(PlotPath(vertices, codes), facecolor='#ededdf', edgecolor='#363d42', linewidth=1.1)


def _different(a, b):
    common = set(a.outcomes) & set(b.outcomes)
    return (any(a.outcomes[f] != b.outcomes[f] for f in common) or
            pd.isna(a.minimum_force_n) != pd.isna(b.minimum_force_n) or
            (pd.notna(a.minimum_force_n) and pd.notna(b.minimum_force_n) and
             not math.isclose(a.minimum_force_n, b.minimum_force_n, abs_tol=1e-9)))


def plot_section_force_map(run_dir, *, max_radius_mm=3.0, radius_fraction=0.42,
                           sector_fraction=0.80, center_tolerance_mm=1e-5, dpi=180):
    """Создать PNG и таблицы пересчёта для одной детали одной серии."""
    if max_radius_mm <= 0 or not 0 < radius_fraction < 0.5 or not 0 < sector_fraction < 1:
        raise ValueError('Invalid ring/sector size')
    run_dir = Path(run_dir)
    table, comparisons, manifest, settings = build_pose_table(run_dir, center_tolerance_mm)
    heights = table['section_z_mm'].to_numpy()
    if np.ptp(heights) > center_tolerance_mm:
        raise ValueError('Initial jaw-pad heights differ; separate sections are required')
    loops = section_loops(settings.model_path, heights[0] / 1000)
    centers = table.drop_duplicates('center_id').set_index('center_id')
    xy = centers[['center_x_mm', 'center_y_mm']].to_numpy()
    radii = {}
    for identifier, point in zip(centers.index, xy):
        distances = np.linalg.norm(xy - point, axis=1)
        neighbors = distances[distances > center_tolerance_mm]
        radii[identifier] = min(max_radius_mm, radius_fraction * neighbors.min()) if neighbors.size else max_radius_mm
    table['ring_radius_mm'] = table['center_id'].map(radii)
    directions = np.sort(table['closing_line_deg'].unique())
    gaps = np.diff(np.r_[directions, directions[0] + 180])
    width = sector_fraction * (gaps[gaps > 1e-6].min() if len(directions) > 1 else 10)
    forces = manifest['forces_n']
    norm = Normalize(min(forces), max(forces) if max(forces) > min(forces) else min(forces) + 1)
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(13, 9), layout='constrained')
    ax.add_patch(_section_patch(loops))
    for identifier, row in centers.iterrows():
        x, y = row.center_x_mm, row.center_y_mm
        ax.add_patch(Circle((x, y), radii[identifier], facecolor='none', edgecolor='#b4bec5', linewidth=.35))
        ax.plot(x, y, '.', color='black', markersize=1.5)
    for (identifier, direction), group in table.groupby(['center_id', 'closing_line_deg']):
        measured = group[group['tested_forces'] > 0]
        if measured.empty:
            continue  # Непроверенные направления остаются пробелами.
        observations = [row for _, row in measured.sort_values(['angle_deg', 'offset_mm']).iterrows()]
        conflict = any(_different(a, b) for a, b in combinations(observations, 2))
        identical = all(row.outcomes == observations[0].outcomes for row in observations)
        if not conflict and identical:
            observations = [max(observations, key=lambda row: row.tested_forces)]
        radius = radii[identifier]
        for band, row in enumerate(observations):
            outer = radius * (1 - 0.48 * band / len(observations))
            band_width = radius * 0.48 / len(observations)
            color = cmap(norm(row.minimum_force_n)) if pd.notna(row.minimum_force_n) else '#a7acb0'
            hatch = ('..' if not row.complete else '') if pd.notna(row.minimum_force_n) else ('//' if row.complete else 'xx')
            edge = '#c00020' if conflict or row.opposite_disagreement else '#454545'
            for opposite in (0, 180):
                ax.add_patch(Wedge((row.center_x_mm, row.center_y_mm), outer,
                                  direction + opposite - width/2, direction + opposite + width/2,
                                  width=band_width, facecolor=color, edgecolor=edge,
                                  linewidth=.7 if conflict or row.opposite_disagreement else .12, hatch=hatch))
    all_points = np.concatenate([*loops, xy])
    margin = max(4, max(radii.values()) + 1)
    ax.set_xlim(all_points[:, 0].min() - margin, all_points[:, 0].max() + margin)
    ax.set_ylim(all_points[:, 1].min() - margin, all_points[:, 1].max() + margin)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X детали от центра масс, мм')
    ax.set_ylabel('Y детали от центра масс, мм')
    ax.axhline(0, color='gray', linewidth=.4, alpha=.5)
    ax.axvline(0, color='gray', linewidth=.4, alpha=.5)
    ax.grid(alpha=.12)
    mode = settings.placement_mode
    ax.set_title(f'{manifest["part"]} · {run_dir.parent.name} · {mode}\n'
                 f'Сечение Z={heights[0]:g} мм; минимальное успешное усилие на губку')
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='Заданное усилие на одну губку, Н', shrink=.75)
    ax.legend(handles=[Patch(facecolor='#a7acb0', hatch='//', label='Все усилия проверены, успеха нет'),
                       Patch(facecolor='#a7acb0', hatch='xx', label='Пока нет успеха; перебор неполный'),
                       Patch(facecolor='white', hatch='..', label='Минимум предварительный'),
                       Patch(facecolor='white', edgecolor='#c00020', label='Расхождение повторных/противоположных опытов')],
              loc='upper left', bbox_to_anchor=(0, -.10), fontsize=8, ncol=2)
    fig.supxlabel('Сектор направлен вдоль смыкания и повторён через 180°. Пробел — угол не проверен.\n'
                  'Разные испытания — отдельные полосы: углы по возрастанию снаружи внутрь, без усреднения.', fontsize=9)
    plots = run_dir / 'plots'
    plots.mkdir(exist_ok=True)
    stem = f'minimum_force_section_{manifest["part"]}_{mode}'
    image_path = plots / f'{stem}.png'
    fig.savefig(image_path, dpi=dpi)
    table.drop(columns='outcomes').to_csv(plots / f'{stem}_poses.csv', index=False, encoding='utf-8-sig')
    comparisons.to_csv(plots / f'{stem}_opposites.csv', index=False, encoding='utf-8-sig')
    return fig, table, comparisons, image_path
