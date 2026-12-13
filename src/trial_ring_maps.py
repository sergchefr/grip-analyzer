"""Ring heatmaps from the collected trial dataset; no simulations are run."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd

from .grasp_section_map import section_loops, _section_patch


def plot_trial_ring_maps(trials, part_id, root='.', *, metric=None, metric_label=None,
                         failure_color='#aaaaaa', minimum_metric=False, score_extreme=None):
    """Return (figure, minima) for one part, with one panel per signed offset.

    Angle = grasp_axis_part_deg in the fixed part frame, modulo 180 degrees.
    By default colour is the minimum successful force. With metric, colour is
    the median measured value among successes tied at that minimum force.
    With minimum_metric=True, use the minimum over all successful trials.
    For a score on [0, 1], score_extreme='min' or 'max' includes failures.
    Untested directions stay blank.
    """
    if score_extreme not in (None, 'min', 'max') or (score_extreme and metric is None):
        raise ValueError('score_extreme requires a metric and must be min or max')
    data = trials.loc[trials['part_id'].eq(part_id)].copy()
    if data.empty:
        raise ValueError(f'No trials for {part_id}')
    data['offset_mm'] = (pd.to_numeric(data['inputs.offset_x_m']) * 1000).round(6)
    data['axis_deg'] = pd.to_numeric(data['grasp_axis_part_deg']).round(6) % 180
    data['force_n'] = pd.to_numeric(data['inputs.force_n_per_jaw'])
    success = data['success'].astype(str).str.lower().eq('true')
    valid = data[['offset_mm', 'axis_deg', 'force_n']].notna().all(axis=1)
    if not valid.all():
        import warnings
        warnings.warn(f'{(~valid).sum()} trials omitted: missing offset, axis or force', stacklevel=2)
    data = data.loc[valid].copy()
    data['successful_force'] = data['force_n'].where(success.loc[data.index])
    if data.empty:
        raise ValueError('No trials with a reconstructed pose and force')
    minima = data.groupby(['offset_mm', 'axis_deg'], as_index=False).agg(
        minimum_force_n=('successful_force', 'min'), trials=('force_n', 'size'))
    color_label = 'Минимальное успешное усилие на губку, Н'
    if metric is None:
        minima['color_value'] = minima['minimum_force_n']
        low, high = data.force_n.min(), data.force_n.max()
    else:
        keys = ['offset_mm', 'axis_deg']
        if score_extreme:
            eligible = pd.Series(True, index=data.index)
        elif minimum_metric:
            eligible = data['successful_force'].notna()
        else:
            best_force = data.groupby(keys)['successful_force'].transform('min')
            eligible = data['successful_force'].eq(best_force)
        best = data.loc[eligible, keys + [metric]].copy()
        best['color_value'] = pd.to_numeric(best[metric]).replace([np.inf, -np.inf], np.nan)
        grouped = best.groupby(keys, as_index=False)['color_value']
        if score_extreme:
            values = grouped.agg(score_extreme)
        else:
            values = grouped.min() if minimum_metric else grouped.median()
        minima = minima.merge(values, on=keys, how='left')
        measured = minima['color_value'].dropna()
        low, high = (0, 1) if score_extreme or measured.empty else (measured.min(), measured.max())
        color_label = metric_label or metric

    # Separate sections if recorded jaw heights differ. Never silently overlay
    # a section at an arbitrary height onto measurements at other heights.
    heights = (pd.to_numeric(data['settings.initial_gripper_z']) -
               pd.to_numeric(data['settings.initial_part_z'])).dropna().unique()
    if len(heights) != 1:
        raise ValueError('Expected one known section height; select a consistent set of runs')
    model = Path(root) / 'data/models_pla50' / part_id / 'model.urdf'
    loops = section_loops(model, float(heights[0]))
    offsets = sorted(minima.offset_mm.unique())
    # Keep the rotation-axis crosshair fixed; translate the outline, preserving
    # the signed placement offset. Use identical limits for all panels.
    radius = max(np.linalg.norm(np.concatenate(loops) + [offset, 0], axis=1).max()
                 for offset in offsets) * 1.15
    thickness = radius * .14
    norm = Normalize(low, high if high > low else low + 1)
    cmap = plt.get_cmap('viridis')
    columns = min(3, len(offsets))
    rows = (len(offsets) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5*columns, 5*rows),
                                squeeze=False, layout='constrained')
    for ax, offset in zip(axes.flat, offsets):
        ax.add_patch(_section_patch([loop + [offset, 0] for loop in loops]))
        group = minima.loc[minima.offset_mm.eq(offset)].sort_values('axis_deg')
        angles = group.axis_deg.to_numpy()
        # Narrow sectors with gaps: unobserved directions remain visible.
        gaps = np.diff(np.r_[angles, angles[0] + 180])
        width = min(float(gaps.min()) * .9, 15.) if len(angles) > 1 else 5.
        for row in group.itertuples():
            held = pd.notna(row.minimum_force_n)
            measured = pd.notna(row.color_value)
            color = failure_color
            if score_extreme or held:
                color = cmap(norm(row.color_value)) if measured else '#dddddd'
            hatch = None if measured or (not held and failure_color == 'white') else '//'
            for opposite in (0, 180):
                ax.add_patch(Wedge((0, 0), radius, row.axis_deg + opposite - width/2,
                                   row.axis_deg + opposite + width/2, width=thickness,
                                   facecolor=color, edgecolor='white' if held else '#666666',
                                   linewidth=.25 if held else .5,
                                   hatch=hatch))
        ax.plot(0, 0, '+', color='#333333', markersize=6)
        ax.set(xlim=(-radius*1.1, radius*1.1), ylim=(-radius*1.1, radius*1.1),
               aspect='equal', xlabel='X от прицела, мм', ylabel='Y от прицела, мм',
               title=f'Смещение детали: {offset:+g} мм')
        for angle in (0, 90, 180, 270):
            radians = np.deg2rad(angle)
            ax.text(radius*1.06*np.cos(radians), radius*1.06*np.sin(radians),
                    f'{angle % 180}°', ha='center', va='center', fontsize=8)
    for ax in list(axes.flat)[len(offsets):]:
        ax.set_visible(False)
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=list(axes.flat)[:len(offsets)],
                    label=color_label, shrink=.75)
    name = data.part_name.iloc[0]
    figure.suptitle(f'{part_id} — {name}\nСечение детали и угол оси смыкания в системе детали')
    legend_ax = list(axes.flat)[-1]
    if len(offsets) < rows * columns:
        legend_ax.set_visible(True)
        legend_ax.axis('off')
    handles = [Patch(facecolor=failure_color, edgecolor='#666666',
                     hatch=None if failure_color == 'white' else '//',
                     label='Угол испытан, удержания нет')]
    if score_extreme:
        handles = [Patch(facecolor=cmap(norm(0)), label='Балл 0'),
                   Patch(facecolor='#dddddd', hatch='//', label='Измерение отсутствует')]
    elif metric is not None:
        handles.append(Patch(facecolor='#dddddd', hatch='//', label='Удержана, измерение отсутствует'))
    legend_ax.legend(handles=handles, loc='lower center')
    description = 'Минимум по переданным опытам.'
    if score_extreme:
        description = ('Минимум балла по всем испытаниям.' if score_extreme == 'min' else
                       'Максимум балла по всем испытаниям.')
    elif metric is not None:
        description = ('Минимум метрики среди удержаний.' if minimum_metric else
                       'Метрика при минимальном успешном усилии.')
    figure.supxlabel('0° вдоль X детали, 90° вдоль Y. Секторы повторяются через 180°.\n'
                       'Пробел — направление не испытано. ' + description)
    return figure, minima
