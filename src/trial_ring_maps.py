"""Ring heatmaps from the collected trial dataset; no simulations are run."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd

from .grasp_section_map import section_loops, _section_patch


def plot_trial_ring_maps(trials, part_id, root='.'):
    """Return (figure, minima) for one part, with one panel per signed offset.

    Angle = grasp_axis_part_deg in the fixed part frame, modulo 180 degrees.
    Colour = minimum observed successful force across all runs. Unsuccessful
    angles are grey, untested directions stay blank. No angular interpolation.
    """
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
    low, high = data.force_n.min(), data.force_n.max()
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
            color = cmap(norm(row.minimum_force_n)) if held else '#aaaaaa'
            for opposite in (0, 180):
                ax.add_patch(Wedge((0, 0), radius, row.axis_deg + opposite - width/2,
                                   row.axis_deg + opposite + width/2, width=thickness,
                                   facecolor=color, edgecolor='white', linewidth=.25,
                                   hatch=None if held else '//'))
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
                    label='Минимальное успешное усилие на губку, Н', shrink=.75)
    name = data.part_name.iloc[0]
    figure.suptitle(f'{part_id} — {name}\nСечение детали и угол оси смыкания в системе детали')
    legend_ax = list(axes.flat)[-1]
    if len(offsets) < rows * columns:
        legend_ax.set_visible(True)
        legend_ax.axis('off')
    legend_ax.legend(handles=[Patch(facecolor='#aaaaaa', hatch='//',
                                   label='Угол испытан, удержания нет')], loc='lower center')
    figure.supxlabel('0° вдоль X детали, 90° вдоль Y. Секторы повторяются через 180°.\n'
                       'Пробел — направление не испытано. Минимум по всем сохранённым сериям; без интерполяции.')
    return figure, minima
