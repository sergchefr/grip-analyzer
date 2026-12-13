"""Графики сохранённого перебора; не запускают симуляцию."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_sweep_results(run_dir):
    """Загрузить JSONL, пропустив недописанную последнюю строку активного прогона."""
    path = Path(run_dir) / 'results.jsonl'
    records = []
    lines = path.read_text(encoding='utf-8').splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith('\n'):
                break
            raise
    if not records:
        raise ValueError('Пока нет завершённых опытов в results.jsonl')
    df = pd.json_normalize(records, sep='.')
    df['offset_mm'] = (df['inputs.offset_x_m'] * 1000).round(6)
    df['angle_deg'] = df['inputs.angle_deg']
    df['force_n'] = df['inputs.force_n_per_jaw'].round(6)
    for index, axis in enumerate('xyz'):
        df[f'rotation_max_{axis}_deg'] = df['final.rotation_max_abs_xyz_deg'].map(
            lambda value, i=index: value[i] if isinstance(value, list) else np.nan)
    return df.drop_duplicates(['offset_mm', 'angle_deg', 'force_n'], keep='last')


def minimum_force_tables(df, offsets, angles, forces):
    """Минимум наблюдаемых успешных усилий и число проведённых опытов в точке."""
    subset = df[df['force_n'].isin(forces)]
    counts = subset.groupby(['angle_deg', 'offset_mm'])['force_n'].nunique().unstack()
    successful = subset[subset['success']]
    minimum = successful.groupby(['angle_deg', 'offset_mm'])['force_n'].min().unstack()
    return (minimum.reindex(index=angles, columns=offsets),
            counts.reindex(index=angles, columns=offsets).fillna(0).astype(int))


def _heatmap(ax, values, offsets, angles, *, title, cmap, vmin, vmax, label):
    colors = plt.get_cmap(cmap).with_extremes(bad='#eeeeee')
    image = ax.imshow(values.to_numpy(dtype=float), origin='lower', aspect='auto',
                      cmap=colors, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(offsets)), [f'{v:g}' for v in offsets])
    ax.set_yticks(range(len(angles)), [f'{v:g}' for v in angles])
    ax.set_xlabel('Смещение по X, мм')
    ax.set_ylabel('Угол вокруг Z, °')
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, label=label, shrink=0.85)
    return image


def plot_minimum_force(df, offsets, angles, forces):
    minimum, counts = minimum_force_tables(df, offsets, angles, forces)
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    _heatmap(ax, minimum, offsets, angles, title='Минимальное успешное усилие на одну губку',
             cmap='viridis', vmin=min(forces), vmax=max(forces), label='Усилие, Н')
    for row in range(len(angles)):
        for col in range(len(offsets)):
            value, count = minimum.iloc[row, col], counts.iloc[row, col]
            if pd.notna(value):
                text = f'{value:g}' + ('*' if count < len(forces) else '')
                color = 'white' if value < (min(forces) + max(forces)) / 2 else 'black'
            else:
                text = '—' if count == 0 else '×' if count == len(forces) else '?'
                color = 'black'
            ax.text(col, row, text, ha='center', va='center', color=color, fontsize=10)
    fig.suptitle('× — успеха нет; — — нет опытов; ? — перебор не завершён\n'
                 '* — минимум среди проведённых опытов, пока может уменьшиться', fontsize=10)
    return fig


def plot_force_curves(df, offsets, angles, forces, *, offset_mm=0, angle_deg=0):
    if offset_mm not in offsets or angle_deg not in angles:
        raise ValueError('Выберите смещение и угол из диапазонов перебора')
    subset = df[np.isclose(df['offset_mm'], offset_mm) & np.isclose(df['angle_deg'], angle_deg)]
    data = subset.set_index('force_n').reindex(forces)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for field, label in [('sag_total_mm', 'Общая'), ('sag_lift_mm', 'За подъём'),
                         ('sag_hold_mm', 'За выдержку')]:
        axes[0].plot(forces, pd.to_numeric(data[f'final.{field}']), '.-', label=label)
    axes[0].axhline(0, color='gray', linewidth=0.7)
    axes[0].set_ylabel('Просадка центра относительно схвата, мм')
    axes[0].set_title('Просадка: плюс — опускание центра')
    for field, label in [('final.rotation_max_total_deg', 'Общий угол, максимум'),
                         ('rotation_max_x_deg', 'X, максимум |угла|'),
                         ('rotation_max_y_deg', 'Y, максимум |угла|'),
                         ('rotation_max_z_deg', 'Z, максимум |угла|')]:
        axes[1].plot(forces, pd.to_numeric(data[field]), '.-', label=label)
    axes[1].set_ylabel('Изменение ориентации от начала подъёма, °')
    axes[1].set_title('Проворот за подъём и выдержку')
    for ax in axes:
        # Флажки результатов не заменяют отсутствующие измерения нулями.
        for success, color, label in [(True, '#159447', 'Удержана'), (False, '#d52d2d', 'Провал')]:
            found = subset[subset['success'] == success]
            ax.scatter(found['force_n'], [0.02] * len(found), transform=ax.get_xaxis_transform(),
                       color=color, marker='|', s=80, label=label)
        ax.set_xlabel('Усилие на одну губку, Н')
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f'Смещение {offset_mm:g} мм, угол {angle_deg:g}°; '
                 f'проведено {len(subset)}/{len(forces)} опытов')
    return fig


def plot_metric_maps(df, offsets, angles, forces, *, force_n=1.0):
    if not any(np.isclose(force_n, value) for value in forces):
        raise ValueError('Выберите усилие из диапазона перебора')
    subset = df[np.isclose(df['force_n'], force_n)]
    fields = [('final.sag_lift_mm', 'Просадка за подъём, мм'),
              ('final.sag_hold_mm', 'Просадка за выдержку, мм'),
              ('final.rotation_max_total_deg', 'Максимальный общий проворот, °')]
    grids = [subset.pivot(index='angle_deg', columns='offset_mm', values=field)
             .reindex(index=angles, columns=offsets) for field, _ in fields]
    sag_values = np.concatenate([grid.to_numpy(dtype=float).ravel() for grid in grids[:2]])
    finite = sag_values[np.isfinite(sag_values)]
    limit = max(float(np.max(np.abs(finite))), 0.01) if finite.size else 1
    rotations = grids[2].to_numpy(dtype=float)
    finite_rotation = rotations[np.isfinite(rotations)]
    rotation_limit = max(float(np.max(finite_rotation)), 0.01) if finite_rotation.size else 1
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    for index, (ax, grid, (_, title)) in enumerate(zip(axes, grids, fields)):
        _heatmap(ax, grid, offsets, angles, title=title,
                 cmap='coolwarm' if index < 2 else 'magma',
                 vmin=-limit if index < 2 else 0,
                 vmax=limit if index < 2 else rotation_limit,
                 label='мм' if index < 2 else 'градусы')
        for _, result in subset[~subset['success']].iterrows():
            ax.plot(offsets.index(result['offset_mm']), angles.index(result['angle_deg']),
                    'x', color='#00b5c8', markersize=8, markeredgewidth=2)
    fig.suptitle(f'Усилие {force_n:g} Н на губку. Бирюзовый × — провал; '
                 'серый фон — нет измерения. Просадка включает влияние поворота.')
    return fig
