"""Images for comparing scores, candidate geometry and simulation actions."""

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.engineered_dataset import X_MM
from .geometry import JAW_WIDTH_MM
from .imaging import overlay


def save_bgr(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Unable to encode {path}")
    path.write_bytes(encoded.tobytes())


def render_action(image, projection, pose, force, fallback=False):
    center = (pose.upper + pose.lower) / 2
    half = pose.tangent * JAW_WIDTH_MM / 2
    segments = [projection.to_px(pair) for pair in (
        (pose.upper, pose.lower), (pose.upper - half, pose.upper + half),
        (pose.lower - half, pose.lower + half),
    )]
    return overlay(image, segments, projection.to_px(center)[0], force, fallback)


def action_title(row):
    distance = np.hypot(row.touch_center_x_mm - row.com_x_mm,
                        row.touch_center_y_mm - row.com_y_mm)
    return (f"score {row.score:.4f} | {row.force_n_per_jaw:g} N/jaw | "
            f"axis {row.grasp_axis_part_deg:g}° | scene offset {row.offset_mm:g} mm\n"
            f"opening {row.opening_mm:.2f} mm | distance to COM {distance:.2f} mm")


def save_figure(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def compare_images(images, titles, path, *, columns=2):
    columns = min(columns, len(images))
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, 5.2 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
    save_figure(fig, path)


def geometry_plot(path, image, contour, projection, pose, selected):
    fig, ax = plt.subplots(figsize=(13, 9), layout="constrained")
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def line(points, color, width=1, **options):
        ax.plot(*projection.to_px(points).T, color=color, lw=width, **options)

    def arrow(start, end, color, width):
        a, b = projection.to_px([start, end])
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="->", color=color, lw=width))

    line(np.vstack((contour, contour[0])), "#48f992", 1.1)
    center = (pose.upper + pose.lower) / 2
    for point, color, mark in ((pose.centroid, "white", "+"), (center, "cyan", "o")):
        ax.scatter(*projection.to_px(point)[0], c=color, marker=mark, s=90, zorder=5)
    for side, sign, jaw, contact, samples, profile in zip(
        ("upper", "lower"), (1, -1), (pose.upper, pose.lower), pose.contacts,
        pose.profile_points, pose.profiles,
    ):
        half = pose.tangent * JAW_WIDTH_MM / 2
        line([jaw - half, jaw + half], "#49dbff", 3)
        for x, point, (hit, gap, nx, ny, _) in zip(X_MM, samples, profile):
            anchor = jaw + x * pose.tangent + sign * 2 * pose.normal
            if not hit:
                line([anchor, anchor - sign * (pose.opening + 4) * pose.normal],
                     "#abafbe", .5, ls=":", alpha=.65)
                continue
            line([anchor, point], "#ffe477", .65, alpha=.85)
            if gap <= .5:
                ax.scatter(*projection.to_px(point)[0], color="#ff9a42", s=18, zorder=4)
            if np.isfinite([nx, ny]).all():
                arrow(point, point + 2.5 * (nx * pose.tangent + ny * pose.normal), "#ff7dce", .8)
        ax.scatter(*projection.to_px(contact)[0], c="#ff9a42", s=62, edgecolor="#101010", zorder=5)
        nx, ny = (selected[f"{side}_effective_normal_{axis}"] for axis in ("t", "n"))
        if np.isfinite([nx, ny]).all():
            arrow(contact, contact + 7 * (nx * pose.tangent + ny * pose.normal), "#d8a6ff", 2.7)
        arrow(jaw, jaw + .32 * (center - jaw), "#19edff", 2.7)
    ax.legend(handles=[Line2D([0], [0], color=color, label=label, marker=marker) for label, color, marker in (
        ("Outer contour", "#48f992", ""), ("Outer COM", "white", "+"), ("Grasp centre", "cyan", "o"),
        ("Jaws / closing direction", "#49dbff", ""), ("Measurement rays", "#ffe477", ""),
        ("Missing rays", "#abafbe", ""), ("Contact / gap ≤ 0.5 mm", "#ff9a42", "o"),
        ("Sample normals", "#ff7dce", ""), ("Effective normals", "#d8a6ff", ""),
    )], loc="upper left", facecolor="#222222", labelcolor="white", fontsize=9, ncol=2)
    ax.set_title(action_title(selected))
    ax.axis("off")
    save_figure(fig, path)


def score_plots(ranked, best, chosen, threshold, directory):
    forces = [None, 1.1, 2, 4, 6, 10]
    vmax = max(float(ranked.score.max()), .001)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for ax, force in zip(axes.flat, forces):
        values = ranked if force is None else ranked.loc[ranked.force_n_per_jaw.eq(force)]
        pivot = values.pivot_table(index="grasp_axis_part_deg", columns="offset_mm",
                                   values="score", aggfunc="max")
        # Simulator offset moves the part. The signed physical jaw offset is its negative.
        heat = ax.pcolormesh(-pivot.columns.to_numpy(), pivot.index, pivot.to_numpy(),
                             shading="nearest", cmap="viridis", vmin=0, vmax=vmax)
        for row, mark, color, label in ((best, "*", "white", "Global max"),
                                       (chosen, "x", "red", "Selected")):
            ax.scatter(-row.offset_mm, row.grasp_axis_part_deg, marker=mark, c=color, label=label)
        ax.set(xlabel="Jaw offset along tangent (mm)", ylabel="Closing axis (deg)",
               title="Max across forces" if force is None else f"{force:g} N/jaw")
    axes.flat[0].legend(loc="best")
    fig.colorbar(heat, ax=list(axes.flat), label="Score")
    save_figure(fig, directory / "heatmap.png")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for row in ranked.drop_duplicates("pose_id").head(5).itertuples():
        curve = ranked.loc[ranked.pose_id.eq(row.pose_id)].sort_values("force_n_per_jaw")
        ax.plot(curve.force_n_per_jaw, curve.score, "-o", ms=3,
                label=f"{row.grasp_axis_part_deg:g}°, jaw offset {-row.offset_mm:g} mm")
    if threshold is not None:
        ax.axhline(threshold, color="black", ls="--", label=f"Threshold {threshold:g}")
    ax.legend()
    ax.set(xlabel="Force (N/jaw)", ylabel="Model score", title="Five highest scoring unique poses")
    save_figure(fig, directory / "force_curves.png")
