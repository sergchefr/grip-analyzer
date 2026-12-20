"""Shared sampling of the ray profiles used to build the grasp dataset."""

import numpy as np


LOCAL_X_MM = np.arange(-12, 13)
FIELDS = {
    "y_mm": "y_mm",
    "distance_mm": "gap_mm",
    "tangent_x": "tangent_x",
    "tangent_y": "tangent_y",
    "normal_x": "normal_x",
    "normal_y": "normal_y",
    "tangent_angle_deg": "tangent_angle_deg",
    "curvature_per_mm": "curvature_per_mm",
    "radius_mm": "radius_mm",
}


def sample_profile(profile, positions):
    x = profile["x_mm"].to_numpy(dtype=float)
    if not len(x) or np.any(np.diff(x) <= 0):
        raise ValueError("Surface profile must have unique, increasing X coordinates")
    samples = np.full((len(positions), len(FIELDS) + 1), np.nan)
    # Round off tiny errors at the endpoints without extrapolating.
    inside = (positions >= x[0] - 1e-8) & (positions <= x[-1] + 1e-8)
    samples[inside, 0] = positions[inside]
    query = np.clip(positions[inside], x[0], x[-1])
    for index, field in enumerate(FIELDS, 1):
        values = profile[field].to_numpy(dtype=float)
        if field == "tangent_angle_deg":
            # Interpolate across the ±180° boundary along the shorter arc.
            angles = np.unwrap(np.deg2rad(values))
            samples[inside, index] = (np.rad2deg(np.interp(query, x, angles)) + 180) % 360 - 180
        else:
            samples[inside, index] = np.interp(query, x, values)
    for x_field, y_field in (("tangent_x", "tangent_y"), ("normal_x", "normal_y")):
        indices = [list(FIELDS).index(field) + 1 for field in (x_field, y_field)]
        vectors = samples[np.ix_(inside, indices)]
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        np.divide(vectors, lengths, out=vectors, where=lengths > 0)
        samples[np.ix_(inside, indices)] = vectors
    gap = samples[:, list(FIELDS).index("distance_mm") + 1]
    if inside.any():
        gap[inside] -= gap[inside].min()
    return samples
