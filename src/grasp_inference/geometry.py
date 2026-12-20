"""Model-frame pose sampling and physical first-touch geometry."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.contour import transform_contour
from src.engineered_dataset import PROFILE_FIELDS, X_MM
from src.grasp_profiles import FIELDS, sample_profile
from src.surface_analysis import SurfaceAnalysis

ANGLE_STEP_DEG = 1
OFFSET_STEP_MM = 1
MAX_OFFSET_MM = 35
ANGLES_DEG = list(range(0, 180, ANGLE_STEP_DEG))
OFFSETS_MM = list(range(-MAX_OFFSET_MM, MAX_OFFSET_MM + 1, OFFSET_STEP_MM))
FORCES_N_PER_JAW = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5, 4.0, 6.0, 10.0]
LEGACY_ANGLES_DEG = list(range(0, 180, 10))
LEGACY_OFFSETS_MM = [-35, -25, -15, -10, -5, 0, 5, 10, 15, 25, 35]
JAW_WIDTH_MM = 25.0
PROFILE_INDICES = [1 + list(FIELDS.values()).index(field) for field in PROFILE_FIELDS[1:]]


@dataclass
class Pose:
    phi: float
    offset: float
    tangent: np.ndarray
    axis_deg: float
    model_center: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    opening: float
    profiles: tuple
    centroid: np.ndarray
    contacts: tuple
    profile_points: tuple

    @property
    def normal(self):
        return np.array([-self.tangent[1], self.tangent[0]])


def surface_frame(measured, side):
    data = measured[side]
    return pd.DataFrame(dict(
        x_mm=measured["x_mm"], y_mm=data["points_mm"][:, 1], distance_mm=data["distances_mm"],
        tangent_x=data["tangents"][:, 0], tangent_y=data["tangents"][:, 1],
        normal_x=data["normals"][:, 0], normal_y=data["normals"][:, 1],
        tangent_angle_deg=data["tangent_angles_deg"], curvature_per_mm=data["curvature_per_mm"],
        radius_mm=data["radius_mm"],
    ))


def jaw_support(rotated, center_x):
    """Extrema of the original polygon clipped to the actual jaw footprint."""
    lo, hi = center_x + np.array([-0.5, 0.5]) * JAW_WIDTH_MM
    x, y = rotated.T
    end_x, end_y = np.roll(rotated, -1, axis=0).T
    support = [rotated[(x >= lo) & (x <= hi)]]
    for boundary in (lo, hi):
        hits = ((x < boundary) & (end_x > boundary)) | ((x > boundary) & (end_x < boundary))
        fraction = (boundary - x[hits]) / (end_x[hits] - x[hits])
        support.append(np.column_stack((np.full(len(fraction), boundary),
                                        y[hits] + fraction * (end_y[hits] - y[hits]))))
    values = np.concatenate(support)
    if values.size:
        upper = np.lexsort((abs(values[:, 0] - center_x), -values[:, 1]))[0]
        lower = np.lexsort((abs(values[:, 0] - center_x), values[:, 1]))[0]
        return values[upper], values[lower]
    return np.zeros((2, 2))


def generate_poses(contour, *, max_opening_mm=None, min_opening_mm=0, profile_contour=None,
                   grid="dense", trials=None, placement_origin=None):
    geometry = SurfaceAnalysis(contour)
    measurements = geometry if profile_contour is None else SurfaceAnalysis(profile_contour)
    # Preserve the physical centroid even if resampling changes the model contour slightly.
    shift = measurements.centroid_mm - geometry.centroid_mm
    centroid = geometry.centroid_mm
    origin = np.zeros(2) if placement_origin is None else np.asarray(placement_origin, dtype=float)
    if trials is None:
        angles, offsets = (LEGACY_ANGLES_DEG, LEGACY_OFFSETS_MM) if grid == "legacy" else (ANGLES_DEG, OFFSETS_MM)
        trials = dict.fromkeys(angles, offsets)
    for phi, offsets in trials.items():
        measured = measurements.get_surface_data(angle_deg=phi)
        if not len(measured["x_mm"]):
            continue
        frames = [surface_frame(measured, side) for side in ("upper", "lower")]
        c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
        tangent, normal = np.array([c, -s]), np.array([s, c])
        rotated = transform_contour(contour - centroid, angle_deg=-phi)
        basis = np.stack((tangent, normal))
        for offset in offsets:
            # The simulator translates the part by +offset in world X.
            center_x = -offset + origin @ tangent
            samples = tuple(sample_profile(frame, X_MM + center_x - shift @ tangent) for frame in frames)
            profiles = tuple(np.column_stack((np.isfinite(sample[:, PROFILE_INDICES[0]]),
                                              sample[:, PROFILE_INDICES])) for sample in samples)
            if any(not profile[:, 0].any() for profile in profiles):
                continue
            contact_u, contact_l = jaw_support(rotated, center_x)
            yu, yl = contact_u[1], contact_l[1]
            opening = yu - yl
            if opening <= 0 or opening < min_opening_mm:
                continue
            if max_opening_mm is not None and opening > max_opening_mm:
                continue
            center = center_x * tangent
            yield Pose(phi, offset, tangent, (90 - phi) % 180, -offset * tangent,
                       centroid + center + yu * normal, centroid + center + yl * normal,
                       opening, profiles, centroid + origin,
                       (centroid + contact_u @ basis, centroid + contact_l @ basis),
                       tuple(measurements.centroid_mm + sample[:, :2] @ basis for sample in samples))
