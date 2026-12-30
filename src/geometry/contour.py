"""Common contract for planar contours and directed ray intersections."""

from abc import ABC, abstractmethod
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from math import hypot, isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


Point2D = tuple[float, float]
RayField = Literal["point", "normal", "curvature", "s_mm"]
RaycastMode = Literal["first", "all"]
DEFAULT_CURVATURE_STEP_MM = 1.0

# Weighted quadratic fit in normalized arc length [-1, 1].
_FIT_OFFSETS = np.linspace(-1.0, 1.0, 21)
_FIT_DESIGN = np.column_stack((np.ones_like(_FIT_OFFSETS), _FIT_OFFSETS, _FIT_OFFSETS**2))
_FIT_WEIGHT_ROOT = np.sqrt((1 - np.abs(_FIT_OFFSETS)**3)**3)
_FIT_DERIVATIVES = np.linalg.pinv(_FIT_WEIGHT_ROOT[:, None] * _FIT_DESIGN)[1:] * _FIT_WEIGHT_ROOT


def _point(values) -> Point2D:
    x, y = values
    return float(x), float(y)


def _frame_from_derivatives(first, second, *, speed_tolerance=0.0):
    speed = float(np.hypot(*first))
    if speed <= speed_tolerance:
        return None, None, None
    tangent = first / speed
    normal = np.array([tangent[1], -tangent[0]])
    curvature = abs(float(normal @ (second / speed))) / speed
    return _point(tangent), _point(normal), curvature


def _fit_frame(points):
    relative = points - points[len(points) // 2]
    first, quadratic = _FIT_DERIVATIVES @ relative
    return _frame_from_derivatives(
        first, 2 * quadratic, speed_tolerance=64 * np.finfo(float).eps * np.max(np.abs(relative))
    )


def _ray_inputs(offsets_mm, angles_deg, fields, mode, max_distance_mm, curvature_step_mm, smoothing):
    offsets = np.asarray(offsets_mm, dtype=float)
    single = offsets.shape == (2,)
    if single:
        offsets = offsets[None, :]
    if offsets.ndim != 2 or offsets.shape[1] != 2 or not np.isfinite(offsets).all():
        raise ValueError("Origins must be an XY pair or an N×2 array of finite offsets")
    angles = np.asarray(angles_deg, dtype=float)
    if angles.ndim == 0:
        angles = np.full(len(offsets), angles)
    if angles.shape != (len(offsets),) or not np.isfinite(angles).all():
        raise ValueError("Provide one finite angle or one finite angle per ray")
    if mode not in ("first", "all"):
        raise ValueError("Expected first or all mode")
    fields = frozenset(fields)
    if fields - {"point", "normal", "curvature", "s_mm"}:
        raise ValueError("Unknown raycast field")
    if max_distance_mm is not None and (not isfinite(max_distance_mm) or max_distance_mm < 0):
        raise ValueError("Maximum distance must be finite and nonnegative")
    if not isfinite(smoothing) or smoothing < 0:
        raise ValueError("Smoothing must be finite and nonnegative")
    if smoothing == 0 and "curvature" in fields and (not isfinite(curvature_step_mm) or curvature_step_mm <= 0):
        raise ValueError("Curvature step must be finite and positive")
    return offsets, angles % 360, fields, single


class Crossing(StrEnum):
    ENTER = "enter"
    EXIT = "exit"
    TOUCH = "touch"


@dataclass(frozen=True, slots=True)
class BoundarySample:
    """Boundary properties in the original XY frame."""

    point_mm: Point2D
    tangent: Point2D | None
    normal: Point2D | None
    curvature_per_mm: float | None


@dataclass(frozen=True, slots=True)
class RayHit:
    """One intersection, with a curvature estimate if requested.

    Point coordinates are relative to the contour centroid.
    """

    distance_mm: float
    crossing: Crossing
    boundary_id: int
    point_mm: Point2D | None = None
    normal: Point2D | None = None
    curvature_per_mm: float | None = None
    s_mm: float | None = None


class Contour2D(ABC):
    """Closed material region in XY millimetres with Y pointing up.

    Boundary 0 is the exterior. Positive boundary IDs identify holes.
    Perimeter includes the exterior and every hole boundary.
    """

    @property
    @abstractmethod
    def area_mm2(self) -> float: ...

    @property
    @abstractmethod
    def centroid_mm(self) -> Point2D: ...

    @property
    @abstractmethod
    def perimeter_mm(self) -> float: ...

    @abstractmethod
    def boundary_length_mm(self, boundary_id: int = 0) -> float:
        """Return the length of one boundary, including the closing edge."""

    @abstractmethod
    def evaluate(self, s_mm: float, *, boundary_id: int = 0, smoothing: float = 0.0) -> BoundarySample:
        """Evaluate a boundary at cyclic arc length measured from its first point.

        With smoothing enabled, the point stays on the boundary and the local
        frame and curvature use an arc-length radius of smoothing times the
        length of this boundary, capped at half its length.
        """

    def estimate_curvature(
        self, s_mm: float, *, boundary_id: int = 0, step_mm: float = DEFAULT_CURVATURE_STEP_MM
    ) -> float | None:
        """Return unsigned curvature in 1/mm using three arc-length samples.

        Samples lie at s-step, s and s+step on the same boundary. Coincident
        samples give None. This estimate also applies at polygon vertices.
        """
        if not isfinite(step_mm) or step_mm <= 0:
            raise ValueError("Curvature step must be finite and positive")
        a = self.evaluate(s_mm - step_mm, boundary_id=boundary_id).point_mm
        b = self.evaluate(s_mm, boundary_id=boundary_id).point_mm
        c = self.evaluate(s_mm + step_mm, boundary_id=boundary_id).point_mm
        ab_x, ab_y = b[0] - a[0], b[1] - a[1]
        bc_x, bc_y = c[0] - b[0], c[1] - b[1]
        ab = hypot(ab_x, ab_y)
        bc = hypot(bc_x, bc_y)
        ac = hypot(c[0] - a[0], c[1] - a[1])
        if min(ab, bc, ac) == 0:
            return None
        sine = (ab_x / ab) * (bc_y / bc) - (ab_y / ab) * (bc_x / bc)
        if abs(sine) <= 64 * np.finfo(float).eps:
            return 0.0
        return 2 * abs(sine) / ac

    @abstractmethod
    def raycast(
        self,
        offsets_mm: ArrayLike,
        angles_deg: ArrayLike,
        *,
        fields: Collection[RayField] = (),
        mode: RaycastMode = "first",
        max_distance_mm: float | None = None,
        curvature_step_mm: float = DEFAULT_CURVATURE_STEP_MM,
        smoothing: float = 0.0,
    ) -> RayHit | None | list[RayHit | None] | list[list[RayHit]]:
        """Cast one ray from a single XY pair or a batch from an N×2 array.

        Origins are relative to the centroid. Angles are counterclockwise from
        +X. A scalar angle broadcasts to all rays. A hit at the origin counts.

        In first mode, a miss is None. In all mode, each ray produces a list
        of hits sorted by increasing distance. Batches retain their input order.
        At zero smoothing, the curvature field uses estimate_curvature with
        curvature_step_mm. Positive smoothing uses the same local fit as evaluate
        for requested normals and curvature. Intersections use the original boundary.
        """
