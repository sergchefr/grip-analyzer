"""Closed piecewise cubic contours with intersections against the cubic itself."""

from collections.abc import Collection, Iterable
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline, PchipInterpolator, PPoly
from shapely.geometry import Polygon

from .contour import (
    DEFAULT_CURVATURE_STEP_MM, _FIT_OFFSETS, BoundarySample, Contour2D, Crossing, Point2D,
    RayField, RayHit, RaycastMode, _fit_frame, _frame_from_derivatives, _point, _ray_inputs,
)
from .polygon import PolygonContour


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _interpolant(points, preserve_straight):
    closed = np.vstack((points, points[0]))
    vectors = np.diff(closed, axis=0)
    steps = np.linalg.norm(vectors, axis=1)
    knots = np.r_[0.0, np.cumsum(steps)]
    curve = CubicSpline(knots, closed, bc_type="periodic")
    if not preserve_straight:
        return curve

    # Collinear runs constrain slopes on both sides. A corner between two
    # different straight runs retains its independent one-sided tangents.
    directions = vectors / steps[:, None]
    same_direction = np.linalg.norm(directions - np.roll(directions, 1, axis=0), axis=1) < 1e-9
    straight = same_direction | np.roll(same_direction, -1)
    slopes = curve(knots, 1)
    left = np.where(np.roll(straight, 1)[:, None], np.roll(directions, 1, axis=0), slopes[:-1])
    right = np.where(np.roll(straight, -1)[:, None], np.roll(directions, -1, axis=0), slopes[1:])
    left[straight] = right[straight] = directions[straight]
    quadratic = (3 * directions - 2 * left - right) / steps[:, None]
    cubic = (left + right - 2 * directions) / steps[:, None] ** 2
    quadratic[straight] = cubic[straight] = 0
    return PPoly(np.stack((cubic, quadratic, left, points)), knots, extrapolate="periodic")


class _SplineRing:
    def __init__(self, points, preserve_straight):
        self.curve = _interpolant(points, preserve_straight)
        # A monotone arc-length lookup on eight subintervals per cubic.
        starts = self.curve.x[:-1]
        widths = np.diff(self.curve.x)
        self.crossing_delta = 1e-6 * float(widths.min())
        parameters = np.r_[
            (starts[:, None] + widths[:, None] * np.arange(8) / 8).ravel(), self.curve.x[-1]
        ]
        half = np.diff(parameters) / 2
        samples = (parameters[:-1] + half)[:, None] + half[:, None] * _GAUSS_NODES
        points = self.curve(samples)
        derivatives = self.curve(samples, 1)
        weights = half[:, None] * _GAUSS_WEIGHTS
        lengths = np.r_[0.0, np.cumsum(np.sum(np.linalg.norm(derivatives, axis=2) * weights, axis=1))]
        self.length = float(lengths[-1])
        self.arc_at = PchipInterpolator(parameters, lengths)
        self.param_at = PchipInterpolator(lengths, parameters)
        x, y = np.moveaxis(points, -1, 0)
        dx, dy = np.moveaxis(derivatives, -1, 0)
        self.area = float(np.sum((x * dy - y * dx) * weights) / 2)
        self.moment = np.array([np.sum(x**2 * dy * weights), -np.sum(y**2 * dx * weights)]) / 2
        self.validation_points = self.curve(parameters[:-1])

    def frame(self, parameter, s_mm, smoothing):
        if smoothing > 0:
            radius = min(smoothing, 0.5) * self.length
            sample_s = (s_mm + radius * _FIT_OFFSETS) % self.length
            return _fit_frame(self.curve(self.param_at(sample_s)))
        first = self.curve(parameter, 1)
        tangent, normal, curvature = _frame_from_derivatives(first, self.curve(parameter, 2))
        index = int(np.searchsorted(self.curve.x, parameter))
        if parameter == self.curve.x[index]:
            previous = (index - 1) % (len(self.curve.x) - 1)
            width = self.curve.x[previous + 1] - self.curve.x[previous]
            cubic, quadratic, linear, _ = self.curve.c[:, previous]
            incoming, _, incoming_curvature = _frame_from_derivatives(
                (3 * cubic * width + 2 * quadratic) * width + linear, 6 * cubic * width + 2 * quadratic
            )
            if incoming is None or tangent is None or not np.allclose(incoming, tangent, rtol=0, atol=1e-8):
                return None, None, None
            if not np.isclose(incoming_curvature, curvature, rtol=1e-7, atol=1e-10):
                curvature = None
        return tangent, normal, curvature

    def intersections(self, transverse, lateral, tolerance):
        coefficients = self.curve.c @ transverse
        widths = np.diff(self.curve.x)
        variations = np.abs(coefficients[:3]) * widths ** np.arange(3, 0, -1)[:, None]
        flat = np.all(variations <= tolerance, axis=0)
        on_line = flat & (np.abs(coefficients[3] - lateral) <= tolerance)
        coefficients[:3, on_line] = 0.0
        coefficients[3, on_line] = lateral
        projected = PPoly(coefficients, self.curve.x, extrapolate=False)
        roots = projected.solve(lateral, discontinuity=False, extrapolate=False)
        overlaps = np.flatnonzero(on_line)
        roots = np.r_[roots[np.isfinite(roots)], self.curve.x[overlaps], self.curve.x[overlaps + 1]]
        span = self.curve.x[-1]
        roots = np.sort(roots % span)
        if not len(roots):
            return roots, overlaps
        root_tolerance = 64 * np.finfo(float).eps * span
        roots = roots[np.r_[True, np.diff(roots) > root_tolerance]]
        if len(roots) > 1 and roots[0] + span - roots[-1] <= root_tolerance:
            roots = roots[:-1]
        return roots, overlaps


class SplineContour(Contour2D):
    """Periodic cubic interpolation of ordered rings in the original XY frame.

    With preserve_straight, consecutive collinear chords stay straight and
    a junction of two straight runs can remain a corner.
    """

    def __init__(self, exterior_mm: ArrayLike, *, holes_mm: Iterable[ArrayLike] = (),
                 preserve_straight: bool = True):
        source = PolygonContour(exterior_mm, holes_mm=holes_mm)
        self._anchor = np.asarray(source.centroid_mm)
        self._rings = tuple(_SplineRing(np.asarray(ring) - self._anchor, preserve_straight)
                            for ring in source.boundaries_mm)
        sampled = [ring.validation_points for ring in self._rings]
        if not Polygon(sampled[0], sampled[1:]).is_valid:
            raise ValueError("Spline interpolation creates a self-intersection or invalid hole")
        self._area = sum(ring.area for ring in self._rings)
        self._center = sum(ring.moment for ring in self._rings) / self._area
        self._scale = float(np.max(np.ptp(sampled[0], axis=0)))

    @property
    def area_mm2(self) -> float:
        return self._area

    @property
    def centroid_mm(self) -> Point2D:
        return _point(self._anchor + self._center)

    @property
    def perimeter_mm(self) -> float:
        return sum(ring.length for ring in self._rings)

    @property
    def boundaries_mm(self):
        """Sampled rings for plotting. Raycasting uses the cubic coefficients."""
        return tuple(tuple(map(_point, ring.validation_points + self._anchor)) for ring in self._rings)

    def boundary_length_mm(self, boundary_id: int = 0) -> float:
        if not 0 <= boundary_id < len(self._rings):
            raise ValueError("Unknown boundary ID")
        return self._rings[boundary_id].length

    def evaluate(self, s_mm: float, *, boundary_id: int = 0, smoothing: float = 0.0) -> BoundarySample:
        length = self.boundary_length_mm(boundary_id)
        if not isfinite(s_mm) or not isfinite(smoothing) or smoothing < 0:
            raise ValueError("Arc length must be finite and smoothing must be finite and nonnegative")
        ring = self._rings[boundary_id]
        s_mm = (s_mm % length) % length
        parameter = float(ring.param_at(s_mm))
        point = _point(self._anchor + ring.curve(parameter))
        return BoundarySample(point, *ring.frame(parameter, s_mm, smoothing))

    def _line_hits(self, axis, transverse, lateral, tolerance):
        line_hits = []
        ring_overlaps = []
        for boundary, ring in enumerate(self._rings):
            roots, overlaps = ring.intersections(transverse, lateral, tolerance)
            for parameter in roots:
                point = ring.curve(parameter)
                # The lateral derivative distinguishes the two directed
                # crossings. Near a knot, inspect both sides of the root.
                delta = ring.crossing_delta
                before, after = ring.curve([parameter - delta, parameter + delta]) @ transverse - lateral
                crossing = Crossing.TOUCH
                if before < -tolerance and after > tolerance:
                    crossing = Crossing.EXIT
                elif before > tolerance and after < -tolerance:
                    crossing = Crossing.ENTER
                line_hits.append((float(point @ axis), boundary, float(parameter), crossing))
            for index in overlaps:
                start = ring.curve.x[index]
                end = ring.curve.x[index + 1]
                lo, hi = ring.curve([start, end]) @ axis
                ring_overlaps.append((lo, hi, boundary, start, end))
        return sorted(line_hits), ring_overlaps

    def _ray_hit(self, distance, boundary, parameter, crossing, fields, curvature_step_mm, smoothing):
        ring = self._rings[boundary]
        point = _point(ring.curve(parameter) - self._center) if "point" in fields else None
        s_mm = float(ring.arc_at(parameter)) if fields.intersection(("s_mm", "normal", "curvature")) else None
        normal = curvature = None
        if "normal" in fields or (smoothing > 0 and "curvature" in fields):
            _, normal, curvature = ring.frame(parameter, s_mm, smoothing)
        if smoothing == 0 and "curvature" in fields:
            curvature = self.estimate_curvature(s_mm, boundary_id=boundary, step_mm=curvature_step_mm)
        return RayHit(distance, crossing, boundary, point, normal if "normal" in fields else None,
                      curvature if "curvature" in fields else None, s_mm if "s_mm" in fields else None)

    def raycast(
        self, offsets_mm: ArrayLike, angles_deg: ArrayLike, *, fields: Collection[RayField] = (),
        mode: RaycastMode = "first", max_distance_mm: float | None = None,
        curvature_step_mm: float = DEFAULT_CURVATURE_STEP_MM, smoothing: float = 0.0,
    ) -> RayHit | None | list[RayHit | None] | list[list[RayHit]]:
        offsets, angles, fields, single = _ray_inputs(
            offsets_mm, angles_deg, fields, mode, max_distance_mm, curvature_step_mm, smoothing
        )
        results = []
        axes = {}
        tolerance = 64 * np.finfo(float).eps * self._scale
        for offset, angle in zip(offsets, angles, strict=True):
            axis_angle = angle % 180
            if axis_angle not in axes:
                radians = np.deg2rad(axis_angle)
                axis = np.array([0., 1.]) if axis_angle == 90 else np.array([np.cos(radians), np.sin(radians)])
                axes[axis_angle] = axis, np.array([-axis[1], axis[0]]), {}
            axis, transverse, lines = axes[axis_angle]
            origin = (offset + self._center) @ axis
            lateral = (offset + self._center) @ transverse
            if lateral not in lines:
                lines[lateral] = self._line_hits(axis, transverse, lateral, tolerance)
            line_hits, overlaps = lines[lateral]
            reverse = angle >= 180
            hits = []
            for lo, hi, boundary, start, end in overlaps:
                if min(lo, hi) + tolerance < origin < max(lo, hi) - tolerance:
                    # The ray starts on a linear span of the boundary.
                    parameter = start + (end - start) * (origin - lo) / (hi - lo)
                    hits.append(self._ray_hit(0.0, boundary, parameter, Crossing.TOUCH, fields,
                                              curvature_step_mm, smoothing))
                    break
            if mode == "all" or not hits:
                for position, boundary, parameter, crossing in (reversed(line_hits) if reverse else line_hits):
                    distance = float(origin - position if reverse else position - origin)
                    if distance < -tolerance:
                        continue
                    if max_distance_mm is not None and distance > max_distance_mm + tolerance:
                        break
                    if reverse and crossing != Crossing.TOUCH:
                        crossing = Crossing.EXIT if crossing == Crossing.ENTER else Crossing.ENTER
                    hits.append(self._ray_hit(max(0.0, distance), boundary, parameter, crossing, fields,
                                              curvature_step_mm, smoothing))
                    if mode == "first":
                        break
            results.append(hits if mode == "all" else next(iter(hits), None))
        return results[0] if single else results
