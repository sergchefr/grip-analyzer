"""Polygon boundaries, including holes, with centroid-relative ray casting."""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike
from shapely import contains_xy, is_valid_reason, prepare
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .contour import (
    DEFAULT_CURVATURE_STEP_MM, _FIT_OFFSETS, BoundarySample, Contour2D, Crossing, Point2D,
    RayField, RayHit, RaycastMode, _fit_frame, _point, _ray_inputs,
)


def _ring(points_mm: ArrayLike):
    points = np.asarray(points_mm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("A boundary must be an N×2 array of finite coordinates")
    if len(points):
        points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
        if np.array_equal(points[0], points[-1]):
            points = points[:-1]
    if len(points) < 3:
        raise ValueError("A boundary needs at least three vertices")
    return points


@dataclass(frozen=True, slots=True)
class _LineHit:
    position: float
    edge: int
    fraction: float
    crossing: Crossing


class PolygonContour(Contour2D):
    """Immutable polygon. Rings are normalized while retaining their first vertex.

    The region must be a valid polygon. Self-intersections are rejected.
    A ray along an edge reports the ends of the overlap, or the ray origin
    when it starts within the overlap. Transitions refer to the open interior.
    """

    def __init__(self, exterior_mm: ArrayLike, *, holes_mm: Iterable[ArrayLike] = ()):
        polygon = Polygon(_ring(exterior_mm), [_ring(hole) for hole in holes_mm])
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"Invalid polygon: {is_valid_reason(polygon)}")
        self._polygon = orient(polygon, sign=1.0)
        self._rings = tuple(
            tuple(map(_point, ring.coords[:-1]))
            for ring in (self._polygon.exterior, *self._polygon.interiors)
        )

    @property
    def boundaries_mm(self) -> tuple[tuple[Point2D, ...], ...]:
        return self._rings

    @property
    def area_mm2(self) -> float:
        return self._area_mm2

    @cached_property
    def _area_mm2(self) -> float:
        return float(self._polygon.area)

    @property
    def centroid_mm(self) -> Point2D:
        return self._centroid_mm

    @cached_property
    def _centroid_mm(self) -> Point2D:
        centroid = self._polygon.centroid
        return centroid.x, centroid.y

    @property
    def perimeter_mm(self) -> float:
        return self._perimeter_mm

    @cached_property
    def _perimeter_mm(self) -> float:
        return float(self._polygon.length)

    def boundary_length_mm(self, boundary_id: int = 0) -> float:
        if not 0 <= boundary_id < len(self._rings):
            raise ValueError("Unknown boundary ID")
        return float(self._boundary_lengths[boundary_id][-1])

    @cached_property
    def _vertices(self):
        return tuple(np.asarray(ring) for ring in self._rings)

    @cached_property
    def _boundary_lengths(self):
        lengths = []
        for ring in self._vertices:
            edges = np.roll(ring, -1, axis=0) - ring
            lengths.append(np.r_[0.0, np.cumsum(np.linalg.norm(edges, axis=1))])
        return tuple(lengths)

    @cached_property
    def _edge_data(self):
        starts = np.concatenate(self._rings) - self.centroid_mm
        ends = np.concatenate([np.roll(ring, -1, axis=0) for ring in self._rings]) - self.centroid_mm
        sizes = [len(ring) for ring in self._rings]
        boundaries = np.repeat(np.arange(len(sizes)), sizes)
        local_edges = np.concatenate([np.arange(size) for size in sizes])
        return starts, ends, boundaries, local_edges

    @cached_property
    def _centered_polygon(self):
        rings = [np.asarray(ring) - self.centroid_mm for ring in self._rings]
        polygon = Polygon(rings[0], rings[1:])
        prepare(polygon)
        return polygon

    @cached_property
    def _tolerance(self):
        starts, _, _, _ = self._edge_data
        return 64 * np.finfo(float).eps * np.max(np.abs(starts))

    def _frame(self, boundary_id, edge, fraction):
        ring = self._rings[boundary_id]
        start = np.asarray(ring[edge])
        vector = np.asarray(ring[(edge + 1) % len(ring)]) - start
        tangent = vector / np.linalg.norm(vector)
        if fraction == 0.0 or fraction == 1.0:
            vertex = edge if fraction == 0.0 else (edge + 1) % len(ring)
            incoming = np.asarray(ring[vertex]) - ring[vertex - 1]
            outgoing = np.asarray(ring[(vertex + 1) % len(ring)]) - ring[vertex]
            incoming /= np.linalg.norm(incoming)
            outgoing /= np.linalg.norm(outgoing)
            if not np.allclose(incoming, outgoing, atol=1e-12, rtol=0):
                return None, None, None
        return _point(tangent), (float(tangent[1]), float(-tangent[0])), 0.0

    def _smoothed_frame(self, boundary_id, s_mm, smoothing):
        lengths = self._boundary_lengths[boundary_id]
        radius_mm = min(smoothing, 0.5) * lengths[-1]
        ring = self._vertices[boundary_id]
        positions = (s_mm + radius_mm * _FIT_OFFSETS) % lengths[-1]
        # A tiny negative offset can round to the perimeter after taking modulo.
        positions[positions == lengths[-1]] = 0.0
        edges = np.searchsorted(lengths, positions, side="right") - 1
        starts = ring[edges]
        vectors = ring[(edges + 1) % len(ring)] - starts
        fractions = (positions - lengths[edges]) / (lengths[edges + 1] - lengths[edges])
        points = starts + fractions[:, None] * vectors

        return _fit_frame(points)

    def evaluate(self, s_mm: float, *, boundary_id: int = 0, smoothing: float = 0.0) -> BoundarySample:
        if not 0 <= boundary_id < len(self._rings):
            raise ValueError("Unknown boundary ID")
        if not np.isfinite(s_mm):
            raise ValueError("Arc length must be finite")
        if not np.isfinite(smoothing) or smoothing < 0:
            raise ValueError("Smoothing must be finite and nonnegative")
        lengths = self._boundary_lengths[boundary_id]
        position = s_mm % lengths[-1]
        if position == lengths[-1]:
            position = 0.0
        edge = int(np.searchsorted(lengths, position, side="right")) - 1
        fraction = (position - lengths[edge]) / (lengths[edge + 1] - lengths[edge])
        ring = self._vertices[boundary_id]
        start = ring[edge]
        point = start + fraction * (ring[(edge + 1) % len(ring)] - start)
        if smoothing > 0:
            tangent, normal, curvature = self._smoothed_frame(boundary_id, position, smoothing)
        else:
            tangent, normal, curvature = self._frame(boundary_id, edge, fraction)
        return BoundarySample(_point(point), tangent, normal, curvature)

    def _intersect_line(self, lateral, projected_starts, projected_ends, axis, transverse):
        """Intersect a whole line, in order along its canonical axis."""
        tolerance = self._tolerance
        start_y = projected_starts[:, 1] - lateral
        end_y = projected_ends[:, 1] - lateral
        start_y[np.abs(start_y) <= tolerance] = 0.0
        end_y[np.abs(end_y) <= tolerance] = 0.0
        delta_y = end_y - start_y
        crosses = ((start_y <= 0) & (end_y >= 0)) | ((start_y >= 0) & (end_y <= 0))
        candidates = np.flatnonzero(crosses & (delta_y != 0))
        samples = []
        for edge in candidates:
            fraction = float(-start_y[edge] / delta_y[edge])
            x = projected_starts[edge, 0] + fraction * (projected_ends[edge, 0] - projected_starts[edge, 0])
            crossing = Crossing.EXIT if delta_y[edge] > 0 else Crossing.ENTER
            samples.append(_LineHit(float(x), int(edge), fraction, crossing))

        overlaps = []
        for edge in np.flatnonzero((start_y == 0) & (end_y == 0)):
            start_x, end_x = float(projected_starts[edge, 0]), float(projected_ends[edge, 0])
            overlaps.append((start_x, end_x, int(edge)))
            samples.append(_LineHit(start_x, int(edge), 0.0, Crossing.TOUCH))
            samples.append(_LineHit(end_x, int(edge), 1.0, Crossing.TOUCH))

        samples.sort(key=lambda hit: hit.position)
        groups = []
        for hit in samples:
            if not groups or hit.position - groups[-1][0].position > tolerance:
                groups.append([])
            groups[-1].append(hit)

        hits = []
        for index, group in enumerate(groups):
            hit = group[0]
            if len(group) > 1 or hit.fraction in (0.0, 1.0):
                before = index > 0 and self._interval_inside(
                    groups[index - 1][0].position, hit.position, lateral, axis, transverse, overlaps
                )
                after = index + 1 < len(groups) and self._interval_inside(
                    hit.position, groups[index + 1][0].position, lateral, axis, transverse, overlaps
                )
                crossing = Crossing.TOUCH
                if before != after:
                    crossing = Crossing.EXIT if before else Crossing.ENTER
                hit = _LineHit(hit.position, hit.edge, hit.fraction, crossing)
            hits.append(hit)
        return hits, overlaps

    def _interval_inside(self, lo, hi, lateral, axis, transverse, overlaps):
        midpoint = (lo + hi) / 2
        if any(min(start, end) <= midpoint <= max(start, end) for start, end, _ in overlaps):
            return False
        x, y = lateral * transverse + midpoint * axis
        return bool(contains_xy(self._centered_polygon, x, y))

    def _make_hit(self, hit, distance, direction, fields, curvature_step_mm, smoothing):
        starts, ends, boundaries, local_edges = self._edge_data
        boundary = int(boundaries[hit.edge])
        edge = int(local_edges[hit.edge])
        fraction = hit.fraction
        crossing = hit.crossing
        if direction == -1 and crossing != Crossing.TOUCH:
            crossing = Crossing.EXIT if crossing == Crossing.ENTER else Crossing.ENTER
        point = None
        if "point" in fields:
            point = _point(starts[hit.edge] + fraction * (ends[hit.edge] - starts[hit.edge]))
        normal = curvature = s_mm = None
        smoothed = smoothing > 0 and bool(fields.intersection(("normal", "curvature")))
        if smoothed or fields.intersection(("s_mm", "curvature")):
            lengths = self._boundary_lengths[boundary]
            s_mm = float((lengths[edge] + fraction * (lengths[edge + 1] - lengths[edge])) % lengths[-1])
        if smoothed:
            _, normal, curvature = self._smoothed_frame(boundary, s_mm, smoothing)
        else:
            if "normal" in fields:
                _, normal, _ = self._frame(boundary, edge, fraction)
            if "curvature" in fields:
                curvature = self.estimate_curvature(s_mm, boundary_id=boundary, step_mm=curvature_step_mm)
        return RayHit(distance, crossing, boundary, point, normal if "normal" in fields else None,
                      curvature if "curvature" in fields else None,
                      s_mm if "s_mm" in fields else None)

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
        offsets, angles, fields, single = _ray_inputs(
            offsets_mm, angles_deg, fields, mode, max_distance_mm, curvature_step_mm, smoothing
        )

        starts, ends, _, _ = self._edge_data
        results = [None] * len(offsets)
        axes = angles % 180
        tolerance = self._tolerance
        for angle in np.unique(axes):
            radians = np.deg2rad(angle)
            axis = np.array([np.cos(radians), np.sin(radians)])
            if angle == 90:
                axis = np.array([0.0, 1.0])
            transverse = np.array([-axis[1], axis[0]])
            basis = np.stack((axis, transverse), axis=1)
            projected_starts = starts @ basis
            projected_ends = ends @ basis
            # Opposite rays on the same line reuse its ordered intersections.
            lines = {}
            for index in np.flatnonzero(axes == angle):
                origin, lateral = offsets[index] @ basis
                if lateral not in lines:
                    lines[lateral] = self._intersect_line(lateral, projected_starts, projected_ends, axis, transverse)
                hits, overlaps = lines[lateral]
                direction = 1 if angles[index] < 180 else -1
                ray_hits = []
                for start, end, edge in overlaps:
                    if min(start, end) + tolerance < origin < max(start, end) - tolerance:
                        ray_hits.append(self._make_hit(
                            _LineHit(origin, edge, (origin - start) / (end - start), Crossing.TOUCH),
                            0.0, direction, fields, curvature_step_mm, smoothing,
                        ))
                        break
                if mode == "all" or not ray_hits:
                    ordered = hits if direction == 1 else reversed(hits)
                    for hit in ordered:
                        distance = float(direction * (hit.position - origin))
                        if distance < -tolerance:
                            continue
                        if max_distance_mm is not None and distance > max_distance_mm + tolerance:
                            break
                        ray_hits.append(self._make_hit(
                            hit, max(0.0, distance), direction, fields, curvature_step_mm, smoothing,
                        ))
                        if mode == "first":
                            break
                results[index] = ray_hits if mode == "all" else next(iter(ray_hits), None)
        return results[0] if single else results
