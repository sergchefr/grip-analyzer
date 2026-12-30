"""Convert a horizontal STEP face to a polygon in the original CAD XY frame."""

from math import ceil, isfinite
from pathlib import Path

import numpy as np

from .factory import contour_class
from .polygon import PolygonContour
from .spline import SplineContour


def _load_top_face(step_path):
    import cadquery as cq

    path = Path(step_path)
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")
    solids = cq.importers.importStep(str(path)).solids().vals()
    if len(solids) != 1:
        raise ValueError(f"Expected a single STEP solid, found {len(solids)}")
    face = max(solids[0].Faces(), key=lambda candidate: candidate.Center().z)
    if face.geomType() != "PLANE" or abs(face.normalAt().z) < 0.999999:
        raise ValueError("The top STEP face must be horizontal and planar")
    return face


def _sample_ring(wire, max_step_mm: float):
    from OCP.TopAbs import TopAbs_REVERSED

    segments = []
    for edge in wire:
        length_mm = edge.Length()
        minimum_sections = 1 if edge.geomType() == "LINE" else 2
        if edge.IsClosed():
            minimum_sections = 4
        sections = max(minimum_sections, ceil(length_mm / max_step_mm))
        fractions = np.linspace(0.0, 1.0, sections + 1)
        if edge.wrapped.Orientation() == TopAbs_REVERSED:
            fractions = fractions[::-1]
        segments.append(np.array([point.toTuple() for point in edge.positions(fractions, mode="length")]))

    if not segments:
        raise ValueError("STEP boundary has no edges")
    # Keep one copy of each topological vertex, including the closing vertex.
    for current, following in zip(segments, segments[1:] + segments[:1], strict=True):
        if not np.allclose(current[-1], following[0], atol=1e-4, rtol=0):
            raise ValueError("STEP boundary edges do not form a closed ring")
    return np.concatenate([segment[:-1, :2] for segment in segments])


class StepContourConverter:
    """Read the planar horizontal top face of a single solid from STEP."""

    def convert(
        self,
        step_path: str | Path,
        contour_type: str = "polygon",
        *,
        max_step_mm: float = 0.5,
    ) -> PolygonContour | SplineContour:
        """Convert to 'polygon' or interpolate the sampled rings as 'spline'.

        The polygon includes all inner wires. Arc-length intervals are equal
        within each CAD edge and no longer than max_step_mm. Edge junctions
        stay in the result, so intervals on different edges may differ.
        """
        contour_type_class = contour_class(contour_type)
        if not isfinite(max_step_mm) or max_step_mm <= 0:
            raise ValueError("STEP discretization step must be finite and positive")

        face = _load_top_face(step_path)
        exterior = _sample_ring(face.outerWire(), max_step_mm)
        holes = [_sample_ring(wire, max_step_mm) for wire in face.innerWires()]
        return contour_type_class(exterior, holes_mm=holes)


def polygon_from_step(step_path: str | Path, *, max_step_mm: float = 0.5) -> PolygonContour:
    """Convert a STEP file directly to a polygon."""
    return StepContourConverter().convert(step_path, "polygon", max_step_mm=max_step_mm)
