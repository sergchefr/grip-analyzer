"""Select a contour implementation by name."""

from .polygon import PolygonContour
from .spline import SplineContour


def contour_class(contour_type: str) -> type[PolygonContour] | type[SplineContour]:
    if contour_type == "polygon":
        return PolygonContour
    if contour_type == "spline":
        return SplineContour
    raise ValueError(f"Unsupported contour type {contour_type!r}. Expected 'polygon' or 'spline'.")
