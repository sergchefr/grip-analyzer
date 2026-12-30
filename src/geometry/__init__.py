"""Planar contour geometry in millimetres."""

from .contour import BoundarySample, Contour2D, Crossing, RayHit
from .factory import contour_class
from .photo import PhotoContourConverter
from .polygon import PolygonContour
from .spline import SplineContour
from .step import StepContourConverter, polygon_from_step

__all__ = [
    "BoundarySample", "Contour2D", "Crossing", "PhotoContourConverter", "PolygonContour", "RayHit",
    "SplineContour", "StepContourConverter", "contour_class", "polygon_from_step",
]
