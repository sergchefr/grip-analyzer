"""Extract closed contour rings from a calibrated image of one light part."""

from math import ceil, isfinite, sqrt
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from .factory import contour_class
from .polygon import PolygonContour
from .spline import SplineContour


def _extract_rings(image, min_area_px):
    import cv2

    from ._image import photo_mask

    contours, hierarchy = cv2.findContours(photo_mask(image), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise ValueError("No significant light part found in the photo")
    hierarchy = hierarchy[0]
    external = [index for index, contour in enumerate(contours)
                if hierarchy[index, 3] == -1 and cv2.contourArea(contour) >= min_area_px]
    if len(external) != 1:
        raise ValueError(f"Expected one significant light part, found {len(external)}")
    exterior = external[0]
    height, width = image.shape[:2]
    points = contours[exterior].reshape(-1, 2)
    if (np.any(points <= 0) or np.any(points[:, 0] >= width - 1) or np.any(points[:, 1] >= height - 1)):
        raise ValueError("The part touches the image border")
    holes = [contour for index, contour in enumerate(contours)
             if hierarchy[index, 3] == exterior and cv2.contourArea(contour) > 0]
    area = cv2.contourArea(contours[exterior]) - sum(cv2.contourArea(hole) for hole in holes)
    if area <= 0:
        raise ValueError("The segmented part has no positive material area")
    return [points.astype(float), *(hole.reshape(-1, 2).astype(float) for hole in holes)], area


def _uniform_samples(points, max_step_mm, smoothing):
    deltas = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(deltas, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    count = max(4, ceil(cumulative[-1] / max_step_mm))
    distances = np.linspace(0, cumulative[-1], count, endpoint=False)
    closed = np.vstack((points, points[0]))
    sampled = np.column_stack([np.interp(distances, cumulative, coordinate) for coordinate in closed.T])
    if smoothing > 0:
        # A periodic filter keeps the start/end seam continuous.
        sampled = gaussian_filter1d(sampled, sigma=min(smoothing, 0.5) * count, axis=0, mode="wrap")
    return sampled


def _straighten(points, tolerance, minimum_length_mm):
    import cv2

    from scipy.spatial import cKDTree

    # Candidate endpoints come from polyline simplification. Each accepted
    # run must also be long enough and satisfy the relative sagitta bound.
    perimeter = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()
    candidate_scales = (max(minimum_length_mm, perimeter / 4), minimum_length_mm)
    tree = cKDTree(points)
    input_points = points.astype(np.float32)
    result = points.copy()
    straightened = np.zeros(len(points), dtype=bool)
    for scale in dict.fromkeys(candidate_scales):
        simplified = cv2.approxPolyDP(input_points, tolerance * scale, True)
        _, indices = tree.query(simplified.reshape(-1, 2))
        indices = np.unique(indices)
        for start, end in zip(indices, np.roll(indices, -1), strict=True):
            count = (end - start) % len(points)
            if count < 2:
                continue
            indexes = np.arange(start, start + count + 1) % len(points)
            vector = points[end] - points[start]
            length = np.linalg.norm(vector)
            if length < minimum_length_mm or straightened[indexes].any():
                continue
            relative = points[indexes] - points[start]
            position = relative @ vector / length**2
            distance = np.abs(relative @ np.array([-vector[1], vector[0]])) / length
            if distance.max() <= tolerance * length and np.all(np.diff(position) >= 0):
                result[indexes[1:-1]] = points[start] + np.linspace(0, 1, count + 1)[1:-1, None] * vector
                straightened[indexes[1:-1]] = True
    return result


class PhotoContourConverter:
    """Convert a photo path or uint8 BGR frame to a polygon or a spline.

    Supply exactly one scale source: mm_per_pixel, reference_area_mm2 (material
    area including the subtraction of holes), or a calibration .npz path.
    A scalar calibration assumes a front-facing plane and uses Y up.
    """

    def convert(
        self, photo: str | Path | NDArray[np.uint8], contour_type: str = "polygon", *,
        mm_per_pixel: float | None = None, reference_area_mm2: float | None = None,
        calibration: str | Path | None = None, min_area_px: float = 1000,
        max_step_mm: float = 0.5, smoothing: float = 0.0,
        straight_tolerance: float = 0.0, min_straight_length_mm: float = 5.0,
    ) -> PolygonContour | SplineContour:
        """Process the material rings in millimetres.

        max_step_mm sets the sampling interval before smoothing. Positive
        smoothing sets the Gaussian width as a fraction of each ring length
        and changes the geometry. A positive straight_tolerance allows runs
        with sagitta / chord length below this value to be replaced by exact
        line segments when the chord is at least min_straight_length_mm.
        Both optional geometry changes are disabled at zero.
        """
        implementation = contour_class(contour_type)
        if sum(value is not None for value in (mm_per_pixel, reference_area_mm2, calibration)) != 1:
            raise ValueError("Provide exactly one of mm_per_pixel, reference_area_mm2, or calibration")
        for value in (mm_per_pixel, reference_area_mm2, min_area_px, max_step_mm, min_straight_length_mm):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError("Scale, area, sampling step and minimum straight length must be finite and positive")
        if any(not isfinite(value) or value < 0 for value in (smoothing, straight_tolerance)):
            raise ValueError("Smoothing and straight tolerance must be finite and nonnegative")

        from ._image import calibrated_points, read_photo

        image = photo if isinstance(photo, np.ndarray) else read_photo(photo)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Expected a nonempty uint8 BGR image")
        rings, area_px = _extract_rings(image, min_area_px)
        if calibration is not None:
            rings = calibrated_points(rings, calibration)
        else:
            scale = mm_per_pixel if mm_per_pixel is not None else sqrt(reference_area_mm2 / area_px)
            rings = [ring * [scale, -scale] for ring in rings]
        rings = [_uniform_samples(ring, max_step_mm, smoothing) for ring in rings]
        if straight_tolerance > 0:
            rings = [_straighten(ring, straight_tolerance, min_straight_length_mm) for ring in rings]
        return implementation(rings[0], holes_mm=rings[1:])
