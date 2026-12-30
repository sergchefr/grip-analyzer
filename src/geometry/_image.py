"""Image decoding, part masks and metric calibration for photo contours."""

from pathlib import Path

import cv2
import numpy as np


def read_photo(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Photo file not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode photo: {path}")
    return image


def photo_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def calibrated_points(rings, path):
    with np.load(path, allow_pickle=False) as data:
        if "image_to_mm" not in data:
            raise ValueError("Calibration requires an image_to_mm matrix for the visible part plane")
        if ("camera_matrix" in data) != ("dist_coeffs" in data):
            raise ValueError("Specify camera_matrix and dist_coeffs together")
        matrix = np.asarray(data["image_to_mm"], dtype=float)
        camera = data.get("camera_matrix")
        distortion = data.get("dist_coeffs")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 3×3 image-to-mm homography")
    try:
        np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("Image-to-mm homography is singular") from error
    if camera is not None and (
        camera.shape != (3, 3) or not np.isfinite(camera).all() or not np.isfinite(distortion).all()
        or distortion.size not in (4, 5, 8, 12, 14) or min(camera[0, 0], camera[1, 1]) <= 0
    ):
        raise ValueError("Invalid camera intrinsics")
    result = []
    for ring in rings:
        if camera is not None:
            ring = cv2.undistortPointsIter(
                ring.reshape(-1, 1, 2), camera, distortion, None, camera,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-12),
            ).reshape(-1, 2)
        projected = np.column_stack((ring, np.ones(len(ring)))) @ matrix.T
        z = projected[:, 2]
        if np.any(np.abs(z) < 1e-14) or np.any(np.sign(z) != np.sign(z[0])):
            raise ValueError("Points cross the projection horizon")
        result.append(projected[:, :2] / z[:, None])
    return result
