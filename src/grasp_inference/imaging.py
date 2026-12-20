"""Reversible image-plane calibration and overlay rendering."""

import cv2
import numpy as np


class PlaneProjection:
    def __init__(self, matrix, camera_matrix=None, distortion=None):
        self.matrix = np.asarray(matrix, dtype=float)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("Expected finite 3x3 image-to-mm homography")
        try:
            self.inverse = np.linalg.inv(self.matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("Image-to-mm homography is singular") from error
        self.camera_matrix = camera_matrix
        self.distortion = distortion
        if camera_matrix is not None:
            if (camera_matrix.shape != (3, 3) or not np.isfinite(camera_matrix).all()
                    or not np.isfinite(distortion).all() or distortion.size not in (4, 5, 8, 12, 14)
                    or min(camera_matrix[0, 0], camera_matrix[1, 1]) <= 0):
                raise ValueError("Invalid camera intrinsics")
            self.camera_inverse = np.linalg.inv(camera_matrix)

    @classmethod
    def scaled(cls, scale):
        return cls(np.diag([scale, -scale, 1.0]))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if "image_to_mm" not in data:
                raise ValueError("Calibration requires an image_to_mm matrix for the visible part plane")
            if ("camera_matrix" in data) != ("dist_coeffs" in data):
                raise ValueError("Specify camera_matrix and dist_coeffs together")
            return cls(data["image_to_mm"], data.get("camera_matrix"), data.get("dist_coeffs"))

    @staticmethod
    def transform(points, matrix):
        points = np.column_stack((np.atleast_2d(points), np.ones(len(np.atleast_2d(points)))))
        coordinates = points @ matrix.T
        z = coordinates[:, 2]
        if np.any(np.abs(z) < 1e-14) or np.any(np.sign(z) != np.sign(z[0])):
            raise ValueError("Points cross the projection horizon")
        return coordinates[:, :2] / z[:, None]

    def to_mm(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 1, 2)
        if self.camera_matrix is not None:
            points = cv2.undistortPointsIter(
                points, self.camera_matrix, self.distortion, None, self.camera_matrix,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-12),
            )
        return self.transform(points.reshape(-1, 2), self.matrix)

    def to_px(self, points):
        ideal = self.transform(points, self.inverse)
        if self.camera_matrix is None:
            return ideal
        normalized = self.transform(ideal, self.camera_inverse)
        rays = np.column_stack((normalized, np.ones(len(normalized))))
        zeros = np.zeros(3)
        projected, _ = cv2.projectPoints(rays, zeros, zeros, self.camera_matrix, self.distortion)
        return projected.reshape(-1, 2)


def overlay(image, segments, center, force, fallback, contour=None, centroid=None):
    from matplotlib import get_data_path
    from pathlib import Path
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    if contour is not None:
        points = list(map(tuple, np.vstack((contour, contour[0]))))
        draw.line(points, fill="#7af6a4", width=2)
        x, y = centroid
        draw.line((x - 6, y, x + 6, y), fill="#7af6a4", width=2)
        draw.line((x, y - 6, x, y + 6), fill="#7af6a4", width=2)
    for segment in segments:
        points = list(map(tuple, segment))
        draw.line(points, fill="#151515", width=8)
        draw.line(points, fill="#41eeff", width=4)
    x, y = center
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#41eeff", outline="#151515", width=2)
    label = f"{force:g}".replace(".", ",") + " Н на губку"
    if fallback:
        label += "\nНиже порога"
    path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    width, height = canvas.size
    for size in range(max(14, min(30, round(width / 48))), 3, -1):
        font = ImageFont.truetype(str(path), size)
        left, top, right, bottom = draw.multiline_textbbox((0, 0), label, font=font)
        if right - left + 10 <= width and bottom - top + 8 <= height:
            break
    label_width, label_height = right - left + 10, bottom - top + 8
    u = min(max(0, x + 14 if x + 14 + label_width <= width else x - 14 - label_width),
            max(0, width - label_width))
    v = min(max(0, y + 12 if y + 12 + label_height <= height else y - 12 - label_height),
            max(0, height - label_height))
    draw.rectangle((u, v, u + label_width, v + label_height), fill="#151515")
    draw.multiline_text((u + 5 - left, v + 4 - top), label, font=font, fill="white")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
