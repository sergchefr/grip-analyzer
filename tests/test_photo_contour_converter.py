from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.geometry import Crossing, PhotoContourConverter, PolygonContour, SplineContour


def image_with_hole():
    image = np.zeros((180, 240, 3), np.uint8)
    x = np.arange(30, 210)
    top = np.column_stack((x, np.rint(35 + np.sin(x / 8)).astype(int)))
    outline = np.vstack((top, (209, 146), (30, 146))).astype(np.int32)
    cv2.fillPoly(image, [outline], (255, 255, 255))
    cv2.circle(image, (118, 89), 24, (0, 0, 0), -1)
    return image


class PhotoContourConverterTests(unittest.TestCase):
    def test_polygon_and_spline_keep_hole_and_calibration(self):
        image = image_with_hole()
        converter = PhotoContourConverter()
        for kind, expected in (("polygon", PolygonContour), ("spline", SplineContour)):
            with self.subTest(kind=kind):
                contour = converter.convert(image, kind, mm_per_pixel=0.1, max_step_mm=0.3,
                                            smoothing=0.003, straight_tolerance=0.02)
                self.assertIsInstance(contour, expected)
                self.assertEqual(len(contour.boundaries_mm), 2)
                self.assertLess(contour.centroid_mm[1], 0)
                hits = contour.raycast((-15, 0), 0, mode="all")
                self.assertEqual([hit.boundary_id for hit in hits], [0, 1, 1, 0])
                self.assertEqual([hit.crossing for hit in hits], [Crossing.ENTER, Crossing.EXIT] * 2)

    def test_detector_turns_noisy_edge_into_a_line_in_both_models(self):
        image = image_with_hole()
        converter = PhotoContourConverter()
        required = dict(mm_per_pixel=0.1, max_step_mm=0.25, smoothing=0.003)
        for kind in ("polygon", "spline"):
            with self.subTest(kind=kind):
                raw = converter.convert(image, kind, **required)
                straight = converter.convert(image, kind, **required, straight_tolerance=0.02)
                offsets = [(x, 12) for x in (-5, -2.5, 0, 2.5, 5)]
                raw_hits = raw.raycast(offsets, 270, fields={"point"})
                hits = straight.raycast(offsets, 270, fields={"point", "normal", "curvature"})
                raw_y = np.array([hit.point_mm[1] for hit in raw_hits])
                y = np.array([hit.point_mm[1] for hit in hits])
                self.assertGreater(np.ptp(raw_y), 0.03)
                np.testing.assert_allclose(y, np.linspace(y[0], y[-1], len(y)), atol=1e-9)
                np.testing.assert_allclose([hit.curvature_per_mm for hit in hits], 0, atol=1e-9)
                np.testing.assert_allclose([hit.normal for hit in hits], np.tile(hits[0].normal, (len(hits), 1)))

    def test_image_path_reference_area_and_invalid_inputs(self):
        converter = PhotoContourConverter()
        image = image_with_hole()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            cv2.imencode(".png", image)[1].tofile(path)
            contour = converter.convert(path, reference_area_mm2=220, max_step_mm=0.15)
            self.assertAlmostEqual(contour.area_mm2, 220, delta=0.5)
            calibration = Path(directory) / "camera.npz"
            np.savez(calibration, image_to_mm=np.diag([0.1, -0.1, 1]))
            calibrated = converter.convert(path, calibration=calibration, max_step_mm=0.15)
            scaled = converter.convert(image, mm_per_pixel=0.1, max_step_mm=0.15)
            np.testing.assert_allclose(calibrated.centroid_mm, scaled.centroid_mm)
        for options in ({}, {"mm_per_pixel": -1}, {"mm_per_pixel": 1, "reference_area_mm2": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                converter.convert(image, **options)
        with self.assertRaises(ValueError):
            converter.convert(np.zeros_like(image), mm_per_pixel=1)

    def test_ambiguous_or_cropped_images_are_rejected(self):
        converter = PhotoContourConverter()
        two_parts = np.zeros((100, 150, 3), np.uint8)
        two_parts[10:75, 10:50] = 255
        two_parts[10:75, 90:130] = 255
        with self.assertRaisesRegex(ValueError, "found 2"):
            converter.convert(two_parts, mm_per_pixel=1)
        cropped = np.zeros_like(two_parts)
        cropped[10:75, :50] = 255
        with self.assertRaisesRegex(ValueError, "border"):
            converter.convert(cropped, mm_per_pixel=1)


if __name__ == "__main__":
    unittest.main()
