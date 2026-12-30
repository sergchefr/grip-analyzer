from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cadquery as cq
import numpy as np

from src.geometry import Crossing, PolygonContour, SplineContour, StepContourConverter, polygon_from_step


class StepContourTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.step_path = Path(directory.name) / "part.step"

    def test_rectangle_preserves_cad_frame_corners_and_equal_edge_intervals(self):
        solid = cq.Workplane("XY", origin=(10, 4, 0)).rect(5, 3).extrude(2)
        cq.exporters.export(solid, str(self.step_path))
        converter = StepContourConverter()
        contour = converter.convert(self.step_path, contour_type="polygon", max_step_mm=2)

        self.assertIsInstance(contour, PolygonContour)
        self.assertEqual(contour.boundaries_mm, polygon_from_step(self.step_path, max_step_mm=2).boundaries_mm)
        np.testing.assert_allclose(contour.centroid_mm, (10, 4))
        self.assertAlmostEqual(contour.area_mm2, 15)
        vertices = np.asarray(contour.boundaries_mm[0])
        for corner in [(7.5, 2.5), (12.5, 2.5), (12.5, 5.5), (7.5, 5.5)]:
            self.assertTrue(np.any(np.all(np.isclose(vertices, corner), axis=1)))
        steps = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
        np.testing.assert_allclose(np.sort(steps), [1.5] * 4 + [5 / 3] * 6)

    def test_circle_preserves_hole_and_finer_sampling_improves_area(self):
        solid = cq.Workplane("XY").circle(5).circle(2).extrude(2)
        cq.exporters.export(solid, str(self.step_path))
        converter = StepContourConverter()
        coarse = converter.convert(self.step_path, "polygon", max_step_mm=1)
        fine = converter.convert(self.step_path, "polygon", max_step_mm=0.25)
        spline = converter.convert(self.step_path, "spline", max_step_mm=1)

        self.assertEqual(len(fine.boundaries_mm), 2)
        for ring, radius in zip(fine.boundaries_mm, (5, 2), strict=True):
            vertices = np.asarray(ring)
            step_lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
            np.testing.assert_allclose(np.linalg.norm(vertices, axis=1), radius)
            np.testing.assert_allclose(step_lengths, step_lengths[0], atol=1e-8)
            self.assertLessEqual(max(step_lengths), 0.25)
        area = 21 * np.pi
        self.assertLess(abs(fine.area_mm2 - area), abs(coarse.area_mm2 - area))
        self.assertIsInstance(spline, SplineContour)
        self.assertLess(abs(spline.area_mm2 - area), abs(coarse.area_mm2 - area))
        hits = fine.raycast((-6, 0), 0, mode="all")
        self.assertEqual([hit.boundary_id for hit in hits], [0, 1, 1, 0])
        self.assertEqual([hit.crossing for hit in hits], [Crossing.ENTER, Crossing.EXIT] * 2)

    def test_invalid_steps_are_rejected(self):
        converter = StepContourConverter()
        for step in (0, -1, np.inf, np.nan):
            with self.subTest(step=step), self.assertRaises(ValueError):
                converter.convert(self.step_path, "polygon", max_step_mm=step)

    def test_unknown_contour_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected 'polygon'"):
            StepContourConverter().convert(self.step_path, "unknown", max_step_mm=0.5)


if __name__ == "__main__":
    unittest.main()
