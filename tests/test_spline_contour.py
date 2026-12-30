import unittest

import numpy as np

from src.geometry import Crossing, PolygonContour, SplineContour, contour_class


def circle(radius, count=16):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


class SplineContourTests(unittest.TestCase):
    def test_circle_area_length_and_curvature(self):
        vertices = circle(10)
        polygon, spline = (contour_class(kind)(vertices) for kind in ("polygon", "spline"))
        self.assertLess(abs(spline.area_mm2 - 100 * np.pi), abs(polygon.area_mm2 - 100 * np.pi))
        self.assertLess(abs(spline.perimeter_mm - 20 * np.pi), abs(polygon.perimeter_mm - 20 * np.pi))
        self.assertAlmostEqual(spline.area_mm2, 100 * np.pi, delta=0.05)
        np.testing.assert_allclose(spline.centroid_mm, (0, 0), atol=1e-12)
        np.testing.assert_allclose(spline.evaluate(0).normal, (1, 0), atol=1e-12)
        self.assertAlmostEqual(spline.evaluate(0).curvature_per_mm, 0.1, delta=0.002)
        np.testing.assert_allclose(spline.evaluate(spline.perimeter_mm / 4).point_mm, (0, 10), atol=1e-10)
        np.testing.assert_allclose(spline.evaluate(-spline.perimeter_mm / 4).point_mm, (0, -10), atol=1e-10)

    def test_batched_opposite_rays_with_hole_and_tangency(self):
        contour = SplineContour(circle(10), holes_mm=[circle(3)])
        outward, inward, miss = contour.raycast([(-15, 0), (15, 0), (-15, 20)], [0, 180, 0],
                                                fields={"point", "normal", "s_mm"}, mode="all")
        self.assertEqual(miss, [])
        self.assertEqual([hit.boundary_id for hit in outward], [0, 1, 1, 0])
        self.assertEqual([hit.crossing for hit in outward], [Crossing.ENTER, Crossing.EXIT] * 2)
        np.testing.assert_allclose([hit.distance_mm for hit in outward], [5, 12, 18, 25], atol=1e-10)
        for forward, reverse in zip(outward, reversed(inward), strict=True):
            np.testing.assert_allclose(forward.point_mm, reverse.point_mm)
            np.testing.assert_allclose(forward.normal, reverse.normal)
            self.assertNotEqual(forward.crossing, reverse.crossing)
        self.assertIsNone(contour.raycast((-15, 0), 0, max_distance_mm=4.9))
        touch = contour.raycast((-15, 10), 0)
        self.assertEqual(touch.crossing, Crossing.TOUCH)
        self.assertAlmostEqual(touch.distance_mm, 15, places=5)

    def test_straight_runs_and_relative_smoothing(self):
        points = np.array([(-2, -2), (0, -2), (2, -2), (2, 0), (2, 2), (0, 2), (-2, 2), (-2, 0)])
        spline = SplineContour(points)
        polygon = PolygonContour(points)
        self.assertAlmostEqual(spline.area_mm2, 16)
        self.assertAlmostEqual(spline.perimeter_mm, 16)
        self.assertIsNone(spline.evaluate(0).normal)
        self.assertEqual(spline.evaluate(2).curvature_per_mm, 0)
        for contour in (spline, polygon):
            sample = contour.evaluate(0, smoothing=0.05)
            np.testing.assert_allclose(sample.normal, (-1 / np.sqrt(2), -1 / np.sqrt(2)))
            hit = contour.raycast((0, -4), 90, fields={"point", "normal"})
            np.testing.assert_allclose(hit.point_mm, (0, -2), atol=1e-12)
            np.testing.assert_allclose(hit.normal, (0, -1), atol=1e-12)

    def test_spline_curvature_matches_circle_between_knots(self):
        contour = SplineContour(circle(10, 32))
        for distance in (0.53, 10.1, 20.25):
            sample = contour.evaluate(distance)
            self.assertAlmostEqual(sample.curvature_per_mm, 0.1, delta=0.001)
            self.assertAlmostEqual(contour.estimate_curvature(distance), 0.1, delta=0.001)

    def test_batch_against_analytic_annulus_with_mixed_directions(self):
        spline = SplineContour(circle(10, 32), holes_mm=[circle(3, 32)])
        angles = np.repeat([0, 17, 90, 137, 180, 239, 270, 320], 5)
        lateral = np.tile([0, 2, 4, 8, 11], len(angles) // 5)
        radians = np.deg2rad(angles)
        directions = np.column_stack((np.cos(radians), np.sin(radians)))
        transverse = np.column_stack((-directions[:, 1], directions[:, 0]))
        offsets = -15 * directions + lateral[:, None] * transverse
        results = spline.raycast(offsets, angles, mode="all", fields={"point", "normal"})
        for offset, direction, position, hits in zip(offsets, directions, lateral, results, strict=True):
            expected = []
            for radius, boundary in ((10, 0), (3, 1)):
                if position < radius:
                    half = np.sqrt(radius**2 - position**2)
                    expected.extend([(15 - half, boundary), (15 + half, boundary)])
            expected.sort()
            self.assertEqual([hit.boundary_id for hit in hits], [boundary for _, boundary in expected])
            self.assertEqual([hit.crossing for hit in hits], [Crossing.ENTER, Crossing.EXIT] * (len(hits) // 2))
            np.testing.assert_allclose([hit.distance_mm for hit in hits],
                                       [distance for distance, _ in expected], atol=2e-4, rtol=0)
            for hit in hits:
                np.testing.assert_allclose(hit.point_mm, offset + hit.distance_mm * direction, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
