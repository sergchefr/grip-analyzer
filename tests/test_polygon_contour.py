import unittest

import numpy as np

from src.geometry import Contour2D, Crossing, PolygonContour


class PolygonContourTests(unittest.TestCase):
    def setUp(self):
        self.contour = PolygonContour(
            [(-4, -3), (-4, 3), (4, 3), (4, -3), (-4, -3)],
            holes_mm=[[(1, -1), (3, -1), (3, 1), (1, 1)]],
        )

    def test_properties_and_oriented_boundaries(self):
        self.assertIsInstance(self.contour, Contour2D)
        self.assertEqual(self.contour.area_mm2, 44)
        self.assertEqual(self.contour.perimeter_mm, 36)
        np.testing.assert_allclose(self.contour.centroid_mm, (-8 / 44, 0))
        outer = self.contour.evaluate(4)
        inner = self.contour.evaluate(1, boundary_id=1)
        self.assertEqual((outer.point_mm, outer.normal), ((0, -3), (0, -1)))
        self.assertEqual((inner.point_mm, inner.normal), ((1, 0), (1, 0)))
        self.assertIsNone(self.contour.evaluate(0).normal)
        self.assertEqual(self.contour.evaluate(28), self.contour.evaluate(0))

    def test_batch_of_opposite_rays_through_hole(self):
        angles = np.array([360., 180., 0.])
        angles.setflags(write=False)
        forward, reverse, miss = self.contour.raycast(
            [(-6, 0), (6, 0), (-6, 5)], angles, mode="all", fields={"point", "normal", "s_mm"}
        )
        self.assertEqual(miss, [])
        self.assertEqual([hit.boundary_id for hit in forward], [0, 1, 1, 0])
        self.assertEqual([hit.crossing for hit in forward], [Crossing.ENTER, Crossing.EXIT] * 2)
        for left, right in zip(forward, reversed(reverse), strict=True):
            self.assertEqual((left.point_mm, left.normal, left.s_mm), (right.point_mm, right.normal, right.s_mm))
            self.assertNotEqual(left.crossing, right.crossing)
            self.assertAlmostEqual(left.distance_mm + right.distance_mm, 12)
            self.assertIsNone(left.curvature_per_mm)
        self.assertEqual(angles.tolist(), [360, 180, 0])

    def test_shapes_range_and_inside_origin(self):
        hit = self.contour.raycast((0, 0), 0)
        self.assertEqual((hit.crossing, hit.boundary_id), (Crossing.EXIT, 1))
        self.assertIsNone(hit.point_mm)
        self.assertEqual(self.contour.raycast([(0, 0)], 0), [hit])
        self.assertEqual(self.contour.raycast([(0, 5), (0, 0)], 0), [None, hit])
        self.assertIsNone(self.contour.raycast((0, 0), 0, max_distance_mm=1))
        self.assertEqual(self.contour.raycast(np.empty((0, 2)), 0), [])

    def test_vertex_crossings_and_collinear_touch(self):
        square = PolygonContour([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        diagonal = square.raycast((-2, -2), 45, mode="all", fields={"normal", "curvature", "s_mm"})
        self.assertEqual([hit.crossing for hit in diagonal], [Crossing.ENTER, Crossing.EXIT])
        for hit in diagonal:
            self.assertIsNone(hit.normal)
            self.assertAlmostEqual(hit.curvature_per_mm, np.sqrt(2))
            self.assertEqual(hit.curvature_per_mm, square.estimate_curvature(hit.s_mm))
        along_edge = square.raycast((0, -1), 0, mode="all", fields={"normal", "curvature"})
        self.assertEqual([(hit.distance_mm, hit.crossing) for hit in along_edge],
                         [(0.0, Crossing.TOUCH), (1.0, Crossing.TOUCH)])
        self.assertEqual((along_edge[0].normal, along_edge[0].curvature_per_mm), ((0, -1), 0))
        tangent = square.raycast((-2, 0), 45)
        self.assertEqual(tangent.crossing, Crossing.TOUCH)

    def test_curvature_is_invariant_to_subdividing_edges(self):
        points = np.array([(-2, -2), (2, -2), (2, 2), (-2, 2)], dtype=float)
        subdivided = np.empty((8, 2))
        subdivided[::2] = points
        subdivided[1::2] = (points + np.roll(points, -1, axis=0)) / 2
        coarse, dense = PolygonContour(points), PolygonContour(subdivided)
        for s_mm in (0, 0.25, 2, 4, 15.75):
            self.assertAlmostEqual(coarse.estimate_curvature(s_mm), dense.estimate_curvature(s_mm))
        self.assertEqual(coarse.estimate_curvature(2), 0)
        self.assertIsNone(coarse.estimate_curvature(0, step_mm=coarse.perimeter_mm / 2))
        hit = dense.raycast((-3, -3), 45, fields={"curvature"}, curvature_step_mm=2)
        self.assertAlmostEqual(hit.curvature_per_mm, np.sqrt(2) / 2)
        self.assertIsNone(hit.s_mm)

    def test_curvature_of_discretized_circle(self):
        for count in (128, 512):
            with self.subTest(count=count):
                angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
                circle = PolygonContour(10 * np.column_stack((np.cos(angles), np.sin(angles))))
                for s_mm in (0, 0.137, 1.3, 10):
                    self.assertAlmostEqual(circle.estimate_curvature(s_mm, step_mm=2), 0.1, delta=0.002)

    def test_smoothing_updates_normal_and_curvature_at_original_hit(self):
        square = PolygonContour([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        fields = {"point", "normal", "curvature", "s_mm"}
        raw = square.raycast((-2, -2), 45, fields=fields)
        self.assertEqual(raw, square.raycast((-2, -2), 45, fields=fields, smoothing=0))
        smooth = square.raycast((-2, -2), 45, fields=fields, smoothing=0.05)
        self.assertEqual((smooth.point_mm, smooth.distance_mm, smooth.crossing, smooth.s_mm),
                         (raw.point_mm, raw.distance_mm, raw.crossing, raw.s_mm))
        np.testing.assert_allclose(smooth.normal, [-1 / np.sqrt(2)] * 2)
        wider = square.evaluate(raw.s_mm, smoothing=0.1)
        self.assertGreater(smooth.curvature_per_mm, wider.curvature_per_mm)
        self.assertGreater(wider.curvature_per_mm, 0)
        curvature_only = square.raycast((-2, -2), 45, fields={"curvature"}, smoothing=0.05)
        self.assertIsNone(curvature_only.normal)
        self.assertEqual(curvature_only.curvature_per_mm, smooth.curvature_per_mm)

    def test_smoothing_is_invariant_to_scale_and_edge_subdivision(self):
        points = np.array([(-2, -2), (2, -2), (2, 2), (-2, 2)], dtype=float)
        subdivided = np.empty((8, 2))
        subdivided[::2] = points
        subdivided[1::2] = (points + np.roll(points, -1, axis=0)) / 2
        original = PolygonContour(points).evaluate(0.25, smoothing=0.05)
        dense = PolygonContour(subdivided).evaluate(0.25, smoothing=0.05)
        scaled = PolygonContour(points * 10).evaluate(2.5, smoothing=0.05)
        np.testing.assert_allclose(dense.normal, original.normal)
        np.testing.assert_allclose(scaled.normal, original.normal)
        self.assertAlmostEqual(dense.curvature_per_mm, original.curvature_per_mm)
        self.assertAlmostEqual(10 * scaled.curvature_per_mm, original.curvature_per_mm)

    def test_smoothing_uses_the_length_of_the_hit_boundary(self):
        hole = self.contour.evaluate(0, boundary_id=1, smoothing=0.05)
        isolated = PolygonContour(self.contour.boundaries_mm[1]).evaluate(0, smoothing=0.05)
        np.testing.assert_allclose(hole.normal, -np.asarray(isolated.normal))
        self.assertAlmostEqual(hole.curvature_per_mm, isolated.curvature_per_mm)

    def test_invalid_rings_and_broadcast(self):
        with self.assertRaises(ValueError):
            PolygonContour([(0, 0), (2, 2), (0, 2), (2, 0)])
        with self.assertRaises(ValueError):
            self.contour.raycast([(0, 0), (1, 0)], [90])
        with self.assertRaises(ValueError):
            self.contour.estimate_curvature(1, step_mm=0)
        with self.assertRaises(ValueError):
            self.contour.raycast((0, 0), 0, smoothing=-0.1)
        with self.assertRaises(ValueError):
            self.contour.evaluate(0, smoothing=np.inf)


if __name__ == "__main__":
    unittest.main()
