"""Двустороннее измерение замкнутого контура неподвижными лучами."""

import numpy as np

from .contour import (
    calculate_contact_geometry,
    calculate_contour_properties,
    create_gripper,
    project_points,
    transform_contour,
)


class SurfaceAnalysis:
    """Контур N×2 в мм. Точки должны идти по границе простого многоугольника."""

    def __init__(self, contour_mm):
        contour = np.asarray(contour_mm, dtype=float)
        if contour.ndim != 2 or contour.shape[1] != 2 or not np.isfinite(contour).all():
            raise ValueError("Ожидается конечный массив N×2")
        # Убираем повторные соседние вершины, включая явное замыкание.
        if len(contour):
            keep = np.r_[True, np.any(np.diff(contour, axis=0) != 0, axis=1)]
            contour = contour[keep]
            if np.array_equal(contour[0], contour[-1]):
                contour = contour[:-1]
        self.area_mm2, self.centroid_mm = calculate_contour_properties(contour)
        self._contour = contour - self.centroid_mm
        self._radius = float(np.linalg.norm(self._contour, axis=1).max())
        self._tolerance = 1e-10 * self._radius

    def get_surface_data(self, angle_deg=0.0, delta_x=1.0, *, vizualizaation=False):
        """Измерить деталь, повёрнутую против часовой стрелки вокруг центроида.

        Координаты и расстояния в мм, углы в градусах, кривизна в 1/мм.
        Массивы upper/lower выровнены по x_mm и содержат только попадания.
        vizualizaation=True показывает контур, губки и измеренные лучи.
        """
        if not np.isfinite(angle_deg) or not np.isfinite(delta_x) or delta_x <= 0:
            raise ValueError("Угол должен быть конечным, а шаг — конечным и положительным")
        contour = transform_contour(self._contour, angle_deg=-angle_deg)
        ends = np.roll(contour, -1, axis=0)
        dx = ends[:, 0] - contour[:, 0]
        vertical = np.abs(dx) <= self._tolerance
        half_count = int(np.floor((self._radius + self._tolerance) / delta_x))
        grid = np.arange(-half_count, half_count + 1) * float(delta_x)
        span = 2 * (self._radius + self._tolerance)
        jaws = create_gripper(jaw_length=span, jaw_gap=span)
        result = dict(x_mm=grid, angle_deg=float(angle_deg), delta_x_mm=float(delta_x))
        side_data = {}
        for side, jaw in jaws.items():
            origins = np.column_stack((grid, np.full(len(grid), jaw["start"][1])))
            side_data[side] = dict(
                origins_mm=origins, hit=np.zeros(len(grid), dtype=bool),
                points_mm=np.full((len(grid), 2), np.nan),
                distances_mm=np.full(len(grid), np.nan),
                tangents=np.full((len(grid), 2), np.nan),
                normals=np.full((len(grid), 2), np.nan),
                tangent_angles_deg=np.full(len(grid), np.nan),
                curvature_per_mm=np.full(len(grid), np.nan),
                radius_mm=np.full(len(grid), np.nan),
            )
        for ray, x in enumerate(grid):
            within = ((x >= np.minimum(contour[:, 0], ends[:, 0]) - self._tolerance)
                      & (x <= np.maximum(contour[:, 0], ends[:, 0]) + self._tolerance))
            edges = np.flatnonzero(within)
            if not len(edges):
                continue
            fractions = np.zeros(len(edges))
            sloped = ~vertical[edges]
            fractions[sloped] = np.clip(
                (x - contour[edges[sloped], 0]) / dx[edges[sloped]], 0, 1)
            intersections = contour[edges] + fractions[:, None] * (ends[edges] - contour[edges])
            # У вертикальных рёбер учитываем оба конца совпадающего отрезка.
            vertical_edges = edges[~sloped]
            intersections = np.concatenate((intersections, ends[vertical_edges]))
            edges = np.concatenate((edges, vertical_edges))
            fractions = np.concatenate((fractions, np.ones(len(vertical_edges))))
            for side, pick in (("upper", np.argmax), ("lower", np.argmin)):
                index = pick(intersections[:, 1])
                point = intersections[index]
                geometry = self._geometry(contour, point, edges[index], fractions[index], side)
                data = side_data[side]
                data["hit"][ray] = True
                data["points_mm"][ray] = point
                for output, original in (
                    ("tangents", "tangents"), ("normals", "normals"),
                    ("tangent_angles_deg", "tangent_angles"),
                    ("curvature_per_mm", "curvature"), ("radius_mm", "radius"),
                ):
                    data[output][ray] = geometry[original][0]
        result["x_mm"] = grid[side_data["upper"]["hit"]]
        for side, data in side_data.items():
            hits = data.pop("hit")
            for name, values in data.items():
                data[name] = values[hits]
            data["distances_mm"] = project_points(data["points_mm"], jaws[side])["distances"]
        result.update(side_data)
        if vizualizaation:
            self._plot_surface(contour, jaws, result)
        return result

    @staticmethod
    def _plot_surface(contour, jaws, data):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        _, ax = plt.subplots(layout="constrained")
        closed = np.vstack((contour, contour[0]))
        ax.plot(*closed.T, color="black", label="Контур детали")
        ax.plot(0, 0, "k+", label="Центроид")
        for side, color, label in (
            ("upper", "tab:blue", "Верхняя губка"),
            ("lower", "tab:orange", "Нижняя губка"),
        ):
            jaw = jaws[side]
            ax.plot(*np.stack((jaw["start"], jaw["end"])).T, color=color, label=label)
            samples = data[side]
            points = samples["points_mm"]
            segments = np.stack((samples["origins_mm"], points), axis=1)
            ax.add_collection(LineCollection(segments, colors=color, alpha=0.45))
            ax.scatter(*points.T, color=color, s=12)
        ax.set(xlabel="X, мм", ylabel="Y, мм", aspect="equal",
               title=f'Измерения при {data["angle_deg"]:g}°, шаг {data["delta_x_mm"]:g} мм')
        ax.legend()
        plt.show()

    def _geometry(self, contour, point, edge, fraction, side):
        if fraction == 0:
            index = edge
        elif fraction == 1:
            index = (edge + 1) % len(contour)
        else:
            index = edge + 1
            contour = np.insert(contour, index, point, axis=0)
        # Исходный расчёт принимает набор кандидатов на касание. Здесь
        # кандидат один: первое пересечение этого луча, соседи идут по контуру.
        window_limit = (len(contour) - 1) // 2
        return calculate_contact_geometry(
            contour, {"valid": True, "indices": np.array([index]), "points": contour[[index]]},
            {"first_jaw": side}, tolerance=0,
            tangent_window=min(3, window_limit), curvature_window=min(10, window_limit),
        )[side]
