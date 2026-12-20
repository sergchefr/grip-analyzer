from pathlib import Path
import argparse
import re

import cadquery as cq
import numpy as np
import matplotlib.pyplot as plt



def sample_wire(wire, step=0.5):
    """
    Получает точки внешнего контура из Wire
    с приблизительно равномерным шагом.

    step — максимальная длина участка между соседними
    точками, в мм.
    """

    edges = list(wire.Edges())

    if not edges:
        raise ValueError("Внешний контур не содержит рёбер")

    segments = []

    for edge in edges:
        # Длина текущего ребра
        length = edge.Length()

        # Количество отрезков
        n = max(1, int(np.ceil(length / step)))

        # Равномерно получаем точки вдоль ребра
        points = [
            edge.positionAt(i / n)
            for i in range(n + 1)
        ]

        segment = np.array([
            [point.x, point.y, point.z]
            for point in points
        ])

        segments.append(segment)

    tolerance = 1e-4
    contour = list(segments.pop(0))

    # Объединяем рёбра в единый контур
    while segments:
        current_end = contour[-1]

        best_index = None
        best_reverse = False
        best_distance = float("inf")

        for i, segment in enumerate(segments):
            d_start = np.linalg.norm(current_end - segment[0])
            d_end = np.linalg.norm(current_end - segment[-1])

            if d_start < best_distance:
                best_distance = d_start
                best_index = i
                best_reverse = False

            if d_end < best_distance:
                best_distance = d_end
                best_index = i
                best_reverse = True

        if best_distance > tolerance:
            raise ValueError(
                "Не удалось собрать рёбра в единый замкнутый контур"
            )

        segment = segments.pop(best_index)

        if best_reverse:
            segment = segment[::-1]

        contour.extend(segment[1:])

    contour = np.array(contour)

    if np.linalg.norm(contour[-1] - contour[0]) > tolerance:
        raise ValueError("Полученный контур не замкнут")

    return contour[:-1]



def calculate_contour_properties(contour):
    """
    Вычисляет площадь и центр тяжести замкнутого контура.

    contour — массив точек Nx2.

    Возвращает:
        area — площадь контура;
        centroid — координаты центра тяжести [x, y].
    """
    contour = np.asarray(contour, dtype=float)

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Контур должен иметь размерность Nx2")

    if len(contour) < 3:
        raise ValueError("Для расчёта необходимы минимум 3 точки")

    # Координаты текущих и следующих точек
    x = contour[:, 0]
    y = contour[:, 1]

    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)

    # Вспомогательные произведения
    cross = x * y_next - x_next * y

    # Знаковая площадь
    signed_area = 0.5 * np.sum(cross)

    if np.isclose(signed_area, 0.0):
        raise ValueError("Площадь контура равна нулю")

    # Центр тяжести
    cx = np.sum((x + x_next) * cross) / (6 * signed_area)
    cy = np.sum((y + y_next) * cross) / (6 * signed_area)

    area = abs(signed_area)
    centroid = np.array([cx, cy])

    return area, centroid




def discover_part_steps(directory):
    """Find part STEP files, preserving the original ID and leading zeros."""
    parts = {}
    for path in sorted(Path(directory).iterdir()):
        stem = path.stem.casefold()
        if (not path.is_file() or path.suffix.casefold() not in {".step", ".stp"}
                or not re.fullmatch(r"part_[0-9]+", stem)):
            continue
        if stem in parts:
            raise ValueError(f"Повтор идентификатора модели: {parts[stem].name}, {path.name}")
        parts[stem] = path
    return list(parts.values())


def load_step_contour(step_path, step=0.5):
    """
    Загружает STEP-модель и извлекает её внешний контур.

    Центр тяжести и площадь определяются исключительно
    по дискретизированному контуру.

    Координаты возвращаются в миллиметрах.
    """

    step_path = Path(step_path)

    if not step_path.exists():
        raise FileNotFoundError(f"Файл не найден: {step_path}")

    # Импорт STEP и получение твёрдых тел
    solids = cq.importers.importStep(
        str(step_path)
    ).solids().vals()

    if len(solids) != 1:
        raise ValueError(
            f"Ожидалось одно твёрдое тело, найдено: {len(solids)}"
        )

    solid = solids[0]

    # Ищем самую верхнюю грань
    top = max(
        solid.Faces(),
        key=lambda face: face.Center().z
    )

    # Проверяем, что грань плоская и горизонтальная
    if (
        top.geomType() != "PLANE"
        or abs(top.normalAt().z) < 0.999999
    ):
        raise ValueError(
            "Верхняя грань должна быть плоской и горизонтальной"
        )

    # Получаем внешний контур
    outer_wire = top.outerWire()

    # Дискретизируем контур
    contour_3d = sample_wire(
        outer_wire,
        step=step
    )

    # Оставляем координаты XY без смещения
    contour_xy = contour_3d[:, :2]

    # Рассчитываем площадь и центр тяжести по контуру
    area, centroid = calculate_contour_properties(contour_xy)

    # Переносим начало координат в центр тяжести
    contour_xy = contour_xy - centroid

    return contour_xy, centroid, area




def transform_contour(contour, offset_x=0.0, offset_y=0.0, angle_deg=0.0):
    """
    Переводит контур из системы координат детали
    в систему координат схвата.

    offset_x, offset_y — положение центра схвата
    относительно центра масс детали, мм.

    angle_deg — угол поворота схвата относительно детали, градусы.
    """
    contour = np.asarray(contour, dtype=float)

    # Переводим угол в радианы
    angle = np.radians(angle_deg)

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # Смещаем контур относительно центра схвата
    x = contour[:, 0] - offset_x
    y = contour[:, 1] - offset_y

    # Поворачиваем контур на обратный угол
    transformed = np.column_stack((
        x * cos_a + y * sin_a,
        -x * sin_a + y * cos_a
    ))

    return transformed



def create_gripper(jaw_length, jaw_gap):
    """
    Создаёт две параллельные губки в локальной системе координат схвата.

    jaw_length — длина губок, мм.
    jaw_gap — расстояние между губками, мм.
    """

    half_length = jaw_length / 2
    half_gap = jaw_gap / 2

    jaws = {
        "upper": {
            "start": np.array([-half_length, half_gap]),
            "end": np.array([half_length, half_gap])
        },
        "lower": {
            "start": np.array([-half_length, -half_gap]),
            "end": np.array([half_length, -half_gap])
        }
    }

    return jaws



def check_initial_position(contour, jaw_length, max_gap, center_y=0.0, tol=1e-9):
    """
    Проверяет, помещается ли контур между губками
    при максимальном раскрытии.

    Учитываются только точки контура в пределах длины губок.

    Возвращает словарь с результатом проверки.
    """

    contour = np.asarray(contour, dtype=float)

    # Проверяем корректность входных параметров
    if jaw_length <= 0 or max_gap <= 0:
        raise ValueError("jaw_length и max_gap должны быть положительными")

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("contour должен иметь форму Nx2")

    # Координаты концов губок по X
    half_length = jaw_length / 2

    # Отбираем точки, находящиеся напротив рабочей длины губок
    mask = (
        (contour[:, 0] >= -half_length - tol) &
        (contour[:, 0] <= half_length + tol)
    )

    points = contour[mask]
    indices = np.where(mask)[0]

    # Если подходящих точек нет, проверку выполнить нельзя
    if len(points) == 0:
        return {
            "valid": False,
            "reason": "Нет точек контура в пределах длины губок",
            "points": points,
            "indices": indices
        }

    # Координаты верхней и нижней губок
    upper_y = center_y + max_gap / 2
    lower_y = center_y - max_gap / 2

    # Ищем точки, выходящие за пределы раскрытия
    upper_violations = points[points[:, 1] > upper_y + tol]
    lower_violations = points[points[:, 1] < lower_y - tol]

    # Проверяем, находится ли весь рассматриваемый контур между губками
    valid = (
        len(upper_violations) == 0 and
        len(lower_violations) == 0
    )

    return {
        "valid": valid,
        "points": points,
        "indices": indices,
        "upper_y": upper_y,
        "lower_y": lower_y,
        "upper_violations": upper_violations,
        "lower_violations": lower_violations,
        "y_min": np.min(points[:, 1]),
        "y_max": np.max(points[:, 1])
    }




def find_first_contact(check, center_y=0.0, min_gap=0.0):
    """
    Определяет, какая губка первой коснётся контура
    при симметричном закрытии схвата.

    check — результат check_initial_position().
    center_y — координата средней линии схвата.
    min_gap — минимальное раскрытие губок.
    """

    # Начальное положение должно быть допустимым
    if not check["valid"]:
        return {
            "contact": False,
            "reason": "Недопустимое начальное положение"
        }

    # Крайние точки контура в пределах длины губок
    points = check["points"]

    upper_idx = np.argmax(points[:, 1])
    lower_idx = np.argmin(points[:, 1])

    upper_point = points[upper_idx]
    lower_point = points[lower_idx]

    # Раскрытие, при котором произойдёт первое касание
    upper_gap = 2 * (upper_point[1] - center_y)
    lower_gap = 2 * (center_y - lower_point[1])

    # Выбираем губку, которая коснётся первой
    if upper_gap > lower_gap:
        first_jaw = "upper"
        contact_gap = upper_gap
        contact_point = upper_point
    elif lower_gap > upper_gap:
        first_jaw = "lower"
        contact_gap = lower_gap
        contact_point = lower_point
    else:
        first_jaw = "both"
        contact_gap = upper_gap
        contact_point = None

    # Проверяем, произойдёт ли касание
    # до достижения механического предела закрытия
    if contact_gap < min_gap:
        return {
            "contact": False,
            "reason": "Контакта не будет до минимального раскрытия",
            "upper_gap": upper_gap,
            "lower_gap": lower_gap
        }

    return {
        "contact": True,
        "first_jaw": first_jaw,
        "contact_gap": contact_gap,
        "upper_gap": upper_gap,
        "lower_gap": lower_gap,
        "upper_point": upper_point,
        "lower_point": lower_point,
        "contact_point": contact_point
    }



def calculate_contact_geometry(
    contour,
    check,
    contact,
    tolerance=0.25,
    tangent_window=3,
    curvature_window=10
):
    """
    Вычисляет точки контакта, касательные и внешние нормали
    для верхней и нижней губок.

    contour — замкнутый контур Nx2;
    check — результат check_initial_position();
    tolerance — допуск выделения контактного участка, мм;
    tangent_window — количество точек для расчёта касательной.

    Возвращает геометрию контакта для обеих губок.
    """

    if not check["valid"]:
        raise ValueError("Начальное положение схвата недопустимо")

    if len(contour) < 3:
        raise ValueError("Для расчёта необходимо минимум 3 точки")

    if tolerance < 0:
        raise ValueError("tolerance не может быть отрицательным")

    if tangent_window < 1:
        raise ValueError("tangent_window должен быть не меньше 1")

    # 0. Определяем активные губки
    first_jaw = contact["first_jaw"]

    if first_jaw == "both":
        active_jaws = ["upper", "lower"]
    else:
        active_jaws = [first_jaw]

    contour = np.asarray(contour, dtype=float)

    # 1. Определяем направление обхода контура
    x = contour[:, 0]
    y = contour[:, 1]

    cross = (
        x * np.roll(y, -1)
        - np.roll(x, -1) * y
    )

    signed_area = 0.5 * np.sum(cross)

    if np.isclose(signed_area, 0.0):
        raise ValueError("Невозможно определить направление обхода контура")

    # 2. Определяем направление внешней нормали
    # Для обхода против часовой стрелки внешняя нормаль справа.
    # Для обхода по часовой стрелке — слева.
    orientation = np.sign(signed_area)

    # 3. Определяем индексы точек в рабочей области губок
    indices = check["indices"]
    points = check["points"]

    y_max = np.max(points[:, 1])
    y_min = np.min(points[:, 1])

    # Выделяем окрестности верхнего и нижнего экстремумов
    upper_mask = points[:, 1] >= y_max - tolerance
    lower_mask = points[:, 1] <= y_min + tolerance

    if active_jaws == ["upper"]:
        contact_indices = {
            "upper": indices[upper_mask]
        }
    elif active_jaws == ["lower"]:
        contact_indices = {
            "lower": indices[lower_mask]
        }
    else:
        contact_indices = {
            "upper": indices[upper_mask],
            "lower": indices[lower_mask]
        }

    result = {}

    # 4. Рассчитываем локальную геометрию
    for name, current_indices in contact_indices.items():

        contact_points = contour[current_indices]

        # Индексы соседних точек с учётом замкнутости контура
        previous_indices = (
            current_indices - tangent_window
        ) % len(contour)

        next_indices = (
            current_indices + tangent_window
        ) % len(contour)

        previous_points = contour[previous_indices]
        next_points = contour[next_indices]

        # Центральная разность — приближение касательной
        tangents = next_points - previous_points

        # Нормируем касательные
        lengths = np.linalg.norm(tangents, axis=1)

        if np.any(lengths < 1e-12):
            raise ValueError(
                f"Невозможно вычислить касательную для губки {name}"
            )

        tangents = tangents / lengths[:, np.newaxis]

        # 5. Вычисляем внешние нормали
        normals = orientation * np.column_stack((
            tangents[:, 1],
            -tangents[:, 0]
        ))

        # 6. Угол касательной относительно оси X
        tangent_angles = np.degrees(
            np.arctan2(tangents[:, 1], tangents[:, 0])
        )

        # 7. Вычисляем подписанную кривизну
        # Берём точки на заданном расстоянии от каждой контактной точки

        curvature_previous_indices = (
            current_indices - curvature_window
        ) % len(contour)

        curvature_next_indices = (
            current_indices + curvature_window
        ) % len(contour)

        curvature_previous = contour[curvature_previous_indices]
        curvature_next = contour[curvature_next_indices]

        # Длины сторон треугольника
        a = np.linalg.norm(
            contact_points - curvature_previous,
            axis=1
        )

        b = np.linalg.norm(
            curvature_next - contact_points,
            axis=1
        )

        c = np.linalg.norm(
            curvature_next - curvature_previous,
            axis=1
        )

        # Векторное произведение
        v1 = contact_points - curvature_previous
        v2 = curvature_next - contact_points

        cross_product = (
            v1[:, 0] * v2[:, 1]
            - v1[:, 1] * v2[:, 0]
        )

        # Кривизна через радиус описанной окружности
        denominator = a * b * c

        curvature = np.zeros_like(denominator)

        valid = denominator > 1e-12

        curvature[valid] = (
            orientation * 2 * cross_product[valid]
            / denominator[valid]
        )

        # Радиус кривизны
        radius = np.full_like(curvature, np.inf)

        nonzero = np.abs(curvature) > 1e-9
        radius[nonzero] = 1 / np.abs(curvature[nonzero])

        result[name] = {
            "indices": current_indices,
            "points": contact_points,
            "tangents": tangents,
            "normals": normals,
            "tangent_angles": tangent_angles,
            "curvature": curvature,
            "radius": radius
        }

    return result



def project_points(contour, jaw):
    """
    Вычисляет ортогональные проекции всех точек контура
    на конечный отрезок одной губки.

    Сохраняются только точки, проекции которых попадают
    непосредственно на отрезок.

    Расстояние до губки не ограничивается.
    """

    start = jaw["start"]
    end = jaw["end"]

    # Вектор направления губки
    vector = end - start

    # Квадрат длины губки
    length_squared = np.dot(vector, vector)

    if length_squared == 0:
        raise ValueError("Длина губки не может быть равна нулю")

    # Векторы от начала губки до всех точек контура
    relative_points = contour - start

    # Параметр положения проекции вдоль губки
    t = np.dot(relative_points, vector) / length_squared

    # Оставляем только проекции внутри конечного отрезка
    mask = (t >= 0) & (t <= 1)

    # Индексы исходных точек
    indices = np.where(mask)[0]

    # Исходные точки, попавшие в выборку
    selected_points = contour[mask]

    # Параметры t для выбранных точек
    selected_t = t[mask]

    # Координаты ортогональных проекций
    projected_points = (
        start + selected_t[:, np.newaxis] * vector
    )

    # Векторы от проекций до исходных точек
    distances_vectors = selected_points - projected_points

    # Обычное расстояние до губки
    distances = np.linalg.norm(
        distances_vectors,
        axis=1
    )

    # Знаковое расстояние по нормали к губке
    signed_distances = (
        vector[0] * distances_vectors[:, 1]
        - vector[1] * distances_vectors[:, 0]
    ) / np.sqrt(length_squared)

    return {
        "indices": indices,
        "points": selected_points,
        "projections": projected_points,
        "t": selected_t,
        "distances": distances,
        "signed_distances": signed_distances
    }



def plot_gripper_analysis(
    contour,
    jaws,
    projections,
    contact,
    centroid,
    contact_geometry=None
):
    """
    Отображает контур детали, губки и ортогональные проекции.
    """

    plt.figure(figsize=(10, 10))

    # Замыкаем контур для отображения
    closed_contour = np.vstack([
        contour,
        contour[0]
    ])

    plt.plot(
        closed_contour[:, 0],
        closed_contour[:, 1],
        color="black",
        label="Контур детали"
    )

    # Центр тяжести
    plt.scatter(
        centroid[0],
        centroid[1],
        color="red",
        marker="x",
        s=80,
        label="Центр тяжести"
    )

    for name, jaw in jaws.items():

        start = jaw["start"]
        end = jaw["end"]

        # Рисуем губку
        plt.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            linewidth=4,
            label=f"Губка {name}"
        )

        result = projections[name]

        points = result["points"]
        projected = result["projections"]

        if len(points) == 0:
            continue

        # Рисуем исходные точки, проекции которых попали на губку
        plt.scatter(
            points[:, 0],
            points[:, 1],
            s=8
        )

        # Рисуем проекции
        plt.scatter(
            projected[:, 0],
            projected[:, 1],
            s=8
        )

        # Соединяем исходные точки с проекциями
        for point, projection in zip(points, projected):
            plt.plot(
                [point[0], projection[0]],
                [point[1], projection[1]],
                linestyle="--",
                linewidth=0.5,
                alpha=0.4
            )

    # Положение губок в момент первого касания
    if contact["contact"]:
        contact_jaws = create_gripper(
            jaw_length=jaws["upper"]["end"][0] - jaws["upper"]["start"][0],
            jaw_gap=contact["contact_gap"]
        )

        for name, jaw in contact_jaws.items():
            start = jaw["start"]
            end = jaw["end"]

            # Рисуем положение губок при первом касании
            plt.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                linestyle="--",
                linewidth=3,
                alpha=0.4,
                color=plt.gca().lines[
                    list(jaws.keys()).index(name)
                ].get_color(),
                label=f"Губка {name} — первое касание"
            )
    
    # Визуализация локальной геометрии контакта
    if contact_geometry is not None:

        # Длина отображаемых векторов
        arrow_length = 0.05 * max(
            np.ptp(contour[:, 0]),
            np.ptp(contour[:, 1])
        )

        all_points = []
        all_curvatures = []

        for name, geometry in contact_geometry.items():

            points = geometry["points"]
            tangents = geometry["tangents"]
            normals = geometry["normals"]
            curvature = geometry["curvature"]

            if len(points) == 0:
                continue

            # Собираем данные для цветового отображения кривизны
            all_points.append(points)
            all_curvatures.append(curvature)

            # Ограничиваем число стрелок, чтобы график не был перегружен
            indices = np.linspace(
                0,
                len(points) - 1,
                min(12, len(points)),
                dtype=int
            )

            selected_points = points[indices]
            selected_tangents = tangents[indices]
            selected_normals = normals[indices]

            # Касательные
            plt.quiver(
                selected_points[:, 0],
                selected_points[:, 1],
                selected_tangents[:, 0] * arrow_length,
                selected_tangents[:, 1] * arrow_length,
                angles="xy",
                scale_units="xy",
                scale=1,
                color="blue",
                width=0.004,
                label=f"Касательные {name}"
            )

            # Внешние нормали
            plt.quiver(
                selected_points[:, 0],
                selected_points[:, 1],
                selected_normals[:, 0] * arrow_length,
                selected_normals[:, 1] * arrow_length,
                angles="xy",
                scale_units="xy",
                scale=1,
                color="green",
                width=0.004,
                label=f"Нормали {name}"
            )

        # Контактные точки окрашиваем в зависимости от кривизны
        curvature_limit = 0.1  # Максимальный модуль кривизны для цветовой шкалы, 1/мм
        if all_points:

            all_points = np.vstack(all_points)
            all_curvatures = np.concatenate(all_curvatures)

            scatter = plt.scatter(
                all_points[:, 0],
                all_points[:, 1],
                c=all_curvatures,
                cmap="coolwarm",
                vmin=-curvature_limit,
                vmax=curvature_limit,
                s=35,
                edgecolors="black",
                zorder=5,
                label="Точки контакта"
            )

            plt.colorbar(
                scatter,
                label="Кривизна, 1/мм"
            )

    plt.xlabel("X, мм")
    plt.ylabel("Y, мм")
    plt.title("Анализ проекций контура на губки")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()



def plot_contour(contour):
    """Отображает извлечённый контур в плоскости XY."""

    # Добавляем первую точку в конец только для отображения,
    # чтобы график выглядел замкнутым.
    closed_contour = np.vstack([
        contour,
        contour[0]
    ])

    plt.figure(figsize=(8, 8))

    plt.plot(
        closed_contour[:, 0],
        closed_contour[:, 1],
        "-o",
        markersize=2
    )

    plt.scatter(
        0, 0,
        color="red",
        marker="x",
        s=80,
        label="Центр масс"
    )

    plt.xlabel("X, мм")
    plt.ylabel("Y, мм")
    plt.title("Внешний контур детали")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Анализ контура детали и первого контакта губок"
    )

    parser.add_argument(
        "step_path",
        type=Path,
        help="Путь к STEP-файлу"
    )

    parser.add_argument(
        "--step",
        type=float,
        default=0.5,
        help="Шаг дискретизации контура в мм"
    )

    parser.add_argument(
        "--jaw-length",
        type=float,
        default=30.0,
        help="Длина губок в мм"
    )

    args = parser.parse_args()

    # 1. Загрузка контура детали
    contour, centroid, area = load_step_contour(
        args.step_path,
        step=args.step
    )

    print(f"Площадь контура: {area:.2f} мм²")
    print(
        f"Центр тяжести в исходной системе: "
        f"X = {centroid[0]:.3f}, Y = {centroid[1]:.3f} мм"
    )
    print(f"Количество точек контура: {len(contour)}")

    # 2. Параметры начального положения схвата
    # Положение и ориентация схвата
    offset_x = 0.0
    offset_y = 0.0
    angle_deg = 0.0

    # Переводим контур в систему координат схвата
    transformed_contour = transform_contour(
        contour,
        offset_x=offset_x,
        offset_y=offset_y,
        angle_deg=angle_deg
    )

    transformed_centroid = transform_contour(
        np.array([[0.0, 0.0]]),
        offset_x=offset_x,
        offset_y=offset_y,
        angle_deg=angle_deg
    )[0]

    # Проверяем корректность преобразования
    max_difference = np.max(np.abs(contour - transformed_contour))

    print("\nПроверка преобразования координат:")
    print(f"Смещение: X = {offset_x} мм, Y = {offset_y} мм")
    print(f"Угол поворота: {angle_deg}°")
    print(f"Максимальное отличие координат: {max_difference:.12f} мм")

    max_gap = 40.0
    center_y = 0.0
    min_gap = 0.0

    print("\nПараметры схвата:")
    print(f"Максимальное раскрытие: {max_gap:.2f} мм")
    print(f"Минимальное раскрытие: {min_gap:.2f} мм")
    print(f"Длина губок: {args.jaw_length:.2f} мм")
    print(f"Смещение средней линии: {center_y:.2f} мм")

    # 3. Проверка начального положения
    check = check_initial_position(
        transformed_contour,
        jaw_length=args.jaw_length,
        max_gap=max_gap,
        center_y=center_y
    )

    print("\nПроверка начального положения:")

    if not check["valid"]:
        print("Начальное положение недопустимо!")

        if "upper_violations" in check:
            print(
                f"Точек выше верхней губки: "
                f"{len(check['upper_violations'])}"
            )
            print(
                f"Точек ниже нижней губки: "
                f"{len(check['lower_violations'])}"
            )

        print(check.get(
            "reason",
            "Контур пересекает границы раскрытия"
        ))
        return

    print("Начальное положение допустимо.")
    print(f"Верхняя губка: y = {check['upper_y']:.2f} мм")
    print(f"Нижняя губка: y = {check['lower_y']:.2f} мм")
    print(f"Минимальная координата Y: {check['y_min']:.2f} мм")
    print(f"Максимальная координата Y: {check['y_max']:.2f} мм")
    print(f"Учтено точек контура: {len(check['points'])}")

    # 4. Определение первого касания
    contact = find_first_contact(
        check,
        center_y=center_y,
        min_gap=min_gap
    )

    print("\nАнализ первого касания:")

    if not contact["contact"]:
        print("Контакт не обнаружен.")
        print(contact["reason"])

    else:
        print(
            f"Верхняя губка коснётся при gap = "
            f"{contact['upper_gap']:.2f} мм"
        )

        print(
            f"Нижняя губка коснётся при gap = "
            f"{contact['lower_gap']:.2f} мм"
        )

        print(f"\nПервой коснётся: {contact['first_jaw']}")

        print(
            f"Раскрытие в момент первого касания: "
            f"{contact['contact_gap']:.2f} мм"
        )

        if contact["contact_point"] is not None:
            x, y = contact["contact_point"]
            print(
                f"Точка первого касания: "
                f"X = {x:.2f}, Y = {y:.2f} мм"
            )

        second_gap = min(
            contact["upper_gap"],
            contact["lower_gap"]
        )

        if second_gap >= min_gap:
            print(
                f"Вторая губка коснётся при gap = "
                f"{second_gap:.2f} мм"
            )
        else:
            print(
                "Вторая губка не коснётся детали "
                "до минимального раскрытия."
            )

    # 5. Расчёт локальной геометрии контакта
    contact_geometry = None

    if contact["contact"]:

        contact_geometry = calculate_contact_geometry(
            transformed_contour,
            check,
            contact,
            tolerance=0.25,
            tangent_window=3
        )

        for name, geometry in contact_geometry.items():

            print(f"\nГеометрия контакта: {name}")

            print(
                f"Количество контактных точек: "
                f"{len(geometry['points'])}"
            )

            print(
                f"Средняя кривизна: "
                f"{np.mean(geometry['curvature']):.5f} 1/мм"
            )


    # 6. Создание геометрии схвата
    jaws = create_gripper(
        args.jaw_length,
        max_gap
    )

    # 7. Вычисление проекций на каждую губку
    projections = {
        name: project_points(transformed_contour, jaw)
        for name, jaw in jaws.items()
    }

    # 8. Визуализация
    plot_gripper_analysis(
        transformed_contour,
        jaws,
        projections,
        contact,
        transformed_centroid,
        contact_geometry=contact_geometry
    )


if __name__ == "__main__":
    main()
