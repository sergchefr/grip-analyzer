import numpy as np

from src.contour import (
    transform_contour,
    create_gripper,
    check_initial_position,
    find_first_contact,
    project_points,
    plot_gripper_analysis,
    calculate_contact_geometry
)


def analyze_grasp(
    contour,
    jaw_length=30.0,
    max_gap=40.0,
    min_gap=0.0,
    offset_x=0.0,
    offset_y=0.0,
    angle_deg=0.0,
    center_y=0.0,
    show_plot=True
):
    """
    Выполняет полный геометрический анализ схвата
    для центрированного контура детали в миллиметрах.

    Источник контура не имеет значения:
    STEP или фотография.
    """

    contour = np.asarray(contour, dtype=float)

    # 1. Переводим контур в систему координат схвата
    transformed_contour = transform_contour(
        contour,
        offset_x=offset_x,
        offset_y=offset_y,
        angle_deg=angle_deg
    )

    # Центроид в системе координат схвата.
    # Исходный контур уже центрирован относительно него.
    transformed_centroid = transform_contour(
        np.array([[0.0, 0.0]]),
        offset_x=offset_x,
        offset_y=offset_y,
        angle_deg=angle_deg
    )[0]

    # 2. Создаём губки в максимально раскрытом положении
    jaws = create_gripper(
        jaw_length=jaw_length,
        jaw_gap=max_gap
    )

    # 3. Проверяем начальное положение
    check = check_initial_position(
        transformed_contour,
        jaw_length=jaw_length,
        max_gap=max_gap,
        center_y=center_y
    )

    print("\nПроверка начального положения:")

    if not check["valid"]:
        print("Начальное положение недопустимо!")
        print(check.get("reason", "Контур не помещается между губками"))

        if "upper_violations" in check:
            print(
                f"Точек выше верхней губки: "
                f"{len(check['upper_violations'])}"
            )
            print(
                f"Точек ниже нижней губки: "
                f"{len(check['lower_violations'])}"
            )

        return {
            "valid": False,
            "contour": transformed_contour,
            "jaws": jaws,
            "check": check
        }

    print("Начальное положение допустимо.")
    print(f"Учтено точек контура: {len(check['points'])}")

    # 4. Определяем первое касание
    contact = find_first_contact(
        check,
        center_y=center_y,
        min_gap=min_gap
    )

    contact_geometry = calculate_contact_geometry(
        transformed_contour,
        check,
        contact,
        tolerance=0.25,
        tangent_window=3
    )

    # Вывод характеристик локальной геометрии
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

        print(
            f"Максимальная абсолютная кривизна: "
            f"{np.max(np.abs(geometry['curvature'])):.5f} 1/мм"
        )

        finite_radii = geometry["radius"][
            np.isfinite(geometry["radius"])
        ]

        if len(finite_radii) > 0:
            print(
                f"Минимальный радиус кривизны: "
                f"{np.min(finite_radii):.3f} мм"
            )
    

    print("\nАнализ первого касания:")

    if contact["contact"]:
        print(f"Первой коснётся губка: {contact['first_jaw']}")
        print(
            f"Раскрытие при первом касании: "
            f"{contact['contact_gap']:.2f} мм"
        )

        print(
            f"Верхняя губка: {contact['upper_gap']:.2f} мм"
        )
        print(
            f"Нижняя губка: {contact['lower_gap']:.2f} мм"
        )
    else:
        print("Контакт не обнаружен.")
        print(contact["reason"])

    # 5. Рассчитываем проекции и расстояния
    projections = {
        name: project_points(transformed_contour, jaw)
        for name, jaw in jaws.items()
    }

    for name, result in projections.items():
        print(f"\nГубка {name}:")

        print(
            f"Количество проекций: "
            f"{len(result['points'])}"
        )

        if len(result["distances"]) > 0:
            print(
                f"Минимальное расстояние: "
                f"{np.min(result['distances']):.3f} мм"
            )

    # 6. Визуализация
    if show_plot:
        plot_gripper_analysis(
            transformed_contour,
            jaws,
            projections,
            contact,
            transformed_centroid,
            contact_geometry=contact_geometry
        )

    return {
        "valid": True,
        "contour": transformed_contour,
        "jaws": jaws,
        "check": check,
        "contact": contact,
        "projections": projections,
        "centroid": transformed_centroid,
        "contact_geometry": contact_geometry
    }
