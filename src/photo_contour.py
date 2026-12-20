import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from src.contour import load_step_contour, calculate_contour_properties
from src.grasp_analysis import analyze_grasp


def load_photo_contour(photo_path, min_area=1000):
    """
    Извлекает внешний контур детали из фотографии.

    Parameters
    ----------
    photo_path : str or Path
        Путь к фотографии.
    min_area : float
        Минимальная площадь контура в пикселях.

    Returns
    -------
    image : ndarray
        Исходная фотография.
    contour : ndarray
        Внешний контур детали (N x 2).
    """

    image = read_photo(photo_path, ignore_orientation=False)
    contours = find_photo_contours(image, min_area)
    if not contours:
        raise ValueError("На фотографии не найден контур детали")
    return image, max(contours, key=lambda contour: cv2.contourArea(contour.astype(np.float32)))


def read_photo(photo_path, *, ignore_orientation=True):
    photo_path = Path(photo_path)

    if not photo_path.exists():
        raise FileNotFoundError(f"Фотография не найдена: {photo_path}")

    # Чтение изображения с поддержкой Unicode-путей в Windows
    image_data = np.fromfile(str(photo_path), dtype=np.uint8)
    if not image_data.size:
        raise ValueError(f"Не удалось загрузить фотографию: {photo_path}")
    flags = cv2.IMREAD_COLOR
    if ignore_orientation:
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(image_data, flags)

    if image is None:
        raise ValueError(f"Не удалось загрузить фотографию: {photo_path}")
    return image


def photo_mask(image):
    # Переводим изображение в оттенки серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Выделяем светлую деталь на тёмном фоне
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def find_photo_contours(image, min_area=1000):
    """Return all significant external contours in local BGR image coordinates."""

    contours, _ = cv2.findContours(
        photo_mask(image),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    # Убираем слишком маленькие контуры
    contours = [
        c for c in contours
        if cv2.contourArea(c) >= min_area
    ]

    return [contour.reshape(-1, 2).astype(float) for contour in contours]



def convert_contour_to_mm(contour_px, step_area_mm2):
    """
    Переводит контур из пикселей в миллиметры,
    используя площадь соответствующей STEP-модели.
    """

    # Площадь и центроид контура на фотографии
    photo_area_px2, photo_centroid = calculate_contour_properties(
        contour_px
    )

    # Коэффициент перевода: мм / пиксель
    scale = np.sqrt(step_area_mm2 / photo_area_px2)

    # Переносим начало координат в центроид детали
    contour_mm = (contour_px - photo_centroid) * scale

    # Переворачиваем ось Y:
    # в изображении Y направлена вниз,
    # в обычной декартовой системе — вверх
    contour_mm[:, 1] *= -1

    return contour_mm, scale, photo_area_px2



def resample_contour(contour, step=0.5):
    """
    Выполняет равномерную дискретизацию замкнутого контура.

    Parameters
    ----------
    contour : ndarray
        Исходный контур размерности Nx2, мм.
    step : float
        Расстояние между соседними точками, мм.

    Returns
    -------
    sampled : ndarray
        Новый равномерно дискретизированный контур.
    """

    contour = np.asarray(contour, dtype=float)

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Контур должен иметь размерность Nx2")

    if len(contour) < 3:
        raise ValueError("Недостаточно точек для дискретизации")

    if step <= 0:
        raise ValueError("Шаг дискретизации должен быть положительным")

    # Следующая точка для каждой точки,
    # включая замыкание последней точки на первую
    next_points = np.roll(contour, -1, axis=0)

    # Длины всех сегментов
    segment_lengths = np.linalg.norm(
        next_points - contour,
        axis=1
    )

    # Накопленные длины вдоль контура
    cumulative_lengths = np.concatenate((
        [0.0],
        np.cumsum(segment_lengths)
    ))

    perimeter = cumulative_lengths[-1]

    if perimeter <= 0:
        raise ValueError("Длина контура равна нулю")

    # Расстояния, в которых будут расположены новые точки
    distances = np.arange(0, perimeter, step)

    # Находим сегмент, содержащий каждую новую точку
    segment_indices = np.searchsorted(
        cumulative_lengths,
        distances,
        side="right"
    ) - 1

    # Положение точки внутри соответствующего сегмента
    local_distances = (
        distances - cumulative_lengths[segment_indices]
    )

    # Доля пройденного сегмента
    ratios = (
        local_distances / segment_lengths[segment_indices]
    )

    # Линейная интерполяция координат
    sampled = (
        contour[segment_indices]
        + ratios[:, None]
        * (next_points[segment_indices] - contour[segment_indices])
    )

    return sampled



def plot_photo_contour(image, contour):
    """
    Отображает исходную фотографию и найденный контур.
    """

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(image_rgb)
    axes[0].set_title("Исходная фотография")
    axes[0].axis("equal")

    axes[1].imshow(image_rgb)

    axes[1].plot(
        np.append(contour[:, 0], contour[0, 0]),
        np.append(contour[:, 1], contour[0, 1]),
        color="red",
        linewidth=1
    )

    axes[1].set_title("Извлечённый контур")
    axes[1].axis("equal")

    plt.tight_layout()
    plt.show()



def main():
    project_root = Path(__file__).resolve().parent.parent

    photo_paths = [
        project_root / "data" / "photo" / "part_02.jpg",
        project_root / "data" / "photo" / "part_03.jpg",
        project_root / "data" / "photo" / "part_04.jpg"
    ]

    for photo_path in photo_paths:
        print(f"\n{'=' * 45}")
        print(f"Обработка: {photo_path.stem}")

        # Путь к соответствующей STEP-модели
        step_path = (
            project_root / "data" / "cad" /
            f"{photo_path.stem}.step"
        )

        # Извлекаем контур из фотографии
        image, contour_px = load_photo_contour(photo_path)

        # Получаем площадь соответствующей STEP-модели
        _, _, step_area = load_step_contour(step_path)

        # Переводим фотографический контур в миллиметры
        contour_mm, scale, photo_area = convert_contour_to_mm(
            contour_px, step_area
        )
        # Равномерная дискретизация с шагом 0.5 мм
        contour_mm = resample_contour(contour_mm, step=0.5)

        # Периметр дискретизированного контура
        perimeter = np.sum(
            np.linalg.norm(
                np.roll(contour_mm, -1, axis=0) - contour_mm,
                axis=1
            )
        )

        print(f"Количество точек после дискретизации: {len(contour_mm)}")
        print(f"Периметр: {perimeter:.2f} мм")
        print(f"Заданный шаг: 0.5 мм")

        print(f"Площадь STEP: {step_area:.2f} мм²")
        print(f"Площадь фотографии: {photo_area:.2f} пикселей²")
        print(f"Масштаб: {scale:.5f} мм/пиксель")

        print(f"Количество точек: {len(contour_mm)}")

        # Проверяем габариты полученного контура
        width = np.ptp(contour_mm[:, 0])
        height = np.ptp(contour_mm[:, 1])

        print(f"Ширина детали: {width:.2f} мм")
        print(f"Высота детали: {height:.2f} мм")

        # Исходная фотография с найденным контуром
        plot_photo_contour(image, contour_px)

        # Параметры схвата
        jaw_length = 30.0
        max_gap = 40.0

        # Положение и ориентация
        offset_x = 0.0
        offset_y = 0.0
        angle_deg = 0.0

        # Полный анализ схвата
        result = analyze_grasp(
            contour=contour_mm,
            jaw_length=jaw_length,
            max_gap=max_gap,
            min_gap=0.0,
            offset_x=offset_x,
            offset_y=offset_y,
            angle_deg=angle_deg
        )
        


if __name__ == "__main__":
    main()
