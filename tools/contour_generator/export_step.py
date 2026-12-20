"""Export the reviewed CSV as a checked batch of vertical STEP solids."""

import csv
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cadquery as cq
from shapely.geometry import Polygon
from shapely.validation import explain_validity


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "contours" / "batch_001.csv"
CAD_DIR = ROOT / "data" / "cad"
REPORT = ROOT / "reports" / "contours" / "batch_001_step.csv"
PART_IDS = tuple(f"part_{number:03d}" for number in range(7, 57))
CSV_FIELDS = "part_id family seed revision height_mm point_index x_mm y_mm".split()
REPORT_FIELDS = [
    "part_id", "family", "seed", "revision", "vertices", "size_x_mm", "size_y_mm",
    "size_z_mm", "area_mm2", "expected_volume_mm3", "measured_volume_mm3",
    "center_x_mm", "center_y_mm", "center_z_mm", "section_difference_mm2",
    "path", "status", "reason",
]
HEIGHT_MM = 30.0
BASE_Z_MM = 0.0
MAX_AXIS_MM = 100.0
CLOSURE_TOL_MM = 1e-6
ROUNDING_TOL_MM = 1e-6
GEOMETRY_TOL_MM = 0.001
AREA_ABS_TOL_MM2 = 0.001
VOLUME_ABS_TOL_MM3 = 0.001
REL_TOL = 1e-5


@dataclass(frozen=True)
class Part:
    part_id: str
    family: str
    seed: int
    revision: int
    height: float
    points: tuple
    polygon: Polygon


def _read_part(part_id, rows):
    family, seed, revision, height = (rows[0][field] for field in CSV_FIELDS[1:5])
    for field in CSV_FIELDS[1:5]:
        if any(row[field] != rows[0][field] for row in rows):
            raise ValueError(f"разные значения {field}")
    if not family.strip():
        raise ValueError("пустое поле family")
    seed, revision, height = int(seed), int(revision), float(height)
    if height != HEIGHT_MM:
        raise ValueError(f"height_mm: ожидается {HEIGHT_MM}, получено {height}")

    vertices = sorted(
        (int(row["point_index"]), float(row["x_mm"]), float(row["y_mm"])) for row in rows
    )
    if [index for index, _, _ in vertices] != list(range(len(vertices))):
        raise ValueError("point_index должен начинаться с нуля и идти без пропусков и дублей")
    ring = tuple((x, y) for _, x, y in vertices)
    if not all(math.isfinite(value) for point in ring for value in point):
        raise ValueError("координаты X/Y должны быть конечными")
    if len(ring) < 4 or len(set(ring[:-1])) < 3:
        raise ValueError("нужны минимум три разные вершины и замыкающий повтор")
    if math.dist(ring[0], ring[-1]) > CLOSURE_TOL_MM:
        raise ValueError("контур не замкнут")
    points = ring[:-1]
    if any(a == b for a, b in zip(points, (*points[1:], points[0]))):
        raise ValueError("нулевое ребро")
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 0 or polygon.interiors:
        raise ValueError(f"недопустимый полигон: {explain_validity(polygon)}")
    if not polygon.exterior.is_ccw:
        raise ValueError("вершины должны идти против часовой стрелки")
    x0, y0, x1, y1 = polygon.bounds
    if max(x1 - x0, y1 - y0) > MAX_AXIS_MM + ROUNDING_TOL_MM:
        raise ValueError(f"габарит X/Y превышает {MAX_AXIS_MM:g} мм: {x1-x0:g} × {y1-y0:g}")
    return Part(part_id, family, seed, revision, height, points, polygon)


def read_batch(source, expected_ids=PART_IDS):
    """Validate all CSV groups and return valid parts and per-ID errors."""
    groups = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(CSV_FIELDS):
            raise ValueError(f"ожидаются столбцы {', '.join(CSV_FIELDS)}")
        for row in reader:
            part_id = row["part_id"]
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{part_id or 'CSV'}, строка {reader.line_num}: неверное число полей")
            groups[part_id].append(row)
    parts, errors = {}, {}
    for part_id in expected_ids:
        if part_id not in groups:
            errors[part_id] = "ID отсутствует в CSV"
            continue
        try:
            parts[part_id] = _read_part(part_id, groups[part_id])
        except ValueError as exc:
            errors[part_id] = str(exc)
    for part_id in sorted(groups.keys() - set(expected_ids)):
        errors[part_id] = "неожиданный part_id"
    return parts, errors


def build_solid(part):
    return cq.Workplane("XY", origin=(0, 0, BASE_Z_MM)).polyline(part.points).close().extrude(part.height).val()


def _expect_near(label, expected, measured, tolerance):
    if not math.isclose(expected, measured, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: ожидалось {expected:.9g}, измерено {measured:.9g}, допуск {tolerance:.9g}")


def verify_step(path, part, check_full_shape=False, measurements=None):
    """Read the STEP from disk and compare the actual section with the CSV face."""
    measured = {} if measurements is None else measurements
    shapes = cq.importers.importStep(os.fspath(path)).vals()
    imported = cq.Compound.makeCompound(shapes)
    solids = imported.Solids()
    if len(solids) != 1:
        raise ValueError(f"ожидался один солид, найдено {len(solids)}")
    solid = solids[0]
    shells = solid.Shells()
    if not solid.isValid() or len(shells) != 1 or not shells[0].Closed():
        raise ValueError("солид должен быть валидным и иметь одну замкнутую оболочку")
    for topology in ("Shells", "Faces", "Wires", "Edges", "Vertices"):
        if len(getattr(imported, topology)()) != len(getattr(solid, topology)()):
            raise ValueError(f"посторонняя геометрия в STEP ({topology})")

    box = solid.BoundingBox()
    volume = solid.Volume()
    center = solid.Center().toTuple()
    measured.update(size_x_mm=box.xlen, size_y_mm=box.ylen, size_z_mm=box.zlen,
                    measured_volume_mm3=volume, center_x_mm=center[0], center_y_mm=center[1], center_z_mm=center[2])
    xmin, ymin, xmax, ymax = part.polygon.bounds
    zmid = BASE_Z_MM + part.height / 2
    for label, expected, actual in (
        ("X min", xmin, box.xmin), ("X max", xmax, box.xmax),
        ("Y min", ymin, box.ymin), ("Y max", ymax, box.ymax),
        ("Z min", BASE_Z_MM, box.zmin), ("Z max", BASE_Z_MM + part.height, box.zmax),
        ("центр X", part.polygon.centroid.x, center[0]), ("центр Y", part.polygon.centroid.y, center[1]),
        ("центр Z", zmid, center[2]),
    ):
        _expect_near(label, expected, actual, GEOMETRY_TOL_MM)
    expected_volume = part.polygon.area * part.height
    volume_tolerance = max(VOLUME_ABS_TOL_MM3, expected_volume * REL_TOL)
    _expect_near("объём, мм³", expected_volume, volume, volume_tolerance)

    section = cq.Workplane(obj=solid).section(zmid).val().Faces()
    if len(section) != 1 or section[0].innerWires() or not section[0].outerWire().Closed():
        raise ValueError("в сечении ожидается одно замкнутое наружное кольцо без отверстий")
    reference = cq.Workplane("XY", origin=(0, 0, zmid)).polyline(part.points).close().wire().val()
    face = cq.Face.makeFromWires(reference)
    difference = sum(item.Area() for item in (face.cut(section[0]), section[0].cut(face)))
    measured["section_difference_mm2"] = difference
    _expect_near("симметрическая разность сечения, мм²", 0, difference,
                 max(AREA_ABS_TOL_MM2, part.polygon.area * REL_TOL))
    if check_full_shape:
        expected = build_solid(part)
        difference = expected.cut(solid).Volume() + solid.cut(expected).Volume()
        _expect_near("симметрическая разность тел, мм³", 0, difference, volume_tolerance)
    return measured


def _existing_steps(cad_dir):
    matches = defaultdict(list)
    if cad_dir.is_dir():
        for path in cad_dir.iterdir():
            if path.suffix.casefold() in {".step", ".stp"}:
                matches[path.stem.casefold()].append(path)
    return matches


def _write_report(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows.values())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def export_batch(source=SOURCE, cad_dir=CAD_DIR, report=REPORT, expected_ids=PART_IDS):
    """Stage and validate everything before publishing without overwriting."""
    rows = {name: dict(part_id=name, path=str(cad_dir / f"{name}.step"), status="not_published")
            for name in expected_ids}
    try:
        parts, errors = read_batch(source, expected_ids)
    except (ValueError, csv.Error, UnicodeError) as exc:
        _write_report(report, {"": dict(status="error", reason=str(exc))})
        return Counter(error=1)
    for name, part in parts.items():
        rows[name].update(family=part.family, seed=part.seed, revision=part.revision,
                          vertices=len(part.points), area_mm2=part.polygon.area,
                          expected_volume_mm3=part.polygon.area * part.height)
    for name, error in errors.items():
        rows.setdefault(name, dict(part_id=name)).update(status="error", reason=error)
    if errors:
        for name in parts:
            rows[name]["reason"] = "ошибка в CSV партии"
        _write_report(report, rows)
        return Counter(row["status"] for row in rows.values())

    existing = _existing_steps(cad_dir)
    cad_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="step-stage-", dir=cad_dir.parent) as temp:
        staged = {}
        for name, part in parts.items():
            destination = cad_dir / f"{name}.step"
            candidates = existing[name.casefold()]
            measurements = {}
            try:
                if candidates:
                    if len(candidates) != 1 or candidates[0].name != destination.name or not candidates[0].is_file():
                        raise ValueError(f"конфликт имени/расширения: {', '.join(path.name for path in candidates)}")
                    try:
                        verify_step(destination, part, check_full_shape=True, measurements=measurements)
                    except Exception as exc:
                        raise ValueError(f"конфликт с существующим STEP: {exc}") from exc
                    rows[name]["status"] = "skipped"
                else:
                    path = Path(temp) / destination.name
                    cq.exporters.export(build_solid(part), os.fspath(path), exportType="STEP")
                    verify_step(path, part, measurements=measurements)
                    staged[name] = path
            except Exception as exc:
                rows[name].update(status="error", reason=str(exc))
            rows[name].update(measurements)

        if any(row["status"] == "error" for row in rows.values()):
            for name in staged:
                rows[name]["reason"] = "ошибка проверки другой детали партии"
        else:
            published = []
            try:
                if staged:
                    cad_dir.mkdir(exist_ok=True)
                latest = _existing_steps(cad_dir)
                for name, path in staged.items():
                    if latest[name.casefold()]:
                        raise FileExistsError(f"{name}: STEP появился во время проверки")
                    destination = cad_dir / path.name
                    os.link(path, destination)
                    published.append((name, path, destination))
                    rows[name]["status"] = "created"
                _write_report(report, rows)
            except BaseException as exc:
                for published_name, path, destination in reversed(published):
                    if destination.exists() and destination.samefile(path):
                        destination.unlink()
                    rows[published_name]["status"] = "not_published"
                if not isinstance(exc, Exception):
                    raise
                rows.setdefault("", {}).update(status="error", reason=f"публикация отменена: {exc}")
                for name in staged:
                    rows[name]["reason"] = "ошибка публикации партии"
            else:
                return Counter(row["status"] for row in rows.values())
        _write_report(report, rows)
    return Counter(row["status"] for row in rows.values())


def main():
    if not SOURCE.is_file():
        print(f"Не найден {SOURCE}. Завершите ручной отбор всех 50 деталей и из корня проекта "
              "выполните python tools/contour_generator/export.py, затем повторите экспорт STEP.", file=sys.stderr)
        return 1
    try:
        counts = export_batch()
    except (OSError, ValueError) as exc:
        print(f"Ошибка экспорта STEP: {exc}", file=sys.stderr)
        return 1
    print(f"Создано: {counts['created']}; пропущено: {counts['skipped']}; ошибок: {counts['error']}; "
          f"не опубликовано: {counts['not_published']}. Отчёт: {REPORT}")
    if counts["error"]:
        with REPORT.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["status"] == "error":
                    print(f"{row['part_id'] or 'Партия'}: {row['reason']}", file=sys.stderr)
    return int(bool(counts["error"]))


if __name__ == "__main__":
    sys.exit(main())
