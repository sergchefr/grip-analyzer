"""Convert one vertical STEP extrusion, or a folder of them, to PyBullet URDFs."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import cadquery as cq


def convert_step_models(sources, output, *, density=1000, mass=None, skip_existing=False):
    value = density if mass is None else mass
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Mass or density must be finite and positive")
    output.mkdir(parents=True, exist_ok=True)
    for source in sources:
        target = output / source.stem
        if target.exists():
            if skip_existing and (target / "model.urdf").is_file():
                continue
            raise FileExistsError(f"{target} already exists. Choose a fresh output directory.")
        with TemporaryDirectory(dir=output) as temp:
            stage = Path(temp) / "model"
            stage.mkdir()
            convert(source, stage, density, mass)
            stage.rename(target)
        print(target / "model.urdf")

def vector(values):
    return " ".join(f"{value:.12g}" for value in values)


def mesh(link, kind, filename):
    item = ET.SubElement(link, kind)
    geometry = ET.SubElement(item, "geometry")
    ET.SubElement(geometry, "mesh", filename=filename)
    return item


def write_obj(path, vertices, faces):
    with path.open("w", encoding="ascii") as stream:
        for point in vertices:
            stream.write(f"v {vector(point)}\n")
        for face in faces:
            stream.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def convert(source, output, density, mass_override):
    solids = cq.importers.importStep(str(source)).solids().vals()
    if len(solids) != 1:
        raise ValueError(f"{source}: expected a single solid")
    solid = solids[0]
    volume = solid.Volume()
    top = max(solid.Faces(), key=lambda face: face.Center().z)
    if top.geomType() != "PLANE" or abs(top.normalAt().z) < 0.999999:
        raise ValueError(f"{source}: expected a flat horizontal top face")
    bottom = min(vertex.Center().z for vertex in solid.Vertices())
    height = top.Center().z - bottom
    # Compare against an extrusion of the top face, including its holes.
    extrusion = cq.Solid.extrudeLinear(top.outerWire(), top.innerWires(), (0, 0, -height))
    tolerance = volume * 1e-6
    if (abs(extrusion.Volume() - volume) > tolerance
            or abs(solid.intersect(extrusion).Volume() - volume) > tolerance):
        raise ValueError(f"{source}: only constant-section vertical extrusions are supported")

    center = solid.Center()
    mass = mass_override if mass_override is not None else density * volume * 1e-9
    root = ET.Element("robot", name=source.stem)
    link = ET.SubElement(root, "link", name="part")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass:.12g}")
    inertia = cq.Shape.matrixOfInertia(solid)
    components = {}
    for i, j in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]:
        components["i" + "xyz"[i] + "xyz"[j]] = f"{inertia[i][j]*mass/volume*1e-6:.12g}"
    ET.SubElement(inertial, "inertia", components)

    def coordinates(point):
        return tuple(v * 0.001 for v in (point - center).toTuple())

    nodes, faces = solid.tessellate(0.05, 0.1)
    write_obj(output / "visual.obj", map(coordinates, nodes), faces)
    visual = mesh(link, "visual", "visual.obj")
    material = ET.SubElement(visual, "material", name="green")
    ET.SubElement(material, "color", rgba="0.15 0.8 0.2 1")

    nodes, triangles = top.tessellate(0.05, 0.1)
    prism_faces = [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
    for index, triangle in enumerate(triangles):
        points = [coordinates(nodes[i]) for i in triangle]
        a, b, c = points
        cross = (b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])
        if abs(cross) < 1e-18:
            continue
        if cross < 0:
            points.reverse()
        vertices = points + [(x, y, z - height * 0.001) for x, y, z in points]
        filename = f"prism_{index:03d}.obj"
        write_obj(output / filename, vertices, prism_faces)
        mesh(link, "collision", filename)

    ET.indent(root)
    ET.ElementTree(root).write(output / "model.urdf", encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/models"))
    parser.add_argument("--new-parts", action="store_true",
                        help="Find part_*.step/.stp in the input directory and skip existing URDFs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--density", type=float, default=1000, help="kg/m3 (default 1000)")
    group.add_argument("--mass", type=float, help="kg per part, overrides density")
    args = parser.parse_args()
    if args.new_parts:
        if __package__:
            from .contour import discover_part_steps
        else:
            from contour import discover_part_steps

        if not args.source.is_dir():
            parser.error("--new-parts requires a STEP directory")
        sources = discover_part_steps(args.source)
    else:
        sources = sorted(args.source.iterdir()) if args.source.is_dir() else [args.source]
    sources = [p for p in sources if p.is_file() and p.suffix.lower() in {".step", ".stp"}]
    if not sources:
        parser.error("No STEP files found")
    try:
        convert_step_models(sources, args.out, density=args.density, mass=args.mass,
                            skip_existing=args.new_parts)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
