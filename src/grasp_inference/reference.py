"""Align a photographed part with CAD and join exact simulation actions."""

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from src.contour import calculate_contour_properties, load_step_top_face, sample_wire
from src.engineered_dataset import FEATURE_COLUMNS, KEY_COLUMNS, POSE_COLUMNS, PROFILE_COLUMNS
from src.grasp_nn.data import SCALARS, read_side
from src.photo_contour import find_photo_contours, photo_mask, read_photo, resample_contour
from .adapters import build_batch, merged_batch
from .geometry import generate_poses
from .imaging import PlaneProjection

ACTION = ["part_angle_deg", "offset_mm", "force_n_per_jaw"]
INPUTS = ["inputs.angle_deg", "inputs.offset_x_m", "inputs.force_n_per_jaw"]


def rotation(angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def align_external(metric, step):
    """Rigid, orientation-preserving fit around the two outer centroids."""
    _, center = calculate_contour_properties(metric)
    photo = resample_contour(metric - center)
    cad = resample_contour(step)
    tree = cKDTree(cad)

    def error(angle):
        points = photo @ rotation(angle).T
        forward = tree.query(points)[0]
        reverse = cKDTree(points).query(cad)[0]
        return (np.mean(forward**2) + np.mean(reverse**2)) / 2

    angles = np.arange(-180, 180, 3)
    values = np.array([error(a) for a in angles])
    minima = angles[(values <= np.roll(values, 1)) & (values <= np.roll(values, -1))]
    results = sorted((minimize_scalar(error, bounds=(a - 3, a + 3), method="bounded")
                      for a in minima), key=lambda fit: fit.fun)
    best = results[0]
    return rotation(best.x), center, float((best.x + 180) % 360 - 180), np.sqrt(best.fun), (
        np.sqrt(results[1].fun) if len(results) > 1 else np.nan)


def photo_holes(image):
    contours, hierarchy = cv2.findContours(photo_mask(image), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    hierarchy = hierarchy[0]
    root = max(np.flatnonzero(hierarchy[:, 3] == -1), key=lambda i: cv2.contourArea(contours[i]))
    holes = [i for i in np.flatnonzero(hierarchy[:, 3] == root) if cv2.contourArea(contours[i]) > 0]
    return [contours[i].reshape(-1, 2) for i in holes]


def load_geometry(photo, step_path):
    face = load_step_top_face(step_path)
    outer = sample_wire(face.outerWire())[:, :2]
    area, cad_center = calculate_contour_properties(outer)
    step = outer - cad_center
    bounds = face.BoundingBox()
    image = read_photo(photo)
    contours = find_photo_contours(image)
    if len(contours) != 1:
        raise ValueError(f"{photo}: expected one segmented part, got {len(contours)}")
    pixels = contours[0]
    if np.any((pixels <= 0) | (pixels >= (image.shape[1] - 1, image.shape[0] - 1))):
        raise ValueError(f"{photo}: segmented contour touches image boundary")
    px_area, _ = calculate_contour_properties(pixels)
    projection = PlaneProjection.scaled(np.sqrt(area / px_area))
    metric = projection.to_mm(pixels)
    rot, center, angle, rms, alternate = align_external(metric, step)
    aligned = (metric - center) @ rot.T
    mapping = np.eye(3)
    mapping[:2, :2] = rot
    mapping[:2, 2] = -rot @ center
    aligned_projection = PlaneProjection(mapping @ projection.matrix)
    entries = [calculate_contour_properties(aligned_projection.to_mm(hole)) for hole in photo_holes(image)]
    holes_area = sum(a for a, _ in entries)
    photo_area, photo_center = calculate_contour_properties(aligned)
    photo_material_center = (photo_area * photo_center -
                             sum((a * xy for a, xy in entries), start=np.zeros(2))) / (photo_area - holes_area)
    # The simulation mesh is a constant-section extrusion centered on solid COM.
    # Its projected COM therefore equals the centroid of the face with inner wires.
    simulation_origin = np.array(face.Center().toTuple()[:2]) - cad_center
    if np.linalg.norm(simulation_origin) < 1e-9:
        simulation_origin[:] = 0
    return dict(image=image, pixels=pixels, metric=metric, projection=projection,
                aligned=aligned, aligned_projection=aligned_projection, step=step, area=area,
                simulation_origin=simulation_origin,
                alignment=dict(rotation_deg=angle, rms_mm=rms, alternate_rms_mm=alternate,
                               simulation_com_from_outer_center_mm=simulation_origin.tolist()),
                comparison=dict(
                    STEP=[face.Area(), area, *(np.array(face.Center().toTuple()[:2]) - cad_center),
                          0., 0., bounds.xlen, bounds.ylen, len(face.Wires()) - 1],
                    Photo=[photo_area - holes_area, photo_area, *photo_material_center,
                           *photo_center, *np.ptp(aligned, axis=0), len(entries)]))


def reference_trials(train, data_dir, part):
    trials = train.loc[train.part_id.eq(part)].copy()
    if trials.empty:
        return trials
    manifest = pd.read_csv(data_dir / "grasp_trials.csv", usecols=KEY_COLUMNS + INPUTS)
    trials = trials.merge(manifest.loc[manifest.part_id.eq(part)], on=KEY_COLUMNS,
                          how="left", validate="one_to_one")
    trials[ACTION[:2]] = trials[INPUTS[:2]].to_numpy() * [1, 1000]
    # Canonicalize CSV floating-point noise, with no spatial nearest-neighbor matching.
    trials[ACTION] = trials[ACTION].round(9)
    phi = np.deg2rad(trials.part_angle_deg.to_numpy())
    offset = trials.offset_mm.to_numpy()
    expected = np.column_stack((-offset * np.cos(phi), offset * np.sin(phi),
                                (90 - trials.part_angle_deg) % 180))
    trials["world_x_match"] = np.isclose(trials[POSE_COLUMNS], expected, atol=1e-7, rtol=0).all(axis=1)
    return trials


def dataset_profiles(trials, data_dir):
    part = trials.part_id.iloc[0]
    blocks = []
    for chunk in pd.read_csv(data_dir / "dataset_merged.csv",
                             usecols=KEY_COLUMNS + PROFILE_COLUMNS, chunksize=12000):
        selected = chunk.loc[chunk.part_id.eq(part)]
        if not selected.empty:
            blocks.append(selected)
        if sum(len(block) for block in blocks) >= len(trials):
            # Some historical rows were filtered. Test exact key coverage before stopping.
            keys = pd.MultiIndex.from_frame(pd.concat(blocks, ignore_index=True)[KEY_COLUMNS])
            if pd.MultiIndex.from_frame(trials[KEY_COLUMNS]).isin(keys).all():
                break
    if not blocks:
        raise ValueError(f"{part}: no original merged profiles")
    profiles = pd.concat(blocks).set_index(KEY_COLUMNS)
    requested = pd.MultiIndex.from_frame(trials[KEY_COLUMNS])
    if not profiles.index.is_unique or not requested.isin(profiles.index).all():
        raise ValueError(f"{part}: some exact trial keys have no original merged profiles")
    profiles = profiles.reindex(requested)
    return (read_side(profiles, "upper"), read_side(profiles, "lower"),
            trials[list(SCALARS)].to_numpy(dtype=np.float32))


def exact_batch(contour, trials, *, resample=False, placement_origin=None, include_merged=False):
    supported = trials.loc[trials.world_x_match]
    if supported.empty:
        return pd.DataFrame(columns=[*dict.fromkeys(ACTION + FEATURE_COLUMNS), "pose_id", "candidate_id"]), [], None
    grid = supported.groupby("part_angle_deg").offset_mm.unique().to_dict()
    forces = sorted(supported.force_n_per_jaw.unique())
    area, _ = calculate_contour_properties(contour)
    poses = list(generate_poses(contour, trials=grid,
                                profile_contour=resample_contour(contour) if resample else None,
                                placement_origin=placement_origin))
    if not poses:
        return pd.DataFrame(columns=[*dict.fromkeys(ACTION + FEATURE_COLUMNS), "pose_id", "candidate_id"]), poses, None
    table, batch = build_batch(poses, area, "engineered", forces=forces)
    table = table[ACTION + ["pose_id", "candidate_id"]].join(batch.drop(columns="force_n_per_jaw"))
    table[ACTION] = table[ACTION].round(9)
    return table, poses, merged_batch(poses, batch, forces) if include_merged else None
