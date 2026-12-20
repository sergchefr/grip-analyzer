"""Public photo and contour inference API."""

from dataclasses import dataclass, field
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from zipfile import BadZipFile

import cv2
import numpy as np
import pandas as pd

from src.contour import calculate_contour_properties
from src.photo_contour import find_photo_contours, read_photo, resample_contour
from .adapters import build_batch, load_adapter
from .candidates import annotate_candidates, project_candidates, rank_candidates, score_batch, select_candidate
from .geometry import FORCES_N_PER_JAW, JAW_WIDTH_MM, generate_poses
from .imaging import PlaneProjection, overlay
from .registry import DEFAULT_MODEL, POLICIES, REGISTRY


@dataclass
class GraspResult:
    status: str
    message: str
    model_name: str
    policy: str | None = None
    score: float | None = None
    threshold: float | None = None
    fallback: bool = False
    force_n_per_jaw: float | None = None
    center_px: tuple | None = None
    center_mm: tuple | None = None
    angle_image_deg: float | None = None
    angle_mm_deg: float | None = None
    opening_mm: float | None = None
    upper_px: tuple | None = None
    lower_px: tuple | None = None
    offset_mm: float | None = None
    overlay_bgr: np.ndarray | None = field(default=None, repr=False)
    model_center_mm: tuple | None = None
    area_mm2: float | None = None
    candidate_count: int = 0
    timings_s: dict = field(default_factory=dict)
    candidates: pd.DataFrame | None = field(default=None, repr=False)
    source: Path | None = field(default=None, repr=False)
    target: str | None = None

    def output_path(self, path):
        path = Path(path)
        if self.source is not None and (path.resolve() == self.source.resolve()
                or (path.exists() and self.source.samefile(path))):
            raise ValueError("Output would overwrite the input photograph")
        return path

    def save_overlay(self, path):
        if self.overlay_bgr is None:
            raise ValueError("There is no overlay to save")
        path = self.output_path(path)
        ok, encoded = cv2.imencode(path.suffix, self.overlay_bgr)
        if not ok:
            raise ValueError(f"Could not encode {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded.tobytes())
        return path

    def save_candidates(self, path):
        if self.candidates is None:
            raise ValueError("There are no scored candidates to save")
        path = self.output_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.candidates.to_csv(path, index=False)
        return path


class GraspPredictor:
    def __init__(self, model=DEFAULT_MODEL, *, mm_per_pixel=None, calibration=None, step_area_mm2=None,
                 roi=None, min_area_px=1000, min_opening_mm=0, max_opening_mm=None,
                 policy=None, threshold=None, device="cpu", debug=False, grid="dense"):
        self.model = model
        self.roi = roi
        self.debug = debug
        if grid not in ("dense", "legacy"):
            raise ValueError("Expected dense or legacy grid")
        self.grid = grid
        self.projection = None
        self.step_area_mm2 = step_area_mm2
        self.min_area_px = min_area_px
        self.min_opening_mm = min_opening_mm
        self.max_opening_mm = max_opening_mm
        self.policy = policy
        self.threshold = threshold
        self.error = None
        spec = REGISTRY.get(model)
        self.target = spec.target if spec is not None else None
        if spec is None:
            self.error = ("unknown_model", f"Unknown model {model!r}. Registered: {', '.join(REGISTRY)}")
            return
        try:
            self.adapter, info = load_adapter(spec, device)
        except (FileNotFoundError, ImportError) as error:
            self.error = ("model_unavailable", str(error))
            return
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError,
                EOFError, UnpicklingError) as error:
            self.error = ("model_schema_mismatch", str(error))
            return
        self.kind = spec.input_type
        self.policy = info["policy"] if policy is None else policy
        self.threshold = info["threshold"] if threshold is None else threshold
        if self.policy not in POLICIES or (self.threshold is not None
                                          and not 0 <= self.threshold <= 1):
            self.error = ("invalid_policy", "Specify a valid policy and a threshold in [0, 1]")
        elif self.policy == "min_force" and self.threshold is None:
            self.error = ("threshold_required", "Choose max_score or specify a verified threshold")
        if (not np.isfinite(min_opening_mm) or min_opening_mm < 0 or
                (max_opening_mm is not None and (not np.isfinite(max_opening_mm)
                 or max_opening_mm <= 0 or max_opening_mm < min_opening_mm))):
            raise ValueError("Invalid jaw opening limits")
        if not np.isfinite(min_area_px) or min_area_px <= 0:
            raise ValueError("min_area_px must be positive")
        try:
            if sum(value is not None for value in (mm_per_pixel, calibration, step_area_mm2)) > 1:
                raise ValueError("Specify one calibration method")
            for value in (mm_per_pixel, step_area_mm2):
                if value is not None and (not np.isfinite(value) or value <= 0):
                    raise ValueError("Scale and reference area must be finite and positive")
            if mm_per_pixel is not None:
                self.projection = PlaneProjection.scaled(mm_per_pixel)
            if calibration is not None:
                self.projection = PlaneProjection.load(calibration)
        except (ValueError, OSError, BadZipFile, np.linalg.LinAlgError) as error:
            self.error = ("invalid_calibration", str(error))

    def _result(self, status, message, **kwargs):
        return GraspResult(status, message, self.model, target=self.target, policy=self.policy,
                           threshold=self.threshold, **kwargs)

    def predict(self, photo):
        """Infer from a file path or a full-resolution uint8 BGR NumPy frame."""
        if self.error:
            return self._result(*self.error)
        if self.projection is None and self.step_area_mm2 is None:
            return self._result("calibration_required", "Provide mm_per_pixel, calibration or STEP area")
        start = perf_counter()
        source = None
        try:
            if isinstance(photo, np.ndarray):
                image = photo
            else:
                source = Path(photo).resolve()
                image = read_photo(source)
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
                raise ValueError("Expected a nonempty uint8 BGR image")
            h, w = image.shape[:2]
            x, y, rw, rh = (0, 0, w, h) if self.roi is None else self.roi
            if not (0 <= x < x + rw <= w and 0 <= y < y + rh <= h):
                raise ValueError("ROI is outside the image")
            contours = find_photo_contours(image[y:y + rh, x:x + rw], self.min_area_px)
        except (ValueError, OSError, TypeError, cv2.error) as error:
            return self._result("invalid_image", str(error))
        if not contours:
            return self._result("no_contour", "No significant light object found")
        if len(contours) > 1:
            return self._result("multiple_objects", "Several objects found. Specify an ROI around one part")
        contour = contours[0]
        if np.any((contour <= 0) | (contour >= (rw - 1, rh - 1))):
            return self._result("cropped_contour", "Contour touches the image or ROI boundary")
        contour += (x, y)
        try:
            projection = self.projection
            if projection is None:
                area, _ = calculate_contour_properties(contour)
                projection = PlaneProjection.scaled(np.sqrt(self.step_area_mm2 / area))
            metric = projection.to_mm(contour)
            # Use the project photo workflow's spacing for the normal/curvature windows.
            profiles = resample_contour(metric, step=0.5)
        except (ValueError, cv2.error) as error:
            return self._result("invalid_contour", str(error))
        photo_time = perf_counter() - start
        result = self._predict_contour(metric, image, projection, profiles)
        result.source = source
        result.timings_s["photo_to_contour"] = photo_time
        return result

    def predict_contour(self, contour_mm, *, image_bgr=None):
        """Infer on an ordered metric polygon in XY (Y up), optionally drawing on a calibrated frame."""
        if self.error:
            return self._result(*self.error)
        if image_bgr is not None and self.projection is None:
            return self._result("calibration_required", "Provide image calibration to overlay a metric contour")
        return self._predict_contour(contour_mm, image_bgr, self.projection)

    def _predict_contour(self, contour, image, projection, profiles=None):
        timings = {}
        start = perf_counter()
        try:
            contour = np.asarray(contour, dtype=float)
            if not np.isfinite(contour).all():
                raise ValueError("Contour contains nonfinite coordinates")
            area, centroid = calculate_contour_properties(contour)
            poses = list(generate_poses(contour, max_opening_mm=self.max_opening_mm,
                                        min_opening_mm=self.min_opening_mm, profile_contour=profiles,
                                        grid=self.grid))
        except ValueError as error:
            return self._result("invalid_contour", str(error))
        timings["geometry"] = perf_counter() - start
        if not poses:
            return self._result("no_valid_grasp", "No pose fits both surfaces and the opening limits",
                                timings_s=timings, area_mm2=area)
        start = perf_counter()
        try:
            table, batch = build_batch(poses, area, self.kind)
            timings["features"] = perf_counter() - start
            start = perf_counter()
            scores = score_batch(self.adapter, batch, len(table))
        except (ValueError, TypeError, RuntimeError) as error:
            return self._result("model_schema_mismatch", str(error), timings_s=timings,
                                area_mm2=area, candidate_count=len(poses) * len(FORCES_N_PER_JAW))
        timings["score"] = perf_counter() - start
        start = perf_counter()
        if self.kind == "engineered":
            table = table.join(batch.drop(columns="force_n_per_jaw"))
        ranked = rank_candidates(table, scores)
        if projection is not None:
            try:
                ranked = project_candidates(ranked, projection)
            except (ValueError, cv2.error) as error:
                return self._result("invalid_calibration", str(error), timings_s=timings)
        selected, fallback = select_candidate(ranked, self.policy, self.threshold)
        timings["select"] = perf_counter() - start
        pose = poses[int(selected.pose_id)]
        center = (pose.upper + pose.lower) / 2
        message = "Ниже порога." if fallback else ""
        if self.max_opening_mm is None:
            message = (message + " Досягаемость механизма не проверена.").strip()
        result = self._result(
            "ok", message, score=float(selected.score), fallback=fallback,
            force_n_per_jaw=float(selected.force_n_per_jaw), center_mm=tuple(center - centroid),
            angle_mm_deg=pose.axis_deg, opening_mm=float(pose.opening), offset_mm=pose.offset,
            model_center_mm=tuple(pose.model_center), area_mm2=area, candidate_count=len(table),
            timings_s=timings, candidates=annotate_candidates(ranked.sort_index(), selected, self.policy,
                                                             self.threshold, fallback).assign(target=self.target),
        )
        if projection is not None:
            start = perf_counter()
            try:
                upper = (selected.upper_jaw_x_px, selected.upper_jaw_y_px)
                lower = (selected.lower_jaw_x_px, selected.lower_jaw_y_px)
                center_px = (selected.touch_center_x_px, selected.touch_center_y_px)
                result.upper_px, result.lower_px, result.center_px = map(tuple, (upper, lower, center_px))
                result.angle_image_deg = float(selected.angle_image_deg)
                if image is not None:
                    half = pose.tangent * JAW_WIDTH_MM / 2
                    segments = [(upper, lower), *(projection.to_px([jaw - half, jaw + half])
                                                  for jaw in (pose.upper, pose.lower))]
                    result.overlay_bgr = overlay(
                        image, segments, center_px, result.force_n_per_jaw, fallback,
                        projection.to_px(contour) if self.debug else None,
                        projection.to_px(centroid)[0] if self.debug else None,
                    )
            except (ValueError, cv2.error) as error:
                return self._result("invalid_calibration", str(error), timings_s=timings)
            timings["overlay"] = perf_counter() - start
        return result
