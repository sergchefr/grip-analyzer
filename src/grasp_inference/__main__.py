"""Run grasp inference from the command line."""

import argparse
import json
from pathlib import Path

import cv2

from . import GraspPredictor, list_models
from .registry import DEFAULT_MODEL, POLICIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--mm-per-pixel", type=float)
    calibration.add_argument("--calibration", type=Path)
    calibration.add_argument("--step", type=Path, help="Corresponding STEP for known-area scale")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--min-area-px", type=float, default=1000)
    parser.add_argument("--min-opening-mm", type=float, default=0)
    parser.add_argument("--max-opening-mm", type=float)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--grid", choices=("dense", "legacy"), default="dense")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-candidates", type=Path)
    args = parser.parse_args()
    if args.list_models:
        print(json.dumps(list_models(), ensure_ascii=False, indent=2))
        return 0
    if args.image is None:
        parser.error("--image is required for prediction")

    try:
        area = None
        if args.step is not None:
            from src.contour import load_step_contour

            _, _, area = load_step_contour(args.step)
        predictor = GraspPredictor(
            args.model, mm_per_pixel=args.mm_per_pixel, calibration=args.calibration,
            step_area_mm2=area, roi=args.roi, min_area_px=args.min_area_px,
            min_opening_mm=args.min_opening_mm, max_opening_mm=args.max_opening_mm,
            policy=args.policy, threshold=args.threshold, device=args.device, debug=args.debug, grid=args.grid,
        )
        result = predictor.predict(args.image)
        report = {name: value for name, value in vars(result).items()
                  if name not in ("overlay_bgr", "candidates", "source")}
        if result.status == "ok":
            output = args.output or (Path("outputs/grasp_inference") /
                                     f"{args.image.stem}__{args.model}.png")
            result.output_path(output)
            if args.save_candidates is not None:
                candidate_path = result.output_path(args.save_candidates)
                if (candidate_path.resolve() == output.resolve()
                        or (candidate_path.exists() and output.exists() and candidate_path.samefile(output))):
                    raise ValueError("Overlay and candidate table need different output paths")
            report["output"] = str(result.save_overlay(output))
            if args.save_candidates is not None:
                report["candidate_table"] = str(result.save_candidates(args.save_candidates))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if result.status == "ok" and args.show:
            cv2.imshow("Grasp inference", result.overlay_bgr)
            try:
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
        return 0 if result.status == "ok" else 1
    except (ValueError, OSError, ImportError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
