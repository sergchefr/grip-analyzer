"""Names and contracts for trusted local inference bundles."""

from dataclasses import dataclass
from importlib.util import find_spec
import json
from pathlib import Path

from src.engineered_dataset import FEATURE_COLUMNS, PROFILE_FIELDS, X_MM
from src.grasp_nn.data import LIMITS, SCALARS

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "grasp_inference"
POLICIES = ("max_score", "min_force")
DEFAULT_MODEL = "rf_engineered_raw_hold"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    input_type: str
    backend: str = "joblib"
    version: str = "v1"
    architecture: str | None = None
    dependency: str = "sklearn"
    target: str = "strict"

    @property
    def path(self):
        extension = "pt" if self.backend.startswith("torch") else "joblib"
        return MODEL_DIR / self.name / f"{self.version}.{extension}"

    @property
    def manifest(self):
        return self.path.with_suffix(".json")


REGISTRY = {}
CLASSIC_EXPORTS = {}
for prefix, family, dependency in (
    ("dt", "DecisionTree", "sklearn"), ("rf", "RandomForest", "sklearn"),
    ("catboost", "CatBoost", "catboost"), ("xgb", "XGBoost", "xgboost"),
    ("et", "ExtraTrees", "sklearn"), ("lr", "LogisticRegression", "sklearn"),
    ("mlp", "MLP", "sklearn"),
):
    for kind in ("engineered", "merged"):
        for suffix in ("", "_balanced"):
            name = f"{prefix}_{kind}{suffix}"
            if name in ("mlp_merged", "mlp_merged_balanced"):
                continue
            REGISTRY[name] = ModelSpec(name, family, kind, dependency=dependency)
            if kind == "engineered" and prefix in ("rf", "catboost", "xgb", "lr"):
                CLASSIC_EXPORTS[name] = family, bool(suffix)

for prefix, architecture in (("mlp", "MLP"), ("cnn1d", "Joint CNN"), ("siamese", "Siamese CNN")):
    for suffix in ("", "_balanced"):
        name = f"{prefix}_merged{suffix}"
        REGISTRY[name] = ModelSpec(name, architecture, "merged", "torch",
                                   architecture=architecture, dependency="torch")
    name = f"{prefix}_merged_raw_hold"
    REGISTRY[name] = ModelSpec(name, architecture, "merged", "torch_ensemble",
                               architecture=architecture, dependency="torch", target="raw_hold")

RAW_HOLD_CLASSICS = {}
for prefix in ("rf", "catboost", "xgb", "lr"):
    base = REGISTRY[f"{prefix}_engineered"]
    name = f"{base.name}_raw_hold"
    REGISTRY[name] = ModelSpec(name, base.family, base.input_type, dependency=base.dependency,
                               target="raw_hold")
    RAW_HOLD_CLASSICS[name] = base.family


def input_columns(kind):
    if kind == "engineered":
        return list(FEATURE_COLUMNS)
    return [f"{side}_{point:02d}_{channel}" for side in ("upper", "lower")
            for channel in PROFILE_FIELDS for point in range(1, len(X_MM) + 1)] + list(SCALARS)


def metadata(spec):
    return dict(name=spec.name, family=spec.family, version=spec.version,
                schema_version=1, input_type=spec.input_type, backend=spec.backend,
                architecture=spec.architecture, input_columns=input_columns(spec.input_type),
                profile_positions_mm=X_MM.tolist(), profile_channels=list(PROFILE_FIELDS),
                units=dict(distance="mm", area="mm^2", curvature="1/mm", force="N/jaw",
                           angle="deg", normals="unitless"),
                normals="jaw_frame_outward" if spec.input_type == "engineered"
                else "jaw_frame_outward_lower_y_flipped",
                label=(dict(positive_class=1, column="success_raw", limits=None)
                       if spec.target == "raw_hold" else dict(positive_class=1, limits=LIMITS)),
                preprocessing="profile_preprocessor" if spec.backend.startswith("torch") else "pipeline",
                balanced=spec.name.endswith("_balanced"))


def validate_metadata(spec, info):
    for key, value in metadata(spec).items():
        if info.get(key) != value:
            raise ValueError(f"{spec.name}: incompatible artifact field {key}")
    policy, threshold = info.get("policy"), info.get("threshold")
    if policy not in POLICIES:
        raise ValueError(f"{spec.name}: missing or invalid policy")
    if threshold is not None and (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
        raise ValueError(f"{spec.name}: invalid threshold")


def list_models():
    rows = []
    for spec in REGISTRY.values():
        policy, reason = None, ""
        if not spec.path.is_file() or not spec.manifest.is_file():
            reason = f"Missing bundle or manifest: {spec.path.relative_to(MODEL_DIR.parent)}"
        else:
            try:
                info = json.loads(spec.manifest.read_text(encoding="utf-8"))
                validate_metadata(spec, info)
                policy = info["policy"]
                if policy == "min_force" and info.get("threshold") is None:
                    reason = "Missing threshold for min_force; select max_score or pass a verified threshold"
                for dependency in dict.fromkeys((spec.dependency, "sklearn", "joblib")
                                                if spec.backend == "joblib" else ("torch",)):
                    if find_spec(dependency) is None:
                        reason = f"Missing dependency: {dependency}"
                        break
            except (ValueError, OSError, AttributeError) as error:
                reason = str(error)
        rows.append(dict(name=spec.name, family=spec.family, version=spec.version,
                         input_type=spec.input_type, target=spec.target, policy=policy,
                         ready=not reason, reason=reason))
    return rows
