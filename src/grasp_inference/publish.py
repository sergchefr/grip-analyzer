"""Publish a trusted, already fitted model under its registered name."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapters import SklearnAdapter, TorchAdapter, TorchEnsembleAdapter
from .registry import REGISTRY, metadata, validate_metadata


def publish_model(name, *, policy, threshold=None, estimator=None, weights=None,
                  preprocessor=None, model_kwargs=None, training=None):
    """Validate and save a deployment model and its matching preprocessing state.

    The producer supplies the final fitted model and any threshold established
    on held-out groups. This function performs no training or threshold fitting.
    """
    spec = REGISTRY[name]
    if spec.backend == "torch_ensemble":
        raise ValueError("Use publish_torch_ensemble for outer-fold checkpoints")
    info = metadata(spec) | dict(policy=policy, threshold=threshold, training=training or {})
    validate_metadata(spec, info)
    if policy == "min_force" and threshold is None:
        raise ValueError("Publishing min_force requires a verified threshold")
    if spec.backend == "torch":
        import torch

        bundle = dict(metadata=info, weights={key: tensor.detach().cpu() for key, tensor in weights.items()},
                      preprocessor={key: value.tolist() if hasattr(value, "tolist") else value
                                    for key, value in preprocessor.items()},
                      model_kwargs=model_kwargs or {})
        TorchAdapter(spec, bundle, "cpu")
    else:
        bundle = dict(metadata=info, estimator=estimator)
        SklearnAdapter(spec, bundle)

    return _write_bundle(spec, bundle)


def publish_torch_ensemble(name, members, *, training):
    spec = REGISTRY[name]
    if spec.backend != "torch_ensemble":
        raise ValueError("This name does not accept a Torch ensemble")
    info = metadata(spec) | dict(policy="max_score", threshold=None, training=training)
    bundle = dict(metadata=info, members=members)
    TorchEnsembleAdapter(spec, bundle, "cpu")
    return _write_bundle(spec, bundle)


def _write_bundle(spec, bundle):
    info = bundle["metadata"]
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=spec.path.parent) as directory:
        staged = Path(directory) / spec.path.name
        manifest = staged.with_suffix(".json")
        manifest.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        if spec.backend.startswith("torch"):
            import torch

            torch.save(bundle, staged)
        else:
            import joblib

            joblib.dump(bundle, staged, compress=3)
        staged.replace(spec.path)
        manifest.replace(spec.manifest)
    return spec.path
