"""Load and apply a locally produced classifier bundle."""

from importlib.metadata import version
from time import perf_counter

import joblib

from .features import COLOR_SETS, FEATURE_NAMES, SCHEMA_VERSION, decode, extract

RUNTIME_PACKAGES = ("scikit-learn", "scikit-image", "numpy", "joblib", "Pillow")


def runtime_versions():
    return {name: version(name) for name in RUNTIME_PACKAGES}


def load_bundle(path):
    bundle = joblib.load(path)
    recipe = bundle.get("recipe")
    if recipe not in COLOR_SETS or bundle.get("schema") != SCHEMA_VERSION:
        raise ValueError("Model feature schema is incompatible.")
    expected = [FEATURE_NAMES[i] for i in COLOR_SETS[recipe]]
    if bundle.get("feature_names") != expected or bundle.get("packages") != runtime_versions():
        raise ValueError("Model feature order or runtime versions are incompatible.")
    return bundle


def predict_rgb(bundle, rgb):
    start = perf_counter()
    vector = extract(rgb, bundle["recipe"])
    model = bundle["model"]
    probabilities = model.predict_proba(vector[None, :])[0]
    order = (-probabilities).argsort(kind="stable")[:3]
    return {
        "status": "Prediction" if probabilities[order[0]] >= bundle["threshold"] else "Uncertain",
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "model_version": bundle["model_version"],
        "elapsed_ms": (perf_counter() - start) * 1000,
        "candidates": [(str(model.classes_[i]), float(probabilities[i])) for i in order],
    }


def predict_image(bundle, source):
    return predict_rgb(bundle, decode(source))
