"""Evaluate per-crop exposure correction across the frozen geographic folds."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES, decode, extract

OUT = ROOT / "results/color_normalization_164.json"
VARIANTS = ("baseline", "exposure", "channel_gain")


def corrected_features(row):
    rgb = decode(row["image"])
    image = rgb.astype(np.float32)
    luminance = image @ np.array([0.2126, 0.7152, 0.0722])
    # A single exposure factor preserves channel ratios before clipping.
    exposure = np.clip(120.0 / max(np.median(luminance), 1.0), 0.67, 1.5)
    means = image.mean(axis=(0, 1))
    # Keep most of the original chromaticity. This tests a mild white-balance correction.
    gains = np.clip((means.mean() / np.maximum(means, 1.0)) ** 0.35, 0.8, 1.25)
    corrected = [np.clip(np.rint(image * factor), 0, 255).astype(np.uint8)
                 for factor in (exposure, gains)]
    return np.stack([extract(rgb), *(extract(x) for x in corrected)])


def main():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train = pd.DataFrame(scope["train"]).set_index("pixel_id")
    audit = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
    by_id = {row["pixel_id"]: row for row in audit}
    assert set(train.index).isdisjoint(row["pixel_id"] for row in scope["validation"] + scope["test"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        vectors = np.stack(list(pool.map(corrected_features, (by_id[k] for k in train.index))))
    assert vectors.shape == (len(train), len(VARIANTS), 164)
    cached = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    np.testing.assert_allclose(vectors[:, 0], cached.loc[train.index, FEATURE_NAMES], atol=1e-6)
    results = {}
    for column, variant in enumerate(VARIANTS):
        scores = []
        for fold in scope["folds"]:
            fit, check = fold["fit"], fold["check"]
            assert set(train.loc[fit, "group"]).isdisjoint(train.loc[check, "group"])
            x, validation = [vectors[train.index.get_indexer(keys), column] for keys in (fit, check)]
            model = ExtraTreesClassifier(**(params | {"n_jobs": 2})).fit(x, train.loc[fit, "label"])
            reference = train.loc[check, "label"]
            pred = model.predict(validation)
            scores.append({"accuracy": accuracy_score(reference, pred),
                           "macro_f1": f1_score(reference, pred, average="macro"),
                           "recall": dict(zip(model.classes_, recall_score(reference, pred, labels=model.classes_,
                                                                          average=None, zero_division=0)))})
        results[variant] = {"folds": scores,
                            "mean_accuracy": float(np.mean([r["accuracy"] for r in scores])),
                            "mean_macro_f1": float(np.mean([r["macro_f1"] for r in scores]))}
        print(variant, results[variant]["mean_accuracy"], results[variant]["mean_macro_f1"], flush=True)
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
