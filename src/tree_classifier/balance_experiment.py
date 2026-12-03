"""Compare class weighting on the existing Indian development folds."""

from collections import Counter
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES

OUT = ROOT / "results/imbalance_164.json"
KARANJ = "pongamia pinnata"
KHEJRI = "prosopis cineraria"


def run():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train = pd.DataFrame(scope["train"]).set_index("pixel_id")
    feature_path = ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet"
    features = pd.read_parquet(feature_path).set_index("pixel_id").loc[train.index, FEATURE_NAMES]
    classes = sorted(train["label"].unique())
    assert features.shape[1] == 164
    assert set(train.index).isdisjoint(r["pixel_id"] for r in scope["validation"] + scope["test"])
    candidates = [("extra_trees", 0.0, None), ("extra_trees", 0.5, None),
                  ("extra_trees", 1.0, None), ("extra_trees_priority", 0.5, None)]
    candidates += [("scaled_rbf_svc", strength, cost)
                   for strength in (0.0, 0.5, 1.0) for cost in (1, 10)]
    report = {"reference_run": REFERENCE.name, "feature_count": 164, "development_only": True,
              "cohort_size": len(train), "candidates": []}
    for method, strength, cost in candidates:
        folds = []
        for fold in scope["folds"]:
            fit, check = fold["fit"], fold["check"]
            assert set(train.loc[fit, "group"]).isdisjoint(train.loc[check, "group"])
            y, reference = train.loc[fit, "label"], train.loc[check, "label"]
            counts = Counter(y)
            weights = {label: (len(y) / (len(classes) * count)) ** strength
                       for label, count in counts.items()}
            if method == "extra_trees_priority":
                for label in (KARANJ, KHEJRI):
                    weights[label] *= 2
            if method == "scaled_rbf_svc":
                model = make_pipeline(StandardScaler(), SVC(C=cost, class_weight=weights))
            else:
                model = ExtraTreesClassifier(**(params | {"class_weight": weights}))
            model.fit(features.loc[fit], y)
            pred = model.predict(features.loc[check])
            folds.append({"accuracy": accuracy_score(reference, pred),
                          "macro_f1": f1_score(reference, pred, average="macro"),
                          "recall": dict(zip(classes, recall_score(reference, pred, labels=classes,
                                                                     average=None, zero_division=0)))})
        result = {"method": method, "weight_exponent": strength, "C": cost, "folds": folds,
                  "mean_accuracy": float(np.mean([f["accuracy"] for f in folds])),
                  "mean_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),
                  "mean_recall": {c: float(np.mean([f["recall"][c] for f in folds])) for c in classes}}
        report["candidates"].append(result)
        temp = OUT.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(OUT)
        print(method, strength, cost, round(result["mean_accuracy"], 4),
              round(result["mean_macro_f1"], 4), flush=True)
    report["completed"] = True
    OUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
