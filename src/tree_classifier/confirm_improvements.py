"""Check development-selected candidates on the separate validation groups."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .color_experiment import VARIANTS, corrected_features
from .features import FEATURE_NAMES

OUT = ROOT / "results/validation_improvements_164.json"


def main():
    split = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train, validation, test = [pd.DataFrame(split[k]).set_index("pixel_id")
                               for k in ("train", "validation", "test")]
    for left, right in ((train, validation), (train, test), (validation, test)):
        assert left.index.intersection(right.index).empty and not set(left["group"]) & set(right["group"])
    baseline = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    source = json.loads((ROOT / "results/imbalance_164.json").read_text())
    top = max(source["candidates"], key=lambda c: c["mean_macro_f1"])
    if top["method"] != "extra_trees":
        raise ValueError("The prespecified validation candidate is a weighted Extra Trees variant")
    counts = Counter(train["label"])
    weights = {label: (len(train) / (len(counts) * count)) ** top["weight_exponent"]
               for label, count in counts.items()}
    trial_specs = {
        "uncorrected": (baseline.loc[train.index, FEATURE_NAMES].to_numpy(),
                        baseline.loc[validation.index, FEATURE_NAMES].to_numpy(), None),
        "weighted_by_class": (baseline.loc[train.index, FEATURE_NAMES].to_numpy(),
                              baseline.loc[validation.index, FEATURE_NAMES].to_numpy(), weights),
    }
    color = json.loads((ROOT / "results/color_normalization_164.json").read_text())
    winner, result = max(color.items(), key=lambda pair: pair[1]["mean_accuracy"])
    if winner != "baseline" and result["mean_accuracy"] > color["baseline"]["mean_accuracy"]:
        ids = train.index.append(validation.index)
        audit = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
        rows = {row["pixel_id"]: row for row in audit}
        with ThreadPoolExecutor(max_workers=2) as pool:
            values = np.stack(list(pool.map(corrected_features, (rows[k] for k in ids))))
        assert values.shape[-1] == 164
        vectors = values[:, VARIANTS.index(winner)]
        trial_specs[winner] = (vectors[:len(train)], vectors[len(train):], None)
    report = {"reference_run": REFERENCE.name, "cohort": "Original separate validation groups",
              "n": len(validation), "classes": sorted(counts), "feature_count": 164, "candidates": {}}
    for name, (x, check, weighting) in trial_specs.items():
        assert x.shape[1] == check.shape[1] == 164
        model = ExtraTreesClassifier(**(params | {"class_weight": weighting, "n_jobs": 2}))
        model.fit(x, train["label"])
        preds = model.predict(check)
        y = validation["label"]
        result = {"accuracy": accuracy_score(y, preds), "macro_f1": f1_score(y, preds, average="macro"),
                  "recall": dict(zip(model.classes_, recall_score(y, preds, labels=model.classes_,
                                                                  average=None, zero_division=0)))}
        report["candidates"][name] = result
        print(name, result, flush=True)
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
