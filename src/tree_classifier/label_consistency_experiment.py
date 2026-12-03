"""Evaluate label consistency weights with nested geographic separation."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .color_experiment import corrected_features
from .features import FEATURE_NAMES
from .geographic_ensemble import metrics

OUT = ROOT / "results/label_consistency_164.json"
QUEUE = ROOT / "results/label_consistency_review.csv"
VARIANTS = {
    "original": (0, 1.0),
    "color_corrected": (1, 1.0),
    "original_consistency": (0, 0.35),
    "color_consistency": (1, 0.35),
    "color_consistency_mild": (1, 0.65),
}


def held_out_label_scores(x, rows, params, classes):
    scores = np.full(len(rows), np.nan)
    labels = rows["label"].to_numpy()
    groups = rows["group"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for inside, check in cv.split(x, labels, groups):
        assert not set(groups[inside]) & set(groups[check])
        model = ExtraTreesClassifier(**(params | {"n_estimators": 120, "n_jobs": 2}))
        model.fit(x[inside], labels[inside])
        assert np.array_equal(model.classes_, classes)
        prob = model.predict_proba(x[check])
        scores[check] = prob[np.arange(len(check)), np.searchsorted(classes, labels[check])]
    if not np.isfinite(scores).all():
        raise ValueError("Missing inner-fold label consistency scores")
    return scores


def label_weights(scores, rows, floor):
    """Downweight within each species and preserve that species' total training weight."""
    if floor == 1:
        return np.ones(len(rows))
    frame = pd.DataFrame({"scores": scores, "species": rows["label"].to_numpy()})
    rank = frame.groupby("species")["scores"].rank(pct=True)
    frame["weights"] = floor + (1 - floor) * rank
    return (frame["weights"] / frame.groupby("species")["weights"].transform("mean")).to_numpy()


def prepare(rows, image_rows, cached):
    with ThreadPoolExecutor(max_workers=2) as pool:
        features = np.stack(list(pool.map(corrected_features, (image_rows[p] for p in rows.index))))
    np.testing.assert_allclose(features[:, 0], cached.loc[rows.index, FEATURE_NAMES], atol=1e-6)
    assert features.shape[-1] == 164
    return features[:, [0, 2]]


def main():
    split = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train, validation, test = [pd.DataFrame(split[k]).set_index("pixel_id")
                               for k in ("train", "validation", "test")]
    for a, b in ((train, validation), (train, test), (validation, test)):
        assert a.index.intersection(b.index).empty and not set(a["group"]) & set(b["group"])
    rows = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
    by_id = {row["pixel_id"]: row for row in rows}
    cached = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    data = prepare(train, by_id, cached)
    classes = np.array(sorted(train["label"].unique()))
    params |= {"n_jobs": 2}
    development = {name: {"folds": []} for name in VARIANTS}

    def fit_and_score(name, fit_data, check_data, fit, check, consistency):
        col, floor = VARIANTS[name]
        model = ExtraTreesClassifier(**params)
        model.fit(fit_data[:, col], fit["label"],
                  sample_weight=label_weights(consistency.get(col, None), fit, floor))
        assert np.array_equal(model.classes_, classes)
        return metrics(check["label"], model.predict_proba(check_data[:, col]), classes)

    for fold in split["folds"]:
        fit, check = train.loc[fold["fit"]], train.loc[fold["check"]]
        assert not set(fit["group"]) & set(check["group"])
        fit_data, check_data = [data[train.index.get_indexer(s.index)] for s in (fit, check)]
        scores = {col: held_out_label_scores(fit_data[:, col], fit, params, classes) for col in (0, 1)}
        for name in VARIANTS:
            development[name]["folds"].append(fit_and_score(name, fit_data, check_data, fit, check, scores))
        print("Finished development fold", len(development["original"]["folds"]), flush=True)
    for result in development.values():
        for metric in ("accuracy", "macro_f1"):
            result[f"mean_{metric}"] = float(np.mean([r[metric] for r in result["folds"]]))
    selections = sorted({"original", "color_corrected",
                         max(development, key=lambda x: development[x]["mean_accuracy"]),
                         max(development, key=lambda x: development[x]["mean_macro_f1"])})
    print("Development selections", selections, flush=True)
    scores = {col: held_out_label_scores(data[:, col], train, params, classes) for col in (0, 1)}
    check_data = prepare(validation, by_id, cached)
    confirmation = {
        n: fit_and_score(n, data, check_data, train, validation, scores) for n in selections
    }
    report = {"feature_count": 164, "development": development, "validation": confirmation,
              "validation_n": len(validation), "validation_previously_seen": True,
              "fresh_test_run": False, "scope": "No labels were altered. Scores are review hints."}
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(OUT)
    priority = train.assign(raw_support=scores[0], corrected_support=scores[1])
    priority["mean_support"] = (priority["raw_support"] + priority["corrected_support"]) / 2
    priority["image"] = [by_id[k]["image"] for k in priority.index]
    priority["verified_scientific_name"] = ""
    priority["tree_identity_confirmed"] = ""
    priority["reviewer"] = ""
    priority["evidence_source"] = ""
    priority.sort_values("mean_support").groupby("label", group_keys=False).head(20).to_csv(QUEUE)
    print("Validation accuracy", {k: v["accuracy"] for k, v in confirmation.items()}, flush=True)


if __name__ == "__main__":
    main()
