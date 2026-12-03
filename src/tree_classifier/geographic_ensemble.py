"""Compare 164-feature classifiers and probability mixtures across geographic groups."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from xgboost import XGBClassifier

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .color_experiment import corrected_features
from .features import FEATURE_NAMES

OUT = ROOT / "results/geographic_ensemble_164.json"
MODELS = {
    "baseline": ("extra", "original", "uniform", {}),
    "color_gain": ("extra", "corrected", "uniform", {}),
    "site_weighted": ("extra", "original", "site", {}),
    "site_class_color": ("extra", "corrected", "site_class", {}),
    "xgb_shallow": ("xgb", "original", "uniform", {"max_depth": 3, "n_estimators": 240}),
    "xgb_site_color": ("xgb", "corrected", "site", {"max_depth": 3, "n_estimators": 240}),
    "xgb_balanced": ("xgb", "original", "site_class", {"max_depth": 4, "n_estimators": 220}),
}
MIXTURES = {
    "color_average": ("baseline", "color_gain"),
    "site_average": ("baseline", "site_weighted", "site_class_color"),
    "boost_average": ("xgb_shallow", "xgb_site_color", "xgb_balanced"),
    "mixed_average": ("baseline", "color_gain", "site_class_color", "xgb_shallow", "xgb_site_color"),
}


def save(report):
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(OUT)


def row_weights(rows, method):
    if method == "uniform":
        return np.ones(len(rows))
    group_size = rows["group"].map(rows["group"].value_counts()).to_numpy()
    weights = group_size.astype(float) ** -0.5
    if method == "site_class":
        class_size = rows["label"].map(rows["label"].value_counts()).to_numpy()
        weights *= class_size.astype(float) ** -0.35
    # Preserve the average weight so regularization has a consistent scale.
    return weights / weights.mean()


def metrics(truth, prob, classes):
    prediction = classes[prob.argmax(axis=1)]
    return {"accuracy": accuracy_score(truth, prediction),
            "macro_f1": f1_score(truth, prediction, labels=classes, average="macro", zero_division=0),
            "recall": dict(zip(classes, recall_score(truth, prediction, labels=classes,
                                                    average=None, zero_division=0)))}


def main():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train, validation, test = [pd.DataFrame(scope[p]).set_index("pixel_id")
                               for p in ("train", "validation", "test")]
    for first, second in ((train, validation), (train, test), (validation, test)):
        assert first.index.intersection(second.index).empty
        assert not set(first["group"]) & set(second["group"])
    audit = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
    rows = {r["pixel_id"]: r for r in audit}
    cache = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    original = cache.loc[train.index.append(validation.index), FEATURE_NAMES]
    with ThreadPoolExecutor(max_workers=2) as pool:
        transformed = np.stack(list(pool.map(corrected_features, (rows[k] for k in train.index))))
    np.testing.assert_allclose(transformed[:, 0], original.loc[train.index], atol=1e-6)
    frames = {"original": original,
              "corrected": pd.DataFrame(transformed[:, 2], index=train.index, columns=FEATURE_NAMES)}
    classes = np.array(sorted(train["label"].unique()))

    def fit_predict(name, fit_rows, check_index):
        family, source, weighting, options = MODELS[name]
        frame = frames[source]
        x, y = frame.loc[fit_rows.index].to_numpy(), np.searchsorted(classes, fit_rows["label"])
        assert x.shape[1] == len(FEATURE_NAMES) == 164 and len(np.unique(y)) == len(classes)
        if family == "extra":
            model = ExtraTreesClassifier(**(params | {"n_jobs": 2}))
        else:
            model = XGBClassifier(objective="multi:softprob", tree_method="hist", learning_rate=0.05,
                                  min_child_weight=5, subsample=0.8, colsample_bytree=0.75,
                                  reg_lambda=4, n_jobs=2, random_state=42, **options)
        model.fit(x, y, sample_weight=row_weights(fit_rows, weighting))
        prob = model.predict_proba(frame.loc[check_index].to_numpy())
        assert np.array_equal(model.classes_, np.arange(len(classes)))
        return prob

    report = {"reference_run": REFERENCE.name, "feature_count": 164, "development": {},
              "comparison_validation_n": len(validation),
              "validation_previously_seen": True, "test_evaluated": False}
    predictions = {}
    for name in MODELS:
        predictions[name] = []
        for fold in scope["folds"]:
            fit_rows = train.loc[fold["fit"]]
            check_index = fold["check"]
            assert not set(fit_rows["group"]) & set(train.loc[check_index, "group"])
            predictions[name].append(fit_predict(name, fit_rows, check_index))
    for name, members in MIXTURES.items():
        predictions[name] = [np.mean([predictions[member][i] for member in members], axis=0)
                             for i in range(len(scope["folds"]))]
    for name, probs in predictions.items():
        folds = [metrics(train.loc[fold["check"], "label"], prob, classes)
                 for fold, prob in zip(scope["folds"], probs)]
        report["development"][name] = {"folds": folds,
                                        "mean_accuracy": float(np.mean([r["accuracy"] for r in folds])),
                                        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in folds]))}
        print(name, report["development"][name]["mean_accuracy"],
              report["development"][name]["mean_macro_f1"], flush=True)
    dev = report["development"]
    winners = sorted({"baseline", max(dev, key=lambda n: dev[n]["mean_accuracy"]),
                      max(dev, key=lambda n: dev[n]["mean_macro_f1"])})
    report["development_selections"] = winners
    save(report)

    required = {m for name in winners for m in MIXTURES.get(name, (name,))}
    if any(MODELS[name][1] == "corrected" for name in required):
        with ThreadPoolExecutor(max_workers=2) as pool:
            values = np.stack(list(pool.map(corrected_features, (rows[k] for k in validation.index))))
        frames["corrected"] = pd.concat((frames["corrected"],
                                       pd.DataFrame(values[:, 2], index=validation.index,
                                                    columns=FEATURE_NAMES)))
    probabilities = {name: fit_predict(name, train, validation.index) for name in sorted(required)}
    report["validation"] = {
        name: metrics(validation["label"],
                      np.mean([probabilities[m] for m in MIXTURES.get(name, (name,))], axis=0), classes)
        for name in winners
    }
    save(report)
    print("Validation", report["validation"], flush=True)


if __name__ == "__main__":
    main()
