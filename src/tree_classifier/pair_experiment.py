"""Test a specialist model for the two most frequently confused species."""

import json
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES
from .geographic_ensemble import metrics
from .label_consistency_experiment import prepare

PAIR = ("azadirachta indica", "vachellia nilotica")
OUT = ROOT / "results/neem_babul_specialist_164.json"


def rerank(prob, expert_prob, indices, threshold):
    top = np.argsort(prob, axis=1)[:, -2:]
    mask = ((top == indices[0]).any(axis=1) & (top == indices[1]).any(axis=1)
            & (np.max(expert_prob, axis=1) >= threshold))
    adjusted = prob.copy()
    swap = mask & (prob.argmax(axis=1) != indices[expert_prob.argmax(axis=1)])
    adjusted[np.ix_(swap, indices)] = prob[np.ix_(swap, indices[::-1])]
    return adjusted


def main():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train, val, test = [pd.DataFrame(scope[k]).set_index("pixel_id")
                         for k in ("train", "validation", "test")]
    for a, b in ((train, val), (train, test), (val, test)):
        assert a.index.intersection(b.index).empty and not set(a["group"]) & set(b["group"])
    audit = {r["pixel_id"]: r for r in json.loads((ROOT / "results/full_audit.json").read_text())["crops"]}
    cache = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    dev_features = prepare(train, audit, cache)[:, 1]
    classes = np.array(sorted(train["label"].unique()))
    indices = np.searchsorted(classes, PAIR)
    config = {"color_baseline": (None, None)}
    config.update({f"{algorithm}_{threshold}": (algorithm, threshold)
                   for algorithm in ("extra", "boost") for threshold in (0.5, 0.65, 0.8)})

    def score(fit, check, x, y, names):
        model = ExtraTreesClassifier(**(params | {"n_jobs": 2})).fit(x, fit["label"])
        assert np.array_equal(model.classes_, classes)
        probability = model.predict_proba(y)
        result = {}
        experts = {}
        pair_rows = fit["label"].isin(PAIR).to_numpy()
        binary = np.searchsorted(PAIR, fit["label"].to_numpy()[pair_rows])
        for name in names:
            algorithm, threshold = config[name]
            if algorithm and algorithm not in experts:
                specialist = (ExtraTreesClassifier(**(params | {"n_jobs": 2})) if algorithm == "extra"
                              else XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                 min_child_weight=5, reg_lambda=4, tree_method="hist",
                                                 n_jobs=2, random_state=42))
                specialist.fit(x[pair_rows], binary)
                experts[algorithm] = specialist.predict_proba(y)
            pred = rerank(probability, experts[algorithm], indices, threshold) if algorithm else probability
            result[name] = metrics(check["label"], pred, classes)
        return result

    results = {name: [] for name in config}
    for fold in scope["folds"]:
        fit, check = train.loc[fold["fit"]], train.loc[fold["check"]]
        assert not set(fit["group"]) & set(check["group"])
        x, y = [dev_features[train.index.get_indexer(part.index)] for part in (fit, check)]
        for name, value in score(fit, check, x, y, config).items():
            results[name].append(value)
        print("Scored development fold", len(results["color_baseline"]), flush=True)
    summary = {name: {"mean_accuracy": float(np.mean([v["accuracy"] for v in folds])),
                      "mean_macro_f1": float(np.mean([v["macro_f1"] for v in folds])),
                      "folds": folds}
               for name, folds in results.items()}
    winner = max(summary, key=lambda name: summary[name]["mean_accuracy"])
    validation_features = prepare(val, audit, cache)[:, 1]
    confirmation = score(train, val, dev_features, validation_features,
                         dict.fromkeys(("color_baseline", winner)))
    report = {"development": summary, "development_winner": winner, "validation": confirmation,
              "n": len(val), "feature_count": 164, "fresh_test_run": False}
    temporary = OUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(OUT)
    print("Validation", winner, {k: v["accuracy"] for k, v in confirmation.items()}, flush=True)


if __name__ == "__main__":
    main()
