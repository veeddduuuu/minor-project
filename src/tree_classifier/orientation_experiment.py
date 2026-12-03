"""Compare rotation augmentation and averaging without changing the 164 features."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES, decode, extract

OUT = ROOT / "results/orientation_164.json"


def rotations(row):
    image = decode(row["image"])
    return np.stack([extract(np.rot90(image, k)) for k in (0, 1, 2, 3)])


def main():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train = pd.DataFrame(scope["train"]).set_index("pixel_id")
    audit = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
    by_id = {row["pixel_id"]: row for row in audit}
    assert set(train.index).isdisjoint(row["pixel_id"] for row in scope["test"] + scope["validation"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        array = np.stack(list(pool.map(rotations, (by_id[k] for k in train.index))))
    assert array.shape == (len(train), 4, 164)
    cached = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    np.testing.assert_allclose(array[:, 0], cached.loc[train.index, FEATURE_NAMES].to_numpy(), atol=1e-6)
    results = {k: [] for k in ("baseline", "average_rotations", "train_and_average_rotations")}
    for fold in scope["folds"]:
        fit, check = fold["fit"], fold["check"]
        assert set(train.loc[fit, "group"]).isdisjoint(train.loc[check, "group"])
        x, validation = [array[train.index.get_indexer(keys)] for keys in (fit, check)]
        labels = train.loc[fit, "label"].to_numpy()
        truth = train.loc[check, "label"].to_numpy()
        model = ExtraTreesClassifier(**(params | {"n_jobs": 2})).fit(x[:, 0], labels)
        predictions = {"baseline": model.predict(validation[:, 0])}
        prob = np.mean([model.predict_proba(validation[:, k]) for k in range(4)], axis=0)
        predictions["average_rotations"] = model.classes_[prob.argmax(axis=1)]
        model.fit(x.reshape(-1, 164), np.repeat(labels, 4))
        prob = np.mean([model.predict_proba(validation[:, k]) for k in range(4)], axis=0)
        predictions["train_and_average_rotations"] = model.classes_[prob.argmax(axis=1)]
        for key, pred in predictions.items():
            classes = model.classes_
            results[key].append({"accuracy": accuracy_score(truth, pred),
                                 "macro_f1": f1_score(truth, pred, average="macro"),
                                 "recall": dict(zip(classes, recall_score(truth, pred, labels=classes,
                                                                          average=None, zero_division=0)))})
        print({k: round(v[-1]["accuracy"], 4) for k, v in results.items()}, flush=True)
    report = {key: {"folds": folds,
                    "mean_accuracy": float(np.mean([f["accuracy"] for f in folds])),
                    "mean_macro_f1": float(np.mean([f["macro_f1"] for f in folds]))}
              for key, folds in results.items()}
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
