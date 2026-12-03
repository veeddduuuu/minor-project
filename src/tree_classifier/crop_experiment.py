"""Compare native-resolution crown crops on the frozen development folds."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

from .audit import ROOT
from .features import decode, extract

REFERENCE = ROOT / "results/77fe202ea07f"
OUT = ROOT / "results/crop_experiment_164"
FRACTIONS = (1.0, 0.8, 0.65)
NEEM = "azadirachta indica"
BABUL = "vachellia nilotica"


def center(rgb, fraction):
    height, width = rgb.shape[:2]
    h, w = [max(3, round(n * fraction)) for n in (height, width)]
    y, x = (height - h) // 2, (width - w) // 2
    return rgb[y:y+h, x:x+w]


def vectors(row):
    rgb = decode(row["image"])
    return [extract(center(rgb, fraction)) for fraction in FRACTIONS]


def summarize(y, pred, edges):
    recall = {s: float(np.mean(pred[y == s] == s)) for s in sorted(set(y))}
    sizes = {}
    for name, mask in (("below_8", edges < 8), ("8_to_15", (edges >= 8) & (edges < 16)),
                       ("16_and_up", edges >= 16)):
        if mask.any():
            sizes[name] = dict(count=int(mask.sum()), accuracy=accuracy_score(y[mask], pred[mask]))
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                recall=recall, size=sizes,
                neem_to_babul=int(np.sum((y == NEEM) & (pred == BABUL))),
                babul_to_neem=int(np.sum((y == BABUL) & (pred == NEEM))))


def main():
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    audit = json.loads((ROOT / "results/full_audit.json").read_text())
    rows = {r["pixel_id"]: r for r in audit["crops"]}
    train = scope["train"]
    ids = [r["pixel_id"] for r in train]
    index = {key: i for i, key in enumerate(ids)}
    assert set(ids).isdisjoint(r["pixel_id"] for r in scope["test"] + scope["validation"])
    data = [rows[key] for key in ids]
    y = np.array([r["label"] for r in train])
    edges = np.array([min(r["width"], r["height"]) for r in data])
    groups = np.array([r["group"] for r in train])
    with ThreadPoolExecutor(max_workers=2) as pool:
        X = np.stack(list(pool.map(vectors, data)))
    assert X.shape == (len(train), len(FRACTIONS), 164)
    print("Extracted", X.shape, flush=True)
    reports, all_predictions = [], {}
    for variant, fraction in enumerate(FRACTIONS):
        predictions = np.full(y.shape, "", dtype=y.dtype)
        folds = []
        for fold in scope["folds"]:
            fit, check = [[index[k] for k in fold[part]] for part in ("fit", "check")]
            assert set(groups[fit]).isdisjoint(groups[check]) and np.all(predictions[check] == "")
            model = ExtraTreesClassifier(**params).fit(X[fit, variant], y[fit])
            predictions[check] = model.predict(X[check, variant])
            folds.append(summarize(y[check], predictions[check], edges[check]))
        assert np.all(predictions != "")
        all_predictions[str(fraction)] = predictions
        reports.append(dict(fraction=fraction, folds=folds, pooled=summarize(y, predictions, edges),
                            mean_fold_accuracy=float(np.mean([r["accuracy"] for r in folds]))))
        print(fraction, reports[-1]["mean_fold_accuracy"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")
    with (OUT / "development_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pixel_id", "region", "species", "width", "height", *all_predictions])
        for i,r in enumerate(data):
            writer.writerow([ids[i],r["region"],y[i],r["width"],r["height"],
                             *(pred[i] for pred in all_predictions.values())])


if __name__ == "__main__":
    main()
