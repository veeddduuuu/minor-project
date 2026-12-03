"""Run a CPU-only grouped experiment and save the evaluated predictor."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, top_k_accuracy_score)
from sklearn.model_selection import ParameterSampler

from .audit import ROOT, normalize
from .features import COLOR_SETS, FEATURE_NAMES, SCHEMA_VERSION, decode, extract
from .predict import predict_image, runtime_versions
from .splits import BUFFER_METERS, geographic_groups, select_splits

COMMON_NAMES = {
    "azadirachta indica": "Neem",
    "vachellia nilotica": "Babul",
    "cocos nucifera": "Coconut",
    "prosopis cineraria": "Khejri",
    "pongamia pinnata": "Karanj",
}
ACCURACY_TARGET = 0.85


def _extract_one(crop):
    path = Path(crop["image"])
    content = path.read_bytes()
    if sha256(content).hexdigest() != crop["digest"]:
        raise ValueError(f"Crop changed after audit: {path.name}")
    return extract(decode(BytesIO(content)))


def feature_matrix(crops, identity, workers):
    cache = ROOT / "features" / f"features_{identity}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        if (list(frame.columns) == ["pixel_id", *FEATURE_NAMES]
                and frame["pixel_id"].tolist() == [c["pixel_id"] for c in crops]):
            values = frame[FEATURE_NAMES].to_numpy(dtype=np.float32)
            if np.isfinite(values).all():
                return values
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = np.stack(list(pool.map(_extract_one, crops)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(values, columns=FEATURE_NAMES)
    frame.insert(0, "pixel_id", [crop["pixel_id"] for crop in crops])
    temporary = cache.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(cache)
    return values


def policy_threshold(scores, correct, unknown_scores, target=0.7):
    """Maximize known validation coverage subject to accuracy and rejection goals."""
    required = max(5, int(np.ceil(0.1 * len(scores))))
    for threshold in np.unique(scores):
        accepted = scores >= threshold
        if accepted.sum() < required:
            break
        unwanted = np.mean(unknown_scores >= threshold) if len(unknown_scores) else 0
        if correct[accepted].mean() >= target and unwanted <= 0.35:
            return float(threshold)
    return 1.01


def selective_metrics(model, X, y, threshold, unknown):
    scores = model.predict_proba(X)
    accepted = scores.max(axis=1) >= threshold
    predictions = model.classes_[scores.argmax(axis=1)]
    return {
        "accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(np.mean(predictions[accepted] == y[accepted]))
        if accepted.any() else None,
        "unknown_count": len(unknown),
        "unknown_acceptance": float(np.mean(model.predict_proba(unknown).max(axis=1) >= threshold))
        if len(unknown) else None,
    }


def run(args):
    audit_bytes = args.audit.read_bytes()
    report = json.loads(audit_bytes)
    if report["scope"] != "full" or not report["metadata_present"]:
        raise ValueError("Training requires a full-scope audit with tree metadata. Use the pilot for smoke checks.")
    if report.get("missing") and not args.allow_partial:
        raise ValueError("The RGB audit is incomplete. Wait for the full sync, or explicitly opt in to a partial experiment.")
    eligible = [crop for crop in report["crops"] if not crop["reason"]]
    if not eligible:
        raise ValueError("No eligible audited images available.")
    all_groups = geographic_groups(eligible)
    # Keep a single representative for exact duplicates after grouping their origins.
    seen = set()
    unique = []
    for crop, group in zip(eligible, all_groups):
        if crop["digest"] not in seen:
            seen.add(crop["digest"])
            unique.append((crop, group))
    labels_requested = tuple(dict.fromkeys(normalize(s) for s in args.species))
    if len(labels_requested) < 3:
        raise ValueError("Choose at least three species.")
    coverage = defaultdict(Counter)
    for crop, group in unique:
        coverage[crop["label"]][group] += 1
    for label in labels_requested:
        if sum(coverage[label].values()) < args.min_class or len(coverage[label]) < 5:
            raise ValueError(f"Insufficient audited samples or geographic groups for {label}.")
    known = [(c, g) for c, g in unique if c["label"] in labels_requested]
    inventory = {
        "publication_images": report.get("expected", len(report["crops"])),
        "audited_images": len(report["crops"]),
        "audit_exclusions": dict(Counter(c["reason"] for c in report["crops"] if c["reason"])),
        "duplicates_removed_after_audit": len(eligible) - len(unique),
        "unique_images_with_other_labels": len(unique) - len(known),
        "known_species_images": len(known),
    }
    crops = [c for c, _ in known]
    groups = np.array([g for _, g in known])
    labels = np.array([c["label"] for c in crops])
    train, validation, test, folds = select_splits(labels, groups, args.seed)
    # Unknown evaluation uses omitted species and the same geographic boundaries.
    unknown = [(c, g) for c, g in unique if c["label"] not in labels_requested]
    validation_groups, test_groups = set(groups[validation]), set(groups[test])
    val_by_label = Counter(c["label"] for c, g in unknown if g in validation_groups)
    test_by_label = Counter(c["label"] for c, g in unknown if g in test_groups)
    val_unknown = {label for label in val_by_label if val_by_label[label] >= test_by_label[label]}
    test_unknown = set(test_by_label) - val_unknown
    # Use the seeded order to allow exact replay without selecting on model scores.
    rng = np.random.default_rng(args.seed)

    def unknown_subset(allowed_labels, allowed_groups):
        candidates = [c for c, g in unknown if c["label"] in allowed_labels and g in allowed_groups]
        indices = rng.permutation(len(candidates))[:400]
        return [candidates[i] for i in sorted(indices)]

    unknown_val = unknown_subset(val_unknown, validation_groups)
    unknown_test = unknown_subset(test_unknown, test_groups)
    packages = runtime_versions()
    extractor_hash = sha256(Path(__file__).with_name("features.py").read_bytes()).hexdigest()
    identity = sha256(json.dumps(
        [extractor_hash, packages, [(c["pixel_id"], c["digest"]) for c in crops + unknown_val + unknown_test]],
        sort_keys=True,
    ).encode()).hexdigest()[:20]
    print(f"Split ready: {len(train)} train, {len(validation)} validation, {len(test)} test", flush=True)
    matrix = feature_matrix(crops + unknown_val + unknown_test, identity, args.workers)
    X, XV, XT = np.split(matrix, [len(crops), len(crops) + len(unknown_val)])

    def forest(**extra):
        params = {"n_estimators": args.trees, "min_samples_leaf": 2,
                  "max_features": "sqrt", "class_weight": "balanced",
                  "n_jobs": args.workers, "random_state": args.seed}
        return RandomForestClassifier(**(params | extra))

    def sample(indices):
        # Stratify by geography and class to preserve every development stratum.
        strata = defaultdict(list)
        for idx in indices:
            strata[(groups[idx], labels[idx])].append(idx)
        if len(indices) <= args.dev_limit:
            return indices
        fraction = args.dev_limit / len(indices)
        return np.sort(np.concatenate([
            rng.choice(rows, size=max(1, round(len(rows) * fraction)), replace=False)
            for rows in strata.values()
        ]))

    sampled_folds = [(sample(fit), check) for fit, check in folds]
    scope = {"known": {}, "unknown": {}}
    for name, indices in (("train", train), ("validation", validation), ("test", test)):
        scope["known"][name] = [
            {"pixel_id": crops[i]["pixel_id"], "label": str(labels[i]), "group": str(groups[i])}
            for i in indices
        ]
    scope["known"]["folds"] = [
        {"fit": [crops[i]["pixel_id"] for i in fit], "check": [crops[i]["pixel_id"] for i in check]}
        for fit, check in sampled_folds
    ]
    scope["unknown"] = {
        "validation": [c["pixel_id"] for c in unknown_val], "test": [c["pixel_id"] for c in unknown_test]
    }
    split_hash = sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    audit_hash = sha256(audit_bytes).hexdigest()
    args.results.mkdir(parents=True, exist_ok=True)
    split_file = args.results / f"splits_{split_hash[:12]}.json"
    split_file.write_text(json.dumps(scope, indent=2) + "\n")

    def experiment(model, recipe):
        start = perf_counter()
        columns = COLOR_SETS[recipe]
        metric_rows = []
        with threadpool_limits(limits=args.workers, user_api="openmp"):
            for fit, check in sampled_folds:
                model.fit(X[fit][:, columns], labels[fit])
                pred = model.predict(X[check][:, columns])
                metric_rows.append((f1_score(labels[check], pred, average="macro", zero_division=0),
                                    balanced_accuracy_score(labels[check], pred),
                                    accuracy_score(labels[check], pred)))
        return {"recipe": recipe, "estimator": type(model).__name__,
                "macro_f1": float(np.mean(metric_rows, axis=0)[0]),
                "balanced_accuracy": float(np.mean(metric_rows, axis=0)[1]),
                "accuracy": float(np.mean(metric_rows, axis=0)[2]),
                "fold_macro_f1": [float(row[0]) for row in metric_rows],
                "elapsed_seconds": perf_counter() - start}

    dummy = experiment(DummyClassifier(strategy="most_frequent"), "rgb")
    ablations = [experiment(forest(), recipe) for recipe in COLOR_SETS]
    recipe = "full"
    best = next(trial for trial in ablations if trial["recipe"] == recipe)
    selected = forest()
    print("Development ablations complete. Final candidates require all 164 features.", flush=True)
    trials = []
    search_space = {"min_samples_leaf": [1, 2, 4, 8], "max_depth": [10, 20, None],
                    "max_features": ["sqrt", "log2", 0.5],
                    "class_weight": [None, "balanced", "balanced_subsample"]}
    for params in ParameterSampler(search_space, n_iter=args.trials, random_state=args.seed):
        candidate = forest(**params)
        trial = experiment(candidate, recipe) | {"params": params}
        trials.append(trial)
        if (trial["accuracy"], trial["macro_f1"]) > (best["accuracy"], best["macro_f1"]):
            best, selected = trial, candidate
    if args.compare_estimators:
        alternatives = [
            ExtraTreesClassifier(n_estimators=args.trees, min_samples_leaf=leaf,
                                 max_features=features, n_jobs=args.workers, random_state=args.seed)
            for leaf in (1, 4) for features in ("sqrt", 0.5)
        ] + [
            HistGradientBoostingClassifier(max_iter=iterations, max_leaf_nodes=leaves,
                                           random_state=args.seed)
            for iterations, leaves in ((100, 15), (150, 31), (200, 63))
        ]
        for candidate in alternatives:
            trial = experiment(candidate, recipe) | {"params": candidate.get_params()}
            trials.append(trial)
            if (trial["accuracy"], trial["macro_f1"]) > (best["accuracy"], best["macro_f1"]):
                best, selected = trial, candidate

    cols = COLOR_SETS[recipe]
    print(f"Selected {type(selected).__name__} with development accuracy {best['accuracy']:.1%}.", flush=True)
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        model = selected.fit(X[train][:, cols], labels[train])
    validation_scores = model.predict_proba(X[validation][:, cols])
    val_unknown_scores = model.predict_proba(XV[:, cols]).max(axis=1) if len(XV) else np.array([])
    threshold = policy_threshold(validation_scores.max(axis=1),
                                 model.classes_[validation_scores.argmax(axis=1)] == labels[validation],
                                 val_unknown_scores, target=ACCURACY_TARGET)
    test_scores = model.predict_proba(X[test][:, cols])
    test_pred = model.classes_[test_scores.argmax(axis=1)]
    truth = labels[test]
    baseline = DummyClassifier(strategy="most_frequent").fit(X[train][:, cols], labels[train])
    baseline_pred = baseline.predict(X[test][:, cols])

    def metrics(y, pred):
        return {"accuracy": accuracy_score(y, pred),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0)}

    test_metrics = metrics(truth, test_pred)
    baseline_metrics = metrics(truth, baseline_pred)
    model_version = sha256(json.dumps(
        [identity, split_hash, audit_hash, type(model).__name__, model.get_params(), recipe,
         threshold, ACCURACY_TARGET],
        sort_keys=True,
    ).encode()).hexdigest()[:12]
    test_policy = selective_metrics(model, X[test][:, cols], truth, threshold, XT[:, cols])
    passed = (test_metrics["accuracy"] >= ACCURACY_TARGET
              and test_metrics["macro_f1"] > baseline_metrics["macro_f1"]
              and test_metrics["balanced_accuracy"] > baseline_metrics["balanced_accuracy"]
              and test_policy["coverage"] >= 0.1
              and test_policy["accepted_accuracy"] is not None
              and test_policy["accepted_accuracy"] >= ACCURACY_TARGET
              and test_policy["unknown_count"] > 0
              and test_policy["unknown_acceptance"] <= 0.35)
    bundle = {"schema": SCHEMA_VERSION, "model_version": model_version, "model": model,
              "recipe": recipe, "feature_names": [FEATURE_NAMES[i] for i in cols],
              "threshold": threshold, "packages": packages, "validated": passed,
              "common_names": COMMON_NAMES, "split_sha256": split_hash, "audit_sha256": audit_hash}
    sample_test = rng.choice(test, size=min(30, len(test)), replace=False)
    elapsed = np.array([predict_image(bundle, crops[i]["image"])["elapsed_ms"] for i in sample_test])
    by_size = np.array([min(crops[i]["width"], crops[i]["height"]) < 16 for i in test])
    evaluation = {
        "model_version": model_version, "recipe": recipe, "validated": passed,
        "feature_count": len(cols), "estimator": type(model).__name__, "accuracy_target": ACCURACY_TARGET,
        "inventory": inventory, "selected_development": best,
        "threshold": threshold, "packages": packages, "split_sha256": split_hash,
        "audit_sha256": audit_hash, "buffer_meters": BUFFER_METERS,
        "class_counts": {part: dict(Counter(labels[ix])) for part, ix in
                         (("train", train), ("validation", validation), ("test", test))},
        "coverage_by_class": {label: int(sum(coverage[label].values())) for label in labels_requested},
        "baseline_development": dummy, "ablations": ablations, "tuning": trials,
        "test": test_metrics | {"top_3_accuracy": (
            top_k_accuracy_score(truth, test_scores, k=3, labels=model.classes_)
            if len(model.classes_) > 3 else 1.0)},
        "baseline_test": baseline_metrics,
        "per_species": classification_report(truth, test_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, test_pred, labels=model.classes_).tolist(),
        "class_order": model.classes_.tolist(),
        "test_size_breakdown": {
            name: {"count": int(mask.sum()), "accuracy": accuracy_score(truth[mask], test_pred[mask])}
            for name, mask in (("short_edge_below_16", by_size), ("short_edge_at_least_16", ~by_size))
            if mask.any()},
        "test_region_breakdown": {
            str(region): {"count": int(mask.sum()),
                          "accuracy": accuracy_score(truth[mask], test_pred[mask])}
            for region in np.unique(groups[test]) if (mask := groups[test] == region).any()},
        "validation_policy": selective_metrics(
            model, X[validation][:, cols], labels[validation], threshold, XV[:, cols]),
        "test_policy": test_policy,
        "warm_inference_ms": {"count": len(elapsed), "p50": float(np.quantile(elapsed, .5)),
                              "p95": float(np.quantile(elapsed, .95))},
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    run_dir = args.results / model_version
    run_dir.mkdir(exist_ok=True)
    temporary = args.model.with_suffix(".tmp")
    joblib.dump(bundle, temporary, compress=3)
    evaluation["model_bytes"] = temporary.stat().st_size
    evaluation["model_sha256"] = sha256(temporary.read_bytes()).hexdigest()
    for name, payload in (("splits", scope), ("evaluation", evaluation)):
        (run_dir / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame({
        "pixel_id": [crops[i]["pixel_id"] for i in test],
        "reference": truth, "prediction": test_pred, "score": test_scores.max(axis=1),
        "accepted": test_scores.max(axis=1) >= threshold,
    }).to_parquet(run_dir / "test_predictions.parquet", index=False)
    temporary.replace(args.model)
    print(json.dumps({"model": str(args.model), "evaluation": str(run_dir / "evaluation.json"),
                      "test": evaluation["test"], "test_policy": test_policy, "validated": passed}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "results/full_audit.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models/predictor_164.joblib")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--species", nargs="+", default=list(COMMON_NAMES))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--dev-limit", type=int, default=2500)
    parser.add_argument("--min-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--compare-estimators", action="store_true")
    args = parser.parse_args()
    if args.trees < 1 or args.dev_limit < 1 or args.min_class < 1 or not 0 <= args.trials <= 108:
        parser.error("Require positive trees, development limit, and minimum class, and 0–108 trials.")
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
