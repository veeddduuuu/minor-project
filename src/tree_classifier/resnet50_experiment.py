"""Train and evaluate a ResNet-50 on the original geographic cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from .audit import ROOT
from .features import decode

REFERENCE = ROOT / "results/77fe202ea07f"
OUT = ROOT / "results/resnet50"
SEED = 42
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
INPUT_PX = 96
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXPERIMENTS = {
    "linear_regularized": (0.03, False),
    "linear_moderate": (0.3, False),
    "last_block_finetuned": (0.03, True),
}


def prepare_image(row):
    source = Path(row["image"]).read_bytes()
    if sha256(source).hexdigest() != row["digest"]:
        raise ValueError(f"Crop changed after audit: {row['pixel_id']}")
    rgb = decode(BytesIO(source))
    image = Image.fromarray(rgb)
    size = tuple(max(1, round(n * INPUT_PX / max(image.size))) for n in image.size)
    scaled = np.asarray(image.resize(size, Image.Resampling.BILINEAR))
    vertical, horizontal = INPUT_PX - size[1], INPUT_PX - size[0]
    rgb = np.pad(scaled, ((vertical // 2, ceil(vertical / 2)),
                          (horizontal // 2, ceil(horizontal / 2)), (0, 0)), mode="edge")
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def prefix(model):
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1,
                         model.layer2, model.layer3, *list(model.layer4.children())[:-1])


def maps_tensor(maps):
    # Gather from the memory-mapped cache into a writable, contiguous float32 batch.
    return torch.from_numpy(np.array(maps, dtype=np.float32)).contiguous(memory_format=torch.channels_last)


def extract_cached(part, ids, audit, trunk, last_block, batch_size):
    """Cache fixed features plus the input to the final trainable block."""
    key = sha256(json.dumps([WEIGHTS.name, INPUT_PX, torch.__version__,
                             sha256(Path(__file__).read_bytes()).hexdigest(),
                             [(k, audit[k]["digest"]) for k in ids]]).encode()).hexdigest()[:16]
    maps_path = OUT / f"{part}_{key}_maps.npy"
    embeddings_path = OUT / f"{part}_{key}_embeddings.npy"
    if not (maps_path.is_file() and embeddings_path.is_file()):
        maps_tmp, embedding_tmp = maps_path.with_suffix(".part"), embeddings_path.with_suffix(".part")
        maps = embeddings = None
        with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                keys = ids[start:start + batch_size]
                images = maps_tensor(np.stack(list(pool.map(prepare_image, (audit[k] for k in keys)))))
                activations = trunk(images)
                block_input = activations.cpu().numpy()
                encoded = last_block(activations).mean(dim=(2, 3)).cpu().numpy()
                if maps is None:
                    maps = np.lib.format.open_memmap(maps_tmp, mode="w+", dtype=np.float32,
                                                     shape=(len(ids), *block_input.shape[1:]))
                    embeddings = np.lib.format.open_memmap(embedding_tmp, mode="w+", dtype=np.float32,
                                                           shape=(len(ids), encoded.shape[1]))
                end = start + len(keys)
                maps[start:end] = block_input
                embeddings[start:end] = encoded
                if start == 0 or end == len(ids) or (start // batch_size) % 20 == 19:
                    print(f"{part}: extracted {end}/{len(ids)}", flush=True)
        maps.flush()
        embeddings.flush()
        del maps, embeddings
        maps_tmp.replace(maps_path)
        embedding_tmp.replace(embeddings_path)
    return np.load(maps_path, mmap_mode="r"), np.load(embeddings_path, mmap_mode="r")


def output_head(train, labels, C):
    transform = StandardScaler().fit(train)
    probe = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
    probe.fit(transform.transform(train), labels)
    assert np.array_equal(probe.classes_, np.arange(len(probe.classes_)))
    head = nn.Linear(train.shape[1], len(probe.classes_))
    weights = probe.coef_ / transform.scale_[None, :]
    offset = probe.intercept_ - weights @ transform.mean_
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(weights))
        head.bias.copy_(torch.from_numpy(offset))
    return head


def fit_model(name, block, cached, labels, indices, epochs, batch_size):
    C, finetune = EXPERIMENTS[name]
    maps, embeddings = cached
    head = output_head(embeddings[indices], labels, C)
    last = deepcopy(block).eval()
    model = nn.Sequential(last, nn.AdaptiveAvgPool2d(1), nn.Flatten(1), head)
    if not finetune:
        return model.eval()
    torch.manual_seed(SEED)
    # Keep batch-normalization in evaluation mode for the small, geographically mixed batches.
    for module in last.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in last.parameters() if p.requires_grad], "lr": 3e-5},
         {"params": head.parameters(), "lr": 1e-4}], weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    for epoch in range(epochs):
        total = 0
        order = rng.permutation(len(indices))
        for start in range(0, len(indices), batch_size):
            selector = order[start:start + batch_size]
            x = maps_tensor(maps[indices[selector]])
            y = torch.from_numpy(labels[selector])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(selector)
        print(f"Fine-tuned final residual block, epoch {epoch + 1}/{epochs}: loss {total / len(indices):.4f}", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, name, cache, indices, batch_size):
    maps, embeddings = cache
    logits = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        if EXPERIMENTS[name][1]:
            logits.append(model(maps_tensor(maps[batch])).numpy())
        else:
            x = torch.from_numpy(np.array(embeddings[batch], copy=True))
            logits.append(model[-1](x).numpy())
    return np.concatenate(logits).argmax(axis=1)


def metrics(truth, predictions, classes, short_edge):
    result = {
        "accuracy": accuracy_score(truth, predictions),
        "balanced_accuracy": balanced_accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, average="macro", zero_division=0),
        "recall": dict(zip(classes, recall_score(truth, predictions, labels=np.arange(len(classes)),
                                               average=None, zero_division=0))),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=np.arange(len(classes))).tolist(),
        "n": len(truth),
    }
    result["crop_size"] = {
        label: {"n": int(mask.sum()), "accuracy": accuracy_score(truth[mask], predictions[mask])}
        for label, mask in (("under_16px", short_edge < 16), ("16px_and_up", short_edge >= 16))
        if mask.any()
    }
    return result


def write_report(report):
    tmp = OUT / "evaluation.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(OUT / "evaluation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--probe-only", action="store_true", help="Skip final residual block fine-tuning")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.epochs) < 1:
        parser.error("threads, batch size, and epochs must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    reference = json.loads((REFERENCE / "evaluation.json").read_text())
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    parts = {name: pd.DataFrame(scope[name]).set_index("pixel_id") for name in ("train", "validation", "test")}
    train = parts["train"]
    assert all(rows.index.is_unique for rows in parts.values())
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert parts[a].index.intersection(parts[b].index).empty
        assert not set(parts[a]["group"]) & set(parts[b]["group"])
    audit = {r["pixel_id"]: r for r in json.loads((ROOT / "results/full_audit.json").read_text())["crops"]}
    classes = np.array(sorted(train["label"].unique()))
    for part in parts.values():
        assert set(part["label"]) == set(classes)
    report = {"architecture": "torchvision ResNet-50", "pretraining": WEIGHTS.name, "reference": REFERENCE.name,
              "input_px": INPUT_PX, "classes": classes.tolist(), "development": {}, "epochs": args.epochs,
              "retrospective_test": True, "part_sizes": {name: len(p) for name, p in parts.items()},
              "handcrafted_reference_test": reference["test"]}
    model = resnet50(weights=WEIGHTS).eval().to(memory_format=torch.channels_last)
    trunk = prefix(model).eval()
    block = model.layer4[-1]
    batch = args.batch_size
    cache = extract_cached("train", train.index.tolist(), audit, trunk, block, batch)

    def label_codes(rows):
        return np.searchsorted(classes, rows["label"].to_numpy()).astype(np.int64)

    def short_edges(ids):
        return np.array([min(audit[k]["width"], audit[k]["height"]) for k in ids])

    for name, (_, finetune) in EXPERIMENTS.items():
        if finetune and args.probe_only:
            continue
        folds = []
        for fold in scope["folds"]:
            fit, check = train.loc[fold["fit"]], train.loc[fold["check"]]
            assert not set(fit["group"]) & set(check["group"])
            fitted = fit_model(name, block, cache, label_codes(fit), train.index.get_indexer(fit.index),
                               args.epochs, batch)
            predicted = predict(fitted, name, cache, train.index.get_indexer(check.index), batch)
            folds.append(metrics(label_codes(check), predicted, classes, short_edges(check.index)))
            print(name, "fold", len(folds), "accuracy", round(folds[-1]["accuracy"], 5), flush=True)
        report["development"][name] = {"folds": folds, "mean_accuracy": np.mean([f["accuracy"] for f in folds]),
                                       "mean_macro_f1": np.mean([f["macro_f1"] for f in folds])}
        write_report(report)
    dev = report["development"]
    winner = max(dev, key=lambda n: (dev[n]["mean_accuracy"], dev[n]["mean_macro_f1"]))
    report["selected"] = winner
    write_report(report)
    print(f"Selected {winner} using geographic development accuracy", flush=True)
    fitted = fit_model(winner, block, cache, label_codes(train), np.arange(len(train)), args.epochs, batch)
    for part in ("validation", "test"):
        rows = parts[part]
        evaluation_cache = extract_cached(part, rows.index.tolist(), audit, trunk, block, batch)
        prediction = predict(fitted, winner, evaluation_cache, np.arange(len(rows)), batch)
        report[part] = metrics(label_codes(rows), prediction, classes, short_edges(rows.index))
        pd.DataFrame({"pixel_id": rows.index, "reference": rows["label"].to_numpy(),
                      "prediction": classes[prediction], "group": rows["group"].to_numpy(),
                      "short_edge": short_edges(rows.index)}).to_csv(OUT / f"{part}_predictions.csv", index=False)
        write_report(report)
        print(part, "accuracy", report[part]["accuracy"], flush=True)
    model.layer4[-1] = fitted[0]
    model.fc = fitted[-1]
    checkpoint = OUT / "resnet50.pt"
    torch.save({"state_dict": model.state_dict(), "classes": classes.tolist(), "input_px": INPUT_PX,
                "pretraining": WEIGHTS.name, "selection": winner}, checkpoint.with_suffix(".tmp"))
    checkpoint.with_suffix(".tmp").replace(checkpoint)
    report["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
    write_report(report)


if __name__ == "__main__":
    main()
