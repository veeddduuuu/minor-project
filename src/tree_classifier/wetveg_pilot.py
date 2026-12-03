"""Audit WetVeg Pongamia polygons and compare augmentation on Indian folds."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, recall_score

from .annotation_experiment import REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES, extract

ARCHIVE = ROOT / "data/wetveg2mm/WetVeg-2mm.zip"
OUT = ROOT / "results/wetveg_karanj"
GSDS = (0.25, 0.50)
SPECIES = "pongamia pinnata"
WETVEG_GSD = 0.002


def target_label(label):
    return " ".join(label.casefold().replace("_", " ").split()) in {
        "6", "pongamia", SPECIES, "millettia pinnata", "karanj"
    }


def candidates():
    """Use only polygons wholly inside a tile and preserve source IDs."""
    stats = Counter()
    labels = Counter()
    seen = set()
    rows = []
    previews = []
    features = {gsd: [] for gsd in GSDS}
    with ZipFile(ARCHIVE) as archive:
        images = {
            path.stem: name for name in archive.namelist()
            if (path := PurePosixPath(name)).suffix.casefold() in {".jpg", ".jpeg"}
            and any(part.casefold() == "jpegimages" for part in path.parts[:-1])
        }
        annotations = [
            name for name in archive.namelist()
            if (path := PurePosixPath(name)).suffix.casefold() == ".json"
            and any(part.casefold() == "json" for part in path.parts[:-1])
        ]
        if not images or not annotations:
            raise ValueError("Could not identify JPEGImages and LabelMe json files in the archive")
        for name in sorted(annotations):
            annotation = json.loads(archive.read(name))
            shapes = annotation.get("shapes", [])
            labels.update(shape["label"] for shape in shapes)
            targets = [(ordinal, shape) for ordinal, shape in enumerate(shapes)
                       if target_label(shape["label"])]
            if not targets:
                continue
            stats["annotated_target_chips"] += 1
            tile = PurePosixPath(name).stem
            image_name = images.get(tile)
            if not image_name:
                stats["missing_chip_image"] += 1
                continue
            with Image.open(BytesIO(archive.read(image_name))) as source:
                image = source.convert("RGB")
            for ordinal, shape in targets:
                stats["target_shapes"] += 1
                points = np.asarray(shape["points"], dtype=float)
                if (shape.get("shape_type", "polygon") != "polygon" or points.ndim != 2
                        or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all()):
                    stats["invalid_polygon"] += 1
                    continue
                lower, upper = points.min(axis=0), points.max(axis=0)
                if np.any(lower <= 1) or np.any(upper >= np.array(image.size) - 2):
                    stats["border_clipped"] += 1
                    continue
                box = (*np.floor(lower).astype(int), *np.ceil(upper).astype(int))
                crop = image.crop(box)
                if min(crop.size) < 3:
                    stats["undersized_native"] += 1
                    continue
                digest = sha256(str(crop.size).encode() + crop.tobytes()).hexdigest()
                if digest in seen:
                    stats["duplicate_pixels"] += 1
                    continue
                seen.add(digest)
                row = {"tile": tile, "polygon": ordinal, "crop_sha256": digest,
                       "width_px": crop.width, "height_px": crop.height}
                resized = {}
                for gsd in GSDS:
                    size = [int(n * WETVEG_GSD / gsd) for n in crop.size]
                    row[f"usable_{gsd}m"] = min(size) >= 3
                    if row[f"usable_{gsd}m"]:
                        version = crop.resize(size, Image.Resampling.BOX)
                        features[gsd].append(extract(np.asarray(version)))
                        resized[gsd] = version
                rows.append(row)
                if len(previews) < 12:
                    previews.append((f"{tile} / {ordinal}", crop, resized))

    audit = {"source": "https://zenodo.org/records/19849119",
             "annotations": len(annotations), "images": len(images), "label_counts": dict(labels),
             "screening": dict(stats), "interior_pixel_unique_polygons": len(rows),
             "scale_eligible_polygons": {str(gsd): len(values) for gsd, values in features.items()},
             "physical_tree_count_verified": False}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False)
    if previews:
        sheet = Image.new("RGB", (610, 24 + 105 * len(previews)), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 5), "Native crop          0.25 m/pixel         0.50 m/pixel         Source tile", fill="black")
        for i, (name, original, scaled) in enumerate(previews):
            y = 24 + 105 * i
            for j, view in enumerate((original, *(scaled.get(gsd) for gsd in GSDS))):
                x = 8 + 125 * j
                if view is None:
                    draw.text((x, y + 25), "Too small", fill="black")
                    continue
                size = tuple(max(1, round(n * 82 / max(view.size))) for n in view.size)
                sheet.paste(view.resize(size, Image.Resampling.NEAREST), (x, y))
            draw.text((385, y + 12), name, fill="black")
        sheet.save(OUT / "screening_preview.png")
    print(json.dumps(audit), flush=True)
    return features


def compare(features):
    """The outside imagery may enter training only. Score the original Indian development folds."""
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    params = json.loads((REFERENCE / "evaluation.json").read_text())["selected_development"]["params"]
    train = pd.DataFrame(scope["train"]).set_index("pixel_id")
    cache = pd.read_parquet(ROOT / "features/features_a6cad5ba8fabe67d4a4e.parquet").set_index("pixel_id")
    names = sorted(train["label"].unique())
    variants = {"planet_only": np.empty((0, len(FEATURE_NAMES)))}
    for gsd, vectors in features.items():
        if vectors:
            variants[f"wetveg_{gsd}m"] = np.stack(vectors)
    results = {}
    for name, added in variants.items():
        folds = []
        for fold in scope["folds"]:
            fit, check = fold["fit"], fold["check"]
            fit_rows, check_rows = train.loc[fit], train.loc[check]
            if set(fit_rows["group"]) & set(check_rows["group"]):
                raise ValueError("Development fold contains overlapping geographic groups")
            X = cache.loc[fit, FEATURE_NAMES].to_numpy()
            y = fit_rows["label"].to_numpy()
            model = ExtraTreesClassifier(**params)
            model.fit(np.concatenate((X, added)), np.r_[y, np.repeat(SPECIES, len(added))])
            prediction = model.predict(cache.loc[check, FEATURE_NAMES].to_numpy())
            reference = check_rows["label"].to_numpy()
            karanj = reference == SPECIES
            sites = {}
            for group in check_rows.loc[karanj, "group"].unique():
                mask = karanj & (check_rows["group"].to_numpy() == group)
                sites[group] = {"count": int(mask.sum()), "correct": int(np.sum(prediction[mask] == SPECIES))}
            folds.append({"accuracy": accuracy_score(reference, prediction),
                          "recall": dict(zip(names, recall_score(reference, prediction, labels=names,
                                                                average=None, zero_division=0))),
                          "karanj_by_group": sites})
        results[name] = {"added_per_training_fold": len(added), "folds": folds,
                         "mean_accuracy": float(np.mean([fold["accuracy"] for fold in folds])),
                         "mean_karanj_recall": float(np.mean([fold["recall"][SPECIES] for fold in folds]))}
        print(name, results[name]["mean_accuracy"], results[name]["mean_karanj_recall"], flush=True)
    report = {"cohort": "Frozen Indian development folds from 77fe202ea07f",
              "feature_count": len(FEATURE_NAMES), "variants": results}
    if len(variants) == 1:
        report["augmentation_blocker"] = "No screened polygon retained at least 3x3 pixels at either target scale"
    temporary = OUT / "comparison.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(OUT / "comparison.json")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    compare(candidates())
