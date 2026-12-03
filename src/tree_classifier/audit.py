"""Build a manifest-backed index from local files without modifying the release."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "data/agroforestry-tree-species-identification-india"
AOI = "planet_aoi_manifest_publication_23156_20260505.csv"
PUBLICATION = "publication_manifest_23156.csv"


def read_csv(path, key):
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = {}
        for row in csv.DictReader(source):
            value = row[key].strip()
            if not value or value in records:
                raise ValueError(f"Blank or duplicate {key} in {path.name}")
            records[value] = row
        return records


def normalize(label):
    return " ".join(label.split()).casefold()


@dataclass
class Crop:
    pixel_id: str
    tree_id: str
    image: str
    publication_label: str
    label: str
    label_source: str
    region: str
    latitude: float | None
    longitude: float | None
    bbox: tuple | None = None
    location_id: str = ""
    legacy_label: str = ""
    legacy_status: str = ""
    legacy_prediction: str = ""
    legacy_species_all: str = ""
    width: int = 0
    height: int = 0
    digest: str = ""
    reason: str = ""
    reviewed: bool = False


def coordinate(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def inspect(crop, path):
    try:
        with Image.open(path) as image:
            if image.format != "JPEG" or image.mode != "RGB":
                return "not_rgb_jpeg"
            if image.width * image.height > 4_000_000:
                return "oversized_image"
            image.load()
            crop.width, crop.height = image.size
        crop.digest = sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        return "decode_failed"
    if min(crop.width, crop.height) < 3:
        return "too_small"
    if not crop.label or not crop.region or crop.latitude is None or crop.longitude is None:
        return "missing_target_or_geography"
    if not -90 <= crop.latitude <= 90 or not -180 <= crop.longitude <= 180:
        return "invalid_coordinates"
    if crop.legacy_status.casefold().strip() in {"no_tree", "unlabeled"}:
        return "legacy_status_requires_review"
    if crop.legacy_label and normalize(crop.legacy_label) != crop.label:
        return "legacy_label_requires_review"
    return ""


def audit(release, pilot=False, reviews=None):
    aoi = read_csv(release / "manifest" / AOI, "pixel_id")
    publication = read_csv(release / "manifest" / PUBLICATION, "pixel_id")
    if aoi.keys() != publication.keys():
        raise ValueError("Publication and AOI manifest have different pixel IDs.")
    base = release / "sample_100" if pilot else release
    separate_pilot = release.parent / "pilot"
    if pilot and not (base / "metadata/sample_100_manifest.csv").is_file():
        base = separate_pilot
    metadata_path = (
        base / "metadata/sample_100_tree_metadata.csv" if pilot else base / "tree_metadata.csv"
    )
    metadata = read_csv(metadata_path, "tree_id") if metadata_path.is_file() else {}
    if pilot:
        expected = read_csv(base / "metadata/sample_100_manifest.csv", "pixel_id")
        if not expected.keys() <= publication.keys():
            raise ValueError("Pilot contains IDs absent from the publication manifest.")
    else:
        expected = publication
    image_dir = base / "skysat_crops"
    local_images = {f.name for f in image_dir.glob("*.jpg") if f.is_file()}
    expected_images = {f"{pixel_id}_0.jpg" for pixel_id in expected}
    records = []
    duplicates = defaultdict(list)
    disagreements = 0
    blank_legacy_labels = 0
    reviews = reviews or {}
    if not reviews.keys() <= publication.keys():
        raise ValueError("Reviewed-label CSV contains IDs absent from the publication manifest.")
    for pixel_id in sorted(expected):
        name = f"{pixel_id}_0.jpg"
        if name not in local_images:
            continue
        geo, target = aoi[pixel_id], publication[pixel_id]
        tree_id = target["tree_id"]
        label = normalize(target["species_name"])
        if tree_id != geo["tree_id"] or label != normalize(geo["species_name"]):
            raise ValueError(f"Publication and AOI label or tree disagree for {pixel_id}.")
        legacy = metadata.get(tree_id, {})
        if legacy.get("pixel_id") not in (None, "", pixel_id):
            raise ValueError(f"Metadata pixel ID disagrees for tree {tree_id}.")
        bbox = tuple(coordinate(geo[key]) for key in
                     ("bbox_west", "bbox_south", "bbox_east", "bbox_north"))
        crop = Crop(
            pixel_id, tree_id, str(image_dir / name), target["species_name"], label,
            target["label_source"], geo["region"].strip(),
            coordinate(geo["tree_lat"]), coordinate(geo["tree_lon"]),
            bbox if None not in bbox else None, legacy.get("location_id", ""),
            legacy.get("species_label", ""), legacy.get("label_status", ""),
            legacy.get("tree_species_prediction", ""), legacy.get("species_all", ""),
        )
        disagreements += bool(crop.legacy_label and normalize(crop.legacy_label) != label)
        blank_legacy_labels += bool(legacy and not normalize(crop.legacy_label))
        if review := reviews.get(pixel_id):
            crop.label = normalize(review["label"])
            if not crop.label:
                raise ValueError(f"Blank reviewed label for {pixel_id}.")
            crop.reviewed = True
        crop.reason = inspect(crop, image_dir / name)
        if crop.reviewed and crop.reason in {"legacy_status_requires_review", "legacy_label_requires_review"}:
            crop.reason = ""
        if not crop.reason and not legacy:
            crop.reason = "missing_metadata"
        if crop.digest:
            duplicates[crop.digest].append(crop)
        records.append(crop)
    for group in duplicates.values():
        if len({crop.label for crop in group}) > 1:
            for crop in group:
                crop.reason = "duplicate_image_conflicting_labels"

    eligible = [crop for crop in records if not crop.reason]
    short_edges = [min(c.width, c.height) for c in records if c.width and c.height]
    return {
        "scope": "pilot" if pilot else "full",
        "expected": len(expected),
        "present": len(local_images & expected_images),
        "missing": sorted(expected_images - local_images),
        "extra": sorted(local_images - expected_images),
        "metadata_present": metadata_path.is_file(),
        "metadata_rows": len(metadata),
        "legacy_disagreements": disagreements,
        "blank_legacy_labels": blank_legacy_labels,
        "reviewed_labels": sum(c.pixel_id in reviews for c in records),
        "exclusions": dict(Counter(c.reason for c in records if c.reason)),
        "eligible": len(eligible),
        "eligible_labels": dict(Counter(c.label for c in eligible).most_common()),
        "eligible_regions": len({c.region for c in eligible}),
        "short_edge": {"min": min(short_edges), "max": max(short_edges),
                       "below_16": sum(edge < 16 for edge in short_edges)} if short_edges else None,
        "crops": [asdict(crop) for crop in records],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--reviewed-labels", type=Path,
                        help="Optional CSV of reviewed pixel_id,label decisions.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reviews = read_csv(args.reviewed_labels, "pixel_id") if args.reviewed_labels else None
    report = audit(args.release.resolve(), args.pilot, reviews)
    output = args.output or ROOT / "results" / f"{report['scope']}_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    summary = {k: v for k, v in report.items() if k not in {"crops", "missing", "eligible_labels"}}
    print(json.dumps({**summary, "missing": len(report["missing"])}, indent=2))
    print(output)


if __name__ == "__main__":
    main()
