"""Inspect Planet's RGB tree-crown dataset before any training."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data" / "agroforestry-tree-species-identification-india"
PILOT = ROOT / "data" / "pilot"
MANIFEST = "manifest/planet_aoi_manifest_publication_23156_20260505.csv"
KEY_FIELDS = {"tree_id", "pixel_id", "species_name", "region"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return reader.fieldnames or [], list(reader)


def describe_csv(path):
    if not path.is_file():
        print(f"Pending: {path.relative_to(ROOT)}")
        return
    columns, rows = read_csv(path)
    print(f"\n{path.name}: {len(rows):,} rows, {len(columns)} columns")
    print("Columns:", ", ".join(columns))
    missing = Counter(
        column for row in rows for column in columns if not (row.get(column) or "").strip()
    )
    print("Most missing:", ", ".join(f"{k}={v:,}" for k, v in missing.most_common(5)) or "none")


def summarize_catalog(rows):
    raw_labels = set()
    variants = defaultdict(Counter)
    regions = defaultdict(set)
    tree_ids = Counter(row["tree_id"] for row in rows)
    pixel_ids = Counter(row["pixel_id"] for row in rows)
    print(f"\nRelease: {len(rows):,} rows")
    for column, ids in (("tree_id", tree_ids), ("pixel_id", pixel_ids)):
        print(f"{column}: {len(ids) - int('' in ids):,} unique non-empty, "
              f"{sum(n > 1 for key, n in ids.items() if key):,} repeated IDs, "
              f"{ids['']:,} blank")
    for row in rows:
        label = row["species_name"]
        key = " ".join(label.split()).casefold()
        if key:
            raw_labels.add(label)
            variants[key][label] += 1
            if row["region"].strip():
                regions[key].add(row["region"].strip())
    all_regions = {row["region"].strip() for row in rows if row["region"].strip()}
    print(f"Species labels: {len(raw_labels)} raw, {len(variants)} after case/whitespace grouping")
    print(f"Regions: {len(all_regions)}")
    print("Most frequent label groups (trees, distinct regions):")
    for key in sorted(variants, key=lambda value: (-variants[value].total(), value))[:15]:
        spellings = variants[key]
        label = spellings.most_common(1)[0][0]
        print(f"  {label}: {spellings.total():,} trees, {len(regions[key])} regions")
        if len(spellings) > 1:
            print("    Source spellings:", ", ".join(f"{name!r} ({count:,})"
                                                     for name, count in spellings.items()))


def make_preview(previews, output, Image, ImageDraw):
    columns = 3
    width, height = 250, 230
    sheet = Image.new("RGB", (columns * width, math.ceil(len(previews) / columns) * height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (image, species, dimensions) in enumerate(previews):
        x = index % columns * width
        y = index // columns * height
        # Enlarge small crops for viewing while retaining the original size in the caption.
        scale = 180 / max(image.size)
        preview_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(preview_size, Image.Resampling.NEAREST)
        sheet.paste(image, (x + (width - image.width) // 2, y + 8))
        draw.text((x + 10, y + 192), species, fill="black")
        draw.text((x + 10, y + 208), f"{dimensions[0]} × {dimensions[1]} px", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def jpeg_paths(directory):
    return sorted(path for path in directory.rglob("*")
                  if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"})


def inspect_images(image_dir, paths, rows, output):
    print(f"\nSkySat JPEGs: {len(paths):,} in {image_dir.relative_to(ROOT)}")
    if not paths:
        print("Image checks pending until JPEGs arrive.")
        return 0, 0, 0
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        raise SystemExit("Install Pillow with python -m pip install -r requirements.txt.") from None

    names = Counter(path.name for path in paths)
    expected = defaultdict(list)
    for row in rows:
        if row["pixel_id"]:
            expected[f"{row['pixel_id']}_0.jpg"].append(row)
    sizes = Counter()
    modes = Counter()
    failures = Counter()
    matches = Counter()
    confirmed_labels = Counter()
    confirmed_regions = set()
    previews = []
    preview_labels = set()
    for path in paths:
        candidates = expected.get(path.name, [])
        unique_match = len(candidates) == 1 and names[path.name] == 1
        matches["unique" if unique_match else "unmatched" if not candidates else "ambiguous"] += 1
        try:
            with Image.open(path) as image:
                image.load()
                if image.format != "JPEG":
                    failures["wrong format"] += 1
                    continue
                sizes[image.size] += 1
                modes[image.mode] += 1
                if not unique_match or not candidates[0]["species_name"].strip():
                    continue
                species = candidates[0]["species_name"]
                key = " ".join(species.split()).casefold()
                if image.mode != "RGB":
                    continue
                confirmed_labels[key] += 1
                if region := candidates[0]["region"].strip():
                    confirmed_regions.add(region)
                if len(previews) < 6 and key not in preview_labels:
                    previews.append((image.copy(), species, image.size))
                    preview_labels.add(key)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            failures["decode error"] += 1
            print(f"  Could not read {path.name}: {error}")

    print("Filename joins:", dict(matches))
    print("Image modes:", dict(modes))
    print("Common dimensions:", sizes.most_common(10))
    print("Read failures:", dict(failures))
    print(f"Joined RGB coverage: {len(confirmed_labels)} label groups, {len(confirmed_regions)} regions")
    print("Most frequent joined labels:", confirmed_labels.most_common(10))
    if previews:
        make_preview(previews, output, Image, ImageDraw)
        print(f"Preview: {output.relative_to(ROOT)}")
    return len(paths), len(paths) - sum(failures.values()), confirmed_labels.total()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Audit the full RGB directory instead of the pilot.")
    args = parser.parse_args()
    manifest = RELEASE / MANIFEST
    if not manifest.is_file():
        manifest = PILOT / "release" / MANIFEST
    if not manifest.is_file():
        parser.exit(1, "The release manifest is missing. Run bash download_pilot.sh first.\n")
    columns, rows = read_csv(manifest)
    if missing := KEY_FIELDS.difference(columns):
        parser.exit(1, f"Manifest missing required fields: {', '.join(sorted(missing))}\n")
    print("Release manifest columns:", ", ".join(columns))
    summarize_catalog(rows)
    metadata = RELEASE / "tree_metadata.csv"
    if not metadata.is_file() and (PILOT / "release" / metadata.name).is_file():
        metadata = PILOT / "release" / metadata.name
    describe_csv(metadata)

    if args.full:
        image_dir = RELEASE / "skysat_crops"
        inspect_images(image_dir, jpeg_paths(image_dir), rows, ROOT / "results/full_rgb_preview.png")
        return

    candidates = [PILOT, RELEASE / "sample_100"]
    image_dir, paths = max(
        ((pilot / "skysat_crops", jpeg_paths(pilot / "skysat_crops")) for pilot in candidates),
        key=lambda entry: len(entry[1]),
    )
    manifests = [pilot / "metadata/sample_100_manifest.csv" for pilot in candidates]
    describe_csv(next((path for path in manifests if path.is_file()), manifests[0]))
    files, readable, joined_rgb = inspect_images(
        image_dir, paths, rows, ROOT / "results/sample_images.png"
    )
    print(f"Pilot JPEGs readable: {readable}/100 ({files} files found)")
    print(f"Pilot RGB JPEGs with a unique labeled match: {joined_rgb}/100")


if __name__ == "__main__":
    main()
