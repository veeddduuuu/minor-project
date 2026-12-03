"""Convert confirmed field reviews to a training-only audit override file."""

import argparse
import csv
import json
from pathlib import Path

from .annotation_experiment import REFERENCE
from .audit import normalize
from .field_match import TAXA


def approved_labels(input_path, scope):
    training_ids = {row["pixel_id"] for row in scope["train"]}
    held_out_ids = {row["pixel_id"] for part in ("validation", "test") for row in scope[part]}
    if training_ids & held_out_ids:
        raise ValueError("Reference split contains repeated trees")
    labels = {}
    with input_path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            confirmation = normalize(row["tree_identity_confirmed"])
            if confirmation != "yes":
                continue
            pixel_id = row["pixel_id"].strip()
            name = normalize(row["verified_scientific_name"])
            if pixel_id not in training_ids:
                raise ValueError(f"{pixel_id} is outside the frozen training cohort")
            if name not in {normalize(taxon) for taxon in TAXA}:
                raise ValueError(f"Unsupported or missing verified species for {pixel_id}")
            if not row["reviewer"].strip() or not row["evidence_source"].strip():
                raise ValueError(f"Reviewer and evidence reference are required for {pixel_id}")
            if pixel_id in labels and labels[pixel_id] != name:
                raise ValueError(f"Conflicting confirmed labels for {pixel_id}")
            labels[pixel_id] = name
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scope = json.loads((REFERENCE / "splits.json").read_text())["known"]
    labels = approved_labels(args.review, scope)
    temp = args.output.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("pixel_id", "label"))
        writer.writerows(sorted(labels.items()))
    temp.replace(args.output)
    print(f"{len(labels)} confirmed training labels exported")


if __name__ == "__main__":
    main()
