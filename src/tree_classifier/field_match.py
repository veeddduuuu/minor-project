"""Screen public GBIF observations for aerial crown review.

A spatial hit is a review candidate. The workflow cannot establish botanical
identity or automatically admit a match to training.
"""

import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from .audit import ROOT

API = "https://api.gbif.org/v1"
DATA = ROOT / "data/field_references"
OUT = ROOT / "results/field_match"
TAXA = ("Azadirachta indica", "Vachellia nilotica", "Cocos nucifera",
        "Prosopis cineraria", "Pongamia pinnata")
RADIUS_M = 6371008.8
PAGE_SIZE = 300
MAX_PAGES_PER_SPECIES = 3


def get_json(path, params):
    response = requests.get(f"{API}/{path}", params=params, timeout=(8, 35))
    response.raise_for_status()
    return response.json()


def fetch_species(taxon):
    match = get_json("species/match", {"name": taxon, "rank": "SPECIES"})
    if match.get("matchType") != "EXACT":
        raise ValueError(f"GBIF did not resolve {taxon} exactly")
    key = match.get("acceptedUsageKey") or match["usageKey"]
    query = {"taxonKey": key, "country": "IN", "hasCoordinate": "true",
             "hasGeospatialIssue": "false", "coordinateUncertaintyInMeters": "0,10"}
    count = get_json("occurrence/search", query | {"limit": 0})["count"]
    offsets = range(0, min(count, PAGE_SIZE * MAX_PAGES_PER_SPECIES), PAGE_SIZE)
    results = []
    for offset in offsets:
        page = get_json("occurrence/search", query | {"offset": offset, "limit": PAGE_SIZE})
        for record in page["results"]:
            if (record.get("taxonRank") not in ("SPECIES", "SUBSPECIES", "VARIETY", "FORM")
                    or record.get("basisOfRecord") != "HUMAN_OBSERVATION"
                    or record.get("occurrenceStatus") not in ("PRESENT", "DETECTED")
                    or not record.get("decimalLatitude") or not record.get("decimalLongitude")
                    or not 0 < (record.get("coordinateUncertaintyInMeters") or 0) <= 10):
                continue
            fields = ("key", "datasetKey", "decimalLatitude", "decimalLongitude",
                      "coordinateUncertaintyInMeters", "eventDate", "basisOfRecord", "license")
            results.append({field: record.get(field) for field in fields}
                           | {"species": taxon.casefold(), "media_count": len(record.get("media", []))})
    print(f"{taxon}: {len(results)} eligible records from up to {min(count, PAGE_SIZE * MAX_PAGES_PER_SPECIES)} queried",
          flush=True)
    return {"species": taxon.casefold(), "taxon_key": key, "api_count": count,
            "pagination_cap": PAGE_SIZE * MAX_PAGES_PER_SPECIES, "records": results}


def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return RADIUS_M * np.column_stack((np.cos(lat) * np.cos(lon),
                                       np.cos(lat) * np.sin(lon), np.sin(lat)))


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def match(records):
    audit = json.loads((ROOT / "results/full_audit.json").read_text())["crops"]
    trees = [r for r in audit if r["latitude"] is not None and r["longitude"] is not None and r["bbox"]]
    positions = xyz(np.array([t["latitude"] for t in trees]), np.array([t["longitude"] for t in trees]))
    index = cKDTree(positions)
    lat = np.array([r["decimalLatitude"] for r in records])
    lon = np.array([r["decimalLongitude"] for r in records])
    points = xyz(lat, lon)
    existing = []
    for r, point in zip(records, points):
        indices = index.query_ball_point(point, r["coordinateUncertaintyInMeters"] + 2.0)
        for i in indices:
            tree = trees[i]
            west, south, east, north = tree["bbox"]
            if not (west <= r["decimalLongitude"] <= east and south <= r["decimalLatitude"] <= north):
                continue
            existing.append({**r, "pixel_id": tree["pixel_id"], "planet_species": tree["label"],
                             "distance_m": round(float(np.linalg.norm(point-positions[i])), 2),
                             "nearby_planet_trees": len(indices), "audit_status": tree["reason"],
                             "tree_identity_confirmed": "", "verified_scientific_name": "",
                             "reviewer": "", "evidence_source": ""})
    chips = pd.read_parquet(ROOT / "results/annotation_review/chips.parquet", columns=["id", "bbox", "gsd"])
    overlaps = []
    for chip in chips.itertuples():
        box = chip.bbox
        inside = (lat >= box["ymin"]) & (lat <= box["ymax"]) & (lon >= box["xmin"]) & (lon <= box["xmax"])
        for i in np.flatnonzero(inside):
            overlaps.append({**records[i], "chip": chip.id, "gsd": chip.gsd,
                             "tree_identity_confirmed": "", "verified_scientific_name": "",
                             "reviewer": "", "evidence_source": ""})
    return existing, overlaps


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = DATA / "india_gbif_precise_v2.json"
    if snapshot.is_file():
        sources = json.loads(snapshot.read_text())
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            sources = list(pool.map(fetch_species, TAXA))
        tmp = snapshot.with_suffix(".tmp")
        tmp.write_text(json.dumps(sources, indent=2) + "\n")
        tmp.replace(snapshot)
    records = list({r["key"]: r for group in sources for r in group["records"]}.values())
    if not records:
        raise ValueError("The GBIF query returned no usable coordinates")
    existing, overlaps = match(records)
    fields = ["key", "datasetKey", "species", "decimalLatitude", "decimalLongitude",
              "coordinateUncertaintyInMeters", "eventDate", "basisOfRecord", "license", "media_count"]
    review = ["tree_identity_confirmed", "verified_scientific_name", "reviewer", "evidence_source"]
    write_csv(OUT / "existing_crown_candidates.csv", existing, fields + [
        "pixel_id", "planet_species", "distance_m", "nearby_planet_trees", "audit_status"] + review)
    write_csv(OUT / "imagery_footprint_candidates.csv", overlaps, fields + ["chip", "gsd"] + review)
    report = {
        "sources": [{k: v for k, v in group.items() if k != "records"} for group in sources],
        "observations_screened": len(records),
        "observation_species": dict(Counter(r["species"] for r in records)),
        "existing_crown_hits": len(existing),
        "chip_footprint_hits": len(overlaps),
        "chip_observations_by_species": dict(Counter(
            {r["key"]: r["species"] for r in overlaps}.values())),
        "training_records_admitted": 0,
        "interpretation": "Coordinate overlap only. A reviewer must confirm the same individual crown.",
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
