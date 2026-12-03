#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset=agroforestry-tree-species-identification-india
release="$project/data/$dataset"
pilot="$project/data/pilot"
source="s3://planet/$dataset"
options=(--endpoint-url https://data.source.coop --no-sign-request --no-progress)
manifest=planet_aoi_manifest_publication_23156_20260505.csv

mkdir -p "$release/manifest" "$pilot/metadata" "$pilot/skysat_crops"

# Keep the pilot separate from the full-release sync.
aws s3 sync "$source/sample_100/skysat_crops/" "$pilot/skysat_crops/" "${options[@]}"
aws s3 sync "$source/sample_100/metadata/" "$pilot/metadata/" "${options[@]}"

# Use a separate directory for any metadata missing from the full release.
for key in tree_metadata.csv "manifest/$manifest"; do
  if [[ ! -s "$release/$key" && ! -s "$pilot/release/$key" ]]; then
    mkdir -p "$pilot/release/$(dirname "$key")"
    temp="$(mktemp "$pilot/release/$key.XXXXXX")"
    trap 'rm -f -- "$temp"' EXIT
    aws s3 cp "$source/$key" "$temp" "${options[@]}"
    mv -f -- "$temp" "$pilot/release/$key"
    trap - EXIT
  fi
done
