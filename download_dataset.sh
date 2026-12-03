#!/usr/bin/env bash
set -euo pipefail

dataset_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset_name="agroforestry-tree-species-identification-india"
source_uri="s3://planet/${dataset_name}"
destination="${dataset_root}/data/${dataset_name}"
aws_options=(--endpoint-url https://data.source.coop --no-sign-request)

if ! command -v aws >/dev/null 2>&1; then
  printf 'AWS CLI is required. Install AWS CLI v2, then rerun this script.\n' >&2
  exit 1
fi

mkdir -p "${destination}"
if [[ "${1:-}" == "--rgb-only" && "$#" == 1 ]]; then
  manifest="manifest/planet_aoi_manifest_publication_23156_20260505.csv"
  printf 'Downloading SkySat RGB crops and tree metadata to %s\n' "${destination}"
  aws s3 sync "${source_uri}/skysat_crops/" "${destination}/skysat_crops/" "${aws_options[@]}"
  for key in tree_metadata.csv "${manifest}"; do
    if [[ ! -s "${destination}/${key}" ]]; then
      mkdir -p "${destination}/$(dirname "${key}")"
      aws s3 cp "${source_uri}/${key}" "${destination}/${key}" "${aws_options[@]}"
    fi
  done
  printf '\nDownload complete. Run python3 src/explore_dataset.py --full to verify the images.\n'
  exit 0
fi

if (( $# != 0 )); then
  printf 'Usage: bash download_dataset.sh [--rgb-only]\n' >&2
  exit 2
fi

printf 'Downloading dataset to %s\n' "${destination}"
aws s3 sync "${source_uri}" "${destination}" "${aws_options[@]}"

printf '\nDownload complete. Local dataset size:\n'
du -sh "${destination}"
