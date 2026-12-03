"""Group by region, crop proximity, and known duplicate identities."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

BUFFER_METERS = 50


def geographic_groups(crops, buffer_meters=BUFFER_METERS):
    if not crops:
        return np.array([], dtype=str)
    regions = {crop["region"]: crop["region"] for crop in crops}

    def root(region):
        while regions[region] != region:
            regions[region] = regions[regions[region]]
            region = regions[region]
        return region

    def merge(left, right):
        left, right = sorted((root(left), root(right)))
        regions[right] = left

    identities = {}
    for crop in crops:
        for field in ("tree_id", "digest", "location_id"):
            if value := crop.get(field):
                key = (field, value)
                prior = identities.setdefault(key, crop["region"])
                merge(prior, crop["region"])

    radius = 6_371_000
    lat, lon = np.radians([(c["latitude"], c["longitude"]) for c in crops]).T
    xyz = radius * np.column_stack((np.cos(lat) * np.cos(lon),
                                    np.cos(lat) * np.sin(lon), np.sin(lat)))
    for left, right in cKDTree(xyz).query_pairs(buffer_meters, output_type="ndarray"):
        merge(crops[left]["region"], crops[right]["region"])

    footprints = sorted((*crop["bbox"], crop["region"]) for crop in crops if crop.get("bbox"))
    active = []
    for west, south, east, north, region in footprints:
        if west > east or south > north:
            raise ValueError("Invalid crop bounding box.")
        active = [box for box in active if box[2] >= west]
        for _, lower, _, upper, other_region in active:
            if south <= upper and lower <= north:
                merge(region, other_region)
        active.append((west, south, east, north, region))
    return np.array([root(crop["region"]) for crop in crops])


def select_splits(labels, groups, seed=42, minimum=20):
    """Freeze two disjoint holdouts using only target/group coverage."""
    classes = set(labels)
    if len(set(groups)) < 5:
        raise ValueError("Need at least five independent geographic groups.")

    def well_supported(indices):
        counts = Counter(labels[indices])
        return all(counts[label] >= minimum for label in classes)

    def candidates(indices, fraction, offset):
        subset_groups = groups[indices]
        if len(set(subset_groups)) < 4:
            return []
        search = GroupShuffleSplit(n_splits=96, test_size=fraction, random_state=seed + offset)
        results = []
        seen = set()
        for keep, hold in search.split(indices, groups=subset_groups):
            keep, hold = indices[keep], indices[hold]
            key = frozenset(groups[hold])
            if key not in seen and well_supported(hold):
                seen.add(key)
                results.append((keep, hold))
        return sorted(results, key=lambda pair: abs(len(pair[1]) / len(indices) - fraction))

    all_indices = np.arange(len(labels))
    for remainder, test in candidates(all_indices, 0.2, 0):
        for train, validation in candidates(remainder, 0.2, 1):
            if len(set(groups[train])) < 3:
                continue
            folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                         .split(train, labels[train], groups[train]))
            if not all(set(labels[train[a]]) == set(labels[train[b]]) == classes for a, b in folds):
                continue
            for left, right in combinations((train, validation, test), 2):
                if set(groups[left]) & set(groups[right]):
                    raise RuntimeError("Geographic leakage in assigned split.")
            return train, validation, test, [(train[a], train[b]) for a, b in folds]
    raise ValueError("No group-disjoint split with adequate class coverage. Review class scope.")
