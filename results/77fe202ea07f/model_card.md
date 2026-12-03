# Fixed 164-feature SkySat experiment

The model uses 57 RGB, 57 HSV, 40 GLCM, and 10 LBP features. Training compared 28 candidates using this complete feature set across Random Forest, Extra Trees, and histogram gradient boosting. Grouped development accuracy selected Extra Trees with 300 trees, a minimum of four samples per leaf, and half the columns available per split.

## Dataset accounting

All 23,156 release images were audited. The audit flagged 9,048 records: 4,028 without matching legacy metadata, 2,985 with identical image bytes and conflicting labels, 1,953 with conflicting legacy labels, 70 with legacy status conflicts, and 12 undersized crops. Exact deduplication then removed 891 eligible copies. Another 4,140 unique records belonged to labels outside the five target species. The five-class cohort contains 9,077 images, split into 5,828 for training, 1,442 for validation, and 1,807 for testing. Some out-of-scope labels were sampled separately to check how the uncertainty rule handles unsupported species.

## Results and release decision

The previously reported test cohort was reused for comparison. No test scores were used to select the estimator or threshold for this run. The selected estimator achieved 41.0% mean development accuracy, then 57.7% top-1 accuracy on 1,807 held-out images. That was 1,042 correct predictions. The earlier 124-feature experiment reached 48.3% and the majority baseline reached 54.5%. The 164-feature model achieved 0.318 macro-F1 and 30.8% balanced accuracy. It correctly identified zero of the 60 Khejri test images and one of the 38 Karanj images.

The 85% target remains unmet. Validation found no cutoff satisfying the accuracy, coverage, and unsupported-species criteria. The dashboard displays this bundle as experimental and marks every prediction Uncertain.

A separate development-only experiment added 423 unique, group-aligned publisher records with fresh annotations and no matching legacy metadata. Mean accuracy remained approximately 40.9% with and without these records. These rows were not included in the deployed bundle.

A stronger release would require cleaner reference labels or better-resolved crowns for the same target species. Use an independently collected geographic holdout before claiming the target has been met.
