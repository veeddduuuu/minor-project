# Aerial tree classification progress

## Accuracy target

Reach 85% top-1 accuracy on an independent Indian geographic test set using 164 image features. The previous result was 57.7% on 1,807 held-out images. Karanj recall was 1 out of 38 and Khejri recall was 0 out of 60. See [the prior evaluation](results/77fe202ea07f/evaluation.json).

## Work started on 29 November 2026

- Resumed monitoring the checksum-verified WetVeg-2mm download. The detached pipeline starts its audit after the download completes.
- A preliminary screen found 179 Karanj polygons in 163 tiles. Only two polygons were inside tile boundaries, and neither had the dimensions needed for the 164-feature extractor at the tested target resolutions. The complete audit will check the actual pixels.
- Started a comparison of class weighting and standardized support vector machines on the same Indian development folds. The geographically held-out test data will be needed to validate a final claim.
- WetVeg source files are from [Zenodo](https://zenodo.org/records/19849119). [The local preliminary screen](results/wetveg_karanj/remote_prescreen.json) explains what was counted.

## Verified results from 29 November 2026

- The WetVeg archive passed its MD5 check, and the audit and comparison exited successfully. Of 179 Karanj polygons, 177 touched a tile edge. The two interior polygons were only 178 × 115 and 95 × 137 pixels at a native 2 mm scale. Neither retained the required 3 × 3 pixels after resampling to 0.25 or 0.50 m/pixel. The experiment therefore retrained and scored the Planet baseline on the original folds with zero new samples. [Pixel audit](results/wetveg_karanj/audit.json) · [Comparison](results/wetveg_karanj/comparison.json)
- Mild channel gain correction, selected on the development folds, improved accuracy on the separate 1,442-image validation set from 28.57% to 29.82%. Macro-F1 improved from 0.181 to 0.189. Class weighting instead improved macro-F1 to 0.223 and raised Karanj recall from 0.33% to 7.92% and Khejri recall from 3.95% to 14.47%, with lower overall accuracy at 26.77%. [Validation results](results/validation_improvements_164.json)
- The Mula River source yielded 1,742 target-species observations with coordinates, including 1,460 Karanj observations. I could confirm no compatible coverage at that site from the checked Planet detection, OpenAerialMap, and HOTOSM imagery catalogs. These observations remain potential reference data pending a verified link to individual crowns. [GBIF dataset](https://www.gbif.org/dataset/c1982085-3fa7-4910-91ac-43a14ee67878) · [Local source audit](data/field_references/audit.json)
- I edited the downloader while it was running, which caused a shell parse error after it had verified and moved the archive. I reran the current downloader against the final file and independently confirmed the checksum. All four project tests passed, and the changed Python modules compiled.

The previously evaluated dashboard model remains at 57.7% on the earlier geographic test. The new validation gain is preliminary. To evaluate the 85% target credibly, the missing input is independently identified Indian trees matched to suitable overhead crown images, with additional Khejri and Karanj examples and fresh geographic test sites.

## Geographic model comparison at 15:17 IST

- I compared seven models and four probability averages on the frozen development folds. Every base estimator used 164 features. Site weights reduced the influence of large training groups. The mixed ensemble led this run at 41.45% development accuracy versus 41.04% for the uncorrected baseline.
- On the separate, previously used 1,442-image validation set, the mixed ensemble got 420 images correct (29.13%) versus 412 (28.57%) for the baseline. The earlier single-model color correction still led with 430 correct (29.82%). Weighted XGBoost reached 27.18% accuracy and 0.210 macro-F1, below the earlier weighted Extra Trees macro-F1 of 0.223.
- The results support keeping the simpler color correction as the strongest accuracy candidate for a fresh test. The dashboard's previously measured 57.7% geographic test accuracy is the current reference. The 85% target remains unmet.
- All four project tests passed and the dependency check passed. [Complete comparison](results/geographic_ensemble_164.json)

## Independent label acquisition at 15:35 IST

- Added a GBIF screening job for the five target species. It resolves scientific names against GBIF, downloads a bounded sample of precise Indian observations, and checks them against existing SkySat crowns and Planet detection imagery footprints. Each overlap enters a review queue with blank confirmation fields. [GBIF API](https://techdocs.gbif.org/en/openapi/v1/occurrence) · [Job log](results/field_match/run.log)
- Added an importer that requires a confirmed tree identity, a target species, a named reviewer, and an evidence reference. It blocks validation and test trees from the frozen experiment. The current field review queue produced zero confirmed training labels. A fixture confirmed the importer accepts a completed training record and rejects missing evidence and held-out records.
- Bengaluru's municipal tree census is listed by OpenCity. The public API endpoints checked returned access errors, so coverage against the 20 Planet detection chips in the Bengaluru area has not been verified. [Census listing](https://data.opencity.in/dataset/bengaluru-tree-census-data)
- All four project tests passed.

### Acquisition results

- The GBIF screen completed. It checked 3,671 observations, including all 71 Khejri results under the query filters and up to 900 per other target species. The sample yielded zero overlaps with existing crop footprints or the detection imagery catalog. The first query filter was corrected to include GBIF records marked `DETECTED` as well as `PRESENT`. [Screening results](results/field_match/audit.json)
- A follow-up Karanj query searched eight areas in Karnataka where the existing Karanj crops had the most Planet detection-image overlap. The query returned zero eligible observations within those area bounds with reported uncertainty of 10 metres or less. [Targeted query results](results/field_match/karanj_targeted.json)
- The next acquisition dependency is a survey that supplies original overhead imagery and a field-verified tree-to-crown manifest together. Public point records alone supplied zero usable training labels. The best documented Indian survey lead remains NRSC and ICAR's Karnataka work. [Survey proceedings](https://incaindia.org/images/uploads/documents/eProceedings_43INCA.pdf)

## Training-label consistency experiment

- I tested five 164-feature configurations. The new method gave less weight to examples whose published label was hard to predict from other regions. Estimates for a training image came from models that excluded the image's geographic group. Weighting was ranked within each species to preserve that species' overall representation. No labels were changed.
- Combining this weighting with color correction scored 41.37% mean development accuracy and 0.269 macro-F1. Color correction alone scored 41.34% and 0.260.
- On the same previously used 1,442-image validation set, the combined method got 432 correct (29.96%), compared with 430 from color correction alone and 412 from the original baseline. Karanj recall rose from 5 of 303 with color correction alone to 7 of 303. Khejri recall fell from 3 of 76 to 2 of 76. The gain is small and does not establish a fresh test result.
- Created a review list of 100 training images, 20 per species. Low label support flags a sample for review and does not verify that its label is wrong. [Experiment metrics](results/label_consistency_164.json) · [Training image review queue](results/label_consistency_review.csv)
- Tested six Neem–Babul specialist configurations with the same 164 features. The best development specialist got 426 validation images correct (29.54%) versus 430 (29.82%) for color correction alone. The specialist was not adopted. [Specialist experiment](results/neem_babul_specialist_164.json)
- All four project tests passed. The dashboard's earlier 57.7% geographic test remains the reference and the 85% target remains unmet.

## ResNet-50 experiment

- Compared three ResNet-50 configurations using the same 5,828 development images and geographic folds. Two configurations trained only a new classifier on frozen ImageNet features. The third also fine-tuned the last residual block for two epochs.
- Original crowns are resized with aspect ratio preserved and edge padding to 96 × 96. This is a CPU experiment with a smaller input than the published ImageNet evaluation recipe. Resizing does not recover native image detail.
- The regularized classifier on frozen features led the development folds at 33.29%. Fine-tuning the final block reached 32.56%, and the less regularized frozen variant reached 31.46%. Extra Trees scored 41.04% on those folds.
- The selected model got 411 of 1,442 validation images right (28.50%) and 797 of 1,807 historical test images right (44.11%). The 164-feature Extra Trees model reached 57.66% on that test. The historical test has already been examined, so this comparison cannot establish an independent release result.
- ResNet improved Karanj recognition from 1 of 38 to 6 of 38 and Khejri from 0 of 60 to 10 of 60. Neem recall fell from 787 of 985 to 504 of 985. Balanced accuracy was 31.37% versus 30.83%, and macro-F1 was approximately 0.318 for both. Extra Trees retains the higher top-1 accuracy and remains the dashboard model.
- [Evaluation](results/resnet50/evaluation.json) · [Test predictions](results/resnet50/test_predictions.csv) · [Training log](results/resnet50/run.log) · [Checkpoint](results/resnet50/resnet50.pt)

<!-- live status follows -->

## Live status as of 29 November 2026, 15:05:13 IST

- WetVeg archive downloaded and verified against the published checksum.
- The pixel audit retained 0 WetVeg polygons at 0.25 m/pixel and 0 at 0.50 m/pixel. [Audit](results/wetveg_karanj/audit.json)
- planet only scored 41.04% mean development accuracy with 0 added samples per fold.
- No screened polygon retained at least 3x3 pixels at either target scale.
- [WetVeg comparison](results/wetveg_karanj/comparison.json)
- Weighting and estimator study has produced 10 candidates. Best mean development accuracy 41.04% versus 41.04% for the baseline.
- Best mean development macro-F1 0.279 versus 0.252. [Fold metrics](results/imbalance_164.json)
- Rotation study finished. Best mean development accuracy 41.04% using baseline. [Fold metrics](results/orientation_164.json)
- Exposure and color study finished. Best mean development accuracy 41.34% using channel gain. [Fold metrics](results/color_normalization_164.json)
- Mula River field inventory has 1742 target-species observations with coordinates. Planet and the two OpenAerialMap catalogs supplied no compatible coverage of the study area. [Source audit](data/field_references/audit.json)
- Separate validation groups, uncorrected 28.57% accuracy and 0.181 macro-F1 across 1,442 images.
- Separate validation groups, weighted by class 26.77% accuracy and 0.223 macro-F1 across 1,442 images.
- Separate validation groups, channel gain 29.82% accuracy and 0.189 macro-F1 across 1,442 images.
- [Separate validation results](results/validation_improvements_164.json)
- The 85% target remains unverified. Development scores describe tuning performance.
- [Download log](results/wetveg_karanj/download.log) · [Pipeline log](results/wetveg_karanj/pipeline.log)
