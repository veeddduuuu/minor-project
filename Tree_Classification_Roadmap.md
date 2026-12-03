# Indian tree species classification implementation plan

Revised 29 November 2026. Detailed download observations below are a snapshot around 12:20 IST, not a live progress display. A final check at 12:26 IST confirmed that the sync was still active, Sentinel-2 had reached 16,115 finalized CSVs, the main RGB count remained zero, and root tree metadata remained missing.

Build a local application that predicts a supported tree species from one overhead RGB tree-crown crop. Keep Python, handcrafted image features, a CPU Random Forest, and Streamlit. Establish image quality, label provenance, and geographic evaluation before building the dashboard around an evaluated model.

The main changes to the pasted plan are to prioritize RGB acquisition, reconcile conflicting label fields, test features on very small native crops, freeze geographic evaluation, and choose the final feature set from measured results. There is no measured model accuracy yet.

## 1. Current project and download status

The project is at `/home/vedant/Projects/tree-classification`.

Already present:

- A `.venv`, README, roadmap, `download_dataset.sh`, `download_pilot.sh`, and `src/explore_dataset.py`.
- Release manifests, summary/context files, and the release's `sample_100/` pilot.
- All 100 pilot JPEGs decode as RGB and match the sample manifest uniquely. The pilot covers 55 normalized label groups and eight regions.
- A pilot preview at `results/sample_images.png`.
- The full manifest has 23,156 unique trees/pixel IDs, 51 region values, and 106 label groups after case/whitespace normalization. These are label groups pending taxonomy review, not a verified species count.

At the download inspection:

- The original full-release AWS sync was active, having started around 09:57 IST. It was fetching Sentinel-2 CSVs.
- Finalized Sentinel-2 files increased from 13,299 to 13,571 in 41 seconds, confirming progress.
- The main `skysat_crops/` directory had **0 of the expected 23,156 canonical JPEGs**.
- Root `tree_metadata.csv` was missing. Pilot metadata does not replace the full release table.
- Required publication and AOI manifests, `dataset_summary.json`, README, `all_locations.csv`, `all_metadata.json`, and context/provenance files were present.
- PlanetScope had 23,153 finalized CSVs and Sentinel-1 had 23,149, each against 23,156 expected. These are unnecessary for the RGB model.
- The release occupied roughly 4.3 GiB on disk; available disk space was approximately 31–32 GiB, depending on the inspection time and filesystem accounting.

**Readiness conclusion:** the pilot is ready for pipeline checks. The full RGB training dataset is not ready. Downloaded gigabytes do not establish RGB completeness, and there is no defensible precise completion ETA.

The current script supports `--rgb-only`, but that edit does not change the already-running full sync. Leave the active process running. After it exits, inspect required files and use RGB-only acquisition if needed. Avoid concurrent sync processes writing to the same destination. No download process was stopped or restarted during this review.

Hardware/software snapshot: AMD Ryzen 5 7530U, approximately 14.4 GiB total RAM, system Python 3.14.4. The existing environment has Pillow and PyYAML; NumPy, pandas, scikit-learn, scikit-image, and Streamlit were not installed in the inspected environment. Features, training, prediction, and dashboard implementation remain open. The pasted plan's blanket “0% complete” tracker is out of date.

## 2. Product scope and success criteria

Use **Indian aerial tree species classifier** as the product name, describing V1 as a research prototype for individual crown crops.

The application will:

1. Accept one JPG/JPEG/PNG crop centered on one overhead tree crown.
2. Validate the image and use exactly the training-time preprocessing/features.
3. Show scientific name, reviewed common name when available, up to three candidates, model scores, native dimensions, and model version.
4. Show **Uncertain** or **Unsupported input** when the implemented score/quality policy calls for it.
5. Provide dataset analytics, supported species, measured evaluation, and prediction CSV export.
6. Run locally on the CPU without paid inference services.

Supported inputs are SkySat-like overhead RGB crops represented in evaluation. Ground-level leaf photos, arbitrary drone imagery, whole scenes, and unknown species require separate evidence. Detection, automatic crown cropping, counting, height estimation, and complete forest inventory are later projects.

Release requires at least 85% top-1 accuracy across all eligible images in the geographic test, improvement over the majority baseline on macro-F1 and balanced accuracy, reviewable per-class results, and useful coverage under the uncertainty policy. The 85% goal applies to the full test cohort, including images the dashboard would mark uncertain. Train/inference parity and measured local latency also remain release checks.

## 3. Architecture and stack

```text
RGB images + manifests + metadata
 -> audited index and reviewed label policy
 -> frozen geographic test and development folds
 -> shared image preprocessing/features
 -> versioned feature cache
 -> dummy baseline, RF ablations, grouped tuning
 -> development-only calibration/threshold selection
 -> frozen model bundle and final evaluation
 -> shared predictor
 -> Streamlit upload, analytics, and CSV export
```

Use Python, NumPy, pandas, Pillow, scikit-image, scikit-learn, joblib, PyArrow, Matplotlib, Streamlit, PyYAML, and pytest. Plotly is optional. Reuse AWS CLI acquisition. OpenCV, React, a database, and FastAPI are unnecessary for V1.

Preserve raw data. Retain labels, geography, and provenance for auditing and evaluation; the model feature matrix contains image-derived values only.

## 4. Phase 0 Establish the environment

1. Reuse the existing environment if a compatible dependency set resolves. Check Python/binary-wheel compatibility first. If necessary, create a separate ML environment with a supported Python version while preserving the working audit environment.
2. Maintain a short dependency input file and a resolved version lock. Do not replace the only dependency specification with an unexplained freeze dump.
3. Record package versions, CPU, memory, seeds, and commands in experiment metadata.
4. Keep large raw data, caches, and models outside ordinary Git history. Preserve the current ignore rules; explicitly version small configs, taxonomy maps, split assignments, code, and report summaries, or document their artifact location.
5. Start feature extraction with two workers, then try four after measuring resources. Allow for the active download and other applications.

**Outputs:** reproducible environment, configuration skeleton, successful imports.

**Gate:** decode and process a fixture with recorded dependency versions. GPU setup is unnecessary.

## 5. Phase 1 Complete required acquisition

V1 requires canonical SkySat RGB JPEGs, `tree_metadata.csv`, publication/AOI manifests, summary/context files, and provenance/license information. Existing manifests provide coordinates and regions. Sentinel time series, PlanetScope series, GSV imagery, and multimodal classification vectors are not classifier inputs.

After the active sync finishes:

1. Compare manifest pixel IDs against local canonical JPEG keys.
2. Fetch missing required RGB/metadata files.
3. Record exit status, missing/extra/zero-byte files, sizes, and temporary files.
4. Decode every JPEG. Use publisher checksums when available; otherwise save local SHA-256 fingerprints for reproducibility and duplicate checks. An S3 ETag is not universally a file MD5.
5. Count pilot/full copies of the same tree once.

These commands are already implemented:

```bash
cd /home/vedant/Projects/tree-classification

# After the active sync exits, only if required RGB files remain missing:
bash download_dataset.sh --rgb-only

# Use an interpreter with Pillow available:
.venv/bin/python src/explore_dataset.py --full
```

The explorer checks basic joins, decoding, modes, dimensions, and coverage. It does not yet implement the full audit below. The RGB-only script fetches images, tree metadata, and the AOI manifest; retain or separately acquire other required context files when starting from an empty directory.

**Outputs:** expected/present/missing inventory and acquisition record.

**Gate:** account for all 23,156 expected RGB IDs and document missing/invalid records. A training subset can be eligible without the full release being complete; label those states separately.

## 6. Phase 2 Audit images and label provenance

Create `data/processed/image_index.parquet` containing tree/pixel IDs, relative image path, publication and alternative labels, label source/review status, canonical label, region, coordinates, footprint, native dimensions, image mode/hash, quality flags, and exclusion reasons.

Join through publisher IDs/manifests. Check duplicate identities, unmatched rows, corrupt images, missing coordinates, exact/near duplicates, overlapping footprints, and conflicting labels.

### Reconcile the targets

The manifest has 17,671 records from `current_5full_release` and 5,485 from `fresh_cvat_20260504`. These source names alone do not establish independent field verification.

For the 100-tree pilot:

- Publication `species_name` differs from older metadata `species_label` on **23/100** after case/whitespace normalization.
- The older `species_label` equals `tree_species_prediction` on **98/100**.
- Older statuses include one `unlabeled` and one `no_tree` record despite publication species names being present.
- `species_all` can contain several semicolon-separated taxa.

These are provenance discrepancies to investigate, not proof that publication labels are wrong. Use publication `species_name` as the initial index label, preserve alternatives, and resolve a documented source policy before fitting. Put unresolved cases in a review/exclusion queue. Version synonym/spelling mappings, preserve raw text, and handle genus-only or mixed labels explicitly.

Where trustworthy reference evidence exists, create a manually reviewed evaluation subset. Visual inspection of tiny aerial crops can assess crop quality without necessarily establishing biological species. Without independent verification, describe results as agreement with curated publication labels.

Exclude publisher predictions/confidence, label fields, tree/pixel IDs, filenames, region/coordinates, and species-derived vectors from model predictors.

### Native-resolution feasibility

The pilot short edge ranges from 4 to 44 pixels; 63/100 are below 16 pixels. This is a pilot observation, not a full-release size distribution.

Measure the full distribution by class, region, and label source. Start color features on native pixels. Check texture behavior on tiny and constant images. Upscaling to 64 or 128 pixels adds interpolation, not new biological detail. Test resizing only as a declared development experiment with fixed interpolation/aspect-ratio rules.

**Outputs:** authoritative index, label-source report, taxonomy map, quality/contact-sheet report.

**Gate:** every included record has a clear target policy and usable grouping information; unresolved records and quality-related coverage losses are recorded.

## 7. Phase 3 Select classes and freeze splits

Candidate manifest counts below precede quality, label reconciliation, and split exclusions. The second figure is the number of regions with at least 20 records:

- Neem, *Azadirachta indica*: 5,292 records; 37 regions.
- Babul, *Vachellia nilotica*: 4,396; 34.
- Coconut, *Cocos nucifera*: 2,680; 17.
- Khejri, *Prosopis cineraria*: 1,285; 13.
- Karanj, *Pongamia pinnata*: 1,285; 13.
- Maharukh, *Ailanthus excelsa*: 1,079; 6.
- Vilayati Babul, *Prosopis juliflora*: 671; 9.
- Tamarind, *Tamarindus indica*: 610; 7.
- Mango, *Mangifera indica*: 513; 6.
- Shisham, *Dalbergia sissoo*: 429; 4.

Start with the first five if the audit supports them, and approximately 1,500–3,000 usable development crops across regions. Expand data/classes after the workflow works. The 100-image pilot is unsuitable for a meaningful 55-class experiment.

A proposed initial class screen is at least 200 usable examples across five meaningful groups, with adequate examples in every development fold and final test. This is a planning screen, not a universal statistical rule. Adjust it from coverage before examining performance.

Split procedure:

1. Resolve the meaning of regions/site IDs/coordinates and source imagery. Region names alone do not guarantee independence.
2. Keep repeated trees, identical images, overlapping crowns, and nearby/shared imagery together. Choose spatial blocks/buffers from footprints and spatial dependence; record boundary exclusions.
3. Freeze roughly 20% as whole geographic groups for final testing. Exact ratios are secondary to separation and class coverage.
4. Use roughly three grouped development folds initially. Pass explicit group-disjoint indices to selection; inspect every fold's class support. Stratification cannot create missing geographic coverage.
5. Reserve separate development groups for calibration and threshold validation where feasible, or implement explicit grouped cross-fitting. Default random calibration folds are inappropriate.
6. Assign groups before sampling or feature/model comparisons. Pilot/full copies inherit the same assignment.
7. Keep separate unsupported-species/unsuitable-input development and test collections; use distinct withheld species where feasible.

Geographic holdout is the main generalization experiment. A random split is optional as a leakage-sensitivity comparison. Coordinates are not predictor inputs.

**Outputs:** frozen assignments, folds, counts, seed, duplicate/buffer audit.

**Gate:** no forbidden identity/spatial overlap and adequate per-class coverage. Narrow scope before modeling if necessary.

## 8. Phase 4 Build the shared feature contract

The final predictor must use **57 RGB + 57 HSV + 40 GLCM + 10 LBP = 164** features.

Implement one extractor for training and inference. Proposed initial definitions:

1. **Decode:** consistent EXIF orientation, RGB uint8, native dimensions preserved. Define grayscale/RGBA behavior; reject corrupt, ambiguous multi-frame, unsupported, or excessive-size images.
2. **RGB 57:** each channel has 16 fixed equal-width bins covering integer 0–255, normalized counts, plus mean/population standard deviation/median on [0,1] values. Save channel-major order.
3. **HSV 57:** choose scikit-image RGB-to-HSV on [0,1]; use fixed bins and the same statistics. Record hue wraparound and low-saturation limitations. Circular-hue alternatives change the schema and are separate experiments.
4. **GLCM 40:** one documented RGB-to-gray conversion, rounded/clipped uint8, quantized to 16 levels. Start distances [1,2], angles [0, pi/4, pi/2, 3*pi/4], symmetric normalized matrices, and contrast/dissimilarity/homogeneity/energy/correlation. Save property-distance-angle order. Check valid pairs and effective integer offsets on tiny images.
5. **LBP 10:** uint8 grayscale, P=8, R=1, uniform method, histogram codes 0–9 with fixed edges. Exclude a one-pixel border; define empty-interior handling.
6. **Output:** float32, fixed ordered names, exact expected dimension, finite-value validation, and config/schema hash.

Compare feature ablations on the same eligible records. Texture comparisons initially require a short edge of at least three pixels, nonempty LBP interior, and valid pairs for every GLCM offset. This is a computational minimum, not proof of reliable texture. Define constant-image correlation behavior. Reject mathematically undefined inputs instead of inventing zero-valued evidence. Evaluate stricter size filters separately and report coverage cost.

Cache `features/features_<schema_hash>.parquet`, including raw-file/config identity. Keep labels and grouping separate from the feature-column allowlist. Fixed label-independent extraction can run on test images; learned transforms and feature-setting selection use development data only.

Report simpler color models as comparisons. Select the final predictor only from candidates that use all 164 features.

**Outputs:** shared extractor, schema, cache, focused correctness tests and extraction timing.

**Gate:** train/inference parity, correct vector length, stable finite values, documented tiny/constant/corrupt handling.

## 9. Phase 5 Baselines and ablations

Use the pilot for smoke checks only. On the larger development subset:

1. Train a majority-class DummyClassifier on the same partitions.
2. Start RF with 100–200 trees, minimum leaf size 2, sqrt feature selection, balanced class weights, seed 42, and at most four workers.
3. Compare RGB 57, RGB+HSV 114, RGB+HSV+GLCM 154, RGB+HSV+LBP 124, and full 164 on identical rows/folds/settings.
4. Record grouped macro-F1, balanced accuracy, per-class recall, timing, and image-size/source/region breakdowns.
5. Review errors and repeat important comparisons with more seeds if instability changes the conclusion. Excluding geography columns does not eliminate background/scene confounding.

**Outputs:** measured baselines/ablations and feasibility decision.

**Gate:** useful performance beyond dummy. If weak, investigate labels, resolution, scope, and background cues before expanding search.

## 10. Phase 6 Bounded tuning

Tune one or two promising feature configurations. Begin with 10–15 random settings and three grouped folds; expand toward 20–25 only if timing/improvement justify it.

Candidate settings: 100/200/300 trees; depth 10/20/None; leaf size 1/2/4/8; sqrt/log2/0.5 maximum features; class weights None/balanced/balanced_subsample. A 500-tree run is optional. Select by development macro-F1 and inspect stability/per-class effects.

Parallelize at one level: sequential candidates with four forest workers, or a few search workers with single-threaded forests. Limit pre-dispatch and numerical-library threads as needed. Measure wall time/peak RAM. The integrated GPU is unnecessary.

The raw 23,156×164 float32 matrix is about 14.5 MiB, calculated from dimensions; forest trees, copies, workers, and validation fits consume additional memory.

**Outputs:** search history, selected config, reproducible training procedure.

**Gate:** freeze preprocessing/features/model settings without consulting final-test results.

## 11. Phase 7 Calibration and final evaluation

Call raw outputs **model scores** until calibration is validated. Fit optional calibration on group-disjoint development data or explicit grouped cross-fitting. Assess reliability and suitable multiclass log loss/Brier-style metrics.

Choose thresholds on development data. Measure accepted accuracy together with coverage, rejected supported examples, and unsupported-example acceptance. A confidence threshold cannot guarantee unknown-species detection. Keep quality filtering separate from unknown-species claims.

Freeze classes, quality rules, calibration, and thresholds before final evaluation. The saved predictor must be the same fitted system evaluated. Do not refit on calibration/test records afterward and attach the old score to a changed artifact.

On the locked geographic test and unsupported-input test, report:

- Macro-F1, balanced accuracy, accuracy, weighted-F1, and per-class precision/recall/F1/support.
- Count and row-normalized confusion matrices; top-3 accuracy with verified score/class order.
- Results by region, native image size, quality, and label source where counts permit.
- Group/region bootstrap intervals when enough independent groups exist; state when intervals are unstable.
- Accepted accuracy, coverage, rejection counts, and unsupported-input acceptance under the fixed policy.
- Model size, load time, warm p50/p95 inference latency, benchmark conditions, and sample count.
- Development-set feature-block permutation importance, interpreted cautiously for correlated features.

Save per-image predictions and failure examples. If final evaluation reveals problems, report them; further tuning needs a new evaluation protocol.

**Outputs:** metrics, predictions, figures, model card and limitations.

**Gate:** evidence corresponds to the exact released artifact and supported input scope.

## 12. Phase 8 Package the predictor

Bundle model/calibrator, feature/preprocessing config, names/order/hash, class mapping, quality/threshold policy, package versions, dataset/label/split/config fingerprints, seed, checksum, date, and measured evaluation.

Implement shared `predict_image` returning status, ranked species/scores, native dimensions, quality findings, timing, and model version. Match probability columns to `model.classes_`; do not assume a separately sorted class list matches.

Use joblib for project-controlled artifacts with a compatible environment. Give clear errors for absent/incompatible model files. Inference must not trigger retraining or acquisition.

**Outputs:** versioned bundle and standalone predictor.

**Gate:** a fresh process reproduces stored fixture features/predictions within documented tolerances.

## 13. Phase 9 Streamlit dashboard

First build single-image classification:

1. Validate decoded JPG/JPEG/PNG bytes and limits.
2. Display native dimensions; enlarge tiny previews with nearest-neighbor rendering and label their original size.
3. Give brief single-crown input guidance.
4. Cache the trusted loaded model and use the shared predictor.
5. Show status, scientific/common names, candidates, labeled scores, and model version.
6. Export prediction CSV with result/status/scores/version/timestamp. Process uploads in memory by default.

Then add dataset analytics, measured performance, and supported-species pages. Read real results from the bundle; illustrative scores are not production results. Expose precise coordinates only if necessary.

After single-image checks pass, add bounded batch upload/CSV export with per-file failures. Defer TIFF until band interpretation, bit depth, and color conversion are defined.

Proposed target: warm single-image inference under two seconds on this PC, measured separately from UI/upload time. This is an engineering target, not an observed benchmark.

After implementation/dependency installation, launch with:

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

**Outputs:** local dashboard, analytics, supported classes, CSV export.

**Gate:** dashboard predictions match the standalone predictor; invalid inputs have recoverable messages.

## 14. Phase 10 Verification and handoff

Focus tests on ID/label joins, split leakage, feature ordering/dimensions, histogram normalization, tiny/constant texture behavior, finite outputs, prediction parity, class-score alignment, and missing/incompatible artifacts.

Exercise the UI with held-out species, corrupt upload, unsupported format, tiny crop, unsupported/whole-scene example, repeated uploads, and CSV export. An unsupported example receiving a high score is a model failure to document, not a reason to substitute filename-based predictions.

Reproduce setup/inference from a fresh terminal. Separate acquisition instructions from the runnable demo bundle so it can launch without downloading the release again. Capture screenshots and a short demo of actual results.

Deliver source, dependency lock, configs, label/split records, model bundle, evaluation, attribution/license information, and README. Document feature generation/training/evaluation commands once implemented; currently only acquisition and exploration commands exist.

**Gate:** clean launch, matching predictions, reviewable evidence, documented sensor/species limitations.

## 15. Target repository structure

This is intended structure, not an assertion that all files exist:

```text
tree-classification/
├── README.md
├── Tree_Classification_Roadmap.md
├── requirements.txt
├── requirements.lock.txt
├── download_dataset.sh                 # exists
├── download_pilot.sh                   # exists
├── configs/                           # experiments, taxonomy, feature schema
├── data/
│   ├── agroforestry-tree-species-identification-india/
│   ├── pilot/
│   ├── processed/image_index.parquet
│   └── splits/
├── src/
│   ├── explore_dataset.py             # exists
│   └── tree_classifier/
│       ├── __init__.py
│       ├── audit.py
│       ├── labels.py
│       ├── splits.py
│       ├── preprocessing.py
│       ├── features.py
│       ├── extract.py
│       ├── train.py
│       ├── tune.py
│       ├── calibrate.py
│       ├── evaluate.py
│       └── predict.py
├── features/                          # keyed by data/schema fingerprints
├── models/<version>/                  # predictor/config/classes/policy/metadata
├── results/<experiment>/              # audit/ablations/search/metrics/predictions/figures
├── app.py
├── pages/                             # dataset, model, supported species
├── tests/
└── notebooks/                         # optional exploration
```

## 16. Schedule and progress

Estimate **10–14 focused working days after required RGB acquisition**, conditional on label reconciliation and the geographic feasibility baseline. Download time, independent label verification, or a failed gate can extend this.

- Days 1–2: environment, download verification, image/label audit, scope.
- Day 3: geographic groups, class coverage, fixed folds/test and unknown collections.
- Days 4–5: shared features, focused tests/cache, dummy and color baseline.
- Days 6–7: ablations, errors, bounded tuning.
- Day 8: calibration/thresholds and frozen evaluation.
- Days 9–10: bundle, predictor, classification UI.
- Days 11–12: analytics, species, CSV, bounded batch if feasible.
- Days 13–14: fresh-launch checks, documentation and demo.

Track concrete evidence:

- **Present:** basic environment, scripts, manifests, pilot, explorer, preview, planning.
- **In progress:** original full-release download.
- **Awaiting data/audit:** final classes and split freeze.
- **Not implemented:** complete features, ML experiments, calibration/evaluation, bundle, predictor, dashboard.

While downloading, resolve environment compatibility, specify features, review label provenance, and prepare split logic. Large training waits for the audit gate. This review updates planning; it does not implement those remaining components.

## 17. Later versions

Test embeddings/transfer learning only after investigating signal in the tiny native crops. Upscaling/larger networks do not automatically solve limited resolution. Detection needs suitable scene imagery and crown annotations; mapping/counting/height estimation need their own datasets and acceptance tests.

## 18. Sources

- [Planet release and attribution/license information](https://source.coop/planet/agroforestry-tree-species-identification-india). Local release manifests/context files supply the counts and schemas above. The curated release is CC BY-NC 4.0; preserve attribution and check stated terms before redistribution/commercial use.
- [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#stratifiedgroupkfold).
- [scikit-image GLCM and LBP API](https://scikit-image.org/docs/stable/api/skimage.feature.html).
- [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- [scikit-learn parallelism](https://scikit-learn.org/stable/computing/parallelism.html).
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html).
- [Streamlit file uploads](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader).

Local findings came from repository files, package metadata, active-process/progress information, manifests, and decoded pilot images. Full RGB integrity and model performance remain future verification gates.
