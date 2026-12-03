# Indian aerial tree species classifier

A local prototype for classifying one overhead RGB tree-crown crop. The code audits local SkySat data, compares image features and a CPU Random Forest on geographic splits, and serves the resulting model in Streamlit. See the [implementation roadmap](Tree_Classification_Roadmap.md) for the study design.

## Setup and audit

Python 3.14.4 and the locked dependencies were verified on Linux. From the project root:

```bash
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m src.tree_classifier.audit --pilot
.venv/bin/python -m src.tree_classifier.audit
```

The audit reports expected, present and missing RGB images and metadata status. It decodes images, records dimensions and SHA-256 fingerprints, checks both release manifests, and flags conflicts with older metadata and exact duplicates with different labels. A conflict is a reason to review the record. A reviewed decision can be supplied through `--reviewed-labels path/to/reviewed_labels.csv` with header `pixel_id,label`. Keep the evidence for each decision with the review file.

An active full-release download can continue while the audit runs. Once that download exits, run `bash download_dataset.sh --rgb-only` if the RGB files or metadata are still missing. The default training command requires a complete RGB inventory and full tree metadata. `--allow-partial` permits a deliberate partial-data experiment with metadata and enough geographic coverage.

## Train and evaluate

```bash
.venv/bin/python -m src.tree_classifier.audit
.venv/bin/python -m src.tree_classifier.train
```

The default experiment starts with Neem, Babul, Coconut, Khejri and Karanj. It checks the usable counts and geographic coverage before fitting. Use `--species` with quoted scientific names if those checks support a different scope.

Training saves group assignments before fitting and runs a bounded CPU search. Every candidate for the final predictor uses exactly 164 image features, with 57 RGB, 57 HSV, 40 GLCM, and 10 LBP. Smaller feature sets are retained for comparison. The release target is 85% top-1 accuracy on held-out regions. A separate validation set determines the uncertainty threshold.

The run produces `models/predictor_164.joblib`, a feature cache and an evaluation directory under `results/`. The dashboard flags experimental models that fail evaluation. To compare additional estimators, run:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.tree_classifier.train --model models/predictor_164.joblib --compare-estimators --workers 4 --trees 300 --trials 20 --dev-limit 10000
```

The dashboard uses `models/predictor_164.joblib` when it is present.

## Run the local dashboard

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Before training, the app supports upload preview and audit inspection. After a bundle is available, it supports ranked predictions, uncertainty messages, evaluation, supported species and CSV export. Use one RGB JPEG or PNG crop centered on one crown. Use only model bundles built by this project.

```bash
.venv/bin/python -m pytest -q
```

The integration tests use isolated synthetic images. Actual model quality comes from the geographic evaluation on the downloaded release.

Dataset and labels by Planet. The curated [Planet agroforestry release](https://source.coop/planet/agroforestry-tree-species-identification-india) is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Deploy the dashboard

Use Python 3.14 (tested with 3.14.4) and select `app.py` as the Streamlit entry point.
Install with `python -m pip install -r requirements.txt`. This uses the pinned
runtime versions checked by the bundled model. On a host that supplies a port,
start the app with:

```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}"
```

The repository includes the trained five-species predictor, its geographic evaluation,
and five sample uploads in `dashboard_test_images/`. Prediction works without
downloading the training dataset. See the [model card](results/77fe202ea07f/model_card.md)
for measured performance and limitations.
