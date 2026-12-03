from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from src.tree_classifier import train
from src.tree_classifier.features import COLOR_SETS, decode, extract
from src.tree_classifier.predict import load_bundle, predict_image
from src.tree_classifier.splits import geographic_groups


def test_feature_ablation_slices_match_standalone_extraction():
    rgb = np.random.default_rng(42).integers(0, 256, size=(4, 6, 3), dtype=np.uint8)
    full = extract(rgb)
    for recipe, columns in COLOR_SETS.items():
        assert np.array_equal(full[columns], extract(rgb, recipe))
    assert np.isfinite(extract(np.zeros((3, 3, 3), dtype=np.uint8))).all()
    with pytest.raises(ValueError, match="at least"):
        extract(rgb[:2])


def test_geo_groups_keep_cross_boundary_duplicates_and_adjacent_crops_together():
    crops = [
        {"region": "a", "latitude": 10, "longitude": 10, "digest": "duplicate"},
        {"region": "b", "latitude": 12, "longitude": 10, "digest": "duplicate"},
        {"region": "c", "latitude": 12.0001, "longitude": 10},
        {"region": "d", "latitude": 13, "longitude": 10, "bbox": (10, 13, 10.1, 13.1)},
        {"region": "e", "latitude": 13.2, "longitude": 10, "bbox": (10, 13.09, 10.1, 13.2)},
    ]
    assert geographic_groups(crops).tolist() == ["a", "a", "a", "d", "d"]


def test_training_saves_replayable_group_disjoint_model(tmp_path, monkeypatch):
    from argparse import Namespace

    monkeypatch.setattr(train, "ROOT", tmp_path)
    rng = np.random.default_rng(17)
    labels = ["species alpha", "species beta", "species gamma"]
    crops = []
    for region in range(12):
        for species, label in enumerate(labels + ["unknown alpha", "unknown beta"]):
            for j in range(12):
                pixel_id = f"{region}_{species}_{j}"
                path = tmp_path / f"{pixel_id}.jpg"
                rgb = rng.integers(0, 30, size=(8, 8, 3), dtype=np.uint8)
                if species < 3:
                    rgb[:, :, species] += 190
                else:
                    rgb += 90
                Image.fromarray(rgb).save(path)
                crops.append({"pixel_id": pixel_id, "tree_id": pixel_id, "image": str(path),
                              "label": label, "reason": "", "region": str(region),
                              "latitude": 10 + region, "longitude": 10,
                              "width": 8, "height": 8, "digest": sha256(path.read_bytes()).hexdigest()})
    audit = tmp_path / "fixture_audit.json"
    audit.write_text(json.dumps({"scope": "full", "metadata_present": True, "crops": crops}))
    model = tmp_path / "models/predictor.joblib"
    results = tmp_path / "results"
    train.run(Namespace(audit=audit, model=model, results=results, species=labels,
                        workers=1, trees=8, trials=1, dev_limit=200, min_class=80, seed=42,
                        compare_estimators=False))
    bundle = load_bundle(model)
    assert bundle["recipe"] == "full" and bundle["model"].n_features_in_ == 164
    run_dir = results / bundle["model_version"]
    split = json.loads((run_dir / "splits.json").read_text())["known"]
    groups = Counter(g for subset in ("train", "validation", "test")
                     for g in {item["group"] for item in split[subset]})
    assert max(groups.values()) == 1
    first = split["test"][0]
    path = tmp_path / f"{first['pixel_id']}.jpg"
    assert predict_image(bundle, BytesIO(path.read_bytes()))["candidates"][0][0] == first["label"]
    metrics = json.loads((run_dir / "evaluation.json").read_text())
    assert metrics["test"]["macro_f1"] > metrics["baseline_test"]["macro_f1"]
    assert metrics["model_sha256"] == sha256(model.read_bytes()).hexdigest()
    app = tmp_path / "app.py"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "app.py", app)
    dashboard = AppTest.from_file(app).run()
    dashboard.file_uploader[0].upload("crown.jpg", path.read_bytes(), "image/jpeg").run()
    assert not dashboard.exception
    assert any("model score" in item.value for item in dashboard.markdown)
    assert dashboard.get("download_button")


def test_dashboard_previews_an_upload_without_a_model():
    dashboard = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not dashboard.exception
    assert dashboard.title[0].value == "Indian aerial tree species classifier"
    image = BytesIO()
    Image.new("RGB", (4, 6), "green").save(image, "PNG")
    dashboard.file_uploader[0].upload("crop.png", image.getvalue(), "image/png").run()
    assert not dashboard.exception
    assert dashboard.get("image")
    dashboard.file_uploader[0].upload("broken.jpg", b"invalid", "image/jpeg").run()
    assert any("Unsupported image" in error.value for error in dashboard.error)
