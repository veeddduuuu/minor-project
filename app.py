"""Local dashboard for a supported, single overhead RGB tree-crown crop."""

from io import BytesIO
from pathlib import Path
from hashlib import sha256
import json
import time

import altair as alt
import pandas as pd
from PIL import Image
import streamlit as st

from src.tree_classifier.features import decode
from src.tree_classifier.predict import load_bundle, predict_rgb

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/predictor.joblib"
FULL_FEATURE_MODEL = ROOT / "models/predictor_164.joblib"


@st.cache_resource
def cached_model(path, modification_ns):
    return load_bundle(path)


def show_audit():
    audit_file = ROOT / "results/full_audit.json"
    if not audit_file.is_file():
        audit_file = ROOT / "results/pilot_audit.json"
    if not audit_file.is_file():
        st.info("Run the dataset audit to see local image coverage.")
        return
    audit = json.loads(audit_file.read_text())
    st.subheader(f"{audit['scope'].capitalize()} dataset audit")
    col1, col2, col3 = st.columns(3)
    col1.metric("Local RGB files", f"{audit['present']:,}")
    col2.metric("Expected RGB files", f"{audit['expected']:,}")
    col3.metric("Eligible records before deduplication", f"{audit['eligible']:,}")
    if audit["exclusions"]:
        st.dataframe(pd.DataFrame(audit["exclusions"].items(), columns=["Reason", "Records"]),
                     hide_index=True)
    st.caption("Counts reflect the last local audit. Dataset and labels by Planet. CC BY-NC 4.0.")


def model_report(bundle):
    path = ROOT / "results" / bundle["model_version"] / "evaluation.json" if bundle else None
    return json.loads(path.read_text()) if path and path.is_file() else None


def matching_resnet(report):
    path = ROOT / "results/resnet50/evaluation.json"
    if not report or not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result.get("reference") != report["model_version"] or "test" not in result:
        return None
    return result


def method_overview(report, resnet):
    st.subheader("Can we identify five Indian tree species from satellite crops?")
    st.write("We compare hand-designed image features with a pretrained neural network, then test on regions "
             "kept separate from training.")
    if report:
        counts = report["class_counts"]
        total_test = sum(counts["test"].values())
        split_path = ROOT / "results" / report["model_version"] / "splits.json"
        groups = set()
        if split_path.is_file():
            split = json.loads(split_path.read_text())
            groups = {item["group"] for item in split["known"]["test"]}
        with st.container(border=True):
            a, b, c, d = st.columns(4)
            a.metric("Target species", len(report["class_order"]))
            b.metric("Held-out images", f"{total_test:,}")
            c.metric("Extra Trees accuracy", f"{report['test']['accuracy']:.1%}")
            if resnet:
                d.metric("ResNet-50 accuracy", f"{resnet['test']['accuracy']:.1%}")
            else:
                d.metric("Held-out geographic groups", len(groups) or "—")
        image = ROOT / "dashboard_test_images/preview.png"
        if image.is_file():
            st.image(str(image), width="stretch")
            st.caption("Five real SkySat crops from the evaluated cohort, enlarged for viewing. "
                       "Names are the dataset's reference labels.")
        left, right = st.columns(2)
        with left:
            st.markdown("#### How it works")
            st.write("Crop one crown → calculate 164 color and texture features → rank five species. "
                     "The ResNet experiment learns from RGB pixels directly.")
        with right:
            st.markdown("#### Where it stands")
            goal = report.get("accuracy_target", .85)
            if report["test"]["accuracy"] < goal:
                st.write(f"The {goal:.0%} accuracy goal is unmet. The model reports ranked candidates "
                         "with an uncertainty warning. Tiny crowns and weak performance on several species "
                         "limit its use.")
            else:
                st.write("Use the Results tab to check performance by species and inspect the uncertainty policy.")


def demo_examples(bundle):
    folder = ROOT / "dashboard_test_images"
    labels = folder / "labels.csv"
    if not bundle or not labels.is_file():
        return
    examples = pd.read_csv(labels, dtype=str)
    choices = examples.apply(lambda row: f"{row['common_name']} · {row['region']}", axis=1).tolist()
    st.subheader("Try a held-out example")
    selected = st.selectbox("Example image", choices)
    row = examples.iloc[choices.index(selected)]
    path = folder / Path(row["filename"]).name
    if not path.is_file():
        st.info("This example image is unavailable.")
        return
    try:
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Example image no longer matches its manifest.")
        rgb = decode(BytesIO(data))
        result = predict_rgb(bundle, rgb)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(f"Could not open the example. {error}")
        return
    with st.container(border=True):
        left, right = st.columns([1, 1.45])
        with left:
            preview = Image.fromarray(rgb)
            preview.thumbnail((320, 250))
            scale = min(290 / preview.width, 220 / preview.height)
            preview = preview.resize(tuple(max(1, round(n * scale)) for n in preview.size),
                                     Image.Resampling.NEAREST)
            st.image(preview, caption=f"{row['region']} · {rgb.shape[1]} × {rgb.shape[0]} native pixels")
            st.markdown(f"**Dataset label** · {row['common_name']} (*{row['dataset_species']}*)")
        with right:
            st.markdown("#### Live prediction")
            if result["status"] == "Uncertain":
                st.warning("Uncertain")
            for name, value in result["candidates"]:
                common = bundle["common_names"].get(name, name.capitalize())
                st.progress(float(value), text=f"{common} · {value:.1%} model score")
            st.caption("Scores rank candidates and have not been calibrated as probabilities. "
                       "This example was already included in the reported evaluation.")


def result_charts(report, resnet, common_names):
    methods = [{"Model": "Extra Trees", "Top-1": report["test"]["accuracy"]},
               {"Model": "Majority guess", "Top-1": report["baseline_test"]["accuracy"]}]
    if resnet:
        methods.insert(1, {"Model": "ResNet-50", "Top-1": resnet["test"]["accuracy"]})
    st.subheader("Accuracy on the same geographic test")
    goal = report.get("accuracy_target", 0.85)
    frame = pd.DataFrame(methods)
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, size=21).encode(
        x=alt.X("Top-1:Q", title="Top-1 accuracy", axis=alt.Axis(format="%", tickCount=6),
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Model:N", sort=frame["Model"].tolist(), title=None, axis=alt.Axis(labelOverlap=False)),
        color=alt.Color("Model:N", scale=alt.Scale(domain=["Extra Trees", "ResNet-50", "Majority guess"],
                                                 range=["#246b50", "#6484a3", "#a2aaa1"]), legend=None),
        tooltip=["Model", alt.Tooltip("Top-1:Q", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=6).encode(text=alt.Text("Top-1:Q", format=".1%"),
                                                        color=alt.value("#172a21"))
    line = alt.Chart(pd.DataFrame({"Target": [goal]})).mark_rule(
        strokeDash=[5, 4], color="#a65a31", strokeWidth=2
    ).encode(x=alt.X("Target:Q", title="Top-1 accuracy"), tooltip=[alt.Tooltip("Target:Q", format=".0%")])
    st.altair_chart((bars + labels + line).properties(height=135), width="stretch")
    st.caption(f"The dashed line marks the {goal:.0%} target. Accuracy is the share of all held-out "
               "images ranked correctly at number one, including uncertain predictions.")

    names = report["class_order"]
    recall_rows = []
    for name in names:
        index = names.index(name)
        total = sum(report["confusion_matrix"][index])
        correct = report["confusion_matrix"][index][index]
        recall_rows.append({"Species": common_names.get(name, name.capitalize()), "Model": "Extra Trees",
                            "Recall": correct / total if total else 0, "Correct": correct, "Test images": total})
        if resnet:
            other = resnet["classes"].index(name)
            row = resnet["test"]["confusion_matrix"][other]
            recall_rows.append({"Species": common_names.get(name, name.capitalize()), "Model": "ResNet-50",
                                "Recall": row[other] / sum(row) if sum(row) else 0,
                                "Correct": row[other], "Test images": sum(row)})
    recall = alt.Chart(pd.DataFrame(recall_rows)).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Recall:Q", axis=alt.Axis(format="%", tickCount=6), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Species:N", title=None),
        yOffset="Model:N",
        color=alt.Color("Model:N", scale=alt.Scale(domain=["Extra Trees", "ResNet-50"],
                                                  range=["#246b50", "#6484a3"])),
        tooltip=["Species", "Model", "Correct", "Test images", alt.Tooltip("Recall:Q", format=".1%")],
    )
    st.markdown("#### How often each species was recognized")
    st.altair_chart(recall.properties(height=260), width="stretch")
    st.caption("Recall shows the share of images of each species that the model ranked first. "
               "Check this chart alongside overall accuracy because the test set has more Neem images.")


def main():
    st.set_page_config(page_title="Indian aerial tree species classifier", page_icon="🌳", layout="wide")
    st.markdown("""<style>
    .block-container { max-width: 1190px; padding-top: 2.8rem; padding-bottom: 3rem; }
    [data-testid="stMetricValue"] { color: #246b50; font-weight: 680; }
    [data-testid="stHeadingWithActionElements"] h1 { letter-spacing: -.04em; }
    </style>""", unsafe_allow_html=True)
    st.caption("APPLIED COMPUTER VISION  /  RESEARCH DEMONSTRATION")
    st.title("Indian aerial tree species classifier")
    st.write("A geographic evaluation of five species using overhead SkySat imagery.")
    try:
        model_path = FULL_FEATURE_MODEL if FULL_FEATURE_MODEL.is_file() else MODEL
        bundle = cached_model(model_path, model_path.stat().st_mtime_ns)
    except FileNotFoundError:
        bundle = None
        st.info("Species predictions will appear here after an audited training run produces a model.")
    except Exception as error:
        bundle = None
        st.error(f"Could not load the project's model bundle. {error}")

    report = model_report(bundle)
    resnet = matching_resnet(report)
    overview, classify, evaluation, dataset, species = st.tabs(
        ["Overview", "Live demo", "Results", "Dataset", "Species"]
    )
    with overview:
        method_overview(report, resnet)
    with classify:
        demo_examples(bundle)
        st.markdown("#### Classify your own image")
        st.caption("Upload an overhead RGB crop centered on a single crown.")
        files = st.file_uploader("Crown images", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True, max_upload_size=10)
        if len(files) > 20:
            st.error("Choose at most 20 files per batch.")
            files = []
        if bundle and not bundle["validated"]:
            st.warning("This experimental model did not meet its geographic evaluation criteria.")
            if bundle["threshold"] > 1:
                st.caption("The validation run found no acceptable score cutoff. Every prediction is marked Uncertain.")
        if bundle:
            st.caption(f"Active model uses {len(bundle['feature_names'])} image features.")
        rows = []
        for file in files:
            with st.container(border=True):
                st.write(file.name)
                try:
                    rgb = decode(BytesIO(file.getvalue()))
                    if min(rgb.shape[:2]) < 3:
                        raise ValueError("The crop must be at least 3 × 3 pixels.")
                    image = Image.fromarray(rgb)
                    if max(image.size) < 180:
                        scale = 180 / max(image.size)
                        image = image.resize(tuple(max(1, round(x * scale)) for x in image.size),
                                             Image.Resampling.NEAREST)
                    st.image(image, caption=f"Native dimensions {rgb.shape[1]} × {rgb.shape[0]} px",
                             width=min(image.width, 420))
                    if not bundle:
                        continue
                    result = predict_rgb(bundle, rgb)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    st.error(f"Unsupported image. {error}")
                    rows.append({"file": file.name, "status": "Unsupported input"})
                    continue

                if result["status"] == "Uncertain":
                    st.warning("Uncertain prediction.")
                else:
                    st.subheader(result["candidates"][0][0].capitalize())
                for name, score in result["candidates"]:
                    common = bundle["common_names"].get(name)
                    label = f"{common} · {name.capitalize()}" if common else name.capitalize()
                    st.write(f"{label} · {score:.1%} model score")
                st.caption(f"Model {result['model_version']} · {result['elapsed_ms']:.1f} ms")
                for rank, (name, score) in enumerate(result["candidates"], start=1):
                    rows.append({"file": file.name, "status": result["status"], "rank": rank,
                                 "species": name, "model_score": score,
                                 "model_version": result["model_version"],
                                 "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if rows:
            # Prefix leading formula characters to keep uploaded filenames inert in spreadsheets.
            for row in rows:
                if row["file"].lstrip().startswith(("=", "+", "-", "@")):
                    row["file"] = "'" + row["file"]
            st.download_button("Download prediction CSV", pd.DataFrame(rows).to_csv(index=False),
                               "tree-predictions.csv", "text/csv")
        st.caption("Evaluated scope is SkySat-like overhead RGB. Unsupported species can still receive high model scores.")

    with dataset:
        show_audit()
        if report:
            split = pd.DataFrame(report["class_counts"]).fillna(0).astype(int)
            split.index = [bundle["common_names"].get(name, name.capitalize()) for name in split.index]
            st.markdown("#### Images used in the five-species experiment")
            st.dataframe(split.rename(columns={"train": "Training", "validation": "Validation", "test": "Test"}))
            st.caption("The split keeps whole geographic groups together. The audited release also includes "
                       "other species and records excluded during quality checks or deduplication.")
        st.markdown("[Planet’s dataset release](https://source.coop/planet/agroforestry-tree-species-identification-india)")
    with evaluation:
        if not report:
            st.info("Geographic evaluation will appear here after training.")
        else:
            result_charts(report, resnet, bundle["common_names"])
            with st.expander("Confusion matrix and experiment details"):
                names = report["class_order"]
                st.caption("Rows show dataset labels and columns show predictions.")
                short = [bundle["common_names"].get(name, name.capitalize()) for name in names]
                st.dataframe(pd.DataFrame(report["confusion_matrix"], index=short, columns=short))
                st.write("Held-out uncertainty policy")
                st.json(report["test_policy"])
                st.write("Development feature comparison")
                st.dataframe(pd.DataFrame(report["ablations"]), hide_index=True)
    with species:
        if not bundle:
            st.info("Supported species will appear here after training.")
        else:
            st.dataframe(pd.DataFrame(
                [(name.capitalize(), bundle["common_names"].get(name, ""))
                 for name in bundle["model"].classes_],
                columns=["Scientific name", "Common name"],
            ), hide_index=True)


if __name__ == "__main__":
    main()
