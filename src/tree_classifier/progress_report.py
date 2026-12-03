"""Record live project status and experiment outputs in PROGRESS_UPDATE.md."""

import json
import os
from pathlib import Path
from time import sleep
from datetime import datetime
from zoneinfo import ZoneInfo

from .audit import ROOT

DATA = ROOT / "data/wetveg2mm"
RESULTS = ROOT / "results/wetveg_karanj"
REPORT = ROOT / "PROGRESS_UPDATE.md"
MARKER = "<!-- live status follows -->"
TOTAL = 1619064893


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def running(pid_file, token):
    try:
        pid = int(pid_file.read_text())
        return token.encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def candidates(lines):
    result = read_json(ROOT / "results/imbalance_164.json")
    if not result or not result["candidates"]:
        return
    best = max(result["candidates"], key=lambda r: r["mean_accuracy"])
    best_macro = max(result["candidates"], key=lambda r: r["mean_macro_f1"])
    baseline = result["candidates"][0]
    lines += [
        f"- Weighting and estimator study has produced {len(result['candidates'])} candidates. "
        f"Best mean development accuracy {best['mean_accuracy']:.2%} versus "
        f"{baseline['mean_accuracy']:.2%} for the baseline.",
        f"- Best mean development macro-F1 {best_macro['mean_macro_f1']:.3f} versus "
        f"{baseline['mean_macro_f1']:.3f}. "
        "[Fold metrics](results/imbalance_164.json)",
    ]


def main():
    while True:
        now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %B %Y, %H:%M:%S IST")
        archive = DATA / "WetVeg-2mm.zip"
        started = running(DATA / "download.pid", "data/wetveg2mm/download.sh")
        pipeline = running(DATA / "pipeline.pid", "run_wetveg_pilot.sh")
        balancing = running(RESULTS / "imbalance.pid", "src.tree_classifier.balance_experiment")
        orientation = running(RESULTS / "orientation.pid", "src.tree_classifier.orientation_experiment")
        color = running(RESULTS / "color.pid", "src.tree_classifier.color_experiment")
        confirming = running(RESULTS / "confirm.pid", "src.tree_classifier.confirm_improvements")
        if archive.exists():
            status = "WetVeg archive downloaded and verified against the published checksum."
        else:
            try:
                received = (DATA / "WetVeg-2mm.zip.part").stat().st_size
            except FileNotFoundError:
                received = 0
            status = f"WetVeg transferred {received / 1e6:,.1f} MB of {TOTAL / 1e6:,.1f} MB ({received / TOTAL:.1%})."
            if not started and not pipeline:
                status += " Download and pipeline processes have exited."
        lines = [f"## Live status as of {now}", "", f"- {status}"]
        audit = read_json(RESULTS / "audit.json")
        comparison = read_json(RESULTS / "comparison.json")
        if audit:
            count = audit["scale_eligible_polygons"]
            lines.append(f"- The pixel audit retained {count['0.25']} WetVeg polygons at 0.25 m/pixel "
                         f"and {count['0.5']} at 0.50 m/pixel. [Audit](results/wetveg_karanj/audit.json)")
        if comparison:
            for name, entry in comparison["variants"].items():
                lines.append(f"- {name.replace('_', ' ')} scored {entry['mean_accuracy']:.2%} "
                             f"mean development accuracy with {entry['added_per_training_fold']} added samples per fold.")
            if comparison.get("augmentation_blocker"):
                lines.append(f"- {comparison['augmentation_blocker']}.")
            lines.append("- [WetVeg comparison](results/wetveg_karanj/comparison.json)")
        candidates(lines)
        for title, filename, active in (
            ("Rotation", "orientation_164.json", orientation),
            ("Exposure and color", "color_normalization_164.json", color),
        ):
            experiment = read_json(ROOT / "results" / filename)
            if experiment:
                winner, best = max(experiment.items(), key=lambda item: item[1]["mean_accuracy"])
                lines.append(f"- {title} study finished. Best mean development accuracy "
                             f"{best['mean_accuracy']:.2%} using {winner.replace('_', ' ')}. "
                             f"[Fold metrics](results/{filename})")
            elif active:
                lines.append(f"- {title} study is running.")
        field_audit = read_json(ROOT / "data/field_references/audit.json")
        if field_audit:
            lines.append(f"- Mula River field inventory has {field_audit['coordinate_records']} target-species observations "
                         f"with coordinates. Planet and the two OpenAerialMap catalogs supplied no compatible coverage "
                         f"of the study area. [Source audit](data/field_references/audit.json)")
        validation = read_json(ROOT / "results/validation_improvements_164.json")
        if validation:
            for name, result in validation["candidates"].items():
                lines.append(f"- Separate validation groups, {name.replace('_', ' ')} "
                             f"{result['accuracy']:.2%} accuracy and {result['macro_f1']:.3f} macro-F1 "
                             f"across {validation['n']:,} images.")
            lines.append("- [Separate validation results](results/validation_improvements_164.json)")
        elif confirming:
            lines.append("- Confirmation on the original geographic validation groups is running.")
        lines.append("- The 85% target remains unverified. Development scores describe tuning performance.")
        lines.append("- [Download log](results/wetveg_karanj/download.log) · [Pipeline log](results/wetveg_karanj/pipeline.log)")
        prior = REPORT.read_text()
        before = prior.split(MARKER, 1)[0].rstrip()
        tmp = REPORT.with_suffix(".live.tmp")
        tmp.write_text(before + "\n\n" + MARKER + "\n\n" + "\n".join(lines) + "\n")
        os.replace(tmp, REPORT)
        if not any((started, pipeline, balancing, orientation, color, confirming)):
            return
        sleep(30)


if __name__ == "__main__":
    main()
