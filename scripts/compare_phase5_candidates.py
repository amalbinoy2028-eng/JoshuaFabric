"""Export common threshold tables and recall-vs-clean-burden plots."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("runs/phase5_controlled_nano")
OUT_CSV = ROOT / "threshold_comparison.csv"
OUT_JSON = ROOT / "matched_clean_burden.json"
OUT_PLOT = ROOT / "recall_clean_burden.png"


def load_variant(path: Path):
    report = json.loads(path.read_text(encoding="utf-8"))
    return report["metrics"]


def records():
    files = [
        ("RF-DETR Nano", "frozen_epoch7", "epoch0", ROOT / "control" / "epoch0_metrics.json"),
        ("RF-DETR Nano", "replay_control", "epoch1", ROOT / "control" / "epoch1_metrics.json"),
        ("RF-DETR Nano", "replay_control", "epoch2", ROOT / "control" / "epoch2_metrics.json"),
        ("RF-DETR Nano", "hardneg", "epoch1", ROOT / "hardneg" / "epoch1_metrics.json"),
        ("RF-DETR Nano", "spot", "epoch1", ROOT / "spot" / "epoch1_metrics.json"),
        ("RF-DETR Nano", "spot", "epoch2", ROOT / "spot" / "epoch2_metrics.json"),
        ("Faster R-CNN Mobile", "frozen_epoch7", "epoch7", ROOT / "mobile_phase4_epoch7" / "metrics.json"),
    ]
    output = []
    for model, variant, stage, path in files:
        if not path.is_file():
            continue
        metrics = load_variant(path)
        for split in ("dev_positive", "dev_spot", "dev_clean_hardneg"):
            for threshold, values in metrics[split]["thresholds"].items():
                output.append({"model": model, "variant": variant, "stage": stage,
                               "split": split, "threshold": float(threshold), **values})
    return output


def main():
    rows = records()
    if not rows:
        raise FileNotFoundError("No candidate metrics available")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    matched = []
    candidates = [
        ("frozen_epoch7", "epoch0", ROOT / "control" / "epoch0_metrics.json"),
        ("replay_control", "epoch1", ROOT / "control" / "epoch1_metrics.json"),
        ("replay_control", "epoch2", ROOT / "control" / "epoch2_metrics.json"),
        ("hardneg", "epoch1", ROOT / "hardneg" / "epoch1_metrics.json"),
        ("spot", "epoch1", ROOT / "spot" / "epoch1_metrics.json"),
        ("spot", "epoch2", ROOT / "spot" / "epoch2_metrics.json"),
        ("frozen_mobile", "epoch7", ROOT / "mobile_phase4_epoch7" / "metrics.json"),
    ]
    for variant, stage, path in candidates:
        if not path.is_file():
            continue
        metrics = load_variant(path)
        clean = metrics["dev_clean_hardneg"]["thresholds"]
        positive = metrics["dev_spot"]["thresholds"]
        for max_alert in (0.01, 0.05, 0.10, 0.20):
            valid = [float(t) for t, value in clean.items() if value["alert_rate"] <= max_alert]
            if not valid:
                matched.append({"variant": variant, "stage": stage,
                                "max_clean_image_alert_rate": max_alert, "threshold": None})
                continue
            choices = []
            for threshold in valid:
                key = str(threshold)
                value = positive[key]
                choices.append((value["box_recall_iou25"], value["box_recall_iou50"], threshold))
            recall25, recall50, threshold = max(choices)
            matched.append({"variant": variant, "stage": stage,
                            "max_clean_image_alert_rate": max_alert,
                            "threshold": threshold,
                            "observed_clean_image_alert_rate": clean[str(threshold)]["alert_rate"],
                            "fabricspot_box_count": metrics["dev_spot"]["targets"],
                            "fabricspot_recall_iou25": recall25,
                            "fabricspot_hits_iou25": positive[str(threshold)]["hits_iou25"],
                            "fabricspot_recall_iou50": recall50,
                            "fabricspot_hits_iou50": positive[str(threshold)]["hits_iou50"]})
    OUT_JSON.write_text(json.dumps(matched, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for variant, stage, path in candidates:
        if not path.is_file():
            continue
        metrics = load_variant(path)
        clean = metrics["dev_clean_hardneg"]["thresholds"]
        for split, label in (("dev_positive", "Phase 4 development"), ("dev_spot", "FabricSpot validation")):
            positive = metrics[split]["thresholds"]
            x = [clean[t]["alert_rate"] * 100 for t in clean]
            y = [positive[t]["box_recall_iou25"] * 100 for t in positive]
            axes[0 if split == "dev_positive" else 1].plot(x, y, marker="o", label=f"{variant} {stage}")
    for ax, title in zip(axes, ("Phase 4 positive development boxes", "FabricSpot stain/spot validation boxes"), strict=True):
        ax.set(title=title, xlabel="Held-out reviewed clean crops flagged (%)", ylabel="Matched box recall @ IoU 0.25 (%)")
        ax.grid(True, alpha=0.25)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
    fig.suptitle("Development recall versus clean-image alert burden\nNo AP or precision: positives may be non-exhaustively annotated")
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=160)
    plt.close(fig)
    print(json.dumps({"threshold_csv": str(OUT_CSV.resolve()),
                      "matched_clean_burden": str(OUT_JSON.resolve()),
                      "plot": str(OUT_PLOT.resolve()), "rows": len(rows),
                      "matched": matched}, indent=2))


if __name__ == "__main__":
    main()
