"""Train or resume one paired RF-DETR Nano hard-negative experiment on CUDA."""

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path[:0] = ["downloads/visiondeps", "downloads/upstream/rf-detr/src"]

import numpy as np
import torch
from torchvision.ops import box_convert, nms

from localization_geometry import box_iou, maximum_cardinality_iou_assignment


BASE_CHECKPOINT = Path("runs/phase4/nano/best.pt")
PRETRAIN = Path("downloads/rf-detr-nano.pth")
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80]
SEED = 431
BATCH = 8
torch.set_num_threads(3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("control", "hardneg", "spot", "stain_pattern", "combined", "small_spot"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase5_controlled_nano"))
    parser.add_argument("--initial-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--reuse-reference-evaluation", action="store_true",
                        help="Skip the initial evaluation when the identical initialization is scored separately")
    parser.add_argument("--epochs", type=int, default=1, help="total target epochs, including any completed epochs")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least one")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to silently train on CPU")

    manifest_path = args.root / f"{args.variant}_manifest.json"
    output = args.root / args.variant
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256(manifest_path)
    base_sha = sha256(args.initial_checkpoint)
    if manifest["base_checkpoint_sha256"] != base_sha or manifest["variant"] != args.variant:
        raise ValueError("Manifest/checkpoint/variant mismatch")
    if len(manifest["train"]) != manifest["train_rows"]:
        raise ValueError("Training row count differs from the paired manifest budget")

    torch.manual_seed(SEED)
    random.seed(SEED)
    from rfdetr import RFDETRNano
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config

    rf = RFDETRNano(pretrain_weights=str(PRETRAIN.resolve()), device="cuda")
    model = rf.model.model
    model.reinitialize_detection_head(2)
    cfg = rf.model_config.model_copy(update={"num_classes": 1})
    criterion, _ = build_criterion_from_config(cfg, TrainConfig(dataset_dir="datasets"))
    criterion.cuda()
    model.backbone.requires_grad_(False)
    model.cuda()
    initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
    if not ((initial.get("name") == "nano" and initial.get("epoch") == 7)
            or (initial.get("variant") == "stain_pattern" and "manifest_sha256" in initial)):
        raise ValueError("Expected an audited Nano initialization")
    model.load_state_dict(initial["model"])
    del initial
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=5e-5, weight_decay=1e-4)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    def image_tensor(row, augment_rng=None):
        array = np.load(row["cache_path"], mmap_mode="r", allow_pickle=False)
        if array.shape != (384, 384, 3) or array.dtype != np.uint8:
            raise ValueError(f"Bad cached image {row['cache_path']}: {array.shape}/{array.dtype}")
        image = torch.from_numpy(np.asarray(array).copy()).permute(2, 0, 1).to("cuda", non_blocking=True).float().div_(255)
        boxes = torch.tensor(row["boxes"], dtype=torch.float32, device="cuda").reshape(-1, 4)
        if augment_rng is not None and augment_rng.random() < 0.5:
            image = image.flip(2)
            if len(boxes):
                boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        return (image - mean) / std, boxes

    def batch(rows, augment_rng=None):
        images, targets = [], []
        for row in rows:
            image, boxes = image_tensor(row, augment_rng)
            images.append(image)
            targets.append({"boxes": box_convert(boxes, "xyxy", "cxcywh"),
                            "labels": torch.zeros(len(boxes), dtype=torch.long, device="cuda")})
        return torch.stack(images), targets

    @torch.inference_mode()
    def predict(rows, label):
        model.eval()
        records = []
        batch_ms = []
        for start in range(0, len(rows), 4):
            part = rows[start:start + 4]
            torch.cuda.synchronize()
            began = time.perf_counter()
            images, _ = batch(part)
            output_rows = model(images)
            for row, boxes, logits in zip(part, output_rows["pred_boxes"], output_rows["pred_logits"], strict=True):
                boxes = box_convert(boxes, "cxcywh", "xyxy").clamp(0, 1)
                scores = logits[:, 0].sigmoid()
                keep = nms(boxes, scores, 0.50)[:20]
                pred = torch.cat([boxes[keep], scores[keep, None]], 1).cpu().tolist()
                records.append({"sha": row["sha"], "pred": pred})
            torch.cuda.synchronize()
            batch_ms.append((time.perf_counter() - began) * 1000 / len(part))
        path = output / "predictions" / f"{label}.json"
        path.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
        return records, float(np.mean(batch_ms)) if batch_ms else 0.0

    def evaluate(rows, records, clean=False):
        if len(rows) != len(records):
            raise ValueError("Prediction count does not match manifest")
        result = {"images": len(rows), "targets": 0 if clean else sum(len(r["boxes"]) for r in rows),
                  "thresholds": {}}
        for threshold in THRESHOLDS:
            flagged = predictions = hits25 = hits50 = tiny_n = tiny_hits = 0
            source_stats = {}
            for row, rec in zip(rows, records, strict=True):
                if row["sha"] != rec["sha"]:
                    raise ValueError("Prediction/manifest SHA order mismatch")
                boxes = [item[:4] for item in rec["pred"] if item[4] >= threshold]
                flagged += int(bool(boxes))
                predictions += len(boxes)
                if clean:
                    continue
                truth = row["boxes"]
                matrix = [[box_iou(pred, target) for target in truth] for pred in boxes]
                hit25 = len(maximum_cardinality_iou_assignment(matrix, 0.25))
                hit50 = len(maximum_cardinality_iou_assignment(matrix, 0.50))
                width, height = row["size"]
                tiny = [box for box in truth if (box[2] - box[0]) * width * (box[3] - box[1]) * height <= 256]
                tiny_matrix = [[box_iou(pred, target) for target in tiny] for pred in boxes]
                tiny_hit = len(maximum_cardinality_iou_assignment(tiny_matrix, 0.25))
                hits25 += hit25
                hits50 += hit50
                tiny_n += len(tiny)
                tiny_hits += tiny_hit
                key = row.get("source", "all")
                values = source_stats.setdefault(key, [0, 0, 0])
                values[0] += len(truth)
                values[1] += hit25
                values[2] += hit50
            metrics = {"flagged_images": flagged, "alert_rate": flagged / max(1, len(rows)),
                       "predictions": predictions}
            if not clean:
                metrics.update({"hits_iou25": hits25, "hits_iou50": hits50,
                                "box_recall_iou25": hits25 / max(1, result["targets"]),
                                "box_recall_iou50": hits50 / max(1, result["targets"]),
                                "tiny_hits_iou25": tiny_hits, "tiny_boxes": tiny_n,
                                "tiny_recall_iou25": tiny_hits / max(1, tiny_n),
                                "per_source": {key: {"boxes": vals[0], "hits_iou25": vals[1], "hits_iou50": vals[2]}
                                               for key, vals in source_stats.items()}})
            result["thresholds"][str(threshold)] = metrics
        return result

    def evaluate_all(stage):
        split_specs = (("dev_positive", manifest["dev_positive"], False),
                       ("dev_spot", manifest["dev_spot"], False),
                       ("dev_clean_hardneg", manifest["dev_clean_hardneg"], True))
        results, speed = {}, {}
        for name, rows, clean in split_specs:
            preds, ms = predict(rows, f"{stage}_{name}")
            results[name] = evaluate(rows, preds, clean)
            speed[name] = ms
        report = {"stage": stage, "device": torch.cuda.get_device_name(0),
                  "device_name": "cuda:0", "mean_batch_ms_per_image": speed,
                  "metrics": results, "manifest_sha256": manifest_sha,
                  "base_checkpoint_sha256": base_sha}
        (output / f"{stage}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"stage": stage,
                          "val": {t: results["dev_positive"]["thresholds"][t] for t in ("0.05", "0.5")},
                          "spot_val": {t: results["dev_spot"]["thresholds"][t] for t in ("0.05", "0.5")},
                          "heldout_clean": {t: results["dev_clean_hardneg"]["thresholds"][t] for t in ("0.05", "0.5")},
                          "ms_per_image": speed,
                          "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)}, indent=2), flush=True)
        return report

    last_path = output / "last.pt"
    history_path = output / "history.json"
    start_epoch, history = 1, []
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last.get("manifest_sha256") != manifest_sha or last.get("base_sha256") != base_sha:
            raise ValueError("Refusing to resume another experiment's checkpoint")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        torch.set_rng_state(last["cpu_rng"])
        torch.cuda.set_rng_state(last["cuda_rng"])
        start_epoch, history = int(last["epoch"]) + 1, last["history"]
        print("resume", "next_epoch", start_epoch, "manifest", manifest_sha, flush=True)
    elif (not args.reuse_reference_evaluation and args.variant != "combined"
          and not (output / "epoch0_metrics.json").exists()):
        torch.cuda.reset_peak_memory_stats()
        evaluate_all("epoch0")

    if start_epoch > args.epochs:
        print("already_complete", "last_epoch", start_epoch - 1, "requested", args.epochs, flush=True)
        return
    for epoch in range(start_epoch, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        model.train()
        model.backbone.eval()
        augment_rng = random.Random(SEED + epoch)
        order = random.Random(SEED + epoch).sample(manifest["train"], len(manifest["train"]))
        losses = []
        for offset in range(0, len(order), BATCH):
            images, targets = batch(order[offset:offset + BATCH], augment_rng)
            optimizer.zero_grad(set_to_none=True)
            components = criterion(model(images), targets)
            loss = sum(value * criterion.weight_dict[key] for key, value in components.items()
                       if key in criterion.weight_dict)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, row {offset}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if offset and offset % 512 == 0:
                print("epoch", epoch, "rows", offset, "loss", round(float(np.mean(losses)), 5),
                      "elapsed_s", round(time.perf_counter() - began, 1), flush=True)

        metrics = evaluate_all(f"epoch{epoch}")
        row = {"epoch": epoch, "mean_loss": float(np.mean(losses)),
               "seconds": time.perf_counter() - began,
               "updates": (len(order) + BATCH - 1) // BATCH,
               "gpu_peak_mb": torch.cuda.max_memory_allocated() / 1e6,
               "gpu": torch.cuda.get_device_name(0), "metrics_file": f"epoch{epoch}_metrics.json"}
        history.append(row)
        temporary = output / "temp.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "manifest_sha256": manifest_sha, "base_sha256": base_sha,
                    "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "seed": SEED, "variant": args.variant}, temporary)
        temporary.replace(last_path)
        shutil.copyfile(last_path, output / f"epoch{epoch}.pt")
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print("epoch_complete", json.dumps({**row, "variant": args.variant,
                                             "manifest_sha256": manifest_sha,
                                             "metrics": metrics["metrics"]}, separators=(",", ":")), flush=True)

    print("finished", args.variant, "epochs", len(history), "manifest", manifest_sha, flush=True)


if __name__ == "__main__":
    main()
