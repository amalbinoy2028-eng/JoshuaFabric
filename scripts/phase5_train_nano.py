"""Fine-tune RF-DETR Nano from Phase 4 with audited spot boxes and mined negatives."""

import hashlib
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path[:0] = ["downloads/visiondeps", "downloads/upstream/rf-detr/src"]

import numpy as np
import torch
from torchvision.ops import box_convert, nms

from localization_geometry import maximum_cardinality_iou_assignment, box_iou


ROOT = Path("runs/phase5_spot_hardneg")
MANIFEST = ROOT / "manifest.json"
OUTPUT = ROOT / "nano"
BASE_CHECKPOINT = Path("runs/phase4/nano/best.pt")
PRETRAIN = Path("downloads/rf-detr-nano.pth")
EPOCHS = 3
BATCH = 8
SEED = 431
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.2908806204795838, 0.35, 0.40, 0.50, 0.60, 0.80]

torch.set_num_threads(3)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(*values):
    print(*values, flush=True)
    with (OUTPUT / "log.txt").open("a", encoding="utf-8") as stream:
        print(*values, file=stream, flush=True)


manifest_sha = sha256(MANIFEST)
base_sha = sha256(BASE_CHECKPOINT)
download_sha = sha256(PRETRAIN)
manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
if not manifest.get("test_manifest_read") is False:
    raise ValueError("Prepared manifest does not declare the locked test split untouched")
if manifest["base_checkpoint_sha256"] != base_sha:
    raise ValueError("Prepared manifest/base checkpoint hash mismatch")
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "predictions").mkdir(exist_ok=True)
(OUTPUT / "checkpoints").mkdir(exist_ok=True)

from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.models.lwdetr import build_criterion_from_config

torch.manual_seed(SEED)
random.seed(SEED)
rf = RFDETRNano(pretrain_weights=str(PRETRAIN.resolve()), device="cuda")
model = rf.model.model
model.reinitialize_detection_head(2)
cfg = rf.model_config.model_copy(update={"num_classes": 1})
criterion, _ = build_criterion_from_config(cfg, TrainConfig(dataset_dir="datasets"))
criterion.cuda()
model.backbone.requires_grad_(False)
model.cuda()

control = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
if control.get("name") != "nano" or int(control.get("epoch", -1)) != 7:
    raise ValueError("Expected the frozen Phase 4 Nano epoch 7 checkpoint")
model.load_state_dict(control["model"])
del control
optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                              lr=5e-5, weight_decay=1e-4)

mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]


def array_for(row):
    path = row.get("cache_path")
    if not path:
        path = str(Path("datasets/derived/phase4/nano") / f"{row['key']}.npy")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (384, 384, 3) or array.dtype != np.uint8:
        raise ValueError(f"Bad Nano cache entry {path}: {array.shape}/{array.dtype}")
    return array


def make_batch(rows, rng=None):
    images, targets = [], []
    for row in rows:
        image_array = np.asarray(array_for(row)).copy()
        image = torch.from_numpy(image_array).permute(2, 0, 1).to("cuda", non_blocking=True).float().div_(255)
        boxes = torch.tensor(row["boxes"], device="cuda", dtype=torch.float32).reshape(-1, 4)
        if rng is not None and rng.random() < 0.5:
            image = image.flip(2)
            if len(boxes):
                boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        images.append((image - mean) / std)
        targets.append({"boxes": box_convert(boxes, "xyxy", "cxcywh"),
                        "labels": torch.zeros((len(boxes),), dtype=torch.long, device="cuda")})
    return torch.stack(images), targets


@torch.no_grad()
def predict(rows, label):
    model.eval()
    results = []
    for start in range(0, len(rows), 4):
        subset = rows[start:start + 4]
        images, _ = make_batch(subset)
        output = model(images)
        for row, boxes, logits in zip(subset, output["pred_boxes"], output["pred_logits"], strict=True):
            boxes = box_convert(boxes, "cxcywh", "xyxy").clamp(0, 1)
            scores = logits[:, 0].sigmoid()
            keep = nms(boxes, scores, 0.50)[:20]
            results.append({"sha": row["sha"], "pred": torch.cat([boxes[keep], scores[keep, None]], 1).cpu().tolist()})
    path = OUTPUT / "predictions" / f"{label}.json"
    path.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    return results


def evaluate_rows(rows, predictions, is_clean=False):
    result = {"images": len(rows), "targets": sum(len(row["boxes"]) for row in rows), "thresholds": {}}
    for threshold in THRESHOLDS:
        flagged = 0
        boxes_total = hits25 = hits50 = small_total = small_hits = image_hits = 0
        predictions_total = 0
        source_counts = defaultdict(lambda: [0, 0, 0, 0])
        for row, prediction in zip(rows, predictions, strict=True):
            if row["sha"] != prediction["sha"]:
                raise ValueError("Prediction/manifest order mismatch")
            boxes = [item[:4] for item in prediction["pred"] if item[4] >= threshold]
            flagged += bool(boxes)
            predictions_total += len(boxes)
            if is_clean:
                continue
            truth = row["boxes"]
            matrix = [[box_iou(pred, target) for target in truth] for pred in boxes]
            hit25 = len(maximum_cardinality_iou_assignment(matrix, 0.25))
            hit50 = len(maximum_cardinality_iou_assignment(matrix, 0.50))
            width, height = row["size"]
            tiny = [box for box in truth if (box[2] - box[0]) * width * (box[3] - box[1]) * height <= 256]
            tiny_matrix = [[box_iou(pred, target) for target in tiny] for pred in boxes]
            tiny_hit = len(maximum_cardinality_iou_assignment(tiny_matrix, 0.25))
            boxes_total += len(truth)
            hits25 += hit25
            hits50 += hit50
            small_total += len(tiny)
            small_hits += tiny_hit
            image_hits += bool(hit25)
            count = source_counts[row.get("source", "all")]
            count[0] += len(truth)
            count[1] += hit25
            count[2] += hit50
            count[3] += len(tiny)
        measure = {"clean_images_flagged": flagged, "clean_image_alert_rate": flagged / max(1, len(rows)),
                   "predictions": predictions_total}
        if not is_clean:
            measure.update({"box_recall_iou25": hits25 / max(1, boxes_total),
                            "box_recall_iou50": hits50 / max(1, boxes_total),
                            "box_hits_iou25": hits25, "box_hits_iou50": hits50,
                            "box_count": boxes_total, "tiny_recall_iou25": small_hits / max(1, small_total),
                            "tiny_hits_iou25": small_hits, "tiny_boxes": small_total,
                            "image_recall_iou25": image_hits / max(1, len(rows)),
                            "per_source": {key: {"boxes": value[0], "hits_iou25": value[1],
                                                 "hits_iou50": value[2], "tiny_boxes": value[3]}
                                           for key, value in source_counts.items()}})
        result["thresholds"][str(threshold)] = measure
    return result


def evaluate_all(epoch_name):
    splits = [("val", manifest["val"], False),
              ("spot_val", manifest["spot_val"], False),
              ("clean_challenge", manifest["clean_challenge"], True)]
    metrics = {}
    for split, rows, clean in splits:
        predictions = predict(rows, f"{epoch_name}_{split}")
        metrics[split] = evaluate_rows(rows, predictions, clean)
    (OUTPUT / f"{epoch_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(epoch_name, {split: {".05": values["thresholds"]["0.05"],
                            ".5": values["thresholds"]["0.5"]}
                     for split, values in metrics.items()})
    return metrics


last_path = OUTPUT / "last.pt"
history_path = OUTPUT / "history.json"
start_epoch = 1
history = []
if last_path.exists():
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    if last.get("manifest_sha256") != manifest_sha or last.get("base_sha256") != base_sha:
        raise ValueError("Existing Phase 5 checkpoint belongs to another manifest/base")
    model.load_state_dict(last["model"])
    optimizer.load_state_dict(last["optimizer"])
    torch.set_rng_state(last["cpu_rng"])
    torch.cuda.set_rng_state(last["cuda_rng"])
    start_epoch = int(last["epoch"]) + 1
    history = last["history"]
    del last
    log("resume", "next_epoch", start_epoch)
elif not (OUTPUT / "epoch0_metrics.json").exists():
    evaluate_all("epoch0")

for epoch in range(start_epoch, EPOCHS + 1):
    began = time.perf_counter()
    model.train()
    model.backbone.eval()
    rng = random.Random(SEED + epoch)
    order = rng.sample(manifest["train"], len(manifest["train"]))
    losses = []
    for offset in range(0, len(order), BATCH):
        rows = order[offset:offset + BATCH]
        images, targets = make_batch(rows, rng)
        optimizer.zero_grad(set_to_none=True)
        components = criterion(model(images), targets)
        loss = sum(value * criterion.weight_dict[key] for key, value in components.items()
                   if key in criterion.weight_dict)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in epoch {epoch} at row {offset}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if offset and offset % 512 == 0:
            log("epoch", epoch, "rows", offset, "loss", round(float(np.mean(losses)), 5),
                "elapsed_s", round(time.perf_counter() - began, 1))

    metrics = evaluate_all(f"epoch{epoch}")
    row = {"epoch": epoch, "mean_loss": float(np.mean(losses)), "seconds": time.perf_counter() - began,
           "gpu_peak_mb": torch.cuda.max_memory_allocated() / 1e6,
           "metrics": {split: {threshold: data["thresholds"][threshold]
                               for threshold in ("0.05", "0.5")}
                       for split, data in metrics.items()}}
    history.append(row)
    torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "history": history, "manifest_sha256": manifest_sha, "base_sha256": base_sha,
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, OUTPUT / "temp.pt")
    (OUTPUT / "temp.pt").replace(last_path)
    torch.save({"epoch": epoch, "model": model.state_dict(), "manifest_sha256": manifest_sha,
                "base_sha256": base_sha}, OUTPUT / "checkpoints" / f"epoch{epoch}.pt")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    log("epoch_complete", row)

log("finished", "phase5_spot_hardneg", "epochs", len(history), "manifest", manifest_sha)
