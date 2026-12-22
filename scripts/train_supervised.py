"""Train and test the FabricVision segmentation and defect classification models."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

from filelock import FileLock, Timeout
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models

CLASSES = ["hole", "stain", "thread damage"]
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]


def segmentation(split, manifest_dir=None):
    manifest_dir = Path(manifest_dir or "manifests/unet")
    rows = list(csv.DictReader((manifest_dir / f"{split}.csv").open(encoding="utf-8")))
    records = []
    for row in rows:
        width, height = int(row["width"]), int(row["height"])
        side = min(width, height)
        if width == height:
            boxes = [(0, 0, width, height)]
        else:
            positions = sorted(set(range(0, width - side + 1, 192)) | {width - side})
            boxes = [(x, 0, x + side, side) for x in positions]
        masks = json.loads(row["mask_paths"])
        for box in boxes:
            positive = False
            for path in masks:
                with Image.open(path) as mask:
                    positive |= mask.crop(box).convert("L").getbbox() is not None
            records.append((row["path"], box, masks, int(positive), row["dataset"]))
    if split == "train":
        positives = [item for item in records if item[3]]
        normals = [item for item in records if not item[3]]
        records = positives + random.Random(42).sample(normals, min(len(normals), len(positives) * 3))
    return records


def classification():
    directory = next(Path("datasets/FabriD-V5").rglob("*annotation dataset*"))
    names = next(line for line in (directory / "data.yaml").read_text().splitlines() if line.startswith("names:"))
    import ast
    source_classes = ast.literal_eval(names.split(":", 1)[1].strip())
    mapping = {}
    for index, name in enumerate(source_classes):
        name = name.lower()
        if "hole" in name or "tear" in name:
            mapping[index] = 0
        elif "stain" in name or "discolor" in name:
            mapping[index] = 1
        elif "missing yarn" in name or "broken stitch" in name or "broken end" in name or "thread" in name:
            mapping[index] = 2
        else:
            mapping[index] = None
    if {value for value in mapping.values() if value is not None} != {0, 1, 2}:
        raise ValueError(f"Unexpected class taxonomy: {source_classes}")
    from evaluate_fabrid_patchcore import fingerprint

    records, prior_names, signatures = {}, set(), []
    for split in ("test", "valid", "train"):
        split_records, new_signatures, group_names = [], [], set()
        reference = np.asarray(signatures, dtype=np.uint64)
        for path in sorted((directory / split / "images").iterdir()):
            group = path.stem.split(".rf.")[0]
            if group in prior_names:
                continue
            lines = (directory / split / "labels" / f"{path.stem}.txt").read_text().splitlines()
            if not any(lines):
                continue
            _, digest, (width, height) = fingerprint(path)
            if reference.size and np.any(np.bitwise_count(reference ^ np.uint64(digest)) <= 4):
                continue
            group_names.add(group)
            new_signatures.append(digest)
            for line in lines:
                if not line.strip():
                    continue
                label, *coords = line.split()
                mapped = mapping[int(label)]
                if mapped is None:
                    continue
                if len(coords) < 6:
                    continue
                xs = [float(x) * width for x in coords[::2]]
                ys = [float(y) * height for y in coords[1::2]]
                pad = max(6, .2 * max(max(xs)-min(xs), max(ys)-min(ys)))
                box = (max(0, int(min(xs)-pad)), max(0, int(min(ys)-pad)),
                       min(width, int(max(xs)+pad+1)), min(height, int(max(ys)+pad+1)))
                split_records.append((str(path), box, [], mapped, "FabriD"))
        records[{"valid": "val"}.get(split, split)] = split_records
        prior_names.update(group_names)
        signatures.extend(new_signatures)
    return records


class Fabric(Dataset):
    def __init__(self, rows, segment, training=False):
        self.rows, self.segment, self.training = rows, segment, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, box, masks, label, _ = self.rows[index]
        size = 256 if self.segment else 160
        with Image.open(path) as source:
            rgb = np.array(source.convert("RGB").crop(box).resize((size, size), Image.Resampling.BILINEAR))
        target = np.zeros((size, size), dtype=bool) if self.segment else label
        for path in masks:
            with Image.open(path) as source:
                mask = np.array(source.convert("L").crop(box).resize((size, size), Image.Resampling.NEAREST))
            target |= mask > 0
        if self.training and random.random() < .5:
            rgb = rgb[:, ::-1].copy()
            if self.segment:
                target = target[:, ::-1].copy()
        return torch.from_numpy(rgb).permute(2, 0, 1), (torch.from_numpy(target)[None] if self.segment else target), index


def normalized(images, device):
    inputs = images.to(device, non_blocking=True, memory_format=torch.channels_last).float() / 255
    return (inputs - MEAN.to(device)) / STD.to(device)


def make_model(segment, pretrained, architecture="mobilenet_v3_small", num_classes=3):
    if segment:
        import segmentation_models_pytorch as smp
        model = smp.Unet("resnet34", encoder_weights=None, classes=1)
        if pretrained:
            state = models.resnet34(weights=models.ResNet34_Weights.DEFAULT).state_dict()
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            model.encoder.load_state_dict(state, strict=False)
        return model
    from torch import nn
    if architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif architecture == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif architecture == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported classifier architecture: {architecture}")
    return model


def classifier_head(model):
    return model.classifier


def configure_classifier_epoch(model, architecture, head_only):
    """Train the new head first; then unfreeze only the last two feature stages."""
    head_parameters = {id(parameter) for parameter in classifier_head(model).parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in head_parameters)
    if not head_only:
        stages = list(model.features.children())
        for stage in stages[-2:]:
            for parameter in stage.parameters():
                parameter.requires_grad_(True)


@torch.inference_mode()
def evaluate(model, loader, segment, thresholds):
    model.eval()
    counts = {str(t): np.zeros(6, dtype=np.int64) for t in thresholds}
    labels, predictions, confidence = [], [], []
    for image, target, _ in loader:
        image = normalized(image, "cuda")
        with torch.autocast("cuda"):
            output = model(image).float().sigmoid() if segment else model(image).float().softmax(1)
        if not segment:
            score, prediction = output.cpu().max(1)
            labels.extend(target.tolist())
            predictions.extend(prediction.tolist())
            confidence.extend(score.tolist())
            continue
        actual = target.cuda().bool()
        present = actual.flatten(1).any(1)
        for cutoff in thresholds:
            pred = output > cutoff
            flagged = pred.flatten(1).any(1)
            counts[str(cutoff)] += torch.stack([
                (pred & actual).sum(), (pred & ~actual).sum(), (~pred & actual).sum(),
                (flagged & present).sum(), (flagged & ~present).sum(), present.sum(),
            ]).cpu().numpy()
    if not segment:
        report = classification_report(labels, predictions, labels=list(range(3)), target_names=CLASSES,
                                       output_dict=True, zero_division=0)
        reject = {}
        for threshold in thresholds:
            accepted = [i for i, score in enumerate(confidence) if score >= threshold]
            reject[str(threshold)] = {"accepted": len(accepted), "total": len(labels),
                                     "accepted_accuracy": sum(labels[i] == predictions[i] for i in accepted) / max(1, len(accepted))}
        return {"classification": report, "confidence_thresholds": reject,
                "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist()}
    return {key: {"dice": 2 * int(tp) / max(1, int(2 * tp + fp + fn)),
                  "iou": int(tp) / max(1, int(tp + fp + fn)), "positive_tile_recall": int(hit) / max(1, int(pos)),
                  "normal_tile_false_alarms": int(false), "positive_tiles": int(pos)}
            for key, (tp, fp, fn, hit, false, pos) in counts.items()}


def save(state, path):
    staging = path.with_suffix(".part")
    torch.save(state, staging)
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["unet", "mobilenet"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int,
                        help="Fix optimizer steps per epoch while comparing data mixes")
    parser.add_argument("--sampler", choices=["label", "source-label"], default="label",
                        help="Balance binary labels (default) or each source × label group")
    parser.add_argument("--reuse-manifests", action="store_true")
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize model weights from a prior best checkpoint; start a fresh optimizer")
    parser.add_argument("--architecture", choices=["mobilenet_v3_small", "mobilenet_v3_large",
                        "efficientnet_b0", "convnext_tiny"], default="mobilenet_v3_small")
    parser.add_argument("--learning-rate", type=float, default=.00025)
    parser.add_argument("--backbone-lr", type=float, default=.00005)
    parser.add_argument("--freeze-epochs", type=int, default=0,
                        help="For classifiers, train only the final classifier head for this many epochs")
    parser.add_argument("--defer-test", action="store_true",
                        help="Do not access the test split during candidate training; evaluate only after selection is frozen")
    args = parser.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    segment = args.task == "unet"
    path = args.output_dir or (Path("models") / f"{args.task}_final")
    path.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path / "training.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print(f"{args.task} training is already running", flush=True)
        return
    try:
        train(args, path, segment)
    finally:
        lock.release()


def train(args, path, segment):
    if (path / "report.json").exists():
        print(f"{args.task} already has a completed test report", flush=True)
        return
    if args.reuse_manifests:
        records = {}
        manifest_source = args.manifest_dir or path
        for split in ("train", "val", "test"):
            candidate = manifest_source / f"{split}_manifest.csv"
            if not candidate.exists():
                candidate = manifest_source / f"{split}.csv"
            with candidate.open(encoding="utf-8", newline="") as file:
                records[split] = [(row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
                                   int(row["label"]), row["dataset"]) for row in csv.DictReader(file)]
    else:
        records = {s: segmentation(s, args.manifest_dir) for s in ("train", "val", "test")} if segment else classification()
    print({key: dict(Counter(r[3] for r in rows)) for key, rows in records.items()}, flush=True)
    for split, rows in records.items():
        with (path / f"{split}_manifest.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["path", "crop", "masks", "label", "dataset"])
            writer.writerows((source, json.dumps(box), json.dumps(masks), label, dataset)
                             for source, box, masks, label, dataset in rows)
    if args.sampler == "source-label":
        counts = Counter((row[4], row[3]) for row in records["train"])
        weights = [1 / counts[row[4], row[3]] for row in records["train"]]
    else:
        counts = Counter(row[3] for row in records["train"])
        weights = [1 / counts[row[3]] for row in records["train"]]
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be positive")
    sample_count = (args.steps_per_epoch * args.batch
                    if args.steps_per_epoch is not None else len(weights))
    sampler = WeightedRandomSampler(weights, sample_count, replacement=True)
    loaders = {key: DataLoader(Fabric(rows, segment, key == "train"),
                               batch_size=args.batch if key == "train" else (args.eval_batch or args.batch),
                               sampler=sampler if key == "train" else None, pin_memory=True)
               for key, rows in records.items()}
    last = path / "last.pt"
    best_file = path / "best.pt"
    if segment and args.architecture != "mobilenet_v3_small":
        parser.error("--architecture applies to mobilenet; U-Net uses its fixed ResNet34 encoder")
    architecture = args.architecture
    model = make_model(segment, not last.exists() and args.init_checkpoint is None, architecture).cuda().to(memory_format=torch.channels_last)
    if args.init_checkpoint is not None and not last.exists():
        initialization = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        saved_architecture = initialization.get("architecture", "mobilenet_v3_small")
        if not segment and saved_architecture != architecture:
            raise ValueError(f"Checkpoint architecture {saved_architecture} does not match {architecture}")
        model.load_state_dict(initialization["model"], strict=True)
        print(f"Initialized model weights from {args.init_checkpoint}", flush=True)
    if segment:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    else:
        head_ids = {id(parameter) for parameter in classifier_head(model).parameters()}
        backbone_parameters = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
        head_parameters = list(classifier_head(model).parameters())
        optimizer = torch.optim.AdamW([
            {"params": backbone_parameters, "lr": args.backbone_lr},
            {"params": head_parameters, "lr": args.learning_rate},
        ])
    scaler = torch.amp.GradScaler("cuda")
    start, best, history = 0, -1, []
    if last.exists():
        old = torch.load(last, weights_only=True)
        saved_architecture = old.get("architecture", "mobilenet_v3_small")
        if not segment and saved_architecture != architecture:
            raise ValueError(f"Resumable checkpoint architecture {saved_architecture} does not match {architecture}")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scaler.load_state_dict(old["scaler"])
        start, best, history = old["epoch"], old["best"], old["history"]
    config = {"task": args.task, "architecture": architecture if not segment else "unet_resnet34",
              "seed": 42, "manifest_dir": str(args.manifest_dir or path),
              "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
              "epochs_requested": args.epochs, "batch": args.batch,
              "sampler": args.sampler, "steps_per_epoch": len(loaders["train"]),
              "learning_rate": args.learning_rate, "backbone_learning_rate": args.backbone_lr,
              "classifier_head_only_epochs": args.freeze_epochs if not segment else 0,
              "classes": CLASSES if not segment else ["background", "defect"],
              "image_size": 256 if segment else 160,
              "pretrained_weights": ({"mobilenet_v3_small":"torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1",
                                      "mobilenet_v3_large":"torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1",
                                      "efficientnet_b0":"torchvision EfficientNet_B0_Weights.IMAGENET1K_V1",
                                      "convnext_tiny":"torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1"}.get(architecture)
                                     if not segment and args.init_checkpoint is None else
                                     "initialized from prior project checkpoint" if args.init_checkpoint else "none")}
    (path / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    thresholds = [.25, .4, .55, .7] if segment else [.5, .65, .8, .9]
    for epoch in range(start, args.epochs):
        model.train()
        head_only = not segment and epoch < args.freeze_epochs
        if not segment:
            configure_classifier_epoch(model, architecture, head_only)
            if head_only:
                model.features.eval()  # freeze BatchNorm statistics with the backbone weights
        total = 0.
        for step, (image, target, _) in enumerate(loaders["train"], 1):
            image, target = normalized(image, "cuda"), target.cuda(non_blocking=True)
            if segment:
                target = target.float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                output = model(image)
                if segment:
                    pred = output.float().sigmoid()
                    dice = (2 * (pred * target).sum((1, 2, 3)) + 1) / ((pred + target).sum((1, 2, 3)) + 1)
                    loss = .5 * F.binary_cross_entropy_with_logits(output, target) + .5 * (1 - dice.mean())
                else:
                    loss = F.cross_entropy(output, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            if step % 100 == 0:
                print(f"Epoch {epoch + 1}: trained {step}/{len(loaders['train'])} batches", flush=True)
        validation = evaluate(model, loaders["val"], segment, thresholds)
        if segment:
            cutoff = max(thresholds, key=lambda t: validation[str(t)]["dice"])
            score = validation[str(cutoff)]["dice"]
        else:
            score = validation["classification"]["macro avg"]["f1-score"]
            eligible = [t for t in thresholds if validation["confidence_thresholds"][str(t)]["accepted_accuracy"] >= .9
                        and validation["confidence_thresholds"][str(t)]["accepted"] > 0]
            cutoff = min(eligible) if eligible else .9
        history.append({"epoch": epoch + 1, "loss": total / len(loaders["train"]), "selection_score": score})
        if score > best:
            best = score
            save({"model": model.state_dict(), "threshold": cutoff, "epoch": epoch + 1,
                  "validation": validation, "classes": CLASSES if not segment else ["normal", "defect"],
                  "architecture": architecture if not segment else "unet_resnet34"}, best_file)
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch + 1, "best": best, "history": history,
              "architecture": architecture if not segment else "unet_resnet34"}, last)
        print(history[-1], flush=True)
        highest = max(history, key=lambda item: item["selection_score"])["epoch"]
        if epoch + 1 >= 4 and epoch + 1 - highest >= args.patience:
            print(f"Stopped after {args.patience} validation epochs without improvement", flush=True)
            break
    winner = torch.load(best_file, weights_only=True)
    model.load_state_dict(winner["model"])
    test = ({"status":"deferred until checkpoint and thresholds are frozen"}
            if args.defer_test else evaluate(model, loaders["test"], segment, [winner["threshold"]]))
    report = {"task": args.task, "threshold": winner["threshold"], "best_epoch": winner["epoch"],
              "architecture": winner.get("architecture", "unet_resnet34" if segment else "mobilenet_v3_small"),
              "tile_or_crop_counts": {key: len(rows) for key, rows in records.items()},
              "sampler": args.sampler, "steps_per_epoch": len(loaders["train"]),
              "manifest_dir": str(args.manifest_dir) if args.manifest_dir else None,
              "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
              "validation": winner["validation"], "test": test, "history": history}
    (path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
