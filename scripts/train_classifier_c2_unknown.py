"""Train a four-outcome MobileNetV3-Large from the C1 checkpoint.

The training/validation manifests must already preserve official source splits.
Epoch selection uses validation macro-F1 across hole, stain, thread damage, and
unknown/review. The test split is never loaded by this trainer.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from train_supervised import Fabric, classifier_head, configure_classifier_epoch, make_model, normalized


CLASSES = ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"]
THRESHOLDS = (0.5, 0.65, 0.8, 0.9)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for row in rows:
        label = int(row["label"])
        if label not in range(len(CLASSES)):
            raise ValueError(f"Label {label} is outside C2 taxonomy in {path}")
        result.append((row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
                       label, row["dataset"]))
    if not result:
        raise ValueError(f"Empty manifest: {path}")
    return result


def install_c1_weights(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    old_state = checkpoint["model"]
    target_state = model.state_dict()
    compatible = {key: value for key, value in old_state.items()
                  if key in target_state and target_state[key].shape == value.shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    last_index = len(model.classifier) - 1
    expected_head = {f"classifier.{last_index}.weight", f"classifier.{last_index}.bias"}
    if set(missing) != expected_head or unexpected:
        raise ValueError(f"Unexpected C1 transfer keys: missing={missing}, unexpected={unexpected}")

    old_weight = old_state[f"classifier.{last_index}.weight"]
    old_bias = old_state[f"classifier.{last_index}.bias"]
    with torch.no_grad():
        model.classifier[-1].weight[:3].copy_(old_weight)
        model.classifier[-1].bias[:3].copy_(old_bias)
        model.classifier[-1].weight[3].copy_(old_weight.mean(dim=0))
        model.classifier[-1].bias[3].copy_(old_bias.min() - 1.0)
    return checkpoint


@torch.inference_mode()
def collect(model, loader, device="cuda"):
    model.eval()
    labels, predictions, confidences, domains = [], [], [], []
    for image, target, indices in loader:
        image = normalized(image, device)
        with torch.autocast("cuda", enabled=str(device).startswith("cuda")):
            probabilities = model(image).float().softmax(1)
        confidence, prediction = probabilities.max(1)
        labels.extend(target.tolist())
        predictions.extend(prediction.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
        domains.extend(loader.dataset.rows[int(index)][4] for index in indices)
    return np.asarray(labels), np.asarray(predictions), np.asarray(confidences), np.asarray(domains)


def decision_metrics(labels, predictions, confidences, threshold):
    known = labels < 3
    unknown = labels == 3
    accepted = (predictions < 3) & (confidences >= threshold)
    selected_known = known & accepted
    unknown_false_known = unknown & accepted
    return {
        "threshold": float(threshold),
        "known_total": int(known.sum()),
        "known_accepted": int(selected_known.sum()),
        "known_reviewed": int((known & ~accepted).sum()),
        "known_review_rate": float((known & ~accepted).sum() / max(1, known.sum())),
        "accepted_known_accuracy": (float((predictions[selected_known] == labels[selected_known]).mean())
                                    if selected_known.any() else None),
        "unknown_total": int(unknown.sum()),
        "unknown_false_known": int(unknown_false_known.sum()),
        "unknown_review_recall": float(1 - unknown_false_known.sum() / max(1, unknown.sum())),
    }


def evaluate(model, loader, thresholds=THRESHOLDS):
    labels, predictions, confidences, domains = collect(model, loader)
    report = classification_report(labels, predictions, labels=list(range(4)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    details = {
        "examples": int(len(labels)),
        "macro_f1": float(f1_score(labels, predictions, labels=list(range(4)), average="macro", zero_division=0)),
        "accuracy": float((labels == predictions).mean()),
        "class_report": report,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(4))).tolist(),
        "decision_thresholds": {str(t): decision_metrics(labels, predictions, confidences, t)
                                for t in thresholds},
        "domains": {},
    }
    for domain in sorted(set(domains.tolist())):
        mask = domains == domain
        local_labels, local_predictions = labels[mask], predictions[mask]
        details["domains"][domain] = {
            "examples": int(mask.sum()),
            "macro_f1_present_classes": float(f1_score(
                local_labels, local_predictions, labels=sorted(set(local_labels.tolist())),
                average="macro", zero_division=0)),
            "accuracy": float((local_labels == local_predictions).mean()),
            "class_report": classification_report(
                local_labels, local_predictions, labels=list(range(4)), target_names=CLASSES,
                output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(local_labels, local_predictions,
                                                   labels=list(range(4))).tolist(),
            "decision_thresholds": {str(t): decision_metrics(
                labels[mask], predictions[mask], confidences[mask], t) for t in thresholds},
        }
    return details


def choose_threshold(validation):
    reports = validation["decision_thresholds"]
    eligible = [threshold for threshold in THRESHOLDS
                if reports[str(threshold)]["accepted_known_accuracy"] is not None
                and reports[str(threshold)]["accepted_known_accuracy"] >= 0.90
                and reports[str(threshold)]["unknown_review_recall"] >= 0.90
                and reports[str(threshold)]["known_accepted"] > 0]
    return min(eligible) if eligible else 0.9


def save_atomic(value, path):
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/classifier_c2_unknown"))
    parser.add_argument("--init-checkpoint", type=Path,
                        default=Path("artifacts/final/mobilenet_v3_large_c1_tilda.pt"))
    parser.add_argument("--architecture", choices=["mobilenet_v3_large", "efficientnet_b0"],
                        default="mobilenet_v3_large")
    parser.add_argument("--imagenet-pretrained", action="store_true",
                        help="Initialize an alternate backbone from its documented torchvision ImageNet weights")
    parser.add_argument("--output-dir", type=Path, default=Path("models/classifier_mnv3_large_c2_unknown"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4,
                        help="Data-loading workers for crop decoding and augmentation")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.00015)
    parser.add_argument("--backbone-lr", type=float, default=0.00002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-lr-factor", type=float, default=1.0,
                        help="Scale saved optimizer learning rates after resume (for example 0.5)")
    parser.add_argument("--steps-per-epoch", type=int,
                        help="Fix optimizer steps per epoch while comparing data mixes")
    parser.add_argument("--sampler", choices=["class", "source-class"], default="class",
                        help="Balance classes (default) or each source × class group")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("C2 training requires CUDA on the configured environment")
    if not 0 < args.resume_lr_factor <= 1:
        parser.error("--resume-lr-factor must be in (0, 1]")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2)

    # Deliberately do not load or read the test manifest until a checkpoint
    # and threshold have been frozen and the separate evaluator is run.
    records = {split: read_rows(args.manifest_dir / f"{split}_manifest.csv")
               for split in ("train", "val")}
    if args.sampler == "source-class":
        sample_groups = [(row[4], row[3]) for row in records["train"]]
    else:
        sample_groups = [row[3] for row in records["train"]]
    sample_counts = Counter(sample_groups)
    for split, rows in records.items():
        missing = [row[0] for row in rows if not Path(row[0]).is_file()]
        if missing:
            raise FileNotFoundError(f"{split} manifest has {len(missing)} missing files; first: {missing[0]}")
        labels = {row[3] for row in rows}
        if split != "test" and labels != set(range(4)):
            raise ValueError(f"{split} split lacks a C2 class: {labels}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = args.output_dir / "best.pt", args.output_dir / "last.pt"
    use_imagenet = bool(args.imagenet_pretrained and not args.resume)
    model = make_model(False, use_imagenet, args.architecture, num_classes=4)
    model = model.cuda().to(memory_format=torch.channels_last)
    head_ids = {id(parameter) for parameter in classifier_head(model).parameters()}
    backbone = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    head = list(classifier_head(model).parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": args.backbone_lr},
        {"params": head, "lr": args.learning_rate},
    ])
    scaler = torch.amp.GradScaler("cuda")
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {last_path}")
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        saved_architecture = checkpoint.get("architecture", args.architecture)
        if saved_architecture != args.architecture:
            raise ValueError(f"Resume architecture {saved_architecture} does not match {args.architecture}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] *= args.resume_lr_factor
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"]
        best = checkpoint["best"]
        history = checkpoint["history"]
    else:
        if last_path.exists() or best_path.exists():
            raise FileExistsError(f"Output already contains C2 checkpoints: {args.output_dir}; choose another directory or --resume")
        if args.architecture == "mobilenet_v3_large":
            c1 = install_c1_weights(model, args.init_checkpoint)
        elif not args.imagenet_pretrained:
            raise ValueError("The EfficientNet-B0 challenger requires --imagenet-pretrained")
        start_epoch, best, history = 0, -1.0, []

    train_dataset = Fabric(records["train"], False, True)
    val_dataset = Fabric(records["val"], False, False)
    weights = [1.0 / sample_counts[group] for group in sample_groups]
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be positive")
    sample_count = (args.steps_per_epoch * args.batch
                    if args.steps_per_epoch is not None else len(weights))
    sampler = WeightedRandomSampler(weights, sample_count, replacement=True,
                                    generator=torch.Generator().manual_seed(
                                        args.seed + (start_epoch if args.resume else 0)))
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    loader_options = {
        "pin_memory": True,
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, batch_size=args.batch, sampler=sampler,
                              **loader_options)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch, shuffle=False,
                            **loader_options)

    config = {
        "task": "four-outcome crop classification",
        "architecture": args.architecture,
        "classes": CLASSES,
        "seed": args.seed,
        "data_loader_workers": args.workers,
        "manifest_dir": str(args.manifest_dir),
        "initial_checkpoint": (str(args.init_checkpoint) if args.architecture == "mobilenet_v3_large" else None),
        "pretrained_weights": ("MobileNetV3-Large C1 project checkpoint" if args.architecture == "mobilenet_v3_large"
                               else "torchvision EfficientNet_B0_Weights.IMAGENET1K_V1"),
        "epochs_requested": args.epochs,
        "batch": args.batch,
        "eval_batch": args.eval_batch,
        "sampler": args.sampler,
        "steps_per_epoch": len(train_loader),
        "learning_rate": args.learning_rate,
        "backbone_learning_rate": args.backbone_lr,
        "resume_lr_factor": args.resume_lr_factor,
        "head_only_epochs": args.freeze_epochs,
        "balanced_sampling": ("inverse frequency across source × class groups" if args.sampler == "source-class"
                               else "inverse frequency across the four class labels"),
        "image_size": 160,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "epoch_selection": "validation macro-F1 across all four classes",
        "review_threshold_selection": "lowest validation threshold with >=90% accepted-known accuracy and >=90% unknown review recall; else 0.90",
        "test_policy": "test manifest is not read by the trainer; use the separate evaluator after checkpoint selection",
        "training_sample_group_counts": {
            (f"{key[0]} / {CLASSES[key[1]]}" if isinstance(key, tuple) else CLASSES[key]): value
            for key, value in sorted(sample_counts.items(), key=lambda item: str(item[0]))
        },
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        head_only = epoch < args.freeze_epochs
        configure_classifier_epoch(model, args.architecture, head_only)
        if head_only:
            model.features.eval()
        loss_sum = 0.0
        for step, (image, target, _) in enumerate(train_loader, 1):
            image = normalized(image, "cuda")
            target = target.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits = model(image)
                loss = F.cross_entropy(logits.float(), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
            if step % 100 == 0:
                print(f"Epoch {epoch + 1}: trained {step}/{len(train_loader)} batches", flush=True)

        validation = evaluate(model, val_loader)
        score = validation["macro_f1"]
        threshold = choose_threshold(validation)
        history.append({"epoch": epoch + 1, "loss": loss_sum / len(train_loader),
                        "validation_macro_f1": score, "review_threshold": threshold,
                        "validation_decisions": validation["decision_thresholds"][str(threshold)]})
        if score > best:
            best = score
            save_atomic({
                "model": model.state_dict(), "threshold": threshold, "epoch": epoch + 1,
                "validation": validation, "classes": CLASSES,
                "architecture": args.architecture, "seed": args.seed,
                "initial_checkpoint": (str(args.init_checkpoint) if args.architecture == "mobilenet_v3_large" else None),
            }, best_path)
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch + 1,
                     "best": best, "history": history,
                     "architecture": args.architecture}, last_path)
        print(history[-1], flush=True)
        best_epoch = max(history, key=lambda item: item["validation_macro_f1"])["epoch"]
        if epoch + 1 >= 4 and epoch + 1 - best_epoch >= args.patience:
            print(f"Stopped after {args.patience} validation epochs without improvement", flush=True)
            break

    winner = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(winner["model"])
    final_validation = winner["validation"]
    report = {
        "task": "four_outcome_c2_unknown_review",
        "architecture": winner["architecture"],
        "classes": CLASSES,
        "best_epoch": winner["epoch"],
        "threshold": winner["threshold"],
        "initial_checkpoint": (str(args.init_checkpoint) if args.architecture == "mobilenet_v3_large" else None),
        "manifest_dir": str(args.manifest_dir),
        "crop_counts": {split: len(rows) for split, rows in records.items()},
        "sampler": args.sampler,
        "steps_per_epoch": len(train_loader),
        "validation": final_validation,
        "test": {"status": "deferred; run scripts/evaluate_classifier_c2_unknown.py after freezing this checkpoint"},
        "history": history,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": report["best_epoch"], "threshold": report["threshold"],
                      "validation_macro_f1": final_validation["macro_f1"],
                      "validation_threshold_metrics": final_validation["decision_thresholds"][str(winner["threshold"])]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
