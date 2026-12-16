"""Compare existing and expanded U-Net checkpoints by dataset on shared manifests."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from train_supervised import Fabric, evaluate, make_model


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [(row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
                 int(row["label"]), row["dataset"]) for row in csv.DictReader(stream)]


@torch.inference_mode()
def score_checkpoint(checkpoint, manifest_dir, split, batch_size):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = make_model(True, False).cuda().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"], strict=True)
    rows = read_rows(manifest_dir / f"{split}_manifest.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[4]].append(row)
    result = {"checkpoint":str(checkpoint),"checkpoint_bytes":checkpoint.stat().st_size,
              "threshold_from_checkpoint":state["threshold"],"split":split,"datasets":{},"total_tiles":len(rows)}
    for dataset, group in sorted(grouped.items()):
        loader = DataLoader(Fabric(group, True, False), batch_size=batch_size, shuffle=False, pin_memory=True)
        started = time.perf_counter()
        metrics = evaluate(model, loader, True, [state["threshold"]])[str(state["threshold"])]
        result["datasets"][dataset] = {"tiles":len(group),"images":len({row[0] for row in group}),
                                       "seconds":time.perf_counter()-started,**metrics}
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/unet_expanded"))
    parser.add_argument("--baseline", type=Path, default=Path("models/unet_final/best.pt"))
    parser.add_argument("--candidate", type=Path, default=Path("models/unet_fabrid_expanded/best.pt"))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("results/unet-domain-comparison"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"protocol":"same immutable expanded manifests; validation and test reported by dataset; no thresholds refit",
              "val":{},"test":{}}
    for split in ("val","test"):
        for name, checkpoint in (("baseline",args.baseline),("expanded_candidate",args.candidate)):
            report[split][name] = score_checkpoint(checkpoint,args.manifest_dir,split,args.batch_size)
            print(split,name,json.dumps(report[split][name]["datasets"],separators=(",",":")),flush=True)
    path=args.output_dir/"unet_domain_comparison.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Saved {path}",flush=True)


if __name__ == "__main__":
    main()
