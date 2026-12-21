"""Record machine state and selected artifact hashes for a FabricVision run."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "audit" / "expanded-run-state.json")
    args = parser.parse_args()
    root_drive = Path(ROOT.anchor)
    usage = shutil.disk_usage(root_drive)
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                      "cuda_version": torch.version.cuda}
        if torch.cuda.is_available():
            torch_info["gpu"] = torch.cuda.get_device_name(0)
            torch_info["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as error:
        torch_info = {"error": f"{type(error).__name__}: {error}"}
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader"], check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as error:
        gpu = f"unavailable: {type(error).__name__}: {error}"

    artifacts = [
        "models/patchcore_v3/patchcore_v3.pt", "models/patchcore_v4/patchcore_v4.pt",
        "models/patchcore_final/patchcore_final.pt", "models/unet_final/best.pt",
        "models/mobilenet_final/best.pt", "manifests/unet_expanded/train_manifest.csv",
        "manifests/unet_expanded/val_manifest.csv", "manifests/unet_expanded/test_manifest.csv",
        "manifests/unet_expanded/fabrid_annotations.json",
    ]
    files = {}
    for relative in artifacts:
        path = ROOT / relative
        if path.is_file():
            files[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    data = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "platform": platform.platform(), "python": sys.version,
        "cpu": platform.processor(), "logical_cpu_count": __import__("os").cpu_count(),
        "torch": torch_info, "nvidia_smi": gpu,
        "root_drive_space_bytes": {"total": usage.total, "used": usage.used, "free": usage.free},
        "artifact_hashes": files,
        "note": "Captured while the expanded U-Net run was active; these are pre-completion baselines for that run.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
