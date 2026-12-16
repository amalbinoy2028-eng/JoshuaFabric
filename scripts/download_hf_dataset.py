"""Download a Hugging Face dataset snapshot at an explicitly pinned revision."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    location = snapshot_download(repo_id=args.repo_id, repo_type="dataset", revision=args.revision,
                                 local_dir=args.output, max_workers=4)
    root = Path(location)
    files = [{"path":str(path.relative_to(root)),"bytes":path.stat().st_size,"sha256":sha256(path)}
             for path in sorted(root.rglob("*")) if path.is_file() and ".cache" not in path.parts]
    meta = {"repo_id":args.repo_id,"revision":args.revision,"local_path":str(root),"files":files,
            "total_bytes":sum(row["bytes"] for row in files)}
    (root / "fabricvision_download_manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps({"repo_id":args.repo_id,"revision":args.revision,"files":len(files),
                      "total_bytes":meta["total_bytes"],"manifest":str(root / "fabricvision_download_manifest.json")},indent=2),flush=True)


if __name__ == "__main__":
    main()
