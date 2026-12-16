"""Resumable, checksum-verified downloads from a public Zenodo record."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def digest(path: Path, name="md5"):
    hasher = hashlib.new(name)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def download(record_id: str, key: str, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(f"https://zenodo.org/api/records/{record_id}", headers={"User-Agent": "FabricVisionDatasetAudit/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    entry = next((item for item in record["files"] if item["key"] == key), None)
    if not entry:
        raise ValueError(f"Zenodo record {record_id} has no file {key}")
    target = folder / key
    part = target.with_suffix(target.suffix + ".part")
    expected = int(entry["size"])
    expected_md5 = entry["checksum"].split(":", 1)[-1]
    if target.exists() and target.stat().st_size == expected and digest(target) == expected_md5:
        print(f"verified existing {key}: {expected} bytes", flush=True)
        return target
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected:
        part.unlink()
        offset = 0
    url = entry["links"]["self"]
    headers = {"User-Agent": "FabricVisionDatasetAudit/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        if offset and response.status != 206:
            part.unlink(missing_ok=True)
            offset = 0
            request = urllib.request.Request(url, headers={"User-Agent": "FabricVisionDatasetAudit/1.0"})
            response = urllib.request.urlopen(request, timeout=120)
        mode = "ab" if offset else "wb"
        started, last, transferred = time.time(), time.time(), 0
        with response, part.open(mode) as output:
            while block := response.read(8 * 1024 * 1024):
                output.write(block)
                transferred += len(block)
                now = time.time()
                if now - last >= 5:
                    current = offset + transferred
                    rate = transferred / max(now - started, .001) / (1024 * 1024)
                    print(f"{key}: {current}/{expected} bytes ({current/expected:.1%}), {rate:.1f} MiB/s", flush=True)
                    last = now
    actual = part.stat().st_size
    if actual != expected:
        raise IOError(f"Incomplete {key}: expected {expected}, got {actual}; rerun to resume")
    actual_md5 = digest(part)
    if actual_md5 != expected_md5:
        raise IOError(f"Checksum mismatch for {key}: expected {expected_md5}, got {actual_md5}")
    part.replace(target)
    print(f"verified {key}: {expected} bytes, md5 {actual_md5}", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    for key in args.keys:
        download(args.record, key, args.folder)


if __name__ == "__main__":
    main()
