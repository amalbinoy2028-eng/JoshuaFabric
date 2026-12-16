"""Resume and verify a public Mendeley dataset ZIP using ranged curl requests."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def ranged_request(url, start, end, destination, header_file):
    result = subprocess.run([
        "curl.exe", "--location", "--fail", "--silent", "--show-error",
        "--max-time", "180", "--retry", "2", "--retry-all-errors",
        "--range", f"{start}-{end}", "--dump-header", str(header_file),
        "--output", str(destination), url,
    ], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"curl failed ({result.returncode}): {result.stderr.strip()}")
    headers = header_file.read_text(encoding="latin-1", errors="replace")
    ranges = re.findall(r"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$", headers)
    if not ranges:
        raise RuntimeError("Final response did not contain a valid Content-Range header")
    got_start, got_end, total = map(int, ranges[-1])
    if (got_start, got_end) != (start, end):
        raise RuntimeError(f"Unexpected byte range {got_start}-{got_end}; expected {start}-{end}")
    expected = end - start + 1
    actual = destination.stat().st_size
    if actual != expected:
        raise RuntimeError(f"Short range {start}-{end}: got {actual}/{expected} bytes")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-mib", type=int, default=1)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    chunk_file = partial.with_suffix(partial.suffix + ".chunk")
    header_file = partial.with_suffix(partial.suffix + ".headers")
    url = f"https://data.mendeley.com/public-api/zip/{args.dataset_id}/download/{args.version}"

    probe = partial.with_suffix(partial.suffix + ".probe")
    total = ranged_request(url, 0, 0, probe, header_file)
    probe.unlink(missing_ok=True)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise RuntimeError(f"Partial archive is larger than published ZIP: {offset}>{total}")

    chunk_size = max(64 * 1024, args.chunk_mib * 1024 * 1024)
    while offset < total:
        end = min(total - 1, offset + chunk_size - 1)
        requested_bytes = end - offset + 1
        started = time.time()
        last_error = None
        for attempt in range(5):
            try:
                total_again = ranged_request(url, offset, end, chunk_file, header_file)
                if total_again != total:
                    raise RuntimeError(f"Published archive size changed: {total_again} vs {total}")
                with partial.open("ab" if offset else "wb") as output, chunk_file.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        output.write(block)
                    output.flush()
                    import os
                    os.fsync(output.fileno())
                chunk_file.unlink(missing_ok=True)
                last_error = None
                break
            except Exception as error:
                last_error = error
                time.sleep(min(15, 2 ** attempt))
        if last_error is not None:
            raise last_error
        offset = partial.stat().st_size
        speed = requested_bytes / max(time.time() - started, .001) / (1024 * 1024)
        print(f"{args.dataset_id}: {offset}/{total} bytes ({offset/total:.1%}), {speed:.2f} MiB/s", flush=True)

    if partial.stat().st_size != total:
        raise IOError(f"Archive length mismatch: {partial.stat().st_size}/{total}")
    digest = hashlib.sha256()
    with partial.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    partial.replace(args.output)
    metadata = {"dataset_id": args.dataset_id, "version": args.version,
                "bytes": total, "sha256_local": digest.hexdigest(),
                "publisher_checksum_available": False}
    args.output.with_suffix(args.output.suffix + ".download.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
