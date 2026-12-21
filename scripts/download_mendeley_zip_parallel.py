"""Resumable, range-validated parallel downloader for public Mendeley ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def request_range(url, start, end, total, root, retry_limit=5):
    expected = end - start + 1
    segment = root.with_name(f"{root.name}.seg.{start}.{end}")
    temporary = segment.with_suffix(segment.suffix + ".tmp")
    headers_path = segment.with_suffix(segment.suffix + ".headers")
    last_error = None
    for attempt in range(retry_limit):
        temporary.unlink(missing_ok=True)
        try:
            result = subprocess.run([
                "curl.exe", "--location", "--fail", "--silent", "--show-error",
                "--max-time", "180", "--range", f"{start}-{end}",
                "--dump-header", str(headers_path), "--output", str(temporary), url,
            ], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"curl failed ({result.returncode}): {result.stderr.strip()}")
            headers = headers_path.read_text(encoding="latin-1", errors="replace")
            ranges = re.findall(r"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$", headers)
            if not ranges:
                raise RuntimeError("Final response had no valid Content-Range header")
            got_start, got_end, got_total = map(int, ranges[-1])
            if (got_start, got_end, got_total) != (start, end, total):
                raise RuntimeError(
                    f"Unexpected Content-Range {got_start}-{got_end}/{got_total}; "
                    f"expected {start}-{end}/{total}"
                )
            actual = temporary.stat().st_size
            if actual != expected:
                raise RuntimeError(f"Short range {start}-{end}: got {actual}/{expected} bytes")
            temporary.replace(segment)
            return segment
        except Exception as error:
            last_error = error
            time.sleep(min(15, 2 ** attempt))
    raise last_error


def atomic_state(path, offset, total):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"verified_offset": offset, "total_bytes": total}, indent=2),
                         encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.chunk_mib < 1 or args.workers < 1:
        parser.error("--chunk-mib and --workers must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    state_path = partial.with_suffix(partial.suffix + ".state.json")
    root = partial.with_suffix(partial.suffix + ".parallel")
    url = f"https://data.mendeley.com/public-api/zip/{args.dataset_id}/download/{args.version}"

    probe = root.with_suffix(root.suffix + ".probe")
    probe_headers = probe.with_suffix(probe.suffix + ".headers")
    result = subprocess.run([
        "curl.exe", "--location", "--fail", "--silent", "--show-error",
        "--max-time", "180", "--range", "0-0", "--dump-header", str(probe_headers),
        "--output", str(probe), url,
    ], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Size probe failed: {result.stderr.strip()}")
    headers = probe_headers.read_text(encoding="latin-1", errors="replace")
    ranges = re.findall(r"(?im)^content-range:\s*bytes\s+0-0/(\d+)\s*$", headers)
    if not ranges or probe.stat().st_size != 1:
        raise RuntimeError("Could not verify publisher ZIP size from a one-byte range probe")
    total = int(ranges[-1])
    probe.unlink(missing_ok=True)
    probe_headers.unlink(missing_ok=True)

    if not partial.exists():
        partial.touch()
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if int(state["total_bytes"]) != total:
            raise RuntimeError("Saved range state has a different publisher archive size")
        offset = int(state["verified_offset"])
        if partial.stat().st_size < offset:
            raise RuntimeError("Partial archive is shorter than its verified resume offset")
        if partial.stat().st_size > offset:
            with partial.open("r+b") as stream:
                stream.truncate(offset)
    else:
        offset = partial.stat().st_size
        atomic_state(state_path, offset, total)
    if offset > total:
        raise RuntimeError(f"Partial archive is larger than publisher ZIP: {offset}>{total}")

    chunk_size = args.chunk_mib * 1024 * 1024
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while offset < total:
            starts = list(range(offset, min(total, offset + args.workers * chunk_size), chunk_size))
            ranges_to_get = [(start, min(total - 1, start + chunk_size - 1)) for start in starts]
            futures = {pool.submit(request_range, url, start, end, total, root): (start, end)
                       for start, end in ranges_to_get}
            segments = {}
            for future in as_completed(futures):
                start, end = futures[future]
                segments[start] = future.result()
                print(f"verified range {start}-{end} ({len(segments)}/{len(futures)} ready)", flush=True)
            for start, end in ranges_to_get:
                segment = segments[start]
                with partial.open("ab") as destination, segment.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        destination.write(block)
                    destination.flush()
                    import os
                    os.fsync(destination.fileno())
                offset = end + 1
                atomic_state(state_path, offset, total)
                segment.unlink(missing_ok=True)
                segment.with_suffix(segment.suffix + ".headers").unlink(missing_ok=True)
                print(f"{args.dataset_id}: {offset}/{total} bytes ({offset / total:.1%})", flush=True)

    if partial.stat().st_size != total:
        raise IOError(f"Archive length mismatch: {partial.stat().st_size}/{total}")
    digest = hashlib.sha256()
    with partial.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    partial.replace(args.output)
    metadata = {"dataset_id": args.dataset_id, "version": args.version,
                "bytes": total, "sha256_local": digest.hexdigest(),
                "publisher_checksum_available": False,
                "transfer": "parallel range-validated; resumed from verified offset"}
    args.output.with_suffix(args.output.suffix + ".download.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    state_path.unlink(missing_ok=True)
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
