"""Download a large range-capable archive with verified, reusable chunks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import re
from pathlib import Path
import shutil
import subprocess
import time
import zipfile


def fetch(url, path, start, end, total=None):
    header = path.with_suffix(".headers")
    staging = path.with_suffix(".part")
    incoming = path.with_suffix(".incoming")
    received = staging.stat().st_size if staging.exists() else 0
    expected = end - start + 1
    if received > expected:
        raise RuntimeError(f"Invalid saved prefix for {path}")
    for attempt in range(12):
        if received == expected and total is not None:
            staging.rename(path)
            return total
        cursor = start + received
        incoming.unlink(missing_ok=True)
        header.unlink(missing_ok=True)
        subprocess.run(
            ["curl.exe", "-fsSL", "--connect-timeout", "12", "--max-time", "45",
             "--speed-limit", "8192", "--speed-time", "18", "--range", f"{cursor}-{end}",
             "-D", str(header), "-o", str(incoming), url],
            capture_output=True,
        )
        if header.exists() and incoming.exists():
            ranges = re.findall(r"^content-range: bytes (\d+)-(\d+)/(\d+)",
                                header.read_text(encoding="latin1"), re.M | re.I)
            if ranges:
                begin, stop, remote_size = map(int, ranges[-1])
                size = incoming.stat().st_size
                if begin != cursor or stop != end or size > expected - received:
                    raise RuntimeError(f"Unexpected response for range {cursor}-{end}")
                if total is not None and remote_size != total:
                    raise RuntimeError("Archive size changed during download")
                total = remote_size
                if size:
                    with staging.open("ab") as target, incoming.open("rb") as source:
                        shutil.copyfileobj(source, target, 2**20)
                    received += size
                incoming.unlink()
                if received == expected:
                    staging.rename(path)
                    return total
        time.sleep(min(attempt + 1, 5))
    raise RuntimeError(f"Range {start}-{end} remains incomplete after retries ({received}/{expected} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-mib", type=int, default=4)
    parser.add_argument("--prefix", type=Path, help="Existing contiguous partial download")
    parser.add_argument("--expected-size", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    chunks = args.output.with_suffix(args.output.suffix + ".chunks")
    chunks.mkdir(parents=True, exist_ok=True)
    total = args.expected_size
    if total is None:
        total = fetch(args.url, chunks / "probe", 0, 0) if not (chunks / "probe").exists() else int(
            re.findall(r"^content-range: bytes 0-0/(\d+)",
                       (chunks / "probe.headers").read_text(encoding="latin1"), re.M | re.I)[-1]
        )
    prefix_size = args.prefix.stat().st_size if args.prefix else 0
    chunk_size = args.chunk_mib * 2**20
    if not 0 <= prefix_size <= total or chunk_size < 1:
        raise ValueError("Invalid archive prefix length or chunk size")
    starts = list(range(prefix_size, total, chunk_size))
    print(f"Using {prefix_size:,} saved bytes of {total:,}; downloading {len(starts)} ranges.", flush=True)
    completed_bytes = prefix_size

    def download(start):
        end = min(start + chunk_size, total) - 1
        part = chunks / f"{start:014}-{end:014}.chunk"
        if not part.exists():
            fetch(args.url, part, start, end, total)
        if part.stat().st_size != end - start + 1:
            raise RuntimeError(f"Invalid saved chunk {part}")
        return part

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        from concurrent.futures import as_completed

        paths = []
        for count, future in enumerate(as_completed(pool.submit(download, start) for start in starts), 1):
            path = future.result()
            paths.append(path)
            completed_bytes += path.stat().st_size
            if count % 8 == 0 or count == len(starts):
                print(f"{completed_bytes:,}/{total:,} bytes ({completed_bytes / total:.1%}); {count}/{len(starts)} ranges.", flush=True)
    assembled = args.output.with_suffix(args.output.suffix + ".assembled")
    with assembled.open("wb") as file:
        for path in ([args.prefix] if args.prefix else []) + sorted(paths):
            with path.open("rb") as chunk:
                shutil.copyfileobj(chunk, file, 2**20)
    if assembled.stat().st_size != total or (args.output.suffix == ".zip" and not zipfile.is_zipfile(assembled)):
        raise RuntimeError("Invalid assembled archive")
    assembled.rename(args.output)
    print(f"Saved {args.output} ({total:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
