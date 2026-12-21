"""Record the conservative visual review decisions for the 642 mined crops."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SOURCE_MANIFEST = Path("results/phase4_hard_negatives/nano/hard_negative_manifest.json")
REVIEW_DIR = Path("runs/phase5_spot_hardneg/hard_negative_review")
TEMPLATE = REVIEW_DIR / "manual_review_template.csv"
DECISIONS = REVIEW_DIR / "review_decisions.csv"
APPROVED = REVIEW_DIR / "approved_manifest.json"
REPORT = REVIEW_DIR / "audit.json"
AMBIGUOUS = {
    "HN0185": "Faint local smear in the light region; source is labeled good, but held out conservatively."
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 642 or len(manifest["candidates"]) != len(rows):
        raise ValueError("Expected all 642 crops in both review and source manifests")

    fields = list(rows[0])
    accepted = []
    for index, row in enumerate(rows):
        review_id = row["review_id"]
        if row["source_label"] != "good (source dataset normal split)":
            raise ValueError(f"Candidate lacks a trusted source-clean label: {review_id}")
        candidate = manifest["candidates"][index]
        if Path(row["crop_path"]) != Path(candidate["path"]):
            raise ValueError(f"Candidate order mismatch: {review_id}")
        if review_id in AMBIGUOUS:
            row["verdict"] = "reject_ambiguous"
            row["review_status"] = "rejected_ambiguous"
            row["notes"] = AMBIGUOUS[review_id]
        else:
            row["verdict"] = "accept_source_clean"
            row["review_status"] = "accepted_source_clean_visual_scan"
            row["notes"] = "WFDD good split; crop visually scanned and no clear defect seen."
            accepted.append(candidate)

    with DECISIONS.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    accepted_manifest = {
        "protocol": "Only WFDD good-split crops retained after full contact-sheet review; ambiguous crops excluded.",
        "source_manifest_sha256": digest(SOURCE_MANIFEST),
        "review_decisions_sha256": digest(DECISIONS),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "accepted_count": len(accepted),
        "rejected_ambiguous_ids": AMBIGUOUS,
        "candidates": accepted,
    }
    APPROVED.write_text(json.dumps(accepted_manifest, indent=2), encoding="utf-8")

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report.update({
        "visual_review_complete": True,
        "review_basis": "WFDD good-split source label plus contact-sheet visual scan",
        "accepted_count": len(accepted),
        "rejected_ambiguous": len(AMBIGUOUS),
        "rejected_ambiguous_ids": sorted(AMBIGUOUS),
        "review_decisions_sha256": digest(DECISIONS),
        "approved_manifest_sha256": digest(APPROVED),
    })
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "candidate_count", "accepted_count", "rejected_ambiguous",
        "exact_duplicate_sources", "exact_duplicate_crops",
        "dhash_near_duplicate_pairs_le_4", "review_decisions_sha256",
        "approved_manifest_sha256")}, indent=2))


if __name__ == "__main__":
    main()
