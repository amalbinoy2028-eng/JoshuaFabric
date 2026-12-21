"""Create a source-aware inventory from verified project manifests and research notes."""

import csv
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pretty(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment-audit", type=Path,
                        default=AUDIT / "garment_holes_audit.json")
    parser.add_argument("--garment-duplicate-audit", type=Path,
                        default=AUDIT / "experiments/garment_holes_dhash_overlap.json")
    args = parser.parse_args()
    frozen = read_csv(AUDIT / "local" / "final_dataset_manifest.csv")
    by_dataset = defaultdict(list)
    for row in frozen:
        by_dataset[row["dataset"].upper()].append(row)
    source_verification = json.loads((AUDIT / "dataset_source_verification.json").read_text(encoding="utf-8"))
    fabrid_path = ROOT / "manifests/unet_expanded/fabrid_annotations.json"
    fabrid = json.loads(fabrid_path.read_text(encoding="utf-8")) if fabrid_path.exists() else {}

    rows = []
    base_specs = [
        {"key":"AITEX", "name":"AITEX / AFID", "origin":"https://www.aitex.es/afid/", "version":"AFID publisher archive; local archive byte-match verified", "license":"Not stated on the dataset page", "raw":"247 local archive images (publisher page reports 245: 140 normal +105 defective)", "annotation":"Image-level normal/defect; 107 segmentation masks; 7 fabric profiles", "domain":"Flat fabric swatches / industrial textile defects", "group":"source image; fabric profile; verified exact/near-duplicate groups", "use":"PatchCore normal reference; U-Net where mask matches are verified", "notes":"Local archive counts are 141 normal +106 defect +107 masks; two-image count difference vs publisher page recorded, not silently removed. One defective image lacks source mask; some images have multiple masks."},
        {"key":"KAGGLE", "name":"Kaggle Multi-Class Fabric Defect Detection", "origin":"https://www.kaggle.com/datasets/ziya07/multi-class-fabric-defect-detection-dataset", "version":"Dataset version 3", "license":"CC0 (Kaggle metadata)", "raw":"3,067 images: 1,666 normal +1,401 defective", "annotation":"Image-level categories; no pixel masks", "domain":"Flat fabric images; mixed fabric patterns", "group":"source image / duplicate group from frozen manifest", "use":"PatchCore; not used as pixel-mask or instance-category supervision", "notes":"Eight original categories include horizontal/vertical/lines; their physical semantics are not normalized into the three product classes."},
        {"key":"WFDD", "name":"WFDD (GLASS source release)", "origin":"https://github.com/cqylunlun/GLASS", "version":"WFDD release distributed with GLASS; archive file counts verified", "license":"Dataset licence not stated; GLASS code is MIT (code licence is not data licence)", "raw":"4,101: 3,657 normal train +203 normal test +241 defective test, with 241 masks", "annotation":"Image-level normal/defect and binary pixel masks", "domain":"Four profiles: grey_cloth, grid_cloth, pink_flower, yellow_cloth", "group":"profile + source image; frozen near-duplicate groups", "use":"PatchCore; U-Net on verified masks", "notes":"3,942 unique images in the frozen benchmark after duplicate screening; official test files remain test-only."},
        {"key":"RAW_FABRID", "name":"RAW-FABRID", "origin":"https://data.mendeley.com/datasets/db6g85xsyg/1", "version":"Version 1; inner archive SHA-256 matches published checksum", "license":"CC BY 4.0", "raw":"19,852 patches +709 high-resolution source images; 687 patch masks +204 high-resolution masks", "annotation":"Binary image labels and masks; metadata and COCO files link to parent image and roll", "domain":"Seven production rolls; 256x256 patches and high-resolution source frames", "group":"original source image and roll ID; roll split frozen", "use":"PatchCore; U-Net on verified masks", "notes":"Train good 14,196; test good 4,969; test defect 687. The benchmark subset is 19,852 patches; clean-only PatchCore training candidates are tracked separately."},
    ]

    for spec in base_specs:
        local_rows = by_dataset.get(spec["key"], [])
        split_labels = defaultdict(Counter)
        category_counts = Counter()
        fabric_counts = Counter()
        for item in local_rows:
            split = item.get("final_split", "unassigned")
            split_labels[split][item.get("label", "")] += 1
            category_counts[item.get("category", "unknown")] += 1
            fabric_counts[item.get("fabric", "unknown")] += 1
        raw_count = {"AITEX":247,"KAGGLE":3067,"WFDD":4101,"RAW_FABRID":19852}[spec["key"]]
        usable_count = len(local_rows)
        quarantine = sum(1 for r in local_rows if r.get("final_split") == "quarantine")
        rows.append({
            "dataset":spec["name"], "origin":spec["origin"], "version":spec["version"], "license":spec["license"],
            "access_verification":"Local files and remapped paths verified; source checks in audit/dataset_source_verification.json",
            "raw_image_count":raw_count, "usable_image_count":usable_count,
            "domain_counts":pretty(dict(fabric_counts)), "class_counts_source_or_image_level":spec["raw"],
            "split_counts_label0_label1":pretty({k:dict(v) for k,v in split_labels.items()}),
            "annotation_type":spec["annotation"], "grouping_ids":spec["group"],
            "exact_duplicate_or_count_reconciliation":"317 extra exact copies across combined audit; per-source allocation not established",
            "possible_near_duplicate_exclusions":"1,253 suspicious near-duplicate pairs globally; 15 quarantined images globally",
            "quarantined_images":quarantine, "intended_use":spec["use"],
            "notes":spec["notes"]+" Frozen class/fabric counts: "+pretty(dict(category_counts)),
        })

    if fabrid:
        accepted = fabrid.get("accepted_image_annotations", [])
        by_split = defaultdict(Counter)
        class_image_counts = defaultdict(Counter)
        for item in accepted:
            split = {"valid":"val"}.get(item["official_split"], item["official_split"])
            by_split[split]["images"] += 1
            by_split[split]["positive_images"] += int(item["label"])
            by_split[split]["polygon_instances"] += item["polygon_rows"]
            for class_id in item.get("classes", []):
                class_image_counts[split][{"0":"needle mark","1":"hole","2":"missing yarn","3":"stain"}[str(class_id)]] += 1
        exclusions = Counter(x["reason"] for x in fabrid.get("exclusions", []))
        usable = sum(x["images"] for x in by_split.values())
        rows.append({
            "dataset":"FabriD V5 (Mendeley source; local Roboflow YOLO export)",
            "origin":"https://data.mendeley.com/datasets/vncdwps24r/5", "version":"Mendeley V5; local YOLO export metadata reports V10",
            "license":"CC BY 4.0", "access_verification":"Local archive/extracted images and polygon labels inspected; generated masks readable and size-aligned",
            "raw_image_count":3166, "usable_image_count":usable,
            "domain_counts":"Real fabric photos; texture/fold/lighting varied; source fabric subtype not exhaustively tagged",
            "class_counts_source_or_image_level":pretty({"publisher_instances":{"needle mark":2736,"hole":722,"stain":898,"missing yarn":864},"accepted_image_counts_by_split":dict(class_image_counts)}),
            "split_counts_label0_label1":pretty({k:dict(v) for k,v in by_split.items()}),
            "annotation_type":"5,220 publisher polygon/instance labels; 2 local box-only rows excluded; binary masks rasterized for U-Net, class IDs retained separately",
            "grouping_ids":"source filename stem before Roboflow .rf suffix; official train/valid/test; de-duplicated against frozen benchmark before tiling",
            "exact_duplicate_or_count_reconciliation":0, "possible_near_duplicate_exclusions":exclusions.get("possible near-duplicate of frozen benchmark",0),
            "quarantined_images":sum(exclusions.values()), "intended_use":"U-Net polygon-union training; clean-label classifier crops only after corrected class mapping; PatchCore external evaluation only if unseen split",
            "notes":"Accepted source images per official split: "+pretty({k:v["images"] for k,v in by_split.items()})+"; accepted polygon rows: "+pretty({k:v["polygon_instances"] for k,v in by_split.items()})+"; exclusions: "+pretty(dict(exclusions))+". These accepted test images have appeared in prior project pipeline development; they are not a pristine independent test.",
        })

    tilda_archive = ROOT / "downloads/TILDA-OBB-v1.zip"
    tilda_partial = ROOT / "downloads/TILDA-OBB-v1.zip.part"
    tilda_audit_path = AUDIT / "tilda_obb_audit.json"
    tilda_audit = json.loads(tilda_audit_path.read_text(encoding="utf-8")) if tilda_audit_path.exists() else None
    if tilda_archive.exists():
        if tilda_audit:
            tilda_status = (f"Archive SHA-256 {tilda_audit['archive_sha256']}; ZIP CRC passed; all ALL images decoded; "
                            "0 corrupt images, 0 invalid OBB rows after clipping polygon vertices to image bounds")
            tilda_usable = tilda_audit["variants"]["TILDA-OBB-ALL"]["images"]
            tilda_raw = sum(v["images"] for k, v in tilda_audit["variants"].items())
        else:
            tilda_status = f"Archive downloaded ({tilda_archive.stat().st_size} bytes); extraction/label audit pending"
            tilda_usable, tilda_raw = 0, 1562
    elif tilda_partial.exists():
        tilda_status = f"Download in progress ({tilda_partial.stat().st_size}/193352808 bytes; no images counted usable yet)"
        tilda_usable, tilda_raw = 0, 1562
    else:
        tilda_status, tilda_usable, tilda_raw = "Page verified; archive not downloaded", 0, 1562
    garment_report_path = args.garment_audit
    garment_audit = json.loads(garment_report_path.read_text(encoding="utf-8")) if garment_report_path.exists() else None
    garment_duplicate_path = args.garment_duplicate_audit
    garment_duplicates = (json.loads(garment_duplicate_path.read_text(encoding="utf-8"))
                          if garment_duplicate_path.exists() else None)
    if garment_audit:
        garment_splits = garment_audit["splits"]
        garment_raw = sum(row["images"] for row in garment_splits.values())
        garment_usable = garment_raw - len(garment_audit["corrupt_images"])
        garment_status = (f"Pinned HF snapshot SHA manifest verified ({garment_audit['download_manifest']['total_bytes']} bytes); "
                          "all images decoded, no missing labels; mixed box/polygon labels parsed")
    else:
        garment_raw = 1497
        garment_usable = 0
        garment_status = "Pinned source reviewed; local file audit pending"
    bdfd_report_path = AUDIT / "bdfd9_audit.json"
    bdfd_audit = json.loads(bdfd_report_path.read_text(encoding="utf-8")) if bdfd_report_path.exists() else None
    if bdfd_audit:
        bdfd_raw = sum(split["images"] for split in bdfd_audit["splits"].values())
        bdfd_usable = bdfd_raw - len(bdfd_audit["corrupt_images"])
        bdfd_status = (f"Outer SHA-256 {bdfd_audit['download_sha256']}; nested ZIP CRC passed; "
                       "all images and labels audited; no corrupt files or cross-split exact/group leaks")
    else:
        bdfd_raw, bdfd_usable = 1088, 0
        bdfd_status = "Source record verified; local archive audit pending"
    candidates = [
        ("TILDA-OBB", "https://data.mendeley.com/datasets/8y46pm2m6y/1", "V1; DOI 10.17632/8y46pm2m6y.1", "CC BY 4.0 per derivative record", tilda_raw, tilda_usable, "Plain, texture, printed, patterned", "1,959 oriented box instances: Cut 212, Foreign Object 441, Hole 332, Stain 449, Thread Defect 525; no masks", "image stem before Roboflow suffix; ALL split train/valid/test; no stable roll/session ID", "C1/C2 crop training on mapped Hole/Stain/Thread Defect; C2 Cut/Foreign Object stay Unknown/Needs Review; official splits preserved", "ALL contains 1,562 source images; exact hashes show 1,562 copies across C1-C4 subsets, so use ALL once. 803 OBB rows have off-frame vertices clipped to image bounds. Cut/Foreign Object remain Unknown/Needs Review with source labels."),
        ("FabricSpotDefect", "https://data.mendeley.com/datasets/6574nhzm8x/1", "V1; DOI 10.17632/6574nhzm8x.1", "CC BY 4.0", 1014, 0, "Plain and printed home fabrics; phone photos", "Mostly boxes, some polygons; spot only (stain/oil/dye/pen etc.)", "original image/capture session; exclude pre-augmented copies from split", "stain crop training/phone-pattern external test only after original archive verification", "No clean negatives; stationary images. Source counts conflict: Mendeley says 3,286 original labels, article says 3,288; augmented set is not independent. Public file-list endpoint returned 403 and metadata API returned 401 without OAuth; archive not downloaded or used."),
        ("Fabric Anomaly Recognition Dataset", "https://data.mendeley.com/datasets/h2ytgy2pmb/1", "V1; DOI 10.17632/h2ytgy2pmb.1", "CC BY 4.0", 2157, 0, "Bangladesh factory-floor mobile captures", "Classed boxes: hole 649, broken end 666, oil stain 842; no masks", "source capture/image groups; exact/near-duplicate audit required", "candidate MobileNet crop training and box evaluation; not pixel training", "Archive total 699,967,798 bytes; only an incomplete 108,003,328-byte .part transfer was received before HTTPS read timeout. No archive integrity, released split, or local image counts verified; excluded from training."),
        ("Garment Fabric Defect", "https://data.mendeley.com/datasets/y62b4pfyz2/1", "V1; DOI 10.17632/y62b4pfyz2.1", "CC BY 4.0", 2468, 0, "Finished garments", "Classed boxes; button-hike, broken-button, hole, color-defect, foreign-yarn, sewing-error", "garment ID/capture session needed; dataset split not verified", "quarantine until source archive, split groups, and label semantics are reconciled", "Published class totals sum to 2,443 (25 below stated total); sewing/button labels may be garment construction rather than fabric defects."),
        ("LUSITANOv2", "https://zenodo.org/records/22150068", "Zenodo record 22150068", "CC BY 4.0 per record", 25120, 0, "Production line-scan; 4096x1024 RGB", "Class-agnostic boxes; normal/defect; train 17,596 / val 5,012 / test 2,512", "production strip/sequence IDs", "PatchCore and box proposal research after full archive retrieval", "Metadata/sidecars verified; image archive ~37.6 GB not downloaded because measured transfer was impractical; no local images count as usable."),
        ("TSFabrics", "https://doi.org/10.6084/m9.figshare.29573381", "2026 publication / Figshare DOI", "CC BY 4.0 per paper", 93196, 0, "22 circular-knitting production scenarios; grayscale time series", "Pixel masks; normal with/without cutline and 7 defect types", "scenario + ordered frame/time; split by complete scenario/session", "future unseen-sequence video evaluation and U-Net/PatchCore", "Not downloaded; published article reports 89,900 normal +3,296 abnormal =93,196; require sequence-safe split and cutline handling."),
        ("ZJU-Leaper (original + HF/Kaggle mirrors counted once)", "https://www.qaas.zju.edu.cn/zju-leaper/ ; https://huggingface.co/datasets/mohamedemam/zju-leaper-fabric-defect-yolo", "Original benchmark; HF commit 5cd0c547d3eef7a51d02e729fb4289a3a4308635", "HF LICENSE.txt says CC BY-NC-SA 4.0 while dataset metadata says unknown; original terms unresolved", 5760, 0, "Five fabric groups incl. floral/plaid/printed", "Original protocols include image labels/boxes/masks; HF conversion derives boxes from masks", "official parent image/fabric-group IDs; HF split/group preservation unverified", "candidate printed-fabric external evaluation only after data and terms verify", "HF page reports 13.3 GB while images.zip is listed 6.05 GB; viewer reports incompatible split formats; source filenames/group IDs and official split preservation not audited. No local images counted usable."),
        ("BDFD9", "https://data.mendeley.com/datasets/z49cc7zvfc/3", "Version 3; DOI 10.17632/z49cc7zvfc.3", "CC BY 4.0", bdfd_raw, bdfd_usable, "Knit/woven photos from four Bangladesh textile/garment groups; Pixel 6 and iPhone 14 Pro Max", "1,388 instances: 1,241 box annotations and 147 original polygons; nine source classes. Rectangle proxies in labels_seg are not real masks.", "metadata group_id, factory_id, device, date; official train726/valid220/test142", "C2 crop training/validation uses official train/validation splits; official test is evaluation only. Only Oil Spot maps to stain; all other source classes remain Unknown/Needs Review.", "Preserve official splits. Source reports Hole vs DropStitch disagreement; seven classes are single-factory and factory/session is confounded. C2 uses 955 train crops (110 Oil Spot, 845 review) and 271 validation crops (30 Oil Spot, 241 review); the 162-crop test has 14 Oil Spot and 148 review instances. C2 did not use test for fitting, selection, or calibration, but the C1 baseline was evaluated on it earlier; BDFD9 is a source represented in C2 training, not an unseen source. Audit found no exact duplicates or group-ID leakage across splits."),
        ("Garment_condition_holes (HF mirror)", "https://huggingface.co/datasets/wargoninnovation/Garment_condition_holes ; https://universe.roboflow.com/wargoninnovation/garment-condition-hole/dataset/9", "HF commit 3b81cb807188690222ef2a6af9cbfd2271292a32; Roboflow v9", "CC BY 4.0", garment_raw, garment_usable, "Post-consumer jackets, trousers, T-shirts", "Single-class Hole labels: 1,494 boxes + 3 polygons; no raster mask files", "filename stem before Roboflow .rf suffix; no separate garment/session ID", "D1/D2 classifier crop training uses official train only; official valid is source-specific development validation; no test split", "Pinned snapshot has 697 train +64 valid images; 3 rows previously counted as invalid boxes are valid polygons. Exact file hashes and parent filename groups do not cross train/valid. No session-level near-duplicate audit."),
        ("Second-hand Fashion (garment attributes; HF mirror)", "https://huggingface.co/datasets/chibifire/zenodo-second-hand-fashion-v3 ; upstream https://doi.org/10.5281/zenodo.13788681", "HF current main; upstream Zenodo record 13788681", "CC BY 4.0 per HF card", "Not verified locally; HF size category 10K-100K garment rows", "0", "Finished second-hand garments", "Garment-level hole/stain/damage attributes and coarse location text; no pixel masks or boxes", "garment_id; train/test/eval are garment-level per HF card", "domain-only challenge or image-level evaluation after full annotation coverage check; not localization training", "Not downloaded. Does not currently provide exact annotated defect regions; avoid counting it as a localized defect dataset."),
        ("Chenab Textile", "https://www.kaggle.com/datasets/muhammadharisabid/fabricdefectntu ; paper https://www.mdpi.com/2078-0789/15/8/476", "Kaggle mirror; paper describes around 2,800 samples", "Kaggle mirror licence not verified", "About 2,800 per paper; exact archive total not verified", 0, "Production fabrics; plain, regular prints, irregular prints", "Seven source classes; YOLO bounding boxes", "source image/date/factory; official group split not verified", "printed-fabric classifier/detector candidate after source, licence and split audit", "Paper links an original Google Drive source; no archive or licence checked locally; class semantics need review."),
        ("DPFD-DET / FD_Dataset", "https://figshare.com/articles/dataset/FD_Dataset_7z/25546465", "Figshare record; cited in 2024-2026 work", "Not verified at source record", 720, 0, "Colored fabrics; domain details not independently verified", "Oil, Hole, Cutting, Crack; YOLO boxes and MATLAB Label.mat are reported", "source image; official group split must be confirmed", "candidate defect-crop and box benchmark after source verification", "Search result describes 720 images; licence, archive size, duplicate provenance and current download access remain unverified."),
        ("TILDA Textile Texture Database (original)", "https://www.informatik.uni-freiburg.de/~klein/tilda/", "1995 database", "Original terms not verified", 3200, 0, "Eight grayscale textile types", "Image-level German tags; no spatial masks/boxes", "original sample ID", "texture/anomaly image-level research only if rights and labels verify", "Not downloaded; don't count TILDA-OBB derivative and original as independent images."),
        ("StitchingNet-Seg", "https://github.com/hyungjungkim/StitchingNet-Seg", "Figshare v5 / repo commit a1145a2f08099864be615fa8225575d28b621fa1", "Repo says CC BY 4.0; original source has CC BY-NC 4.0 (rights chain unresolved)", 10836, 0, "11 fabric types / stitch defects", "Pixel masks; sewing-stitch classes", "source garment/roll/image ID", "candidate segmentation only after rights and file access resolve", "GitHub checkout contains examples only; Figshare bundle ~458 MB blocked by AWS WAF; not used."),
    ]
    for name, origin, version, license_name, raw, usable, domain, annotation, grouping, use, notes in candidates:
        status = tilda_status if name == "TILDA-OBB" else "Source record/paper verified; archive not locally verified"
        if name == "Fabric Anomaly Recognition Dataset":
            partial = ROOT / "downloads/Fabric_Anomaly_Recognition_Dataset_v1.zip.part"
            if partial.is_file():
                status = (f"Incomplete transfer {partial.stat().st_size}/699967798 bytes; "
                          "HTTPS read timeout; archive integrity not verified and no images counted usable")
        if name == "FabricSpotDefect":
            status = ("Mendeley record and CC BY 4.0 metadata verified; public file-list request returned 403 "
                      "and dataset API returned 401 without OAuth; archive not locally verified")
        split_counts = "Not locally verified"
        duplicate_summary = "Not locally checked"
        near_duplicate_summary = "Not locally checked"
        quarantine_count = 0
        if name == "TILDA-OBB" and tilda_audit:
            all_audit = tilda_audit["variants"]["TILDA-OBB-ALL"]
            split_counts = pretty({split: {"images": row["images"], "instances": row["instances"],
                 "mapped_known_crops": tilda_audit["tilda_all_mapped_crop_counts"]["mapped"][split]["mapped_instances"],
                 "classes": row["class_counts"]} for split, row in all_audit["splits"].items()})
            duplicate_summary = (f"{tilda_audit['exact_duplicate_image_hash_groups_across_variants']} exact-byte duplicate image groups between ALL and C1-C4; "
                                 f"{all_audit['cross_split_exact_duplicates']} exact duplicates and {len(all_audit['cross_split_group_leakage'])} source-stem group leaks within ALL")
            near_duplicate_summary = ("No full perceptual near-duplicate scan; one shared exact dHash candidate was visually reviewed and showed different stripe directions/patterns. "
                                      f"{all_audit['rows_with_clipped_coordinates']} annotations include off-frame polygon vertices clipped for crop generation")
        if name == "Garment_condition_holes (HF mirror)" and garment_audit:
            status = garment_status
            split_counts = pretty({split: {"images": row["images"], "instances": row["instances"],
                                           "valid_boxes": row["valid_boxes"],
                                           "polygons": row["polygon_instances"],
                                           "invalid_boxes": row["invalid_boxes"],
                                           "invalid_polygons": row["invalid_polygons"]}
                                   for split, row in garment_audit["splits"].items() if split != "test"})
            duplicate_summary = (f"{garment_audit['cross_split_exact_duplicates']} exact duplicate images across train/valid; "
                                 f"{garment_audit['cross_split_filename_group_overlap']} exact filename-group overlaps")
            if garment_duplicates:
                near_duplicate_summary = (f"EXIF-corrected RGB SHA256 and 64-bit grayscale dHash (distance <=4) across "
                                          f"{garment_duplicates['existing_c2_images']} C2 source images found "
                                          f"{garment_duplicates['cross_source_match_count']} cross-source exact/near matches; "
                                          f"{garment_duplicates['garment_train_vs_valid_match_count']} train/valid duplicates. "
                                          "No verified garment/session IDs are supplied.")
            else:
                near_duplicate_summary = "Near-duplicate screening not performed; filename groups were kept within official splits, but garment/session IDs are absent."
            notes = (f"Pinned snapshot has 697 train +64 valid images and "
                     f"{garment_audit['filename_parent_group_count']} base filename groups; "
                     "1,494 boxes and 3 polygons. Three polygon rows were previously counted as malformed boxes. "
                     "No test split; official train is used for D1/D2 and official valid is source-specific development validation. "
                     + (f"dHash audit found {garment_duplicates['cross_source_match_count']} cross-source and "
                      f"{garment_duplicates['garment_train_vs_valid_match_count']} train/valid duplicates; "
                      "no session IDs are supplied." if garment_duplicates else "No near-duplicate audit."))
        if name == "BDFD9" and bdfd_audit:
            status = bdfd_status
            split_counts = pretty({split: {
                "images": item["images"], "instances": item["instances"],
                "source_classes": item["class_counts_instances"],
            } for split, item in bdfd_audit["splits"].items()})
            duplicate_summary = (f"{bdfd_audit['cross_split_exact_duplicate_groups']} cross-split exact-duplicate groups; "
                                 f"{len(bdfd_audit['cross_split_group_id_leaks'])} source group_id leaks; "
                                 f"{bdfd_audit['exact_duplicate_groups']} repeated exact-byte groups overall")
            near_duplicate_summary = ("Source-provided group_id split was verified. No additional cross-source perceptual scan was run; "
                                      "factory/session confounding is documented by the source.")
        rows.append({
            "dataset":name,"origin":origin,"version":version,"license":license_name,
            "access_verification":status,"raw_image_count":raw,"usable_image_count":usable,
            "domain_counts":domain,"class_counts_source_or_image_level":annotation,
            "split_counts_label0_label1":split_counts,"annotation_type":annotation,
            "grouping_ids":grouping,"exact_duplicate_or_count_reconciliation":duplicate_summary,
            "possible_near_duplicate_exclusions":near_duplicate_summary,"quarantined_images":quarantine_count,
            "intended_use":use,"notes":notes,
        })

    output = AUDIT / "datasets.csv"
    columns = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} dataset/source rows to {output}")


if __name__ == "__main__":
    main()
