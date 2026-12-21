"""Summarize recorded coverage and sparse test-only box comparisons."""

import json
from pathlib import Path

from localization_geometry import box_iou


def read(path):
    return json.loads(path.read_bytes())


def main():
    root=Path("runs/phase8")
    manual=read(Path("runs/phase7/videos/shirt_ink_manual_boxes.json"))
    videos=read(Path("runs/phase7/videos/input_media.json"))
    rows=[]
    for folder in ("replay","replay_warm"):
        for source in sorted((root/folder).glob("*/*/inspection_summary.json")):
            s=read(source)
            clip=source.parent.parent.name
            expected=videos[clip.replace("_"," ")+".mp4"]["frames"]
            if s["analysis_error"] or s.get("source_error") or s["captured_frames"]!=expected:
                raise ValueError(f"Incomplete run: {source}")
            rows.append({"folder":folder,"clip":clip,"mode":source.parent.name,
                         "captured":s["captured_frames"],"analyzed":s["analyzed_frames"],
                         "skipped":s["dropped_frame_count"],"fps":round(s["processed_fps"],2),
                         "first_skipped":s.get("captured_inference_queue_gaps",[])[:1],
                         "events":s["confirmed_events"],"p50_p95":s["stage_timing_ms"],
                         "warmup_ms":s.get("warmup_ms"),"fp16":s["fp16"]})
    labels=[]
    for row in read(root/"visualizations/sampled_boxes.json"):
        if row["clip"]!=manual["clip"]: continue
        ref=manual["frames"][str(row["frame"])]
        labels.append({"frame":row["frame"],**{
            mode:{"iou":max((box_iou(p["xyxy"],ref) for p in row[mode]),default=0.),
                  "stain_at_iou50":any(box_iou(p["xyxy"],ref)>=.5 and p["c2_category"]=="stain/discolouration"
                                       for p in row[mode])}
            for mode in ("nano","mobile")}})
    (root/"replay_summary.json").write_text(json.dumps({"runs":rows,"shirt_ink_snapshots":labels},indent=2),
                                           encoding="utf-8")
    for row in rows:
        print(row["folder"],row["clip"],row["mode"],row["analyzed"],row["skipped"],row["fps"],
              row["p50_p95"]["proposal"]["p50"],flush=True)
    print(labels)


if __name__=="__main__":
    main()
