"""Evaluate unique physical events from exhaustive frame-level phone annotations."""

import argparse
import json
from pathlib import Path

from localization_geometry import box_iou, maximum_cardinality_iou_assignment


def score(events, observations, labels, cutoff=.5):
    if labels.get("exhaustive") is not True:
        raise ValueError("Physical event precision requires exhaustive session annotations")
    truth = labels["defects"]
    if len({x["id"] for x in truth}) != len(truth):
        raise ValueError("Physical defect IDs must be unique")
    event_index = {e["event_id"]: i for i,e in enumerate(events)}
    if len(event_index) != len(events):
        raise ValueError("Event IDs must be unique within the session")
    by_frame = {}
    for j, item in enumerate(truth):
        if not item["boxes"]:
            raise ValueError("Each physical defect requires frame boxes")
        for frame, box in item["boxes"].items():
            by_frame.setdefault(int(frame), []).append((j,box))
    matrix = [[0.0 for _ in truth] for _ in events]
    for row in observations:
        for tracked in row["tracks"]:
            i = event_index.get(tracked["event_id"])
            if i is None:
                continue
            for j, truth_box in by_frame.get(row["frame"], []):
                matrix[i][j] = max(matrix[i][j],box_iou(tracked["box"],truth_box))
    matches = maximum_cardinality_iou_assignment(matrix,cutoff)
    correct = len(matches)
    matched = {i for i,_,_ in matches}
    duplicates = sum(any(v>=cutoff for v in matrix[i]) for i in range(len(events)) if i not in matched)
    named = sum(events[i]["category"] == truth[j]["category"] for i,j,_ in matches)
    clean = labels["clean_intervals"]
    if any(end <= start or (i and start <= clean[i-1][1])
           for i,(start,end) in enumerate(clean)):
        raise ValueError("Clean intervals require ordered, disjoint inclusive frame ranges")
    true_named = [{"event":events[i]["event_id"],"truth":truth[j]["id"],"max_iou":iou}
                  for i,j,iou in matches]
    if any(a <= frame <= b for frame in by_frame for a,b in clean):
        raise ValueError("A clean interval contains an annotated defect")
    false_clean = sum(any(a <= e["alert_frame"] <= b for a,b in clean)
                      for i,e in enumerate(events) if i not in matched)
    minutes = labels["clean_seconds"]/60
    if minutes < 0:
        raise ValueError("Clean seconds must be nonnegative")
    return {"true_events":len(truth),"reported_events":len(events),"matched_events":correct,
            "missed_events":len(truth)-correct,"false_events":len(events)-correct,
            "duplicate_events":duplicates,"correct_named_events":named,
            "recall":correct/len(truth) if truth else None,
            "precision":correct/len(events) if events else None,
            "f1":2*correct/(len(events)+len(truth)) if events or truth else None,
            "named_event_recall":named/len(truth) if truth else None,
            "false_events_started_in_clean":false_clean,"clean_seconds":labels["clean_seconds"],
            "false_alerts_per_clean_minute":false_clean/minutes if minutes else None,
            "matches":true_named}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("inspection",type=Path)
    parser.add_argument("labels",type=Path)
    args=parser.parse_args()
    events=json.loads((args.inspection/"events.json").read_bytes())
    labels=json.loads(args.labels.read_bytes())
    with (args.inspection/"track_observations.jsonl").open(encoding="utf-8") as stream:
        report=score(events,(json.loads(line) for line in stream),labels)
    (args.inspection/"phone_event_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
