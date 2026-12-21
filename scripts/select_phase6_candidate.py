"""Record a checkpoint choice using development results before opening test data."""

import json

from prepare_phase5_pair import sha256
from score_phase6_grouped import ROOT, read


def main():
    scores = read(ROOT / "matched_roll_alerts.json")
    names = read(ROOT / "named_spot_pipeline.json")["models"]
    candidates = [name for name in scores if name.split()[0] in {"stain_pattern", "control", "combined"}]
    if not candidates or not {"Frozen Nano", "Frozen Mobile"} <= set(scores):
        raise ValueError("Required development comparisons are incomplete")
    # Compare strict spot localization at the same clean burden. Prefer more
    # correctly named boxes and then broader defect recall when strict spot
    # localization ties. Use the earlier checkpoint when all scores tie.
    def rank(name):
        return (scores[name]["0.05"]["iou50"],
                names[name]["classifiers"]["D0"]["localized_and_named_stain"],
                scores[name]["broad_development_at_5pct"]["iou50"],
                -int(name.split()[1].removeprefix("epoch")))

    candidate = max(candidates, key=rank)
    arm, epoch = candidate.split()
    checkpoint = ROOT / arm / f"{epoch}.pt"
    result = dict(arm=arm, epoch=epoch, checkpoint=str(checkpoint), sha256=sha256(checkpoint),
                  scores=scores[candidate]["0.05"], development_rank=list(rank(candidate)),
                  comparison_sha256=sha256(ROOT / "matched_roll_alerts.json"),
                  status="Development candidate for locked evaluation. Production gates still apply.")
    with (ROOT / "candidate_selection.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
