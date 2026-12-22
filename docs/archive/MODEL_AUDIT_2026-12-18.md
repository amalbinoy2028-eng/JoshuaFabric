# FabricVision model audit and scorecard

**Audit date:** 18 December 2026
**Scope:** repository state, Phase 4 detector training and validation, defect categorization checks, plus the existing PatchCore, U-Net, and MobileNet C2 reports.
**Decision:** research/development only. No configuration meets the stated continuous-inspection acceptance gates.

## Executive result

The paired Phase 4 training runs completed and the best checkpoints reload to the recorded validation results. RF-DETR Nano (epoch 7) is the stronger image-localization candidate at low confidence, while Faster R-CNN Mobile (epoch 7) produces fewer alerts on clean still images. Neither is ready for automatic inspection: both miss many labeled defects, score poorly on the 128-hole garment transfer set, and category labeling remains a substantial end-to-end bottleneck. Nano at the diagnostic 0.05 threshold flags all 760 labeled validation images and 729/730 clean images.

Use Nano as the current development localization lead only when results are reviewed by a person. Do not suppress alerts using the printed-pattern probe: it removed true matched defects. Retain PatchCore V4, the original U-Net, and MobileNet C2 as the current anomaly, mask-proposal, and crop-category candidates described in [MODEL_REPORT.md](MODEL_REPORT.md); those models answer different questions and their scores are not comparable to detector recall.

## What was audited

- No Python training process was active at audit time; the RTX 3050 GPU was idle. The Mobile and Nano logs both end with `finished`, and both `best.pt` checkpoints were reloaded and rescored.
- Phase 4 used the same corrected, seeded manifest for both models: 3,438 annotated training images, 1,310 native-detail crops, and 768 verified clean negatives per epoch (5,516 input examples). The saved method records 7,031 visible boxes per epoch, pretrained features frozen, batch 8, FP32, AdamW at 0.00005, and four added epochs (4–7).
- The 760-image/976-box validation split and 64-image/128-hole garment set are development evidence. The garment source was added to training; it is not independent. AITEX is absent from Phase 4 detector fitting but has appeared in earlier project development. No fresh phone sessions were evaluated.
- The preparation note reports recovery from one zero-width annotation sliver. Current log entries and outputs use the corrected manifest digest `66517067b394ca0a8a23904248324cae0dc4a58afd310fd5184b317668caa10b`; the earlier `5fd716eb…` attempt is superseded. See METHOD.md (`runs/phase4/METHOD.md`, local run output), checks.log (`runs/phase4/checks.log`, local run output), and manifest.json (`runs/phase4/manifest.json`, local run output).
- The Phase 4 scripts completed checkpoint scale checks, transfer checks, paired metrics, category crop review, and summary generation. summary.json (`runs/phase4/summary.json`, local run output), scores.json for Mobile (`runs/phase4/mobile/scores.json`, local run output), scores.json for Nano (`runs/phase4/nano/scores.json`, local run output), and category_scores.json (`runs/phase4/category_scores.json`, local run output) contain machine-readable results.

## Detector results

Recall is one-to-one matched ground-truth boxes divided by 976 annotations. IoU .25 and .50 are reported separately. Tiny means 36 boxes with area at most 256 original-image pixels, matched at IoU .25. The low-threshold columns use score ≥0.05 and up to 20 predictions per image; the operating-point columns use score ≥0.50. Scores are image-development diagnostics, not final test metrics.

| Detector | Checkpoint | IoU .25 recall | IoU .50 recall | Tiny recall @ .25 | Clean images flagged @ .05 | Clean images flagged @ .50 | Predictions @ .50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Faster R-CNN Mobile pilot | epoch 3 | 66.8% (652/976) | 45.6% (445/976) | 19.4% (7/36) | 626/730 (85.8%) | 22/730 (3.0%) | 216 |
| Faster R-CNN Mobile Phase 4 | epoch 7 | 73.2% (714/976) | 54.7% (534/976) | 27.8% (10/36) | 200/730 (27.4%) | 1/730 (0.1%) | 447 |
| RF-DETR Nano pilot | epoch 3 | 84.7% (827/976) | 63.6% (621/976) | 33.3% (12/36) | 730/730 (100%) | 2/730 (0.3%) | 125 |
| RF-DETR Nano Phase 4 | epoch 7 | **89.2% (871/976)** | **70.7% (690/976)** | **52.8% (19/36)** | 729/730 (99.9%) | 2/730 (0.3%) | 181 |

Compared with its epoch 3 control, Phase 4 raised strict recall by 9.1 points for Mobile and 7.1 points for Nano. Tiny recall rose by 3 and 7 matches respectively. Mobile's clean-image alert rate improved markedly; Nano still alerts on nearly every clean image at 0.05. These are paired package comparisons: added training, native-detail crops, and clean negatives changed together, so their individual effects cannot be isolated.

At score 0.50, Nano finds fewer defects than at 0.05 (144/976 strict matches) but flags only 2 clean photos; Mobile finds 261/976 strict matches and flags 1 clean photo. Increasing confidence is a large recall trade-off. The clean-image counts are not false alerts per minute.

## Defect categories and end-to-end naming

The crop classifier uses Hole/Tear, Stain, Thread Damage, and Unknown/Review. The detector itself is class-agnostic in these Phase 4 runs; categories are assigned by the existing MobileNet C2 classifier after a box is matched to a labeled defect. The 608 supported annotations comprise 136 holes/tears, 257 stains, and 215 thread-damage examples. The other 368 annotations are ambiguous/unsupported and should route to review.

| Detector crop pipeline | Supported defects localized | Correctly named, end to end | End-to-end correct / 608 | Macro-F1 on localized supported crops | Ambiguous defects correctly routed to review* |
|---|---:|---:|---:|---:|---:|
| Faster R-CNN Mobile Phase 4 | 255/608 | 157/608 | 25.8% | 0.737 | 273/368 (74.2%) |
| RF-DETR Nano Phase 4 | 374/608 | 229/608 | **37.7%** | 0.731 | 303/368 (82.3%) |

*Review routing is counted among all ambiguous annotations; the measured matched ambiguous cases that were wrongly accepted as a known class were 6 for Mobile and 13 for Nano. End-to-end correct/n is the most useful supported-class summary because it counts localization misses and wrong labels against the model. The crop macro-F1 excludes localization misses and is conditional on a correctly matched crop; it must not be presented alone as system performance.

| Category | Truth count | Mobile correctly localized and named | Nano correctly localized and named |
|---|---:|---:|---:|
| Hole / tear | 136 | 40 (29.4%) | 53 (39.0%) |
| Stain | 257 | 78 (30.4%) | 118 (45.9%) |
| Thread damage | 215 | 39 (18.1%) | 58 (27.0%) |

This shows clear room for improvement, especially thread damage. Nano catches more cases but its conditional crop classification macro-F1 is not better than Mobile's. Add verified examples of thread damage and hard clean lookalikes, and evaluate out-of-fold detector crops before changing the category model.

## Printed-pattern probe

A DINOv2 feature probe was trained on training-only region labels and evaluated on matched development boxes. Its stain-vs-other score was:

| Pipeline | Stain precision | Stain recall | Stain F1 |
|---|---:|---:|---:|
| Mobile matched proposals | 79.4% | 95.4% | 86.7% |
| Nano matched proposals | 85.4% | 94.6% | 89.8% |

The region classifier is promising as a review aid, but the proposed pattern gate lost 3 of 531 strict Mobile matches and 2 of 688 Nano matches. Since it suppressed true matched defects, automatic suppression is rejected. Keep it in shadow mode; never hide alerts based on this experiment.

## Transfer and independent-source diagnostics

The 64 garment development photos contain 128 holes, including 86 tiny holes. Full-frame strict recall at IoU .50 was 0/128 for Mobile and 5/128 for Nano's epoch 3 control, then 0/128 for Mobile and 5/128 for Nano Phase 4. With overlapping 384-pixel tiles at IoU .50, Mobile improved from 1/128 to 8/128 and Nano from 13/128 to 18/128. The latest tiled tiny-hole matches at IoU .25 were 4/86 for Mobile and 8/86 for Nano. This is not an independent source after garment examples were used in Phase 4 training, and the result remains poor.

AITEX's 50 validation strips are an additional development diagnostic, not a sealed test. At score 0.05, image-level alert accuracy was 58% for Mobile and 42% for Nano. At 0.50 it was 62% and 64%. The threshold trade-offs do not rescue the weak transfer results.

## Existing model family audit

| Role | Current local candidate | Evidence currently reported | Audit reading |
|---|---|---|---|
| Unusual-area heatmap | PatchCore V4 | 2,032-image validation F1 84.43%, AUROC 84.07%; reserved test F1 74.88%, AUROC 92.16% | Best reported PatchCore candidate. Prior AITEX development exposure weakens test independence. Not a defect category model. |
| Pixel region proposals | Baseline ResNet34 U-Net | Test Dice 54.85%, IoU 37.79%, positive-tile recall 60.38%; 549 false-positive normal tiles at cutoff .25 | Retain baseline over the expanded-data candidate, which regressed other sources. Mask scores are not detector box scores. |
| Crop classification and review | MobileNetV3-Large C2 | Validation macro-F1 81.20%; 386/608 known crops accepted at 92.23% accepted accuracy; 352/365 unknown routed to review | Useful supervised crop classifier; training sources overlap known official validation/test sources. Does not solve proposal misses. |
| Detector | RF-DETR Nano epoch 7 | 70.7% strict box recall at IoU .50 on 760 development images; 37.7% end-to-end correct naming of supported defects | Current development localization lead, with extreme clean-image alerts at low threshold and poor garment transfer. |

For details and caveats on model training, split provenance, and historical C2 test scoring, see [MODEL_REPORT.md](MODEL_REPORT.md), [FABRICVISION_MODELS.md](FABRICVISION_MODELS.md), and [DATASET_STEPS.md](DATASET_STEPS.md).

## Acceptance scorecard

The product targets are in [INSPECTION_GOAL.md](../INSPECTION_GOAL.md). Values below are distinct from the development scores above. No annotated moving-phone session or sealed final holdout was available for this audit.

| Required measure | Target | Status | Evidence |
|---|---:|---|---|
| Event recall / precision / F1 | ≥95% / ≥90% / ≥92% | UNVERIFIED | No labeled event tracks; still-image box recall is below target. |
| Classification macro-F1 | ≥90% | UNVERIFIED | Matched-crop C2 macro-F1 0.73–0.74; end-to-end correct naming 25.8–37.7%. |
| Box AP50 / AP50:95 | ≥90% / ≥70% | UNVERIFIED | Current evidence is top-20 recall at fixed thresholds; AP was not measured. |
| Mask IoU / Dice | ≥75% / ≥85% | FAIL on reported U-Net test | Baseline 37.79% IoU / 54.85% Dice; detector boxes do not establish mask quality. |
| False alerts per clean minute | ≤0.5 | UNVERIFIED | Still-image alert counts are not time-based. |
| Usable FPS / p95 camera-to-alert delay | ≥15 / ≤500 ms | UNVERIFIED | No phone capture/inference/display benchmark. Cached-image model time is not end-to-end latency. |
| Gaps / event records documented | 0 / 100% | UNVERIFIED | No continuous labeled run to audit coverage or records. |

Precision, F1, and AP are intentionally marked unverified for the detector: the current development photo labels are not an exhaustive annotation of every possible false alarm, so unmatched proposals cannot safely be declared false positives. No clean-video duration exists to estimate false alerts per minute. Do not infer an overall single score from these incompatible metrics.

The ideal targets remain unverified as well: accuracy ≥99%, event recall ≥99%, event precision ≥95%, event F1 ≥97%, classification macro-F1 ≥95%, AP50 ≥95%, AP50:95 ≥85%, mask IoU ≥85%, Dice ≥90%, misses ≤1%, duplicates ≤1%, false alerts ≤1 per 10 clean minutes, ≥30 analyzed FPS, maximum delay ≤200 ms, zero unreported gaps, and 100% complete event records. No held-out live evidence exists to score those gates.

## Conclusion and next experiment

Phase 4 is complete as a controlled paired image-training experiment. The strongest image-localization result is Nano epoch 7 at 70.7% IoU .50 recall; the strongest end-to-end category count is 229/608 for Nano. Those numbers do not meet the deployment goal. Mobile is the more conservative still-image alert candidate, while Nano is the recall-oriented candidate. Neither should automatically clear a roll.

A local capture-and-review prototype is now available in [live_inspection.py](../../scripts/live_inspection.py), including Phase 4 Nano and Mobile options paired with C2. Static compilation/CLI help succeeded. After removing unused U-Net loading from the detector paths, a paced 2.76-second unlabelled clip replay created the expected recording and reports. Mobile analyzed 71/83 frames at 23.6 processed FPS (38.9 ms per-frame p95); Nano analyzed 67/83 at 22.3 FPS (48.5 ms p95). They logged 12 and 16 frame gaps. Earlier Mobile replay analyzed 61/83, showing run-to-run variability. Nano emitted two review alerts, but the clip has no labels. These are smoke measurements, not an annotated performance result, and any gaps fail the zero-gap target. No attached camera or labeled moving-roll session was available, so the live performance scorecard above remains unchanged. See [LIVE_INSPECTION.md](../LIVE_INSPECTION.md) before connecting a phone stream.

Next, collect a new set of high-resolution, phone-captured printed-fabric examples with defect boxes and categories, grouped by design and recording session. Include small holes, thread faults, faint stains, and clean flowers/dots/seams under the intended light. Keep entire new designs and recording sessions aside for final testing. Train targeted crops and the category model from those crops; compare on the same frozen images, report per-category recall and clean alert workload, and do not promote a checkpoint unless its false-alert cost and tiny-defect recall improve together. Then run timestamped, manually annotated moving-roll sessions before scoring events, coverage, delay, or FPS.

## Reproduction

From `E:\FabricVission`:

```powershell
.\.venv\Scripts\python.exe scripts/phase4_category_scores.py
.\.venv\Scripts\python.exe scripts/phase4_progress.py
```

The training jobs are complete; do not rerun them into the same output folders unless intentionally resuming the Phase 4 experiment. Training commands and full protocol are in METHOD.md (`runs/phase4/METHOD.md`, local run output). The package checkpoints and prior selected models remain unchanged.
