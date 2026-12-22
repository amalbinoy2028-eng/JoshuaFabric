# FabricVision inspection goal and verification

The target is continuous local inspection of moving fabric under a fixed rear phone camera. Start with plain woven cloth in steady light. Validate every additional fabric, speed and lighting range separately. All live gates remain UNVERIFIED.

## Operator experience

Record a full timestamped video independently of analysis. Show numbered alerts immediately with location, affected area, crop, confidence and category. Recognize holes, tears, stains, broken threads and weaving errors. Initially report Hole/Tear, Stain and Thread Damage. Keep distinct weaving errors under Review until labelled and evaluated separately. Show a box as an estimate and reserve exact area claims for validated masks. A flaw visible for ten frames gets one record. Two nearby flaws get two records.

Save the sharpest view, original frame, overlay, roll and event IDs, coordinates, first and last time, category, confidence, model version and operator confirmation, correction or dismissal. Export replay, JSON, CSV and PDF with images and totals. Warn immediately on blur, obstruction, excessive speed, disconnection or skipped coverage. Keep a bounded latest-frame queue and log all drops. Reconcile inspected spans with the continuous recording. Never infer clean cloth from an empty prediction.

## Acceptance

Values are percentages except counts, milliseconds, frames per second and alerts per minute. The same comparison direction applies to both tiers.

| Measure | Minimum | Ideal |
|---|---:|---:|
| accuracy | ≥ 95 | 99 |
| event recall | ≥ 95 | 99 |
| event precision | ≥ 90 | 95 |
| event f1 | ≥ 92 | 97 |
| classification macro f1 | ≥ 90 | 95 |
| map50 | ≥ 90 | 95 |
| map50 95 | ≥ 70 | 85 |
| mask iou | ≥ 75 | 85 |
| dice | ≥ 85 | 90 |
| missed | ≤ 5 | 1 |
| duplicates | ≤ 3 | 1 |
| false alerts per clean minute | ≤ 0.5 | 0.1 |
| usable fps | ≥ 15 | 30 |
| max delay ms | ≤ 500 | 200 |
| unreported gaps | ≤ 0 | 0 |
| documentation | ≥ 100 | 100 |

## Proposed scoring conventions

- Count every physical defect, including uncertain cases, in detection recall. Match alerts one to one by overlapping visibility time and IoU ≥0.50 in at least one shared frame, maximizing number matched then overlap. Report additional matches as duplicates per 100 truths and precision errors. Review alerts can locate a flaw. Reviews of supported flaws count as category misses. Report merges, size, source, speed, lighting and independent roll counts.
- Interpret accuracy as correctly localized and correctly named supported events divided by all supported events. Report crop accuracy separately. Calculate category macro-F1 across supported classes including missed events. Use exhaustive frame annotations for COCO box AP at 0.50 and 0.50 through 0.95 in steps of 0.05. Calculate mask IoU and Dice only on real pixel annotations with missed masks scored zero.
- Measure maximum delay from first visible defect to displayed alert using phone timestamps, plus p50 and p95. Measure usable unique processed FPS across the whole session and per minute. Count false alerts on verified clean minutes. Check every detected ID against complete saved records and readable images. Audit gaps against recording timestamps, visible cloth travel and camera field of view.
- Proposed final evidence floor is 20 independent unseen sessions across at least 5 rolls, 300 distinct events with at least 50 per supported class, 30 clean minutes and 1,000 timed frames. Include long continuous operation, folds, glare, tiny flaws, faint stains and simultaneous defects. Keep the supplied unlabelled WhatsApp clip for visual checks only.
- Freeze configuration, evidence rules and baseline before opening fresh test sessions. Compare once on identical inputs. Report counts and roll-level uncertainty. Any failed minimum rules out release. Insufficient evidence stays UNVERIFIED. Never use final outcomes for tuning.

## Order of work

1. Compare local pretrained detectors with frozen controls on the same development images. See repository checks (`runs/jf_live_inspection_20261218/PUBLIC_CHECK.md`, local run output).
2. Verify box labels and split by roll or parent before cropping. Remove cross-split duplicates and hold out unseen sources. Run paired 3–5 epoch pilots on verified boxes. Add one source addressing tiny or nearby misses, then balance with verified clean examples. Keep seed, steps and validation fixed within each data comparison.
3. Advance only validation improvements. Prioritize recall, then false alarms and stable performance. Test higher resolution and tiling separately. Validate area with true masks and categories on actual detector crops. Compare with frozen C2 at matched review coverage.
4. Compare trackers on labelled moving rolls. Integrate independent recording, warnings, alerts and automatic reports. Verify speed and complete documentation. Use the simplest pipeline meeting all minimums.
5. Freeze the package and test unseen phone sessions. Publish a local verdict per metric with evidence. No industrial readiness claim until the intended environment passes.
