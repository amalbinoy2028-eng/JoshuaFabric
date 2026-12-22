# Current recorded model scores

These are saved evaluation results for the published checkpoints. Classifier metrics use annotated crops, segmentation uses pixel overlap, and detector metrics use box matching. Each row retains its evaluation scope.

| Model and split | F1 / Dice | Other recorded metrics |
| --- | --- | --- |
| C2 D0, best epoch 28, validation 973 crops | Macro-F1 83.35% | Accuracy 83.97%, macro precision 83.30%, macro recall 83.44% |
| C2 D1 garment, best epoch 22, same validation | Macro-F1 82.16% | Accuracy 83.14%, macro precision 81.68%, macro recall 82.78% |
| Packaged original C2, validation | Macro-F1 81.20% | At cutoff .80, accepted-known accuracy 92.23%, unknown review recall 96.44% |
| Packaged original C2, 930-crop historical test | Macro-F1 82.90% | Accepted 459/661 known crops at 93.90% accuracy, false-known accepts 19/269 unknown crops |
| PatchCore V4, 2,032 validation images | F1 84.43% | Precision 82.86%, recall 86.07%, AUROC 84.07%, clean FPR 4.89% |
| PatchCore V4, 3,207 historical test images | F1 74.88% | Precision 73.17%, recall 76.66%, accuracy 87.22%, AUROC 92.16%, clean FPR 9.29% |
| Retained U-Net, existing test report | Dice 54.85% | IoU 37.79%, positive-tile recall 60.38% |

D0 is the classifier used by the later detector comparisons. Its best checkpoint is epoch 28 and its continuation state is epoch 34. D1 has best epoch 22 and continuation epoch 24. The D0 and D1 test evaluations remain deferred in their saved reports. The original C2 test metrics above belong to the separately packaged original checkpoint. [Classifier evidence](evidence/current_classifier_scores.json) and [historical model report](archive/MODEL_REPORT.md)

| Validation decision policy | Cutoff | Known crops accepted | Accepted-known accuracy | Unknown routed to review |
| --- | ---: | ---: | ---: | ---: |
| C2 D0 | .65 | 494/608 | 91.09% | 338/365, 92.60% |
| C2 D1 | .80 | 417/608 | 92.33% | 352/365, 96.44% |

| Phase 8 development detector | Spot matches at IoU .50 | Clean images alerted |
| --- | ---: | ---: |
| Reference Nano full frame | 66/449, 14.70% recall | 7/147 |
| Nano ROI | 54/449, 12.03% recall | 7/147 |
| Mobile full frame | 37/449, 8.24% recall | 7/147 |
| Mobile ROI | 68/449, 15.14% recall | 7/147 |
| EfficientAD pilot | 1/449, .22% recall | 7/147 |

The Phase 6 reference Nano matched 41/535 held-out spot boxes at IoU .50, or 7.66%, and localized and named 30/535 stains, or 5.61%. This holdout has no clean set or annotation exhaustiveness audit, so detector precision and F1 are unavailable for this protocol. [Holdout evidence](evidence/phase6_locked_holdout.json) and [Phase 8 report](PHASE8_REPORT.md)

Warmed Nano ROI analyzed 271/542 recorded frames at 12.33–13.67 FPS across the three clips. Warmed Mobile ROI analyzed 161/542 at 6.85–11.25 FPS. Physical-event precision, recall, F1, false alerts per clean minute, and phone capture-to-visible latency need annotated moving-roll sessions. [Replay evidence](evidence/phase8_replay_aggregate.json)
