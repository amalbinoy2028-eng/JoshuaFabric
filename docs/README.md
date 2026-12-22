# FabricVision documentation

| Document | Contents |
| --- | --- |
| [Root README](../README.md) | Environment, unit tests, still-image smoke test, and a video smoke test |
| [Codebase analysis](CODEBASE.md) | Entry points, data flow, experiment structure, and verification gaps |
| [Training handoff](TRAINING_HANDOFF.md) | Checkpoint installation, frozen replay, private transfer, and continuation |
| [Hosted training](HOSTED_TRAINING.md) and [notebook](../notebooks/continue_training.ipynb) | Linux CUDA setup and resumable runs on Kaggle and Colab |
| [Selected model artifacts](MODEL_ARTIFACTS.md) | Packaged still-image models and ONNX variants |
| [Live inspection](LIVE_INSPECTION.md) | Capture setup, evidence output, and operational limits |
| [Inspection targets](INSPECTION_GOAL.md) and [phone test](PHONE_TEST.md) | Acceptance criteria and scoring inputs |
| [Phase 8 report](PHASE8_REPORT.md) and [aggregate evidence](evidence/) | Model comparisons, replay throughput, and video inventory |
| [Model research](MODEL_RESEARCH.md) | Phase 7 alternatives considered |
| [Dataset inventory](../audit/datasets.csv) and [source provenance](../audit/research_sources.md) | Publisher releases, label availability, implemented baselines, and terms |
| [Historical reports](archive/) | Earlier results, preparation notes, and checklists |

Historical reports refer to generated outputs under `runs/`, `results/`, `audit/`, and `manifests/`. The source checkout includes the aggregate evidence listed above. Regenerate or transfer experiment-specific outputs when reproducing those runs.

[Current recorded F1 and other metrics](CURRENT_SCORES.md) summarizes the latest classifier runs and selected model evidence.
