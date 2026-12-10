# Local model update — Roboflow version 4

The active detector is `models/roboflow-v4.pt`, trained locally for 10 epochs at 512 pixels from the previous three-class pilot. No paid Roboflow training was started.

The exported dataset contains 10,932 images and 21,416 usable unique annotations across seven classes. Known related chart groups stay within one split: 8,752 training images, 1,067 validation images, and 1,113 test images. Five polygons were converted to detection boxes; four zero-area boxes and eight duplicate rows were discarded locally. The source Roboflow annotations remain unchanged.

| Detector | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|
| Previous three-class pilot | 81.0% | 29.3% | 43.1% |
| Updated seven-class model | 92.1% | 50.3% | 65.1% |

Both models were compared by class name on identical held-out images at confidence 0.30 and matching IoU 0.50. The previous model cannot predict four of the new model’s classes, which contributes to its lower overall recall. On the three shared classes, old and new F1 are 66.8% and 78.1%.

The detector was trained on seven classes: `3d_effect`, `colored_background`, `data_labels`, `frame`, `gridlines`, `shadow`, `value_axis`. Quality is uneven: at confidence 0.30, direct-label detection found 0/587 annotated objects and shadow detection found 9/59. These limitations are exposed in model metadata and scan warnings. OCR remains the fallback for direct-label context. Labels are not violations by themselves. Gridlines and axes still require nearby direct-label evidence before the rule engine produces a review suggestion. Font classification remains a separate disabled experiment.

**Limits:** these are fine-tuning holdout results, mostly on generated charts. Ancestor weights may have seen some source images, and other near duplicates have not been fully audited. These scores do not establish accuracy on unseen real websites. Every suggestion requires review.

See [training details](models/roboflow-v4-training.json), [same-image comparison](models/roboflow-v4-comparison.json), [installed-model API checks](roboflow-v4-api-check.json), and [reproduction instructions](docs/local-roboflow-training.md). Previous checkpoints remain available; use `IBCS_MODEL_PATH` for an explicit rollback.

The FastAPI health endpoint reported the updated model. Installed-model API checks returned rule feedback and official IBCS links. All 31 backend regression tests passed before activation; the extension popup checks also passed. A new interactive Chrome scan has not been claimed by this report.
