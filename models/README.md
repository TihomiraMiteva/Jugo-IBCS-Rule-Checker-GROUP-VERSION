`active-model.json` registers the current evaluated checkpoint, `roboflow-v4.pt`, with its classes, SHA-256 checksum, and report filenames. The backend notices registration changes on the next health check or scan.

See `roboflow-v4-training.json` for the local fine-tuning and held-out test results, and `roboflow-v4-comparison.json` for the old/new comparison on identical test images. The dataset was exported from Roboflow; this update was trained locally in Python.

Previous checkpoints (`rule-a-quick.pt`, `detector.pt`, and `roboflow-baseline.pt`) remain available. Set `IBCS_MODEL_PATH` explicitly to select one. Without a usable registration, the backend falls back to the earlier pilot, then `detector.pt`.

`fonts.joblib` is a separate synthetic-font experiment and remains disabled by default. `training-report.json` records the original Roboflow model history, not the current locally trained model. See the repository's `MODEL_UPDATE.md` for current scope and limitations.
