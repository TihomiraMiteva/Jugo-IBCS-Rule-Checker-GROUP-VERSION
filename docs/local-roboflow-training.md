# Updating the detector from Roboflow annotations

Roboflow supplies the images and human annotations. Python and Ultralytics perform the fine-tuning locally; this workflow does not start paid Roboflow training. The Chrome extension still sends its visible-page screenshot to FastAPI and displays rule feedback in its popup.

## Dataset preparation

Export **IBCS-Rule-Checker version 4** in YOLO26 format from the existing workspace. Keep its private download link/API key out of Git. The exported archive contains 10,932 images and seven classes: `3d_effect`, `colored_background`, `data_labels`, `frame`, `gridlines`, `shadow`, and `value_axis`.

```powershell
python scripts/prepare-roboflow-data.py --archive PATH_TO_EXPORT.zip --output .training/roboflow-v4-data
```

Use a fresh output directory. The preparation script validates the annotations, converts five polygon annotations to enclosing detection boxes, and records four discarded zero-area annotations in `audit.json`. It does not modify the source annotations in Roboflow.

The provider splits contained 1,829 known chart groups spanning multiple splits. The local split keeps recognizable generated chart pairs, repeated source names, and byte-identical images together. It produces 8,752 training images, 1,067 validation images, and 1,113 test images, with every class represented in every split. Images without boxes remain useful negative examples; an empty label file is not proof of IBCS compliance. Source images without recognizable naming or byte identity can still be near duplicates. Some images may also have been seen by ancestor weights, so evaluation is a fine-tuning holdout rather than a fully independent benchmark.

## Training and evaluation

Install the project's Python requirements first. The following uses the previous local pilot as the starting checkpoint and expands the detector to all seven classes:

```powershell
python scripts/train-roboflow.py --data .training/roboflow-v4-data/data.yaml --weights models/rule-a-quick.pt --output .training/roboflow-v4-run --epochs 10
```

This uses CPU training, 512-pixel inputs, batch size 8, AdamW, seed 1726, and validation early stopping with patience 5. Augmentation avoids flipping charts or substantially changing their colors. Test images do not determine the training checkpoint. The best validation checkpoint is evaluated on the held-out test split after training. Progress is written atomically to `status.json` in the output directory.

```powershell
python scripts/compare-roboflow-models.py --data .training/roboflow-v4-data/data.yaml --previous models/rule-a-quick.pt --candidate .training/roboflow-v4-run/training/weights/best.pt --output .training/roboflow-v4-run/comparison.json
python scripts/install-roboflow-model.py --report .training/roboflow-v4-run/training-report.json --comparison .training/roboflow-v4-run/comparison.json --target .
```

The comparison matches predictions by class name, not numeric class ID, because the old three-class model and new seven-class model use different label indices. Both run at confidence 0.30 and matching IoU 0.50 on the same test images. The installer requires improved overall F1, no shared-class F1 regression larger than 3 percentage points, the expected seven-class schema, and at least one correct held-out detection for each violation class (3D, background, frame, gridlines, shadow). Context-class failures are disclosed rather than hidden: the current run detected no data-label boxes at confidence 0.30, so OCR remains the fallback for label context. Shadow recall is also low. Classes with recall below 25% are listed in the activation metadata and health response, and their counts appear in scan warnings. A failed gate leaves the old model active for review.

Installation retains the old weights, writes the evaluated model as `models/roboflow-v4.pt`, and registers it in `models/active-model.json`. The updated FastAPI backend picks up a changed registration on the next health check or scan; scans already in progress finish using their original model. `/health` reports the selected model and trained classes. `IBCS_MODEL_PATH` remains an explicit override for rollback. OCR still provides text context; font classification remains a separate disabled experiment.

The training report, comparison report, and installed-model API check provide the results when the run finishes. Scores on generated charts do not establish accuracy on unseen real websites. The rule engine returns potential issues for human review, including the existing contextual checks for gridlines and axes.
