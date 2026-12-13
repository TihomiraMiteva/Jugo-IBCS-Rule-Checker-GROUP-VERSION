> Historical implementation notes from the earlier demo. See [the current model report](../../MODEL_UPDATE.md) for the active version.

# IBCS Rule Checker — Group 2 demo

Clear dashboards. Confident decisions.

Chrome/Edge Manifest V3 extension → screenshot → local FastAPI backend → YOLO detections + OCR + optional font classifier → contextual rule engine → feedback with locations and IBCS links.

## Run

1. Install Python 3.12+ and run `./install.ps1` (or install `requirements.txt` in a virtual environment).
2. The default detector is `models/rule-a-quick.pt`, a focused three-class fine-tune using your existing generated dataset labels. Earlier weights remain in `models/detector.pt` (demo adaptation) and `models/roboflow-baseline.pt` (downloaded original). Alternatively set `ROBOFLOW_API_KEY` and `ROBOFLOW_MODEL_ID` in the process environment for hosted inference. Keys stay in the backend, never in the extension.
3. Run `./start-demo.ps1` (or run `python server.py` in your configured environment). The FastAPI service listens on `http://127.0.0.1:8765/`. Use the extension as the interface. `/demo` is an optional developer chart only.
4. In Chrome visit `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select the `extension` directory. Edge also works through `edge://extensions`.
5. Open a dashboard tab, click the extension, and choose **Allow & scan this page**. Approval captures the visible viewport and starts analysis automatically. Results appear in the popup. Click an issue to expand the screenshot and highlight its location.

The extension is the product interface. The web/ folder contains earlier development artifacts and is not served as the current checker interface. Automatic chart crops now reduce surrounding page controls before YOLO inference.

The extension was loaded unpacked into Chrome and tested on the public Plotly chart. Version 0.3 displays screenshot preview, analysis, issue cards, bounding boxes, and rule links directly in the toolbar popup. It never opens a checker tab. Keep the popup open while analysis runs. Completed results are kept in temporary browser-session storage for 30 minutes so reopening the popup can restore them. Click **Allow & scan this page** to capture the current page again; **Scan again** analyses the previously captured image. Only clicking an official rule link opens a separate website. Other computers require installation and a running backend.

## Models and scope

- Uses the workspace's existing classes: `3d_effect`, `colored_background`, `data_labels`, `frame`, `gridlines`, `shadow`, `value_axis`.
- `data_labels` and `value_axis` are contextual objects, not violations on their own.
- The first training source has six represented classes. `shadow` has zero annotations, so it is not claimed as a supported detector class.
- SI 1.2: coloured backgrounds; SI 2.1: frames and pseudo-3D; SI 3.1: grid/axis plus nearby value labels. A gridline suggestion may also use OCR evidence of at least three numeric regions across the plot interior, excluding the axis area. SI 3.1 always requires human review for exceptions.
- OCR uses RapidOCR when installed, and is reported unavailable otherwise. It supports numeric-label evidence; it is not treated as a substitute for object detection.
- Font checks are **disabled by default**. A tiny classifier was trained from synthetic crops of Windows fonts, but scored only 55.6% on held-out synthetic font families. It does not learn from your Roboflow data, and cannot decide semantic exceptions. The experiment and report are included; set `IBCS_FONT_CHECKS=1` only to explore its unreliable suggestions. No claim is made that font compliance is solved.
- No detections means **no potential violations detected**, never certified compliant.
- The backend errors clearly if no detector is configured. It does not fabricate results or silently substitute mock detections.

## Tests

`python -m pytest tests -q`

`node tests/popup-smoke.cjs` checks the popup capture/session flow using Chrome API doubles, including restricted-page rejection and review before analysis.

## Data and privacy

Screenshots are processed in memory and are not stored by this application. Local weights keep detector inference on your device. Hosted mode sends the submitted image to Roboflow and is clearly identified in the UI. The server binds only to `127.0.0.1`. It rejects arbitrary web origins and oversized payloads; the extension only requests activeTab, local storage, and access to this local backend. It does not automatically read other tabs.

## Rule sources

Feedback is paraphrased. Links use the official IBCS standards page with text fragments to the corresponding rule headings. Case A uses SI 1.2, SI 2.1, SI 2.3, SI 3.1. The linked page contains the relevant online descriptions; human judgement is still needed for exceptions.

- https://www.ibcs.com/standards/page/3/
- https://www.ibcs.com/ibcs-version-2-0/
- https://docs.ultralytics.com/modes/train/
- https://developer.chrome.com/docs/extensions/reference/api/tabs#method-captureVisibleTab

Student project for Jugo Data Experts. Not an IBCS certification product.

## Training outcome

`models/training-report.json` records the Roboflow run. Training consumed 0.19 Roboflow credits. Provider-reported validation mAP@50 was 18%; background AP 31%, frame AP 32%, gridlines AP 7%, value-axis AP 0%. This is a rough baseline. It was not established that related synthetic images are separated by group across the existing splits, so generalization is unproven. Lower thresholds can reveal more objects and more false positives. Do not report these as business-ready performance figures.

The exported detector weights are reported as AGPL-3.0 by Roboflow/Ultralytics. This student source is supplied under AGPL-3.0-or-later; review upstream licensing before commercial deployment.

## Separate demo adaptation

`models/roboflow-baseline.pt` preserves the exact downloaded model from your annotated Roboflow data. `models/detector.pt` is a **separate demo adaptation**, starting from that model and fine-tuned locally on 80 programmatically labelled bar-chart examples (64 training, 16 synthetic validation). `train_demo.py` contains the generator and training recipe. No synthetic examples were added to the Roboflow workspace and no original annotation was changed.

The adaptation is intended to demonstrate the full screenshot-to-feedback flow on simple charts. Its synthetic validation figures are **not real-dashboard accuracy** and must not replace the original Roboflow validation report. The independently rendered browser chart and plain counterpart are qualitative checks only. See `models/demo-adaptation.json` and `demo-analysis.json` for the actual recorded outputs.

To compare an earlier model, set `IBCS_MODEL_PATH` to its absolute path before starting the server. The default now uses `models/rule-a-quick.pt` when present.

The focused Rule A model was fine-tuned for 10 epochs at 512px on 192 images from the existing locally generated dataset, with 64 validation and 64 test images. Related pair IDs were kept together. At confidence 0.30 and IoU 0.50, it recovered 44/48 annotated features (91.7% recall), compared with 3/48 for the previously deployed model on the same test sample. Precision was 86.3%; 2/16 compliant images produced false detections. These are small generated-data results, not real-website accuracy. Overlap between these images and the ancestor Roboflow model's training set was not audited. The saved Plotly screenshot still produced no detections. The pilot detects backgrounds, gridlines and frames; OCR supplies data-label context. See `models/rule-a-quick.json`, `quick-model-evaluation.json` and `quick-model-api-check.json`.

### Chart localization before YOLO

`chart_regions.py` proposes up to eight visual panels and checks for numeric text spread across each panel. The pipeline runs YOLO on qualifying crops and maps boxes back into screenshot coordinates. Same-class duplicates are merged; crop-based frame detections need four visible border edges. Without a qualifying panel, the full-image path remains the fallback. Region proposals themselves never produce violation cards.

The actual Chrome capture of the Roboflow `gen_001499_b.png` view now returns one SI 3.1 gridline review suggestion at 50.8% detection confidence. OCR found six numeric regions within the plot, supporting inferred direct-label context. The same response and official rule link were visibly verified in the installed extension popup. This is a qualitative development check, not an accuracy estimate. The Plotly example remains a known miss. See `chart-cropping-api-check.json` and `chart-live-input-check.json`. No Chrome permission or extension-source change was needed for this backend update.
