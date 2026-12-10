# Chrome extension demo — v0.3

1. Start the Python FastAPI backend: run `start-demo.ps1` after `install.ps1` has installed dependencies.
2. In `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select the `extension` folder. If already loaded, click its Reload button.
3. Open a website containing a graph. Public test page: https://plotly.com/javascript/bar-charts/
4. Scroll until the graph is visible. Click the IBCS Rule Checker extension icon.
5. Click **Allow & scan this page**. This is the extension's explicit scan approval; Chrome also grants active-tab access when you invoke the extension.
6. Keep the popup open while the visible page screenshot goes to FastAPI and the model. Potential violations and official rule links appear inside this same popup.
7. Click an issue card to expand the captured image and highlight its location.

No image upload, drag-and-drop workflow or checker webpage is needed. The API root is a service status response. Browser-internal/protected pages cannot be scanned, and only the visible viewport is captured.

## Updated model

The evaluated model is registered in `models/active-model.json` as `roboflow-v4.pt`. It was fine-tuned locally on the newly annotated Roboflow v4 data and covers all seven chart-element classes. See [the model update report](MODEL_UPDATE.md) for the actual training, comparison results, and limitations. The running backend notices a changed registration on the next health check or scan. Font checks remain disabled; gridline/axis suggestions still need direct-label context.

## Earlier demo results

The earlier `models/rule-a-quick.pt` pilot was a focused detector for colored backgrounds, gridlines and frames. It was trained for 10 epochs on 192 images from your existing generated dataset. On 64 separate test images, it detected 44 of 48 annotated features (91.7% recall), versus 3 of 48 with the previous deployed model, at the same 30% threshold. Precision was 86.3%; 2 of 16 compliant test images had false detections. Related chart pairs were kept in the same split. These are generated-data results, not real-world accuracy. The saved Plotly webpage still produced zero detections.

The earlier models remain available. Set `IBCS_MODEL_PATH` to a specific model file to use one. The focused model excludes 3D, shadows, value-axis and YOLO data-label detection; OCR still supplies text context. Font checks remain disabled. Gridlines require contextual evidence before the rule engine returns a finding. Completed results are retained temporarily in the current browser session.

The extension was installed locally in Chrome and tested on the public Plotly direct-label bar chart on 17 November 2026. The popup completed the screenshot-to-FastAPI flow: 0 detected objects, 32 OCR regions and 0 potential violations at the 30% threshold. This verifies the extension workflow; the model missed chart features in this real webpage test. See `chrome-live-test.json` for the recorded outcome.

It uses activeTab, temporary session storage and the local backend at 127.0.0.1:8765. Other computers still require installation and a running backend.

## Automatic chart crops

The backend now locates candidate chart panels using visual boundaries and numeric-text context, scans those crops with YOLO, then maps detections back onto the captured page. Duplicate boxes are merged. Crop-based frame suggestions also require four visible border edges, reducing page-control false alarms. If no panel qualifies, the original full-image scan remains available as a fallback.

The installed Chrome extension was retested on the Roboflow view of `gen_001499_b.png`: a fresh capture returned one gridline detection at 51% confidence, six numeric regions supporting direct-label context, and one **SI 3.1 — Review gridlines** card with an official rule link. This is a potential issue requiring review, not a certified violation. `chart-cropping-api-check.json` records the backend result; the Chrome screenshot is delivered separately as `chrome-chart-cropping-result.png`.

Charts without distinct panels or readable numbers may still be missed. Cropping did not recover detections on the saved Plotly screenshot. All 26 regression tests passed, including crop-coordinate mapping, duplicate suppression, border checks and device-scale handling. The normal backend does not save captured images; the one-shot development capture used to diagnose scaling is not part of the packaged server.
