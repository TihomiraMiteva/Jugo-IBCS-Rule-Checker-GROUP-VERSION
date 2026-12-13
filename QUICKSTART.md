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

The evaluated model is registered in `models/active-model.json` as `roboflow-v4.pt`. It was fine-tuned locally on the newly annotated Roboflow v4 data across seven chart-element classes, with uneven detection quality. See [the model update report](MODEL_UPDATE.md) for the actual training, comparison results, and limitations. The running backend notices a changed registration on the next health check or scan. Font checks remain disabled; gridline/axis suggestions still need direct-label context.

Direct-label and shadow recall remain weak. OCR supplies fallback context for direct labels; review every suggestion. Earlier demo results and development screenshots are retained in [the archive](docs/archive/README.md).

The extension uses `activeTab`, temporary browser-session storage, and the local backend at `127.0.0.1:8765`. Each computer needs the extension installed and its Python backend running. Only the visible viewport is captured.
