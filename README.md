# Jugo-IBCS-Rule-Checker (GROUP VERSION)

Team development repository. Start with [the collaboration guide](CONTRIBUTING.md): use your `work/<name>` branch, open pull requests into `develop`, and promote stable versions to `main`.

**Clear dashboards. Confident decisions.**

A student industry project for Jugo Data Experts exploring AI-assisted review of business charts under IBCS Rule A: SIMPLIFY, avoid clutter. The product is a Chrome extension that scans the current visible page and shows potential issues, locations and official rule links in its toolbar popup.

![Chrome extension feedback](docs/images/chrome-chart-cropping-result.png)

## Try the extension

Use desktop Chrome and Python 3.12. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe server.py
```

Then open `chrome://extensions`, enable Developer mode, select **Load unpacked**, and choose the `extension` folder. Open a website with a visible chart, click the extension icon, then **Allow & scan this page**. Keep the popup open during analysis. Click a result to show its location; official links open the relevant IBCS rule.

The service runs only at `http://127.0.0.1:8765`. The supplied weights allow local inference. No Roboflow API key is required. `install.ps1` and `start-demo.ps1` are alternative Windows setup helpers. See [quick start](QUICKSTART.md).

## Architecture

```mermaid
flowchart LR
    A[Current Chrome page] --> B[User approves scan]
    B --> C[Visible-page screenshot]
    C --> D[Local FastAPI backend]
    D --> E[OCR and automatic chart crops]
    E --> F[YOLO feature detection]
    F --> G[Contextual IBCS rule engine]
    G --> H[Popup feedback, locations and rule links]
```

Chart crops make embedded charts larger for inference. Coordinates are mapped back to the full screenshot; duplicate detections are merged. Visual proposals alone never produce violations. Without a qualifying panel, the backend falls back to full-image inference.

## Implemented scope and results

The current `models/roboflow-v4.pt` detector improves the earlier three-class pilot using the newly annotated Roboflow v4 dataset. It was fine-tuned locally for 10 epochs across seven chart-element classes; OCR supplies numeric-label context.

On 1,113 held-out charts at confidence 0.30 and IoU 0.50, precision was **92.1%** and recall **50.3%**. F1 on the three classes shared with the earlier pilot improved from 66.8% to 78.1%. Direct-label and shadow recall remain weak, and the generated-chart results do not establish accuracy on unseen real websites. Potential issues require human review.

See [the current model report](MODEL_UPDATE.md) for the comparison, limitations, and recorded API checks. Font classification remains a separate disabled experiment.

## Project materials

- [Current model evaluation](MODEL_UPDATE.md)
- [Local training and dataset preparation](docs/local-roboflow-training.md)
- [Archived project documents and earlier demo evidence](docs/archive/README.md)

The archive retains the project plan, original pipeline, presentation, posters, portfolio evidence, and earlier reports. Team agreements remain excluded.

## Data, attribution and reproducibility

The current dataset export contains 10,932 images. Related chart IDs were grouped into 8,752 training, 1,067 validation, and 1,113 test images. Raw datasets and downloaded runtime dependencies are excluded from Git. The original chart generator remains under `data/`; training and comparison scripts remain under `scripts/`. See the model report for lineage, class definitions, split rules, and limitations.

Tihomira Miteva's portfolio identifies contributions to model research, pipeline design, technical presentation and setting up the Roboflow workspace, annotation rules/classes and task distribution. This repository also contains AI-assisted demo implementation and documentation developed during the project. Original group documents retain their authorship. The bundled detector lineage uses Ultralytics/Roboflow weights; the included AGPL-3.0 text and recorded provider license apply to that code/model lineage. Original portfolio documents, artwork and third-party standards retain their respective rights; their inclusion is not a claim to relicense them.

## Tests

```powershell
python -m pytest tests -q
node tests/popup-smoke.cjs
```

Screenshots stay in memory in the normal server. Credentials, private environment files, runtime packages, caches and team agreements are excluded.
