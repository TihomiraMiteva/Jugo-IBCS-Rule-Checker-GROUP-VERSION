# Jugo-IBCS-Rule-Checker (GROUP VERSION)

**Latest model:** [Roboflow v4 local training and evaluation](MODEL_UPDATE.md). The earlier three-class model descriptions and scores below record the previous demo. The active model is selected by `models/active-model.json`.

Team development repository. Start with [the collaboration guide](CONTRIBUTING.md): use your `work/<name>` branch, open pull requests into `develop`, and promote stable versions to `main`. The owner will invite the group members separately.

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

The active `models/rule-a-quick.pt` model detects **colored backgrounds, gridlines and frames**. OCR supplies numeric-label context. The original six-class Roboflow weights and earlier adaptation are preserved for comparison. Shadow detection has no source annotations; font checks are experimental and disabled; the focused pilot excludes 3D and value-axis detection.

On a separate sample of 64 generated charts, the focused model recovered 44/48 annotated features (91.7% recall), with 86.3% precision at a 30% threshold and IoU 0.50. The previous deployed model recovered 3/48 on the same sample. Two of 16 compliant images had false detections. Related chart pairs were separated for this fine-tuning run; overlap with ancestor Roboflow training data was not audited. These are generated-data results, **not real-world accuracy**.

A fresh Chrome scan of the Roboflow `gen_001499_b.png` view produced one **SI 3.1 gridline review suggestion at 51% confidence**, with six numeric OCR regions supporting direct-label context. The saved Plotly page remains a known miss. All 26 regression tests passed. Potential issues require human review; no detections do not prove compliance.

## Project materials

- [Project plan](docs/portfolio/project-plan.pdf)
- [Original pipeline diagram](docs/portfolio/pipeline.png)
- [First demo presentation](docs/presentation/first-demo-group-2.pptx)
- [A1 event poster](docs/design/poster-a1.pdf), plus original and design iterations
- [Technical implementation and model history](docs/implementation-notes.md)
- [Detailed model evaluation](quick-model-evaluation.json) and [live Chrome check](chart-cropping-live-test.json)

The original plan and presentation describe intended work as well as implemented features. The current code and recorded checks define the actual demo scope. Team agreements are intentionally excluded from this repository.

## Data, attribution and reproducibility

The group dataset context is 10,360 images (4,406 compliant and 5,954 non-compliant). That total is not the number used in this quick model run: it used 192 generated training images, 64 validation images and 64 test images. Large raw datasets and downloaded runtime dependencies are excluded from Git. The original chart generator is included under `data/`; the training and comparison scripts are under `scripts/`. See the model JSON reports for lineage, class definitions, split rules and limitations.

Tihomira Miteva's portfolio identifies contributions to model research, pipeline design, technical presentation and setting up the Roboflow workspace, annotation rules/classes and task distribution. This repository also contains AI-assisted demo implementation and documentation developed during the project. Original group documents retain their authorship. The bundled detector lineage uses Ultralytics/Roboflow weights; the included AGPL-3.0 text and recorded provider license apply to that code/model lineage. Original portfolio documents, artwork and third-party standards retain their respective rights; their inclusion is not a claim to relicense them.

## Tests

```powershell
python -m pytest tests -q
node tests/popup-smoke.cjs
```

Screenshots stay in memory in the normal server. Credentials, private environment files, runtime packages, caches and team agreements are excluded.
