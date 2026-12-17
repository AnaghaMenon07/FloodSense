<p align="center">
  <img src="./frontend/public/logo-full-trans.png" width="250" alt="FloodSense">
  <br>
  <strong>See the scene. Separate the classes. Ground the report.</strong>
  <br><br>
  A research dashboard for exploring aerial flood imagery with semantic segmentation,
  image questions, and source-linked response guidance.
  <br><br>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Next.js-15-000000?logo=next.js&logoColor=white" alt="Next.js 15">
  <img src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.5">
  <img src="https://img.shields.io/badge/Inference-CPU%20supported-0F766E" alt="CPU supported">
</p>

<p align="center">
  <img src="./website_screenshots/floodsense_dashboard_1793001509122.png" alt="FloodSense Studio dashboard" width="100%">
</p>

<p align="center">
  <a href="#quick-start">Run it locally</a> ·
  <a href="#what-it-does">Explore features</a> ·
  <a href="#models--evaluation">Model details</a> ·
  <a href="#limitations--responsible-use">Read the limitations</a>
</p>

---

## What it does

FloodSense is a human-in-the-loop workspace for reviewing aerial flood imagery. Upload an image, inspect the predicted classes, ask image-specific questions, and explore response references in one place.

| Capability | What you can do |
|---|---|
| **10-class segmentation** | Inspect predictions for water, grass, trees, roads, buildings, vehicles, pools, and background. Grass remains a separate class from water. |
| **Image Q&A** | Ask questions about visible evidence in an uploaded or sample image. |
| **Plain-language reports** | Review simple image estimates, a visual evacuation-safety flow, and retrieved references. The guide is general safety information—not an evacuation order or route map. |
| **Relative depth view** | Explore relative scene-depth output; it is not flood-water depth or a calibrated measurement. |
| **3D viewer** | Explore illustrative visualizations. The simulator’s terrain and water values are synthetic, not derived from real elevation or flood measurements. |

### A quick look at the workflow

```mermaid
flowchart LR
    A[Aerial image] --> B[FloodSense Studio]
    B --> C[Flask inference API]
    C --> D[Segmentation mask and class metrics]
    D --> E[Image questions and report]
    E --> F[Retrieved reference passages]
```

## Quick start

You need **Python 3.11** and **Node.js** installed. Start the backend and frontend in separate terminals, from the repository root.

### 1. Install the backend

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the backend

In the first terminal:

```powershell
$env:USE_TF = "0"
.\.venv\Scripts\python.exe dashboard\server.py
```

The API listens at `http://127.0.0.1:5050`.

### 3. Start the frontend

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open **[http://127.0.0.1:3000](http://127.0.0.1:3000)**.

Keep one Next.js dev server running per checkout. Starting multiple instances against the same development cache can cause broken build artifacts.

<details>
  <summary><strong>macOS / Linux commands</strong></summary>

  ```bash
  python3.11 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  USE_TF=0 .venv/bin/python dashboard/server.py
  ```

  In a second terminal:

  ```bash
  cd frontend
  npm ci
  npm run dev
  ```
</details>

### Optional Supabase setup

The frontend can be configured to use Supabase for sign-in and persistent user data. Copy [`frontend/.env.local.example`](./frontend/.env.local.example) to `frontend/.env.local`, then enter your Supabase URL and publishable key. Never expose a `service_role` secret in a `NEXT_PUBLIC_*` variable. The backend URL defaults to `http://localhost:5050`.

## Models & evaluation

The app can use different segmentation paths depending on the available checkpoint and runtime configuration:

| Model path | When it is used | Notes |
|---|---|---|
| **FloodNet SegFormer-B3** | A compatible checkpoint exists and heavy CV is enabled | Fine-tuned checkpoint is not included in this repository. |
| **ADE20K SegFormer-B0** | Local fallback when no fine-tuned checkpoint is available | ADE20K labels are mapped heuristically to FloodNet classes. |
| **Classical CV** | Heavy CV is disabled, or a classical model is requested | Color/threshold-based fallback; not a learned FloodNet model. |

### Current local experiment

The local one-epoch B3 checkpoint scored **81.59% pixel accuracy** and **41.30% mIoU** on a seeded, 79-image custom holdout. On those same images, the ADE20K B0 heuristic baseline scored **31.41% pixel accuracy** and **10.07% mIoU**. This is a preliminary local comparison—not an independent test result. The checkpoint was trained for only one epoch; flooded-road and vehicle predictions remain weak.

The checkpoint and evaluation JSONs are intentionally not committed. The checkpoint is based on `nvidia/mit-b3`; its model card points to a license limiting use of the model and derivatives to non-commercial research or evaluation. Review the license before using or redistributing model weights.

## FloodNet dataset

FloodSense’s examples use the **FloodNet** post-flood aerial imagery dataset. The paper describes flights after Hurricane Harvey, including Fort Bend County, Texas, and other affected areas. This is dataset-level provenance only: sample IDs do **not** provide exact city, neighborhood, or coordinates.

The included Studio examples show original image / ground-truth-mask pairs:

| Image ID | Scene caption |
|---|---|
| `10169` | Homes beside open ground |
| `10815` | Homes, roads, and dense trees |
| `6423` | Road junction and residential blocks |

Captions describe visible scene content; they are not geolocation or incident claims. See the [FloodNet paper](https://arxiv.org/abs/2012.02951).

## Limitations & responsible use

- Segmentation classes and counts are **model predictions**, not field-verified observations.
- Pixel counts are image-space values; the app does not infer real-world area without georeferencing and calibration.
- Relative depth is not calibrated distance or flood depth.
- The 3D simulator uses synthetic terrain and water parameters.
- Dataset image IDs do not identify exact locations.
- Knowledge-base files are repository-provided reference texts. Their issuing bodies, dates, and operational thresholds have not all been independently verified. Confirm sources before relying on generated guidance for an incident.
- The evacuation guide is general and not location-aware. It cannot issue an evacuation order or identify safe roads; follow current local emergency-service instructions.
- Do not treat model outputs, severity labels, similarity scores, or generated reports as operational truth. Have qualified responders verify them.

## API at a glance

The Flask service is also usable independently of the web UI:

| Route | Purpose |
|---|---|
| `GET /api/status` | Check backend health. |
| `GET /api/models` | List available segmentation models. |
| `GET /api/samples` | List sample images. |
| `POST /api/segment` | Segment an uploaded image or a `sample_id`; returns class IDs, flood-related mask, overlay, and metrics. |
| `POST /api/analyze` | Combined segmentation, reference retrieval, and report endpoint. |
| `POST /api/depth` | Generate a relative-depth visualization. |
| `GET /api/rag/status` | Check the retrieval index. |
| `POST /api/rag/query` | Retrieve passages for a JSON `{"query":"...","top_k":5}` request. |
| `GET /api/overlay/<filename>` | Fetch a temporary inference artifact. |

The class-ID mask uses values `0`–`9`; the binary flood-related mask uses `0` or `255`. Grass (class 9) is kept separate from water (class 5). Overlay artifacts are temporary and stored in the server’s temporary cache.

## Training on FloodNet

The trainer supports the official train/validation directory layout and custom image/mask directories. Custom data uses a deterministic split controlled by `--seed` and `--val_fraction`. Use the test split only for a final evaluation—not model selection.

The included downloader fetches only images matching the official labeled training IDs and local masks, and verifies mirror downloads by size and SHA-256. It expects training masks to already exist in `FloodNet/ColorMasks-FloodNetv1/ColorMasks-TrainSet`; see [`models_benchmark/download_floodnet_train_images.py`](./models_benchmark/download_floodnet_train_images.py). Dataset files live under the ignored `FloodNet/` directory and are not part of a normal Git clone.

Example custom-split CPU run, assuming the image and RGB-mask directories are prepared:

```powershell
.\.venv\Scripts\python.exe models_benchmark\06_segformer_finetune.py `
  --img_dir FloodNet\floodnet_labeled_398\images_hf `
  --mask_dir FloodNet\floodnet_labeled_398\masks_rgb `
  --val_fraction 0.2 --seed 42 `
  --epochs 30 --batch_size 1 --grad_accum_steps 4 `
  --checkpoint_dir checkpoints\segformer_full `
  --results_file FloodNet\floodnet_labeled_398\training_results.json
```

CPU fine-tuning can take a long time. Check validation mIoU **and per-class IoU** before claiming improvement; accuracy alone can hide weak performance on rare classes.

<details>
  <summary><strong>Advanced experiments and model configuration</strong></summary>

  SegFormer fine-tuning defaults to `nvidia/mit-b3`, 512-pixel inputs, Dice/Focal loss, and early stopping. See the JSON configs under [`configs/segmentation/`](./configs/segmentation/) for class-balanced training and the DeepLabV3+ comparison. Keep experimental checkpoints and result files separate from the dashboard’s active checkpoint.

  To select a local checkpoint, set `FLOODSENSE_SEGFORMER_CHECKPOINT`. Cloud backends that disable heavy CV require the explicit opt-in `FLOODSENSE_ENABLE_FINETUNED_SEGFORMER=1`. For private Hugging Face model storage, configure `FLOODSENSE_SEGFORMER_REPO_ID`, optional `FLOODSENSE_SEGFORMER_REPO_FILENAME`, and `HF_TOKEN` as a secret. Checkpoint files are excluded from Git and Docker build context.

  For training details, limitations, and the historical comparison protocol, see [`BASELINE_AUDIT.md`](./BASELINE_AUDIT.md) and [`SEGMENTATION_MODEL_COMPARISON.md`](./SEGMENTATION_MODEL_COMPARISON.md).
</details>

## More screenshots

<details>
  <summary><strong>Gallery, settings, and landing page</strong></summary>

  | Landing page | Recon gallery |
  |---|---|
  | ![FloodSense landing page](./website_screenshots/floodsense_landing_1793001472683.png) | ![FloodSense recon gallery](./website_screenshots/floodsense_gallery_1793001527035.png) |

  | Settings | Sign in |
  |---|---|
  | ![FloodSense settings](./website_screenshots/floodsense_settings_1793001541449.png) | ![FloodSense sign in](./website_screenshots/floodsense_signin_1793001488915.png) |
</details>

## MCP integration

FloodSense includes an optional stdio MCP server that wraps the REST endpoints. Install `requirements-mcp.txt`, start the Flask backend, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt
.\.venv\Scripts\python.exe -m mcp_server
```

See [`mcp_server/`](./mcp_server/) and [`.vscode/mcp.json`](./.vscode/mcp.json) for client configuration. Backend and MCP server are separate processes.

## Project map

| Path | Contents |
|---|---|
| [`frontend/`](./frontend/) | Next.js app and Supabase migrations. |
| [`dashboard/server.py`](./dashboard/server.py) | Flask API and inference routes. |
| [`models_benchmark/`](./models_benchmark/) | Segmentation models, training, and evaluation tools. |
| [`rag_pipeline/`](./rag_pipeline/) | Knowledge-base indexing and retrieval. |
| [`report_generation/`](./report_generation/) | Grounded report generation and exports. |
| [`knowledge_base/`](./knowledge_base/) | Curated reference texts used by retrieval. |

---

<p align="center">
  Built for careful image review—not a replacement for field verification.
</p>
