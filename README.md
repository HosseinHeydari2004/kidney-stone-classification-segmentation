<div align="center">

# 🩻 Kidney Stone Classification & Segmentation

### CT Imaging • Deep Learning • Explainable AI

**From a renal CT image to a class prediction, a stone segmentation mask, and an interpretable Grad-CAM visualization — in one research workbench.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-0.21.0-EE4C2C?style=for-the-badge)](https://pytorch.org/vision/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=111827)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6.x-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-CPU%20%2F%20GPU-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[![Model](https://img.shields.io/badge/Classifier-ResNet--50-0D9488?style=flat-square)](#-model-architecture--preprocessing)
[![Segmentation](https://img.shields.io/badge/Segmenter-Modified%20U--Net-0D9488?style=flat-square)](#-model-architecture--preprocessing)
[![Explainability](https://img.shields.io/badge/Explainability-Grad--CAM-7C3AED?style=flat-square)](#-explainable-ai)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?style=flat-square&logo=nvidia&logoColor=white)](#-installation--quick-start)
[![Tests](https://img.shields.io/badge/Recorded%20CPU%20tests-20%20passed-16A34A?style=flat-square)](#-testing--verification)
[![Skipped](https://img.shields.io/badge/Checkpoint%20tests-2%20skipped-D97706?style=flat-square)](#-testing--verification)
[![Status](https://img.shields.io/badge/Status-Research%20prototype-475569?style=flat-square)](#-limitations--medical-disclaimer)

[Overview](#-overview) · [Demo](#-dashboard) · [Results](#-experimental-results) · [Quick Start](#-installation--quick-start) · [API](#-api-reference) · [Contributors](#-contributors)

</div>

---

## 🔬 Overview

A full-stack medical imaging research platform integrating the original trained-model formats, research notebooks, and deterministic preprocessing pipelines for two independent renal CT analysis tasks.

| Capability | Model / technique | Output |
| :--- | :--- | :--- |
| 🧠 Classification | ResNet-50 | Cyst, Normal, Stone or Tumor; four softmax scores |
| 🎯 Segmentation | Modified U-Net | Binary kidney-stone mask, contours, bounding boxes and connected regions |
| 🔍 Explainability | Grad-CAM | Class-specific and segmentation-specific activation maps |
| 💻 Interactive dashboard | React + TypeScript + Vite | Drag-and-drop upload, inspection and result download |
| ⚡ Inference API | FastAPI + PyTorch | Local model execution on CPU, CUDA or MPS |
| 🐳 Deployment | Docker Compose | CPU and NVIDIA GPU configurations |

> [!IMPORTANT]
> This is a research and educational prototype, not a medical diagnostic device. Model checkpoints are not included. The application does not fabricate inference results when weights are missing.

## 🖥️ Dashboard

<div align="center">
  <img src="demo/screenshots/dashboard-no-checkpoints.png" alt="Dark renal CT research dashboard displaying CPU availability and missing model checkpoints" width="100%" />
  <sub>Actual local application screenshot — dark workspace with both trained checkpoints absent. No artificial medical predictions are displayed.</sub>
</div>

The custom dark interface provides classification and segmentation workspaces, dedicated Grad-CAM views, probability visualization, mask overlays, region coordinates, checkpoint status, and image-panel downloads. No database or permanent server-side patient image store is required.

## 📐 System architecture

```mermaid
flowchart TD
    A["2D renal CT image"] --> B["Upload validation"]
    B --> C["Classification preprocessing"]
    B --> D["Segmentation preprocessing"]
    C --> E["ResNet-50"]
    D --> F["Modified U-Net"]
    E --> G["Softmax scores"]
    F --> H["Sigmoid + threshold 0.10"]
    G --> I["Class prediction"]
    H --> J["Binary mask + regions"]
    E --> K["Grad-CAM: layer4.2"]
    F --> L["Grad-CAM: dec1"]
    I --> M["FastAPI → React dashboard"]
    J --> M
    K --> M
    L --> M
```

Classification and segmentation are independent research models, not a validated clinical cascade. Grad-CAM is generated on demand; ordinary predictions do not require gradients.

---

## 📊 Experimental results

The following numbers were **reported in the original research notebooks and technical reports**, not measured from this web application. The two segmentation evaluation protocols are deliberately kept separate.

### ResNet-50 classification

| Metric | Held-out test |
| :--- | ---: |
| Accuracy | **98.89%** |
| Balanced accuracy | 95.66% |
| Macro-F1 | 0.9712 |
| Weighted-F1 | 0.9885 |
| Stone recall | 82.65% |
| Test samples | 1,532 |

Strategy B fine-tuned `layer4` and the classification head; the selected checkpoint was from epoch 11 with validation macro-F1 of 0.9884. The test set contains 98 Stone images.

### Modified U-Net segmentation

| Metric | Dedicated held-out test (125 pairs) | Separate evaluation (838 pairs) |
| :--- | ---: | ---: |
| Inference threshold | 0.10 | 0.50 |
| Pixel Dice | **97.816%** | — |
| Pixel IoU | **95.725%** | — |
| Mean image Dice | 97.004% | 96.7469% |
| Mean image IoU | 94.356% | 93.8902% |

The dedicated study selected 0.10 by validation pixel-level Dice (97.57%). The 838-pair protocol lacks a supplied split manifest and is **not confirmed as independent held-out testing**. Classification grouping was based on exact duplicates and perceptual similarity candidates, not verified patient identifiers. The separate Stone-only folder check is not external multiclass validation. These studies do not establish clinical safety or patient-level generalization.

## 📚 Research notebooks, datasets & reports

| Task | Notebook | Technical report |
| :--- | :--- | :--- |
| Classification | [Jupyter notebook](notebooks/kindy-stone_classification.ipynb) | [Prediction report (PDF)](report/Kidney_Stone_Prediction_Technical_Report.pdf) |
| Segmentation | [Jupyter notebook](notebooks/Kidney_Stone_Segmentation.ipynb) | [Segmentation report (PDF)](report/Kidney_Stone_Segmentation_Report.pdf) |

### Datasets

| Dataset | Samples | Train / validation / test |
| :--- | ---: | :--- |
| [CT Kidney Dataset: Normal, Cyst, Tumor and Stone](https://www.kaggle.com/datasets/hadighahroudi/ct-kidney-dataset-normal-cyst-tumor-and-stone) | 12,441 audited images | 9,034 / 1,875 / 1,532 |
| [KSSD2025 Kidney Stone Segmentation Dataset](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset) | 831 unique matched image–mask pairs | 581 / 125 / 125 |

Seven exact duplicate pairs were removed from the original 838 segmentation pairs. Datasets are not bundled. For detailed training protocols, consult the linked reports.

---

## 🧠 Model architecture & preprocessing

### Classification — ResNet-50

| Property | Specification |
| :--- | :--- |
| Architecture | torchvision ResNet-50, Strategy B |
| Input shape | `[1, 3, 512, 512]` |
| Output | Four class logits → softmax |
| Grayscale preprocessing | 8-bit conversion; 16-bit retains upper 8 bits, integer/float clips to 0–255 |
| Resize | Aspect-preserving LANCZOS letterbox on black canvas |
| Normalization | Checkpoint-defined mean, standard deviation, and optional autocontrast |
| Target layer | `layer4.2` |

The baseline replicates grayscale values into three channels, uses ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, and disables autocontrast. The actual checkpoint metadata controls class ordering, preprocessing and optional `fc_dropout` (linear or dropout + linear head); the app rejects missing or invalid required metadata. No pretrained ImageNet weights are downloaded during inference. The executable notebook, rather than older inconsistent architecture descriptions, is authoritative.

### Segmentation — Modified U-Net

| Property | Specification |
| :--- | :--- |
| Input shape | `[1, 1, 512, 512]` |
| Encoder | 16 → 32 → 64 → 128 channels |
| Bottleneck | 256 channels |
| Decoder | 128 → 64 → 32 → 16 channels |
| Parameters | 1,942,289 |
| Training loss | Combined Dice/BCE |
| Output | Single foreground logit → sigmoid |
| Default inference threshold | **0.10** |
| Grad-CAM target | `dec1` |

The preserved notebook-compatible implementation uses two bias-free 3×3 convolution layers with batch normalization and ReLU per block, dropout (0.05/0.10), max pooling, transposed convolution, concatenated skip connections and a 1×1 output layer. The best reported checkpoint was selected at epoch 149 (validation Dice 97.473% at threshold 0.50).

Inputs are converted to single-channel grayscale, resized to 512×512 and normalized to [0,1]. Native research samples are already 512×512; other image sizes use bilinear resizing, which can stretch non-square inputs, and are explicitly flagged. Masks return to original dimensions using nearest-neighbor interpolation; heatmaps use bilinear interpolation.

Coordinates are zero-based `(x,y)`; bounding boxes are end-exclusive `[x1,y1,x2,y2)`, connected regions use 8-connectivity, and areas are expressed in pixels, not millimeters. The default `SEG_THRESHOLD=0.10` is shared by ordinary inference and segmentation Grad-CAM. No upload or test-set recalibration is performed. Neither model uses inference-time training augmentation.

## 🔍 Explainable AI

Grad-CAM uses the original implementation in `src/explainability/`, including activation hooks, `torch.autograd.grad`, per-module state restoration and optional explicit target-mask support through the Python research API.

- **Classification:** visualize the predicted class logit or select another class; remove letterbox padding before restoring original image dimensions.
- **Segmentation:** average foreground logits over predicted positive pixels at the active threshold. For an empty prediction, use the top 5% of logits as a fallback objective, report `used_fallback`, and leave the binary mask empty.
- **Visualization:** ReLU and min-max normalization, with a zero map for constant CAM, grayscale and colored activation maps, original-size overlays, and structured metadata.
- **Validation:** reject nonfinite tensors and inappropriate target layers or gradient contexts. Parameter gradients are not accumulated.

For aligned original images and CAMs, the offline export method is `AnalysisService.export_figure(gray, cam, output_path, mask)`. The web API does not write figures to disk.

> [!WARNING]
> Grad-CAM is a qualitative interpretability tool, not causal evidence or verified stone localization. A bright heatmap region is not diagnostic confirmation, and a fallback heatmap is not a positive segmentation.

---

## 📁 Repository structure

```text
Kidney_Stone/
├── notebooks/                     Original research notebooks
├── report/                        Technical reports (PDF)
├── models/                        Original weights (add manually)
├── src/
│   ├── api/                       FastAPI routes and schemas
│   ├── explainability/            Grad-CAM and visualization
│   ├── inference/                 Prediction and postprocessing
│   ├── models/                    Checkpoint-compatible architectures
│   ├── preprocessing/             Deterministic image processing
│   ├── services/                  Model registry and analysis service
│   ├── config.py
│   ├── model.py
│   ├── utils.py
│   └── untils.py                   Legacy compatibility import
├── ui/                            React + TypeScript + Vite
├── tests/                         Unit, API and browser smoke tests
├── demo/                          Dashboard preview
├── Dockerfile
├── docker-compose.yml
├── docker-compose.gpu.yml
├── .env.example
├── requirements.txt
├── DELIVERY_REPORT.md
└── README.md
```

## 🚀 Installation & quick start

### 1 · Prerequisites

- Python 3.12 recommended
- NVIDIA driver compatible with CUDA 12.4 for GPU execution (e.g. RTX 4060 Laptop GPU)
- Node.js 22+ for frontend development/rebuild
- Optional: Docker Engine/Desktop and Compose V2

The recorded test environment used CPU PyTorch 2.6.0 / torchvision 0.21.0. CUDA and MPS are supported by the implementation but have not yet been exercised in that environment.

### 2 · Prepare the original weights

Place trusted original training artifacts in the project-root `models/` directory.

```text
models/
├── best_model_final.pt
└── best_modified_unet_kssd2025.pth
```

Both checkpoints are required to use both models. The registry loads them lazily with `torch.load(..., weights_only=True)`, CPU mapping and strict `model_state_dict` validation. The classifier requires its original metadata; the segmentation notebook saves `architecture="ModifiedUNet"`, epoch and model-selection metric. The health endpoint distinguishes missing, not_loaded, loaded and error states.

### 3 · Create a Python environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4 · Install dependencies

Choose **one** PyTorch installation option:

<details open>
<summary><b>🟢 NVIDIA GPU — CUDA 12.4</b></summary>

```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify CUDA recognition:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

</details>

<details>
<summary><b>🔵 CPU only</b></summary>

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

</details>

<details>
<summary><b>🍎 Apple Silicon / macOS</b></summary>

Install compatible macOS wheels of the pinned PyTorch and torchvision versions from PyPI, then install `requirements.txt`. Use `DEVICE=mps` where supported, or CPU otherwise. MPS remains unverified here.

</details>

### 5 · Run the application

**Windows PowerShell — GPU**

```powershell
$env:DEVICE="cuda"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

For CPU, set `$env:DEVICE="cpu"`. On Linux/macOS, prefix the command with `DEVICE=cpu`, `DEVICE=cuda` or `DEVICE=mps` as applicable. The default `DEVICE=auto` chooses CUDA, MPS, then CPU.

| Service | Local address |
| :--- | :--- |
| 🖥️ Dashboard | [http://127.0.0.1:8000](http://127.0.0.1:8000) |
| 📖 Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| ❤️ Health check | [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) |

The delivered archive includes the built frontend. If working from source without `ui/dist/`, build the frontend before starting the API:

```bash
cd ui
npm ci
npm run build
cd ..
```

For live frontend development, run the API in a separate terminal and use:

```bash
cd ui
npm ci
npm run dev
```

The Vite development server is available at [http://127.0.0.1:5173](http://127.0.0.1:5173) and proxies API requests to port 8000.

Supported inputs are de-identified JPEG, PNG, BMP and first-frame TIFF (maximum 12 MiB and 4,194,304 pixels). Browser TIFF preview may be unavailable prior to analysis; model outputs are PNG.

### Runtime configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEVICE` | `auto` | Automatic device selection or explicit cpu/cuda/mps |
| `SEG_THRESHOLD` | `0.10` | Segmentation probability threshold |
| `MODEL_DIR` | `models` | Model directory |
| `CLASSIFIER_PATH` | `models/best_model_final.pt` | Classifier checkpoint |
| `SEGMENTER_PATH` | `models/best_modified_unet_kssd2025.pth` | Segmenter checkpoint |

Use environment variables in the local shell; Docker Compose can read `.env`. Model operations are serialized by the registry to prevent interfering Grad-CAM hooks.

---

## 🔌 API reference

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| GET | `/api/health` | Runtime, device, model readiness and threshold |
| POST | `/api/classification/predict` | Predict renal CT class and scores |
| POST | `/api/segmentation/predict` | Generate segmentation mask and regions |
| POST | `/api/analyze` | Run both predictions |
| POST | `/api/explainability/classification` | Classification Grad-CAM |
| POST | `/api/explainability/segmentation` | Segmentation Grad-CAM |

Every POST accepts multipart field `file`. Classification Grad-CAM optionally accepts `target_class`, e.g. `Stone`; omit it to explain the predicted class.

```bash
curl -F "file=@sample.png" http://127.0.0.1:8000/api/analyze
curl -F "file=@sample.png" -F "target_class=Stone" \
  http://127.0.0.1:8000/api/explainability/classification
curl -F "file=@sample.png" \
  http://127.0.0.1:8000/api/explainability/segmentation
```

On Windows PowerShell, use `curl.exe` if `curl` is aliased to another command, and enter each command on a single line.

Responses contain structured JSON and PNG data URLs, not stored file paths. Response schemas are in `src/api/schemas.py`. Errors include 400 (unsupported/corrupt input), 413 (upload too large), 422 (invalid or missing form), 503 (unavailable weights), and 500 (processing failure). API responses use `Cache-Control: no-store`.

## 🐳 Docker deployment

<details>
<summary><b>CPU container</b></summary>

```bash
docker compose up --build
```

</details>

<details>
<summary><b>NVIDIA GPU container</b></summary>

Requires a compatible NVIDIA driver, NVIDIA Container Toolkit and Docker GPU support.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

</details>

Both configurations bind to localhost:8000, mount model files read-only, build frontend and backend, and include liveness checks. Compose YAML was checked, but Docker builds and GPU container execution remain unverified.

## 🧪 Testing & verification

| Verification | Recorded result |
| :--- | :--- |
| Pytest unit and API suite | ✅ 20 passed, 0 failed |
| Original-checkpoint integration tests | ⏭️ 2 skipped — weights absent |
| Architecture-only 512×512 Grad-CAM smoke tests | ✅ Passed |
| TypeScript type check and Vite production build | ✅ Passed |
| Chromium browser smoke test | ✅ Passed |
| Docker / CUDA / MPS execution | ⏳ Not executed in the test environment |

```bash
python -m pytest -q
cd ui
npm ci
npm run typecheck
npm run build
```

Optional browser smoke test (start the built frontend + API first):

```bash
pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```

Run browser tests from the project root. `CHROMIUM_PATH` can specify an installed compatible Chromium executable. The smoke test exercises the missing-weight failure path and uses isolated intercepted test fixtures for successful response views. No mock predictions are used in application runtime.

See the [delivery report](DELIVERY_REPORT.md) for further verification details.

---

## 🤝 Contributors

Special recognition to **[Seyede Reyhane Khorashadizade](https://github.com/Seyede-Reyhane-Khorashadizade)** for her contributions to the development of the **kidney stone segmentation** and **model interpretability (Explainable AI / Grad-CAM)** components.

[![GitHub Profile](https://img.shields.io/badge/GitHub-Seyede--Reyhane--Khorashadizade-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Seyede-Reyhane-Khorashadizade)

## 🛡️ Limitations & medical disclaimer

- Model scores are not calibrated disease probabilities or clinical evidence.
- The system processes 2D raster images, not DICOM studies, whole CT volumes, HU recovery or physical stone sizing.
- No patient-level external clinical validation has been established.
- The server does not permanently store images, results or patient records; uploaded files may be temporarily spooled and immediately closed.
- The prototype is intended for local use. It has no production authentication, external-access hardening, encryption, or clinical audit trail. De-identify all inputs.
- Actual trained-checkpoint compatibility, prediction quality and GPU/MPS/Docker operation require verification in the intended environment.

**Never use this project as a substitute for professional medical diagnosis or deploy it clinically without appropriate validation, oversight and regulatory approval.**

## 🧭 Roadmap

- [ ] Verify original checkpoint hashes and strict-load compatibility.
- [ ] Compare actual inference and Grad-CAM results against notebook reference samples.
- [ ] Validate external patient-level cohorts, calibration and uncertainty.
- [ ] Profile CPU and GPU latency, memory usage and throughput.
- [ ] Verify Docker runtime, GPU deployment and accessibility.
- [ ] Review deployment security before any wider distribution.

---

<div align="center">

**Research-driven medical imaging · Reproducible inference · Explainable AI**

💀 💀 💀

</div>
