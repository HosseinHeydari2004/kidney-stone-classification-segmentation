# Kidney Stone Classification & Segmentation

> **An experimental computer-vision research project for kidney CT image classification and kidney-stone region segmentation.**

[![Python](https://img.shields.io/badge/Python-notebook%20environment-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-6f42c1)](https://en.wikipedia.org/wiki/Computer_vision)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)](#limitations)
[![Medical Disclaimer](https://img.shields.io/badge/Medical-Not%20for%20clinical%20use-red)](#medical-disclaimer)

This repository documents two complementary medical-image analysis tasks:

1. **Image-level classification** of kidney CT images into Cyst, Normal, Stone, and Tumor classes using a fine-tuned ResNet-50.
2. **Pixel-level segmentation** of kidney-stone regions using a Modified U-Net architecture.

The experiments are documented in the technical reports under [`docs/`](docs/). The repository currently contains documentation and an initial source-code scaffold; the executed notebooks, trained checkpoints, and complete runnable implementation are not included in the current repository snapshot.

---

## Table of Contents

- [Overview](#overview)
- [Project Scope](#project-scope)
- [System Overview](#system-overview)
- [Classification](#1-image-level-classification)
- [Segmentation](#2-pixel-level-segmentation)
- [Datasets](#datasets)
- [Experimental Results](#experimental-results)
- [Understanding the Metrics](#understanding-the-metrics)
- [Repository Structure](#repository-structure)
- [Documentation](#documentation)
- [Installation and Reproducibility](#installation-and-reproducibility)
- [Current Implementation Status](#current-implementation-status)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References and Dataset Sources](#references-and-dataset-sources)
- [Medical Disclaimer](#medical-disclaimer)
- [Author](#author)

---

## Overview

Medical image classification and semantic segmentation solve different problems and provide different kinds of information.

- **Classification** predicts one image-level category. In this project, the classes are Cyst, Normal, Stone, and Tumor.
- **Segmentation** predicts a binary mask that identifies the annotated kidney-stone region at pixel level.

The project explores both tasks using separate model architectures and experimental workflows. Their outputs can provide complementary information: a class prediction describes the image category, while a segmentation mask describes the spatial extent of the target region.

The experiments use 2-D, 8-bit grayscale JPEG/CT image representations. They do not operate on original DICOM pixel data or recoverable Hounsfield Units.

## Project Scope

| Component | Task | Dataset | Model | Framework |
|---|---|---|---|---|
| Classification | Four-class image classification | CT Kidney Dataset (Kaggle) | Fine-tuned ResNet-50 | PyTorch / torchvision |
| Segmentation | Binary kidney-stone segmentation | KSSD2025 | Modified U-Net | PyTorch |

These are separate experiments. Although a later notebook performs inference with both checkpoints, the available repository source code does not currently establish a reusable, production-grade integrated application or deployment pipeline.

## System Overview

The following diagram describes the two experimental branches. It is a conceptual view of the documented experiments, not a claim that a production application or shared inference API is implemented.

```mermaid
flowchart TD
    A[2-D Kidney CT Image] --> B{Analysis Task}
    B --> C[Image Classification]
    B --> D[Kidney-Stone Segmentation]
    C --> E[Preprocessing<br/>Grayscale, Letterbox, Normalize]
    E --> F[Pretrained ResNet-50]
    F --> G[Four Class Scores]
    G --> H[Cyst / Normal / Stone / Tumor]
    D --> I[Grayscale Image<br/>512 x 512]
    I --> J[Modified U-Net]
    J --> K[Pixel-wise Logits]
    K --> L[Sigmoid and Threshold]
    L --> M[Binary Segmentation Mask]
```

## 1. Image-Level Classification

### Objective

Predict one of four folder-defined classes for each input kidney CT image:

| Class | Description |
|---|---|
| Cyst | Cyst category |
| Normal | Normal category |
| Stone | Kidney-stone category |
| Tumor | Tumor category |

This is a single-label, four-class classification task. The model produces four logits; softmax converts them into class scores, and argmax selects the predicted class.

### Dataset audit

The classification experiment audited **12,441 JPEG images**.

| Class | Images | Share |
|---|---:|---:|
| Cyst | 3,708 | 29.80% |
| Normal | 5,077 | 40.81% |
| Stone | 1,376 | 11.06% |
| Tumor | 2,280 | 18.33% |
| **Total** | **12,441** | **100%** |

The dataset is imbalanced: Normal is the largest class, while Stone is the smallest. The audit also found 77 distinct width-height combinations; 37.9% of images were non-square.

### Data partitioning

The classification notebook used seed 42 and a group-aware split based on exact-duplicate and perceptual-similarity relationships. The groups were kept together across partitions to reduce image-level leakage.

| Split | Cyst | Normal | Stone | Tumor | Total |
|---|---:|---:|---:|---:|---:|
| Train | 2,951 | 3,427 | 967 | 1,689 | 9,034 |
| Validation | 349 | 827 | 311 | 388 | 1,875 |
| Test | 408 | 823 | 98 | 203 | 1,532 |

**Important:** Patient, subject, study, and series identifiers were not available. Similarity-based grouping is a leakage-reduction measure, not proof of patient-level independence.

### Preprocessing

The documented classification pipeline includes:

- Convert images to 8-bit grayscale.
- Resize to 512 × 512 using aspect-preserving letterboxing.
- Center the resized image on a black canvas.
- Replicate the grayscale channel three times for ResNet-50.
- Apply ImageNet mean and standard-deviation normalization.
- Use training-only affine and brightness/contrast augmentation.
- Keep horizontal flipping disabled by default.

These inputs are rendered 8-bit images, not original DICOM images. The original Hounsfield Units and CT window/level metadata cannot be recovered from these files.

### Model and fine-tuning

The executed configuration and checkpoint metadata identify the model as **pretrained ResNet-50**, with the original fully connected layer replaced by a four-output classifier.

Three fine-tuning strategies were compared:

| Strategy | Trainable components | Trainable parameters |
|---|---|---:|
| A | Classifier head only | 8,196 |
| B | ResNet-50 layer4 + classifier head | 14,972,932 |
| C | Full network | 23,516,228 |

Strategy B was selected using validation Macro-F1. Its best validation Macro-F1 was 0.9884. The held-out test set was evaluated after model selection.

### Classification test results

| Metric | Result |
|---|---:|
| Test images | 1,532 |
| Accuracy | **98.89%** |
| Balanced accuracy | 95.66% |
| Macro precision | 99.00% |
| Macro recall | 95.66% |
| Macro-F1 | **0.9712** |
| Weighted-F1 | 98.85% |
| Macro one-vs-rest ROC-AUC | 0.9999 |
| Macro one-vs-rest average precision | 0.9994 |

#### Per-class performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cyst | 0.9600 | 1.0000 | 0.9796 | 408 |
| Normal | 1.0000 | 1.0000 | 1.0000 | 823 |
| Stone | 1.0000 | **0.8265** | 0.9050 | 98 |
| Tumor | 1.0000 | 1.0000 | 1.0000 | 203 |

The model made 17 errors in the held-out test set. All 17 were Stone images predicted as Cyst. No false-positive Stone predictions were recorded.

This is why accuracy alone is insufficient: the overall accuracy is high, but the Stone class recall is lower. In this experiment, 17 of 98 Stone test images were missed.

## 2. Pixel-Level Segmentation

### Objective

Predict a binary mask for the kidney-stone region in a 2-D CT image.

| Mask value | Meaning |
|---:|---|
| 0 | Background |
| 1 | Annotated kidney-stone foreground |

The model accepts a single-channel grayscale image and outputs a single-channel logit map. A sigmoid operation converts logits into foreground probabilities; thresholding produces a binary mask.

### Dataset audit

The dedicated segmentation experiment used the **KSSD2025 Kidney Stone Segmentation Dataset**.

| Audit item | Result |
|---|---:|
| Image files found | 838 |
| Mask files found | 838 |
| Matched image-mask pairs | 838 |
| Unmatched images / masks | 0 / 0 |
| Exact duplicate pairs removed | 7 |
| Unique pairs retained | **831** |
| Image resolution | 512 × 512 |
| Foreground pixel prevalence | 0.06372% |

### Train / validation / test split

After duplicate removal, the 831 unique pairs were partitioned with seed 42 using mask-area-stratified image-level splitting.

| Split | Images | Role |
|---|---:|---|
| Train | 581 | Parameter optimization; augmentation enabled |
| Validation | 125 | Checkpoint selection, scheduling, threshold calibration |
| Test | 125 | Held-out evaluation |
| **Total** | **831** | |

### Modified U-Net architecture

The segmentation model is a custom encoder-decoder Modified U-Net implemented in PyTorch.

| Stage | Operation | Output channels |
|---|---|---:|
| Input | Grayscale image | 1 |
| Encoder 1 | Two 3×3 Conv + BatchNorm + ReLU blocks | 16 |
| Encoder 2 | MaxPool + convolution block | 32 |
| Encoder 3 | MaxPool + convolution block | 64 |
| Encoder 4 | MaxPool + convolution block | 128 |
| Bottleneck | MaxPool + convolution block | 256 |
| Decoder 4 | Transposed Conv + skip connection + convolution block | 128 |
| Decoder 3 | Transposed Conv + skip connection + convolution block | 64 |
| Decoder 2 | Transposed Conv + skip connection + convolution block | 32 |
| Decoder 1 | Transposed Conv + skip connection + convolution block | 16 |
| Output | 1×1 convolution | 1 |

Each convolution block contains two 3×3 convolutions, batch normalization, and ReLU. Four max-pooling operations perform downsampling; transposed convolutions and skip connections restore spatial detail during decoding.

**Trainable parameters:** 1,942,289.

### Training configuration

The dedicated segmentation experiment documents the following setup:

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Recorded environment | Google Colab, PyTorch 2.14.1+cu130, CUDA |
| Input | 1 × 512 × 512 grayscale |
| Epoch limit | 150 |
| Batch size | 4 |
| DataLoader workers | 2 |
| Optimizer | AdamW |
| Initial learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Scheduler | ReduceLROnPlateau |
| Gradient clipping | Maximum norm 1.0 |
| Loss | 0.5 × BCEWithLogitsLoss + 0.5 × Dice Loss |
| Best checkpoint | Epoch 149 |
| Selected probability threshold | 0.10 |

Augmentation is applied only to training samples. Validation and test data are not augmented. The threshold of 0.10 was selected using validation predictions and then used for the final test metrics.

### Dedicated held-out segmentation results

The following results belong specifically to the 831-unique-pair experiment with the 581/125/125 split.

| Metric | Test result |
|---|---:|
| Pixel-level Dice | **97.816%** |
| Pixel-level IoU | **95.725%** |
| Precision | 98.231% |
| Recall / Sensitivity | 97.404% |
| Specificity | 99.999% |
| Matthews Correlation Coefficient | 97.815% |
| Balanced accuracy | 98.701% |
| Mean image-wise Dice | **97.004%** |
| Median image-wise Dice | 97.722% |
| Mean image-wise IoU | 94.356% |
| Mean HD95 | 0.956 pixels |
| Mean ASSD | 0.169 pixels |

Pixel-level aggregate scores and image-wise averages are different summaries. Pixel-level metrics pool foreground/background decisions over the evaluated pixels; image-wise Dice first computes a score for each image and then averages across images. They should not be treated as interchangeable.

### Separate checkpoint evaluation — do not conflate protocols

A second notebook in the comprehensive prediction report loads a Modified U-Net checkpoint and evaluates **838 matched KSSD2025 pairs**. That notebook does not provide a split manifest and explicitly does not establish that those 838 pairs form an untouched held-out test set.

Its reported mean per-image metrics are:

| Metric | 838-pair evaluation |
|---|---:|
| Mean per-image Dice | 96.7469% |
| Mean per-image IoU | 93.8902% |
| Mean per-image Precision | 97.7675% |
| Mean per-image Recall | 96.0002% |

These are a separate inference/evaluation result. They are **not** the held-out test metrics in the dedicated segmentation report and must not be presented as such.

## Datasets

The experiments refer to the following public Kaggle dataset locations:

1. **Classification:** [CT Kidney Dataset — Normal, Cyst, Tumor and Stone](https://www.kaggle.com/datasets/hadighahroudi/ct-kidney-dataset-normal-cyst-tumor-and-stone)
2. **Segmentation:** [KSSD2025 — Kidney Stone Segmentation Dataset](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset)
3. **Stone-only folder check:** [CT Kidney Dataset location](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

Dataset access, licensing, provenance, label quality, and permitted use should be checked on the original dataset pages. The repository does not redistribute the datasets.

## Understanding the Metrics

### Classification

- **Accuracy:** Fraction of all images classified correctly. It can hide poor performance on minority classes.
- **Macro precision / recall / F1:** Calculate a metric for each class and average classes equally. Macro-F1 is useful when class counts differ.
- **Class-specific recall:** Measures how many examples of a particular class were detected. Stone recall is especially important to inspect in this experiment because 17 Stone examples were missed.
- **Confusion matrix:** Shows which true classes are predicted as which labels.
- **ROC-AUC / Average Precision:** Summarize one-vs-rest ranking performance; they do not by themselves establish a useful clinical operating threshold.

### Segmentation

- **Dice:** Overlap between predicted and ground-truth foreground masks.
- **IoU:** Intersection divided by union.
- **Precision:** Fraction of predicted foreground pixels that are true foreground.
- **Recall / Sensitivity:** Fraction of ground-truth foreground pixels recovered.
- **HD95:** 95th-percentile Hausdorff boundary distance, reported in pixels.
- **ASSD:** Average symmetric surface distance, reported in pixels.

Pixel-level accuracy and specificity can look exceptionally high when foreground pixels are very rare. Dice, IoU, recall, and boundary distances provide additional information about the target region.

## Repository Structure

The following tree reflects the repository snapshot inspected for this README:

```text
kidney-stone-classification-segmentation/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── docker-compose.yml
├── docs/
│   ├── .gitkeep
│   ├── Kidney_Stone_Prediction_Technical_Report.pdf
│   └── Kidney_Stone_Segmentation_Report.pdf
├── requirements.txt
└── src/
    ├── __init__.py
    ├── model.py
    └── untils.py
```

At the time of inspection, the following files are empty placeholders: `.dockerignore`, `Dockerfile`, `README.md` (this file replaces the empty README), `requirements.txt`, `src/__init__.py`, `src/model.py`, and `src/untils.py`. The `.gitkeep` file is a one-byte placeholder. The `docker-compose.yml` file contains only an empty `services:` declaration.

No executed notebooks, model checkpoints, inference scripts, training scripts, configuration files, or visualization assets were present in the inspected repository tree.

## Documentation

The repository includes two technical reports:

- [Comprehensive Classification and Segmentation Technical Report](docs/Kidney_Stone_Prediction_Technical_Report.pdf)
- [KSSD2025 Segmentation Experiment Report](docs/Kidney_Stone_Segmentation_Report.pdf)

The first report documents classification, the separate 838-pair segmentation evaluation, and the inference workflow. The second report documents the dedicated 831-pair segmentation training experiment and its held-out split.

## Installation and Reproducibility

The current repository snapshot does not yet provide a verified runnable installation path:

- `requirements.txt` is empty, so no dependency installation command can be recommended from this repository.
- The notebooks referenced by the reports are not included in the repository.
- Model checkpoint files are not included.
- `Dockerfile` is empty and `docker-compose.yml` does not define a runnable service.

The following commands only clone the repository and create an isolated Python environment; they do not install project dependencies or reproduce the experiments.

```bash
git clone https://github.com/HosseinHeydari2004/kidney-stone-classification-segmentation.git
cd kidney-stone-classification-segmentation

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

To reproduce the reported experiments, the original executed notebooks, exact dependency versions, dataset preparation instructions, checkpoint provenance, and execution configuration must first be added. The reports indicate that the experiments were run in notebook environments, including Google Colab for the dedicated KSSD2025 segmentation experiment.

## Current Implementation Status

| Capability | Status in repository |
|---|---|
| Classification experiment | Documented in PDF report; notebook not included |
| Segmentation experiment | Documented in PDF report; notebook not included |
| ResNet-50 source implementation | Not present in repository |
| Modified U-Net source implementation | Not present in repository |
| Reusable inference API / CLI | Not present |
| Trained model checkpoints | Not present |
| Dependency lock / requirements | Not present |
| Docker deployment | Not implemented |
| Technical reports | Available under `docs/` |

The reports describe executed experiments and generated artifacts in their original notebook environments. Their existence does not mean those artifacts or workflows are currently packaged in this GitHub repository.

## Limitations

The reported scores are experimental results on the described datasets and protocols. They do not establish clinical reliability or generalization to independent hospitals, scanners, patient populations, or acquisition protocols.

Important limitations include:

1. **No patient-level split guarantee:** Patient, study, and series identifiers were unavailable for the classification dataset. Similarity grouping cannot prove patient-level independence.
2. **Potential shortcut learning:** Class-associated brightness, framing, image dimensions, or rendering patterns may correlate with folder labels. The audits identify these as risks; they do not prove that shortcut learning occurred.
3. **Rendered image inputs:** The classification data consists of 8-bit JPEG renderings, not original DICOM pixel data. Hounsfield Units and original window/level settings are unavailable.
4. **Class-specific errors:** The classifier missed 17 Stone samples in the held-out classification split; Stone recall was 82.65%.
5. **Segmentation dataset size:** The dedicated segmentation experiment uses 831 unique image-mask pairs and an image-level split, not a documented patient-level split.
6. **Separate evaluation protocols:** The 838-pair inference evaluation has no supplied split manifest and is not an independently established held-out test set.
7. **Checkpoint provenance:** The comprehensive report's segmentation notebook loads a checkpoint whose training procedure is not included in that notebook.
8. **No external clinical validation:** No independent multi-institutional evaluation, prospective clinical study, or expert-adjudicated clinical validation is documented.
9. **Incomplete repository packaging:** Source code, notebooks, weights, dependencies, and executable deployment configuration are not present in the inspected repository snapshot.

## Roadmap

The following items are proposed improvements, not claims of existing functionality.

- [ ] Add the executed classification and segmentation notebooks, with clear provenance.
- [ ] Implement reusable model definitions and preprocessing modules in `src/`.
- [ ] Add exact, tested dependency specifications and environment documentation.
- [ ] Publish or document access to model checkpoints and their metadata.
- [ ] Add reproducible dataset preparation scripts and split manifests.
- [ ] Rebuild classification splits using patient/study identifiers when available.
- [ ] Investigate the 17 Stone false negatives and improve Stone-class sensitivity.
- [ ] Evaluate on independent hospitals, scanners, and patient cohorts.
- [ ] Add Grad-CAM or other explainability methods with appropriate sanity checks.
- [ ] Perform segmentation threshold sensitivity and lesion-size analysis.
- [ ] Report confidence intervals and repeat experiments across multiple seeds.
- [ ] Add automated tests for preprocessing, model loading, and inference.
- [ ] Build a documented inference interface only after the underlying modules are implemented.
- [ ] Add Docker support after a reproducible environment and application entry point exist.

## References and Dataset Sources

- Hadighahroudi et al. dataset: [CT Kidney Dataset — Normal, Cyst, Tumor and Stone](https://www.kaggle.com/datasets/hadighahroudi/ct-kidney-dataset-normal-cyst-tumor-and-stone).
- Bouzon et al. dataset: [KSSD2025 — Kidney Stone Segmentation Dataset](https://www.kaggle.com/datasets/murillobouzon/kssd2025-kidney-stone-segmentation-dataset).
- Additional Stone-only folder source cited in the comprehensive report: [CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone).
- Frameworks used in the documented experiments: [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/stable/index.html), and [scikit-learn](https://scikit-learn.org/).

## Medical Disclaimer

This repository is an educational and experimental machine-learning project. It is **not** a clinically validated medical device, diagnostic system, or substitute for professional medical judgment. Predictions and segmentation masks must not be used to make patient-care decisions. The reported metrics are dataset- and protocol-specific and should not be interpreted as evidence of clinical effectiveness.

## Author

**Hossein Heydari**

- GitHub: [@HosseinHeydari2004](https://github.com/HosseinHeydari2004)
- Repository: [kidney-stone-classification-segmentation](https://github.com/HosseinHeydari2004/kidney-stone-classification-segmentation)

---

*This README describes the repository contents and experimental evidence available at the time it was prepared. Update the implementation-status and reproducibility sections as source code, notebooks, checkpoints, and environment files are added.*
