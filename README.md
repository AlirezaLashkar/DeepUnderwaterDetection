<div align="center">

# DeepUnderwaterDetection

### Two-Stage Underwater Object Detection Built Completely from Scratch in PyTorch

[![Course](https://img.shields.io/badge/Course-Machine%20Learning%20(Fall%201404)-0F4C81?style=flat-square)](https://github.com/AlirezaLashkar/DeepUnderwaterDetection)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept.-0D9488?style=flat-square)](https://github.com/AlirezaLashkar/DeepUnderwaterDetection)
[![Framework](https://img.shields.io/badge/PyTorch-From%20Scratch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Aquarium%20COTS%20(7%20Classes)-2563EB?style=flat-square)](https://www.kaggle.com/datasets/slavkoprytula/aquarium-data-cots)

*Course Project for **Machine Learning** — Instructed by **Dr. Ali Sharifi Zarchi***  
*Department of Computer Engineering, Sharif University of Technology · Fall 1404 (2025)*

</div>

---

## Overview

**DeepUnderwaterDetection** implements an end-to-end **Faster R-CNN** two-stage object detector for underwater marine imagery **completely from scratch in PyTorch** — without relying on `torchvision.models` pretrained backbones, external ROI Align C++ kernels, or library NMS implementations.

Underwater scenes pose distinct computer vision challenges: severe **foreground–background imbalance**, **color attenuation** (red-channel loss with depth), **turbidity/motion blur**, **dense overlapping marine life**, and **small-object localization**. To address these under a strict **no-external-pretraining** constraint and a limited dataset size (`448` training images), this repository provides a complete modular pipeline across four notebooks:

1. **Exploratory Data Analysis & Theoretical Foundations** ([`EDA.ipynb`](EDA.ipynb))
2. **Geometry-Aware Underwater Augmentation & Padded DataLoaders** ([`Augmentation and Dataloader.ipynb`](Augmentation%20and%20Dataloader.ipynb))
3. **Self-Supervised Residual Autoencoder Pretraining Ablation** ([`Backbone Train.ipynb`](Backbone%20Train.ipynb))
4. **Full From-Scratch Faster R-CNN (Backbone + GIoU-RPN + Custom ROI Align + VOC mAP)** ([`fastRCNN_final.ipynb`](fastRCNN_final.ipynb))

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Dataset & Exploratory Data Analysis](#dataset--exploratory-data-analysis)
- [Underwater Data Augmentation & Dataloader](#underwater-data-augmentation--dataloader)
- [Self-Supervised Backbone Pretraining (Autoencoder Ablation)](#self-supervised-backbone-pretraining-autoencoder-ablation)
- [Faster R-CNN Architecture (From Scratch)](#faster-r-cnn-architecture-from-scratch)
- [Training & Evaluation Setup](#training--evaluation-setup)
- [Getting Started](#getting-started)
- [Author & Acknowledgments](#author--acknowledgments)

---

## Repository Structure

```text
DeepUnderwaterDetection/
├── EDA.ipynb                         # Theoretical foundations, dataset download, & multi-split EDA
├── Augmentation and Dataloader.ipynb # Geometry-aware bbox augmentations, Mosaic, & padded collate_fn
├── Backbone Train.ipynb              # Residual Autoencoder v1/v2/v3 pretraining & SSIM/L1/MSE evaluation
├── fastRCNN_final.ipynb              # End-to-end Faster R-CNN (Encoder, RPN, ROI Align, NMS, VOC mAP@0.5)
├── ae_comparison.png                 # Visual reconstruction comparison across AE v1, v2, and v3
├── images/
│   ├── fastRCNN.png                  # Two-stage Faster R-CNN pipeline diagram
│   └── rpn.png                       # Region Proposal Network sliding-window & k-anchor diagram
└── README.md
```

---

## Dataset & Exploratory Data Analysis

The project uses the **Aquarium COTS** dataset (`slavkoprytula/aquarium-data-cots` via `kagglehub`), structured in YOLO directory format (`images/` + `labels/` + `data.yaml`) across **7 marine and coastal object classes**:

`fish` · `jellyfish` · `penguin` · `puffin` · `shark` · `starfish` · `stingray`

### Dataset Summary (`EDA.ipynb`)

| Metric | Value |
| :--- | :--- |
| **Train / Valid / Test Splits** | `448` / `127` / `63` images |
| **Corrupted Images (`train`)** | `0` (verified via `PIL.Image.verify()`) |
| **Total Annotated Boxes (`train`)** | `3,324` bounding boxes |
| **Objects per Image (`train`)** | Min: `0` · Max: `56` · **Mean: `7.42`** |
| **Image Preprocessing** | RGB standardization & `[0, 1]` normalization |

### Class Presence in Training Split

| Class | `fish` | `shark` | `stingray` | `penguin` | `puffin` | `starfish` | `jellyfish` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Images with ≥ 1 Object** | `240` | `134` | `91` | `47` | `45` | `37` | `32` |

`EDA.ipynb` also visualizes 10 random annotated samples, width/height aspect ratios, relative box-area ratios, and a multi-split `(train / valid / test)` EDA dashboard, alongside theoretical comparisons of **R-CNN vs. Fast R-CNN vs. Faster R-CNN**, **One-Stage vs. Two-Stage Detectors**, **Soft-NMS**, **GIoU**, and **OHEM**.

---

## Underwater Data Augmentation & Dataloader

Implemented in [`Augmentation and Dataloader.ipynb`](Augmentation%20and%20Dataloader.ipynb) via a centralized `AugmentationConfig` dataclass and `YOLODataset` / `OBJDetectDataset`:

| Augmentation | Implementation Details | Bounding Box Handling |
| :--- | :--- | :--- |
| **Affine Rotation** | Random angle with `cv2.BORDER_REFLECT` to avoid black border artifacts | Transforms all 4 box corners via rotation matrix $M$ and recomputes tight clipped AABB |
| **Random Crop & Resize** | Zooms into a random sub-window (`crop_factor_range`) | Clips boxes to crop bounds, rescales coordinates, drops zero-area boxes |
| **Mosaic (4-in-1)** | Tiles 4 random images into `1024×1024` quadrants | Rescales & clips boxes per quadrant; filters tiny boxes (`w, h ≤ 0.01`) |
| **Blur** | `gaussian`, directional `motion`, and `median` kernels (odd sizes) | Preserved |
| **Photometric & Color** | Brightness scaling, mean-centered Contrast, HSV Color Jitter | Preserved |
| **Sensor Noise** | Additive `gaussian` noise and `salt_and_pepper` corruption | Preserved |

- **Variable-Length Batching:** Custom `collate_fn` implementations (`yolo_collate_fn_v1`, `yolo_collate_fn_v2`, and `fastRCNN_final.ipynb`'s `collate_fn`) pad boxes and labels to `(B, max_boxes, 4)` with boolean `box_masks` so padded slots never contribute to loss or evaluation.

---

## Self-Supervised Backbone Pretraining (Autoencoder Ablation)

Because training a deep detector from random weights on only `448` images risks slow convergence, [`Backbone Train.ipynb`](Backbone%20Train.ipynb) explores **self-supervised autoencoder pretraining** directly on the underwater dataset (`1024×1024` inputs, `AdamW` at `lr=1e-3`, `CosineAnnealingLR`, `epochs=20`, gradient clipping `1.0`), achieving a best validation reconstruction loss of **`0.0779`**.

Three residual encoder–decoder variants were built and evaluated against clean target reconstructions:

| Model | Encoder Depth (Residual Blocks / Stage) | Reconstruction Loss | L1 ↓ | MSE ↓ | SSIM ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **AE v1** | `1` block per stage (`32→64→128→256→512`) | `ReconstructionLossV1` (`L1 + 0.5 × Multi-Scale L1`) | `0.1419` | `0.0383` | `0.5292` |
| **AE v2** | `3` blocks per stage (decoder: `2` / stage) | `ReconstructionLossV1` (`L1 + 0.5 × Multi-Scale L1`) | **`0.1371`** | **`0.0363`** | `0.5007` |
| **AE v3** | `3, 5, 5, 5` blocks per stage | `ReconstructionLossV2` (`L1 + 0.5 × MS-L1 + 0.3 × SSIM`) | `0.1447` | `0.0391` | **`0.5375`** |

<p align="center">
  <img src="ae_comparison.png" alt="Autoencoder v1, v2, and v3 visual reconstruction comparison on augmented underwater scenes" width="95%"/>
</p>

> [!NOTE]
> `AE v2` achieved the lowest pixel reconstruction errors (`L1 = 0.1371`, `MSE = 0.0363`), while `AE v3` with `ReconstructionLossV2` achieved the highest structural similarity (`SSIM = 0.5375`). In the final detector (`fastRCNN_final.ipynb`), the model defaults to `pretrained_backbone_path=None` (full end-to-end training from scratch) while preserving support for loading self-supervised encoder weights.

---

## Faster R-CNN Architecture (From Scratch)

<p align="center">
  <img src="images/fastRCNN.png" alt="Faster R-CNN Two-Stage Architecture" width="82%"/>
</p>

All core detection blocks in [`fastRCNN_final.ipynb`](fastRCNN_final.ipynb) are written from scratch using pure PyTorch primitives:

1. **Custom Residual Backbone (`Encoder`):**
   - `ConvBNReLU(3 → 64)` stem followed by 3 downsampling residual stages (`128 → 256 → 512` channels, `2, 2, 3` `ResidualBlock` layers), reducing a `256×256` input to a `32×32×512` feature map (`stride = 8`).
2. **Region Proposal Network (`RPNnet`) & `AnchorUtils`:**
   - **Anchors:** 9 anchors per feature-map cell (`scales = [32, 128, 256]`, `ratios = [0.5, 1.0, 2.0]`).
   - **GIoU-Based Label Assignment:** Uses Generalized IoU (`box_giou_batch`, `pos_iou_thresh = 0.7`, `neg_iou_thresh = 0.3`) with balanced per-image sampling (`batch_size_per_image = 256`, `pos_fraction = 0.5`) to combat extreme water-background dominance.
   - **Multi-Task RPN Loss:** Objectness `CrossEntropyLoss` + bounding-box offset `SmoothL1Loss` ($\beta = 1/9$).
   - **Pure-PyTorch NMS (`nms`):** Filters proposals (`w, h > 8`), clips to image bounds, and applies greedy IoU suppression (`train_pre_nms_topk = 12000`, `train_post_nms_topk = 2000`, `test_pre_nms_topk = 1000`, `test_post_nms_topk = 300`, `nms_thresh = 0.7`, `pred_nms_thresh = 0.3`).

<p align="center">
  <img src="images/rpn.png" alt="Region Proposal Network Sliding Window and k Anchor Boxes" width="68%"/>
</p>

3. **Detection Head (`ROINet`) & Differentiable ROI Align:**
   - **Custom `roi_align`:** Hand-implemented bilinear spatial sampling (`pool_size = 7`) via `torch.nn.functional.grid_sample(..., align_corners=True)`, ensuring smooth gradient flow back to the backbone without external compiled extensions.
   - **Proposal Sampling & Classification:** Appends ground-truth boxes during training, samples up to `32` foreground ($\text{IoU} \ge 0.5$) and `128` total ROIs per image, and passes flattened `512 × 7 × 7` features through `fc1 → fc2` (`fc_hidden = 1024`) to predict `(num_classes + 1)` class logits and class-specific `num_classes × 4` bounding-box refinements.

---

## Training & Evaluation Setup

| Component | Configuration (`fastRCNN_final.ipynb`) |
| :--- | :--- |
| **Input Resolution** | `256 × 256` (`STRIDE = 8`, `BATCH_SIZE = 8`) |
| **Optimizer & Schedule** | `AdamW` (`lr = 5e-4`, `weight_decay = 5e-4`) + `CosineAnnealingLR` |
| **Epochs & Gradient Clip** | `20` epochs · `clip_grad_norm_ = 10.0` |
| **Active Augmentations** | Brightness, Contrast, Gaussian Blur, HSV Color Jitter, Gaussian Noise, Resize |
| **Evaluation Metric** | Custom VOC 11-point interpolated **`mAP@0.5`** (`evaluate_map`) with per-class AP |

---

## Getting Started

### Prerequisites
- Python `3.10+`
- PyTorch (`torch`), OpenCV (`cv2`), `numpy`, `matplotlib`, `pyyaml`, `tqdm`, `kagglehub`, `pytorch-msssim` (for `Backbone Train.ipynb` SSIM evaluation)

```bash
pip install torch numpy opencv-python matplotlib pyyaml tqdm kagglehub pytorch-msssim pillow
```

### Recommended Execution Order
1. Run **`EDA.ipynb`** to download the Aquarium COTS dataset via `kagglehub` and inspect split/class/box statistics.
2. Run **`Augmentation and Dataloader.ipynb`** to verify bounding-box-aware transforms, Mosaic generation, and padded batching.
3. *(Optional)* Run **`Backbone Train.ipynb`** to pretrain and compare Residual Autoencoder `v1` / `v2` / `v3` encoders.
4. Run **`fastRCNN_final.ipynb`** to train the from-scratch Faster R-CNN detector and evaluate `mAP@0.5`.

> [!TIP]
> The notebooks support automatic device selection (`cuda` / `mps` / `cpu`). Because `nms` and `roi_align` are implemented in pure PyTorch for educational clarity and zero-dependency portability, running on a CUDA GPU (e.g., Kaggle T4/P100) is recommended.

---

## Author & Acknowledgments

- **Author:** **Alireza Lashkarbolooki** — M.Sc. Student in Bioinformatics, Sharif University of Technology  
  [Portfolio](https://alirezalashkar.github.io/) · [GitHub](https://github.com/AlirezaLashkar) · [LinkedIn](https://www.linkedin.com/in/alireza-lashkarbolooki)
- **Course:** Machine Learning (Fall 1404 / 2025), taught by **Dr. Ali Sharifi Zarchi**, Department of Computer Engineering, Sharif University of Technology.
- **Dataset:** Aquarium COTS (`slavkoprytula/aquarium-data-cots`) on Kaggle.
