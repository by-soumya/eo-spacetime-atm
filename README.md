# EO-STFM: Multimodal Space-Time Foundation Model with Cascaded Attention-to-Mask (ATM)

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Sensors](https://img.shields.io/badge/Modalities-Sentinel--1%20SAR%20%2B%20Sentinel--2%20Optical-2ea44f)
![Benchmark](https://img.shields.io/badge/PASTIS--R%20mIoU-0.5113%20(%2B6.2%25%20vs%20TerraMind%20Base)-brightgreen)

A lightweight, native **Space-Time Foundation Model** built from scratch in PyTorch for **cloud-resilient, parcel-sharp agricultural mapping** from multi-date **Sentinel-1 (SAR radar)** and **Sentinel-2 (10-band optical)** satellite time series.

Pre-trained without labels on a **single consumer GPU (6 GB VRAM)**, EO-STFM supports both 19-class crop segmentation and **open-vocabulary text-to-map querying** (e.g., `"soft winter wheat"`, `"sweet corn plantation"`, `"yellow oilseed rape"`) using a frozen `all-MiniLM-L6-v2` text encoder and a **Cascaded Multi-Layer Attention-to-Mask (ATM)** decoder.

On the untouched **PASTIS-R Test Fold 5** benchmark (strict 19-class `argmax`), EO-STFM outperforms **IBM/ESA's TerraMind v1.0 Base** by **+6.20 mIoU points** on clean imagery, **+9.68 points** on Boundary F1, and **+9.46 points** under total optical loss (`No-S2`), while using **7.4× fewer parameters** and **3.9× less peak VRAM** in crop mode.

<!-- Save your screenshots inside assets/ and uncomment or match filenames below -->
<!--
<p align="center">
  <img src="assets/compare_10003_dual.png" alt="EO-STFM vs TerraMind Visual Comparison" width="95%" />
  <br />
  <em>Qualitative comparison on PASTIS-R Test Fold 5 (Clean vs. 50% Cloud Cover): Sentinel-2 Optical, Ground Truth, EO-STFM ATM (Ours), and TerraMind v1.0 Base.</em>
</p>
-->

---

## Key Highlights

* **Beats TerraMind v1.0 Base across every weather & sensor stress test:** Leads on `Clean` (`0.5113` vs. `0.4493`), `Boundary F1` (`0.8382` vs. `0.7414`), `Cloud 50%` (`0.4389` vs. `0.3841`), `Drop 1 Date` (`0.4838` vs. `0.4254`), and `Radar-Only / No-S2` (`0.2837` vs. `0.1891`).
* **Native Factorised Space-Time Attention (`STBackbone`, 6.82M params):** Every `(date, sensor)` observation shares a 16×16 spatial tile grid (`8×8` px = 80m tiles) with 2D sin-cos positional encoding and cyclic Day-of-Year (`DOY`) harmonics. Missing pixels are hard-masked before patch embedding (verified via a zero-leak unit test).
* **Parcel-Sharp 10m Edges (`PixelDecoder`):** Preserves narrow field bunds and roads via valid-weighted temporal mean/std skip connections at full 10m resolution, avoiding the boundary blur of 16×16 (160m) ViT patches.
* **Cascaded Multi-Layer Attention-to-Mask (ATM) + Presence Gate:** Extracts explicit scaled dot-product similarity maps across intermediate backbone layers (deep → mid → early) with auxiliary 16×16 mask supervision and a patch-level crop presence gate to reject absent prompts.
* **Encode Once, Query Many:** `PixelDecoder` runs once per chip to produce dense 128×128 pixel embeddings; text queries run as fast pixel-level dot products.

---

## Architecture Overview

```text
  Multi-Date S1 (2 bands) + S2 (10 bands) + Per-Pixel Validity Masks + Day-of-Year (DOY)
                                         │
                                         ▼
           ┌──────────────────────────────────────────────────────────┐
           │      STBackbone (6.82M params | 8×8 Tiles | Depth=6)     │
           │  • Factorised Spatial Attention (16×16 tile grid)        │
           │  • Factorised Temporal + Cross-Sensor Attention (T × M)  │
           │  • Learned MASK tokens prevent missing-data leakage      │
           └──────────────┬───────────────────────────┬───────────────┘
                          │ Multi-layer taps          │ Final space-time tokens
                          │ (Blocks 2, 4, 6)          ▼
                          │            ┌─────────────────────────────┐
                          │            │ Shared PixelDecoder (1×)    │
                          │            │ • 10m Valid-Weighted Skip   │
                          │            │ • 16→32→64→128px Embeddings │
                          │            └──────────────┬──────────────┘
                          ▼                           │
           ┌──────────────────────────┐               │
           │ Cascaded ATM Query Head  │               │
           │ • Frozen MiniLM Text Enc │               │
           │ • Deep→Mid→Early Masks   │               ▼
           │ • Patch Presence Gate ───┼──► Pixel-Level Dot Product ──► Sharp 128×128 Mask
           └──────────────────────────┘
```

---

## Experimental Results (PASTIS-R, Untouched Test Fold 5)

All models follow strict fold isolation (**Folds 1–3 Train | Fold 4 Validation | Fold 5 Untouched Test**, ignoring `Class 19 = Void`), identical `sqrt` class weighting, and identical `--cloud_aug 0.35` augmentation.

### 1. Head-to-Head Benchmark: EO-STFM vs. TerraMind v1.0 (Strict 19-Class `argmax`)

| Model | Params (Total) | Clean Crop mIoU | Boundary F1 (2px) | Cloud 50% mIoU | Drop 1 Date | Radar-Only (`No-S2`) | Latency (ms/chip) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EO-STFM ATM Prompt (`argmax`)** | 36.63M *(13.9M vision)* | **0.5113** | **0.8382** | **0.4389** | 0.4732 | **0.2837** | 415.45* | **359.3 MB** |
| **EO-STFM ATM Crop (`ft`)** | **13.95M** | 0.5081 | 0.8288 | 0.4330 | **0.4838** | 0.2774 | 150.65 | 394.5 MB |
| **TerraMind v1.0 Small (`ft`)** | 31.91M | 0.4358 | 0.7381 | 0.3597 | 0.4129 | 0.1610 | **141.69** | 550.4 MB |
| **TerraMind v1.0 Base (`ft`)** | 102.84M | 0.4493 | 0.7414 | 0.3841 | 0.4254 | 0.1891 | 152.93 | 1554.6 MB |
| **Best EO-STFM vs. TerraMind Base** | **7.4× smaller** | **+0.0620** | **+0.0968** | **+0.0548** | **+0.0584** | **+0.0946** | **-2.3 ms** *(crop)* | **4.3× less** |

*\*Prompt `argmax` includes uncached per-batch `MiniLM` encoding across all 19 class strings.*

### 2. Ablation: Open-Vocabulary Promptable Segmentation Progression

| Version | Backbone | Decoder & Sampling | Epochs | Val Crop mIoU | Test Seen mIoU | Unseen Phrasings Avg (8 phrases) |
|---|---|---|---:|---:|---:|---:|
| **v1 (Baseline)** | Frozen (6.82M) | FiLM PixelDecoder, uniform sampling | 30 | 0.3410 | 0.3447 | 0.3679 |
| **v2 (ATM + Balance)** | Frozen (6.82M) | Cascaded ATM + Presence Gate + Balanced Sampling | 50 | 0.3859 | 0.3866 | 0.4968 |
| **v3 (ATM Fine-Tuned)** | Unfrozen (`0.1×` LR) | Cascaded ATM + Presence Gate + Balanced Sampling | 60 | 0.5003 | **0.5021** | **0.5355** *(0.6107 on 7/8)* |

*Top single-crop Test Fold 5 IoUs: **Winter Rapeseed `0.8412`**, **Soft Winter Wheat `0.8054`**, **Corn `0.8031`**, **Sugar Beet `0.7705`**, **Soybeans `0.7613`**, **Winter Barley `0.6661`**.*

### 3. Zero-Shot Wording Generalisation (Unseen Phrasings at Test Time)

| Unseen Test Prompt | Unseen IoU | Matched Training Prompt | Seen IoU |
|---|---:|---|---:|
| `"yellow oilseed rape"` | **0.8416** | `"winter rapeseed"` | 0.8412 |
| `"sweet corn plantation"` | **0.8021** | `"corn"` | 0.8031 |
| `"soya bean plantation"` | **0.7504** | `"soybeans"` | 0.7613 |
| `"green pasture grass"` | **0.6172** | `"meadow"` | 0.6178 |
| `"wine grapes"` | **0.4838** | `"grapevine"` | 0.4752 |
| `"sunflower farm"` | **0.4769** | `"sunflower"` | 0.4893 |
| `"fruit trees"` | **0.3027** | `"orchard"` | 0.3031 |

---

## Repository Structure

```text
├── eo_stfm.py                 # Core STBackbone, Cascaded ATMBlock, Shared PixelDecoder, & self-tests
├── train_stfm.py              # Self-supervised multi-date, multi-sensor gap-filling pre-training
├── train_stfm_crop.py         # Supervised 19-class crop segmentation fine-tuning
├── train_stfm_prompt.py       # Promptable text-to-map training (MiniLM + ATM + balanced sampling)
├── ask_stfm.py                # Interactive 4-panel text-to-map inference demo with live GT IoU
├── viz_stfm_crop.py           # Multi-weather visual comparison generator (Clean / Drop-1 / Cloud-50%)
├── benchmark_compare.py       # Unified head-to-head harness vs. TerraMind v1.0 (mIoU, BF1, VRAM, ms)
├── viz_compare_terramind.py   # Side-by-side EO-STFM vs. TerraMind visual & report chart generator
├── run_overnight.ps1          # Automated PowerShell overnight benchmark runner
├── train_eo_ts.py             # Sentinel-1/2 array cleaning & scaling utilities
├── train_ts_unet_v2.py        # Deterministic fold splitting helpers
└── assets/                    # Qualitative maps & benchmark charts
```

---

## Quickstart

### 1. Environment Setup
```powershell
conda create -n eo_bench python=3.11 -y
conda activate eo_bench
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "terratorch>=1.2.5" transformers matplotlib numpy "setuptools<81"
```

### 2. Verify Architecture & Zero-Leakage Unit Test (CPU, ~20 sec)
```powershell
python eo_stfm.py --quick
```

### 3. Dataset & Pre-Trained Checkpoints
* **Dataset:** Uses the public [PASTIS-R](https://github.com/VSainteuf/pastis-benchmark) multi-temporal Sentinel-1 + Sentinel-2 agricultural dataset (not stored in Git due to its 3.6 GB size). Place pre-processed `.npz` chips and `fold_index.json` inside `data_ts/`.
* **Weights:** Pre-trained `backbone_best.pt` (26 MB) and `best_prompt.pt` (140 MB) can be downloaded from the **Releases** tab of this repository.

### 4. Train or Run the Head-to-Head Benchmark
```powershell
# Self-supervised pre-training (no labels)
python train_stfm.py --data_dir .\data_ts --epochs 30 --out outputs_stfm

# Promptable text-to-map training (Cascaded ATM)
python train_stfm_prompt.py --backbone outputs_stfm/backbone_best.pt --data_dir .\data_ts --epochs 60 --unfreeze --out outputs_prompt_atm_ft

# Interactive text-to-map demo
python ask_stfm.py --ckpt outputs_prompt_atm_ft/best_prompt.pt --backbone_dir outputs_stfm --data_dir .\data_ts --thresh 0.65

# Full EO-STFM vs. TerraMind v1.0 benchmark
.\run_overnight.ps1
```

---

## Author

**Soumya Ranjan**  
*Computer Science Graduate | Deep Learning, Multimodal Earth Observation & Backend Systems*
