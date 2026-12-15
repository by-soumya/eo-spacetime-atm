### 3. Head-to-Head Benchmark: EO-STFM vs. TerraMind v1.0 (Strict 19-Class `argmax`)

> *Evaluated on PASTIS-R Test Fold 5 under identical splits, `sqrt` class weighting, `--cloud_aug 0.35`, and stress patterns via `benchmark_compare.py`.*

| Model | Params (Total) | Clean Crop mIoU | Boundary F1 (2px) | Cloud 50% mIoU | Drop 1 Date | Radar-Only (`no_s2`) | Latency (ms/chip) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EO-STFM (ATM Prompt `argmax`)** | 36.63M *(13.9M trainable)* | **0.5113** | **0.8382** | **0.4389** | 0.4732 | **0.2837** | 415.45* | **359.3 MB** |
| **EO-STFM (ATM Crop `ft`)** | **13.95M** | 0.5081 | 0.8288 | 0.4330 | **0.4838** | 0.2774 | 150.65 | 394.5 MB |
| **TerraMind v1.0 Small (`ft`)** | 31.91M | 0.4358 | 0.7381 | 0.3597 | 0.4129 | 0.1610 | **141.69** | 550.4 MB |
| **TerraMind v1.0 Base (`ft`)** | 102.84M | 0.4493 | 0.7414 | 0.3841 | 0.4254 | 0.1891 | 152.93 | 1554.6 MB |

*\*Prompt `argmax` includes uncached per-batch `MiniLM` encoding across all 19 class strings.*
