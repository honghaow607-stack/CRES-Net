# CRES-Net

Official implementation of **CRES-Net: Cover-Referenced Evidence Learning for Low-Payload CNV-QIM Steganalysis** (ICASSP 2027).

Dataset link (VStego800K-based): [Google Drive](https://drive.google.com/drive/folders/152NGEbKxxzWfQhowh_6ufyHuXOznqisU)

---

## 1. Environment

- Python 3.10+
- PyTorch 2.x (CUDA)
- NumPy (`ablation_eval.py` requires only PyTorch + NumPy; ROC-AUC/EER/TPR@FPR/FPR@TPR are implemented in pure NumPy)
- pandas, scikit-learn (for legacy `CRES-Net.py` loader)

---

## 2. Dataset Split & Training Protocol

- **Mixed-rate training/validation pool (1-s CNV-QIM, 10%–40%):** 382,294 segments total (191,147 Cover + 191,147 Stego across 10%/20%/30%/40%: 45,875 / 49,698 / 45,874 / 49,700), split 80%/20% into **305,837 training** and **76,457 validation** segments with source-file separation.
- **Repeated runs:** $N = 3$ random seeds (`20260829`, `20261014`, `20261018`).
- **Validation grid for loss weights:** $\lambda_{\text{ref}} \in \{0.05, 0.10, 0.12, 0.20\}$ and $\lambda_{\text{ord}} \in \{0.05, 0.10, 0.20\}$, selecting $(\lambda_{\text{ref}}, \lambda_{\text{ord}}) = (0.12, 0.10)$.
- **Baseline reference:** DVSF is evaluated using its official repository ([PKQZPC/DVSF](https://github.com/PKQZPC/DVSF)) on identical splits.

---

## 3. Main Paper Results (Mean Accuracy %, 3 Seeds)

| Setting | Rate | CRES-Net (ours) | DVSF |
| :--- | :---: | :---: | :---: |
| 1-s | 10% | **82.80 ± 0.2** | 79.03 ± 0.1 |
| 1-s | 20% | **94.46 ± 0.1** | 91.75 ± 0.0 |
| 1-s | 30% | **97.38 ± 0.0** | 96.88 ± 0.0 |
| 1-s | 40% | 98.09 ± 0.2 | **98.72 ± 0.0** |
| 1-s | 50% | 98.11 ± 0.1 | **99.27 ± 0.0** |
| 0.1-s | 10% | **60.75** | 58.14 |
| 0.1-s | 20% | **68.62** | 66.02 |
| 0.1-s | 30% | **74.87** | 72.56 |
| 0.1-s | 40% | **79.42** | 78.09 |
| 0.1-s | 50% | 82.85 | **83.71** |

---

## 4. Additional Evaluation Results

All controlled comparisons below are evaluated on the exact same fixed split (`seed=20261018`) via `ablation_eval.py`.

### 4.1 Operating-Point Security Analysis (1-s CNV-QIM: CRES-Net vs. DVSF)

| Rate | Method | AUC (%) | EER (%) | TPR@1%FPR (%) | TPR@5%FPR (%) | TPR@10%FPR (%) | FPR@80%TPR (%) | FPR@90%TPR (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10%** | DVSF | 87.79 | 21.57 | 39.00 | 57.40 | 66.77 | 22.83 | 38.23 |
| **10%** | **CRES-Net** | **93.06** | **15.43** | **58.10** | **71.67** | **79.73** | **10.33** | **23.60** |
| **20%** | DVSF | 97.18 | 9.14 | 68.62 | 85.38 | 91.72 | 2.98 | 8.25 |
| **20%** | **CRES-Net** | **98.95** | **5.57** | **84.46** | **93.88** | **97.48** | **0.43** | **2.25** |
| **30%** | DVSF | 99.44 | 4.00 | 90.70 | 97.20 | 98.87 | 0.07 | 0.87 |
| **30%** | **CRES-Net** | **99.81** | **2.23** | **95.77** | **99.13** | **99.70** | **0.00** | **0.13** |
| **40%** | DVSF | 99.85 | 1.72 | 97.72 | 99.26 | 99.63 | 0.00 | 0.00 |
| **40%** | **CRES-Net** | **99.95** | **1.11** | **98.74** | **99.88** | **99.97** | **0.00** | **0.00** |
| **50%** | DVSF | 99.98 | 0.70 | 99.44 | 99.94 | 99.98 | 0.00 | 0.00 |
| **50%** | **CRES-Net** | **99.99** | **0.42** | **99.84** | **99.98** | **100.00** | **0.00** | **0.00** |

### 4.2 Mechanism-Isolating Ablations (1-s CNV-QIM, 10%–50%)

| Variant | Group | Params | Mean Acc 10–50% (%) ↑ | Mean FPR (%) ↓ | 10% AUC (%) ↑ | 10% EER (%) ↓ | 10% Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full CRES-Net** | Full | 259K | **94.23** | **3.19** | 93.06 | **15.43** | 82.27 |
| `z_only` (1-layer) | CRRC | 243K | 94.12 | 3.47 | 93.00 | 15.57 | 82.17 |
| `abs_r_only` (`\|r\|`) | CRRC | 255K | 93.53 | 3.81 | 92.17 | 16.80 | 80.87 |
| `r_z` (`[r, z]`) | CRRC | 257K | 93.95 | 3.78 | 92.97 | 15.47 | 81.87 |
| `static_ref` | CRRC | 247K | 94.06 | 4.17 | 92.58 | 15.80 | 82.65 |
| `wo_crrc` | CRRC | 259K | 93.81 | 3.89 | 92.43 | 16.23 | 81.92 |
| `wo_ordinal` | RASC | 259K | 94.05 | 3.42 | 92.99 | 15.73 | 82.15 |
| `crop_hard_label` | RASC | 259K | 94.05 | 4.48 | **93.08** | 15.77 | 83.07 |
| `wo_crop` | RASC | 259K | 93.14 | 4.69 | 91.42 | 17.37 | 80.75 |
| `wo_rasc` (Hard CE) | RASC | 259K | 93.12 | 4.64 | 91.29 | 17.50 | 80.60 |

*Note: Although `static_ref` and `crop_hard_label` show slightly higher single-threshold 10% accuracy due to looser thresholds, both incur substantially higher false-alarm rates (Mean FPR 4.17% / 4.48% vs. 3.19%), worse 10% EER (15.80% / 15.77% vs. 15.43%), and lower 10%–50% mean accuracy (94.06% / 94.05% vs. 94.23%).*

### 4.3 Cross-Method Generalization on PMS (4 Pitch Fields, 1-s, 10%–50%)

| Rate | DVSF (Acc / AUC / EER %) | `CRES-Net w/o CRRC` (Acc / AUC / EER %) | **CRES-Net (Acc / AUC / EER %)** |
| :---: | :---: | :---: | :---: |
| **10%** | 60.87 / 66.04 / 39.30 | 60.50 / 66.43 / 38.53 | **61.53 / 66.84 / 38.50** |
| **20%** | 68.98 / 77.20 / 31.08 | 70.32 / 78.26 / 29.91 | **70.42 / 78.84 / 29.38** |
| **30%** | 76.75 / 86.04 / 22.93 | 77.55 / 86.73 / 22.50 | **77.12 / 86.53 / 22.93** |
| **40%** | 82.22 / 91.72 / 16.89 | 83.11 / 92.03 / 16.46 | **82.98 / 91.93 / 16.95** |
| **50%** | 84.15 / 94.77 / 12.94 | 85.28 / 95.06 / 12.68 | **85.36 / 95.07 / 12.56** |
| **Mean (10–50%)** | 74.59 / 83.15 / 24.63 | 75.35 / 83.70 / 24.02 | **75.48 / 83.84 / 24.06** |

*Note: CRES-Net uses the exact CNV-QIM hyperparameters without retuning for PMS. At 10% PMS, Full CRES-Net improves over `w/o CRRC` by +1.03% Acc and +2.46% TPR@1%FPR (10.73% vs. 8.27%).*

### 4.4 Bidirectional Cross-Language Generalization (CNV-QIM, 1-s, Chinese ↔ English)

| Direction | Rate | DVSF (Acc / AUC / TPR@1%FPR %) | **CRES-Net (Acc / AUC / TPR@1%FPR %)** |
| :--- | :---: | :---: | :---: |
| **Chinese → English (`zh2en`)** | 10% | 73.61 / 84.81 / 27.91 | **78.18 / 88.28 / 42.17** |
| **Chinese → English (`zh2en`)** | 20% | 88.14 / 95.46 / 60.84 | **90.12 / 96.83 / 67.42** |
| **Chinese → English (`zh2en`)** | 30% | 93.90 / 98.66 / 81.80 | **94.52 / 99.12 / 85.37** |
| **Chinese → English (`zh2en`)** | 40% | 95.56 / 99.62 / 93.06 | **95.43 / 99.71 / 93.79** |
| **Chinese → English (`zh2en`)** | **Mean** | 87.80 | **89.56** |
| **English → Chinese (`en2zh`)** | 10% | 75.17 / 86.34 / 29.19 | **80.34 / 90.66 / 51.36** |
| **English → Chinese (`en2zh`)** | 20% | 90.33 / 96.49 / 64.26 | **92.76 / 98.15 / 78.80** |
| **English → Chinese (`en2zh`)** | 30% | 94.92 / 98.96 / 85.03 | **96.34 / 99.46 / 92.06** |
| **English → Chinese (`en2zh`)** | 40% | 96.19 / 99.80 / 94.94 | **97.29 / 99.91 / 97.88** |
| **English → Chinese (`en2zh`)** | **Mean** | 89.15 | **91.68** |

### 4.5 Hyperparameter Configuration & Validation Protocol

| Hyperparameter | Value / Range | Role & Selection Basis |
| :--- | :---: | :--- |
| Embedding dim $d$ | `24` | Per-field codeword embedding ($3d=72$ input to $\phi$, $4d=96$ input to $g_\theta$). |
| Hidden dim $H$ | `96` | Residual-encoder & temporal-block width (total model size: 259K params). |
| Attention temp $\tau$ | `0.70` | Sharpens frame-score attention $\alpha_t$ toward sparse Stego bursts. |
| Ordering margin $m$ | `0.10` | Enforces monotonic logit-difference separation across Cover and Stego rates. |
| Focal exponent $\gamma$ | `1.0` | Soft-target focal loss weighting for hard low-rate examples. |
| Crop ratio range | `0.1–1.0` ($p=0.5$) | Exposes detector to variable sparse spans; validated against `w/o Cropping` in Section 4.2. |
| Loss weights $(\lambda_{\text{ref}}, \lambda_{\text{ord}})$ | `(0.12, 0.10)` | Selected on validation grid $\lambda_{\text{ref}}\in\{0.05,0.10,0.12,0.20\}$, $\lambda_{\text{ord}}\in\{0.05,0.10,0.20\}$, then fixed across all seeds, rates, 0.1-s, cross-language, and PMS runs without per-dataset retuning. |

---

## 5. Usage

### Evaluate a trained checkpoint (`CRES-Net.py`)
```bash
python CRES-Net.py \
  --test-only \
  --checkpoint path/to/model_best.pth.tar \
  --test-steg path/to/Steg \
  --test-cover path/to/Cover \
  --test-rate 10
```

### Run mechanism-isolating ablations, cross-language, or PMS (`ablation_eval.py`)
```bash
# Mechanism-isolating ablations (full / z_only / abs_r_only / r_z / static_ref / wo_crrc / wo_ordinal / crop_hard_label / wo_crop / wo_rasc)
python ablation_eval.py \
  --data-npz path/to/qim_train_val.npz \
  --variant full \
  --seed 20261018 \
  --test-root path/to/model_test/er \
  --test-prefix CNV-QIM \
  --rates 0.1,0.2,0.3,0.4,0.5

# Cross-language generalization (zh2en or en2zh)
python ablation_eval.py \
  --data-npz path/to/qim_train_val.npz \
  --variant full \
  --lang-split zh2en \
  --seed 20261018

# Cross-method PMS (4 pitch fields)
python ablation_eval.py \
  --data-npz path/to/pms_train_val.npz \
  --variant full \
  --seed 20261018 \
  --test-root path/to/model_test/er \
  --test-prefix PMS \
  --rates 0.1,0.2,0.3,0.4,0.5
```

---

## 6. High-Resolution Architecture Figure (Fig. 1)

Enlarged vector versions of Fig. 1 (minimum label size $\ge 9.46$ pt at 178 mm full-page width) are provided in [`figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf) and [`figures/fig1_architecture.svg`](figures/fig1_architecture.svg).
