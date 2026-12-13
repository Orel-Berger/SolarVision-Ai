# SolarVision: Improving 6-Class Solar Panel Condition Classification Under Viewpoint Shift Using Diffusion-Generated Synthetic Data

**Course:** Generative AI (Midterm Progress Milestone)  
**Instructor:** Dr. Sasha Apartsin  
**Team:** Orel Berger, Roi Cohen, Ariel Azarya  

---

## Presentations & Milestone Deliverables

| Milestone | Slides (PDF) | Editable / Presentation Deck (PPTX) | Status |
| :--- | :--- | :--- | :---: |
| **Project Proposal** | [`proposal/SolarVision.pdf`](proposal/SolarVision.pdf) | [`proposal/SolarVision.pptx`](proposal/SolarVision.pptx) | Completed |
| **Midterm Progress Report** | [`midterm/midterm.pdf`](midterm/midterm.pdf) ([Speaker Script](midterm/SolarVision_Midterm_Hebrew_Speaker_Script.pdf)) | [`midterm/midterm.pptx`](midterm/midterm.pptx) | Completed |

---

## 1. Project Overview & Refined Research Question

Automated visual inspection of photovoltaic (PV) installations from standard RGB imagery enables low-cost maintenance without expensive thermal payloads. **SolarVision** classifies solar panel images into **6 operational conditions**:
`Clean`, `Dusty`, `Bird-drop`, `Electrical-damage`, `Physical-Damage`, and `Snow-Covered`.

### Evidence-Driven Scope Refinement (Proposal → Midterm)

During Phase 1 forensic data auditing of the two public Kaggle RGB archives (`2,459` raw image files), three empirical discoveries reshaped our study into a stronger, leakage-free experimental design:

1. **Eliminating 99% Test Leakage & Cross-Archive Overlap:** Exact (`MD5`) and perceptual (`dHash <= 3`) hashing revealed that the two public Kaggle repositories were heavily overlapping derivatives, and **`94/95` (`98.9%`) of the original Kaggle test split already appeared inside train/validation**. We unified and deduplicated all raw files into a strictly verified **788-image 24-bit RGB benchmark (`SolarVision_Dataset`)** with **0% cross-split overlap**.
2. **From Artificial Source Shift to Real Viewpoint Shift:** Because both raw archives shared identical base photographs, "Source A → Source B" evaluation was scientifically invalid. Instead, viewpoint labeling across all 788 unique images exposed a severe structural skew: localized faults are overwhelmingly photographed up close (`Electrical-damage: 96.6%`, `Physical-Damage: 77.9%`, `Bird-drop: 72.9%`), whereas true aerial/drone views account for only **`1.8%` (`14/788` images)**.
3. **Electrical-Damage RGB Feasibility Gate Passed:** Visible burn marks, scorching, and busbar discoloration achieved **`90.21% ± 2.29%` Macro F1** in our RGB baseline, confirming all 6 classes are visually separable in standard RGB.

> **Refined Research Question:**  
> *Can targeted SDXL augmentation outperform conventional geometric/photometric augmentation on real held-out RGB images and narrow the `-12.22%` Far/Wide viewpoint generalization gap?*

---

## 2. Forensic Data Hygiene & Dataset (`SolarVision_Dataset`)

### Two-Stage Deduplication Pipeline

| Pipeline Stage | Image Count | Action Performed |
| :--- | :---: | :--- |
| **1. Raw Archives** | `2,459` | Two public 6-class Kaggle RGB archives combined (`6` OS `desktop.ini` files removed) |
| **2. Exact Deduplication (`MD5`)** | `873` | Removed `1,586` byte-identical duplicate files |
| **3. Perceptual Deduplication (`dHash <= 3`)** | **`788`** | Merged `85` multi-resolution/recompressed visual twins (retaining highest-resolution parent) |
| **4. Format & Label Standardization** | **`788`** | Converted `17` RGBA files to 24-bit RGB `.jpg`; manually resolved `3` cross-class label conflicts (`#0065`, `#0078` → `Bird-drop`; `#0104/#0630` → `Physical-Damage`) |

![Forensic Deduplication Showcase](midterm/figures/fig1_deduplication_showcase.png)

### Stratified Zero-Leakage Split & Viewpoint Distribution

The 788 unique images are partitioned using joint stratification (`class_label × distance_label`, `seed=42`) into **`552` Train (`70%`) / `118` Validation (`15%`) / `118` Test (`15%`)**, verified with **`0` MD5 overlaps** and **`0` `dHash <= 3` pairs** across splits.

- **Close-up (`441` images, `56.0%`):** Single-panel macro or 1–3 panels filling the camera frame (`307` Train / `67` Val / `67` Test).
- **Far/Drone (`347` images, `44.0%`):** Combines wide-angle ground/rooftop multi-panel arrays (`333` images, `42.2%`) and true elevated aerial/UAV perspectives (`14` images, `1.8%` — `11` Train / `0` Val / `3` Test; merged for evaluation because `N=14` is too small for standalone statistical testing).

| Class | Train (`70%`) | Val (`15%`) | Test (`15%`) | Total Unique | Close-up | Far / Drone |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bird-drop** | 91 | 19 | 19 | **129** | 94 (72.9%) | 35 (27.1%) |
| **Clean** | 126 | 27 | 27 | **180** | 87 (48.3%) | 93 (51.7%) |
| **Dusty** | 124 | 27 | 27 | **178** | 73 (41.0%) | 105 (59.0%) |
| **Electrical-damage** | 61 | 13 | 13 | **87** | 84 (96.6%) | 3 (3.4%) |
| **Physical-Damage** | 48 | 10 | 10 | **68** | 53 (77.9%) | 15 (22.1%) |
| **Snow-Covered** | 102 | 22 | 22 | **146** | 50 (34.2%) | 96 (65.8%) |
| **Total** | **552** | **118** | **118** | **788** | **441 (56.0%)** | **347 (44.0%)** |

![Filtered Dataset Viewpoint Distribution](midterm/figures/fig2_filtered_788_viewpoint_distribution.png)

---

## 3. Controlled Baseline Experimental Setup (Phase 1)

All baseline and future synthetic-data experiments hold the classifier architecture, split, loss function, and evaluation protocol strictly fixed to isolate data-centric effects:

| Parameter | Value / Protocol |
| :--- | :--- |
| **Backbone & Pretrained Weights** | `MobileNetV2` (`IMAGENET1K_V2`), `Dropout(0.3)` classification head |
| **Input Resolution & Batch Size** | `224 × 224` RGB (ImageNet mean/std normalization), `batch_size = 32` |
| **Two-Stage Fine-Tuning (`AdamW`)** | **Stage 1:** `5` epochs frozen backbone (`lr_head = 1e-3`)<br>**Stage 2:** up to `25` epochs full fine-tuning (`lr_backbone = 1e-4`, `lr_head = 5e-4`, `weight_decay = 0.01`) |
| **Loss Function** | Inverse-frequency Class-Weighted Cross-Entropy (`label_smoothing = 0.05`) |
| **Checkpoint Selection** | Early Stopping (`patience = 8`) maximizing **Validation Macro F1** |
| **Statistical Protocol** | `3` fixed random seeds (`42`, `100`, `2026`); reported as `Mean ± Std` on held-out Test (`N = 118`) |
| **Exp 1 (`Real-Only Baseline`)** | Deterministic `224 × 224` resize + normalization only |
| **Exp 2 (`Conventional Aug`)** | `RandomResizedCrop(scale=(0.75, 1.0))`, `RandomHorizontalFlip`, `RandomRotation(±15°)`, `ColorJitter(0.2, 0.2, 0.2, 0.05)` |

---

## 4. Quantitative Results & Key Findings (Midterm)

### Overall Performance (`Mean ± Std` Across Seeds `42, 100, 2026`)

| Experiment | Val Macro F1 | Test Macro F1 (Primary) | Test Accuracy | Close-up F1 (`n=67`) | Far/Drone F1 (`n=51`) | Inference (`ms/img`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Real-Only Baseline** | `88.53% ± 1.32%` | **`90.04% ± 2.05%`** | **`91.24% ± 1.29%`** | **`93.53% ± 3.42%`** | **`81.31% ± 4.34%`** | `5.27` |
| **Exp 2: Conventional Aug** | `90.60% ± 1.70%` | `87.86% ± 1.23%` | `89.27% ± 1.29%` | `90.74% ± 1.99%` | `79.61% ± 6.31%` | `5.26` |

- **Why Conventional Augmentation Degraded Test Macro F1 (`-2.18%`):** `RandomResizedCrop` occasionally crops out small peripheral defects near panel edges, while `ColorJitter` distorts subtle brightness/color cues separating white snow glare, pale dust films, and specular sky reflections (`Snow-Covered` F1 dropped `-5.62%`).
- **Key Discovery — The `-12.22%` Viewpoint Generalization Gap:** In `Exp 1`, Macro F1 drops from **`93.53% ± 3.42%`** on `Close-up` (`n=67`) to **`81.31% ± 4.34%`** on `Far/Drone` (`n=51: 48 Far + 3 Aerial`). Distant `Bird-drop` collapses from **`91.9%` F1 (`92.9%` Recall)** up close to **`66.3%` F1 (`53.3%` Recall)** at wide/distant viewpoints as small droppings blur into `Dusty` after `224 × 224` downsampling.

### Per-Class Test Performance

| Class | Exp 1 Macro F1 | Exp 2 Macro F1 | Exp 1 Recall | Exp 2 Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Bird-drop** | `86.31% ± 2.02%` | `82.45% ± 4.42%` | `82.46%` | `75.44%` |
| **Clean** | `94.92% ± 1.20%` | `94.13% ± 3.87%` | `92.59%` | `97.53%` |
| **Dusty** | `91.25% ± 1.60%` | `91.12% ± 1.79%` | `96.30%` | `95.06%` |
| **Electrical-damage** | `90.21% ± 2.29%` | `89.44% ± 2.49%` | `94.87%` | `87.18%` |
| **Physical-Damage** | `81.53% ± 8.71%` | `79.59% ± 8.69%` | `83.33%` | `86.67%` |
| **Snow-Covered** | `96.05% ± 1.41%` | `90.43% ± 2.61%` | `92.42%` | `86.36%` |

![Close-up vs. Far/Drone Results Comparison](midterm/figures/fig3_closeup_vs_far_exp1_exp2.png)

### Visual Error Analysis on Held-Out Test Images

![Real Held-Out Test Misclassifications](midterm/figures/fig4_real_test_misclassifications.png)

---

## 5. Repository Structure

```text
SolarVision-Ai/
├── README.md                                     # Project overview, methodology, Phase 1 results & roadmap
│
├── proposal/                                     # Milestone 1: Initial Project Proposal deliverables
│   ├── SolarVision.pdf                           # Project Proposal presentation (PDF)
│   └── SolarVision.pptx                          # Project Proposal editable deck (PowerPoint)
│
└── midterm/                                      # Milestone 2: Midterm Progress Report deliverables
    ├── midterm.pdf                               # Final 13-slide Midterm Presentation (PDF)
    ├── midterm.pptx                              # Final 13-slide Midterm Presentation (PowerPoint)
    ├── SolarVision_Midterm_Hebrew_Speaker_Script.pdf # 13-page RTL Hebrew Zoom speaker script (PDF)
    └── figures/                                  # High-resolution analysis charts (fig1 - fig4)
        ├── fig1_deduplication_showcase.png
        ├── fig2_filtered_788_viewpoint_distribution.png
        ├── fig3_closeup_vs_far_exp1_exp2.png
        └── fig4_real_test_misclassifications.png
```

---

## 6. Reproducibility & Experimental Pipeline

### Option A: Local Setup

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/Orel-Berger/SolarVision-Ai.git
   cd SolarVision-Ai
   pip install -r requirements.txt
   ```
2. **(Optional) Rebuild `SolarVision_Dataset` from raw Kaggle archives:**  
   If starting from the two raw Kaggle `.zip` archives placed in the project root:
   ```powershell
   python SolarVision_Dataset/build_split_and_metadata.py
   powershell -ExecutionPolicy Bypass -File SolarVision_Dataset/export_images.ps1
   ```
3. **Run Phase 1 Baseline Experiments (`Exp 1` & `Exp 2`):**  
   Open `SolarVision_Phase1_Baselines_Kaggle.ipynb` (or `SolarVision_Phase1_Baselines.ipynb`) in Jupyter / VS Code — both notebooks automatically fall back to `./SolarVision_Dataset` when run locally.

### Option B: Kaggle Notebooks (`T4 GPU`, ~3 minutes total)

1. Upload `SolarVision_Dataset.zip` as a private/public Kaggle Dataset and attach it via **`+ Add Input`**.
2. Open `SolarVision_Phase1_Baselines_Kaggle.ipynb` on Kaggle.
3. In **Session options**, select **`Accelerator: GPU T4 x2`** (or `P100`) and **`Internet: ON`** (to download `MobileNet_V2_Weights.IMAGENET1K_V2`).
4. Click **`Run All`**. All per-seed predictions, confusion matrices, and JSON/CSV summaries are exported automatically.

---

## 7. Phase 2 & Phase 3 Roadmap (Weeks 9–13)

| Week | Milestone | Description |
| :---: | :--- | :--- |
| **Week 9** | **SDXL Pilot & QC Calibration** | Validate prompt templates and inpainting/img2img conditioning strictly from `train`-split parent images (`5–10` pilot samples per target subgroup). |
| **Week 10** | **Targeted Synthetic Generation + Strict QC Gate** | Generate `+25%` (`Exp 3`) and `+50%` (`Exp 4`) synthetic expansions targeting wide-angle/aerial perspectives and scarce localized fault classes (`Physical-Damage`, `Electrical-damage`, distant `Bird-drop`), filtered by human condition-fidelity review + `dHash` screening against `val`/`test`. |
| **Week 11** | **Controlled Phase 3 Training** | Train identical `MobileNetV2` pipelines (`Exp 3` & `Exp 4`) across the exact same 3 seeds (`42, 100, 2026`) and evaluate strictly on the real 118-image `test` split. |
| **Week 12** | **Statistical & Subgroup Evaluation** | Test whether SDXL augmentation narrows the `-12.22%` `Far/Drone` Macro F1 gap without degrading overall real-test Macro F1 (`90.04%` floor). |
| **Week 13** | **Final Packaging & Report** | Final presentation, ablation summary, and full repository reproducibility check. |

---

## 8. References

1. **Kumar et al. (2026)** — *SolNET: A Convolutional Neural Network for Dust Detection on Solar Panels* (`842` RGB images, binary `Clean` vs. `Dusty` classification).
2. **Hamdi et al. (2025)** — *Multi-Condition RGB Solar Panel Fault Classification Across CNN and Vision Transformer Backbones* (6-class RGB architectural comparison without generative augmentation or viewpoint stratification).
3. **Bello et al. (2024)** — *PVMD: Photovoltaic Module Defect Dataset* (`1,000` UAV thermal infrared images; highlights reliance on specialized thermal payloads in aerial PV datasets).
4. **Ijaz et al. (2026)** — *SolarFCD: Multi-Modal Solar Fault Classification Dataset* (documents widespread duplication and fragmentation across public RGB PV benchmarks).
