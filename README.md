# E-LightGBM: Creator Intelligence

**An engineered, SHAP-optimized LightGBM framework for pre-publication virality prediction among Ghanaian digital content creators.**

[![Status](https://img.shields.io/badge/status-research--in--progress-yellow)]()
[![Python](https://img.shields.io/badge/python-3.11-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![Ethics](https://img.shields.io/badge/ethics-CHRPE%20pending-orange)]()

> **TL;DR** — Most creator tools tell you how content performed *after* you publish. E-LightGBM tries to tell you *before* you publish — and explains exactly which production choices (hook, thumbnail, upload time, caption, etc.) are driving the prediction, using a LightGBM model whose feature set is engineered directly from SHAP attributions rather than picked by hand.

---

## Table of Contents

- [Overview](#overview)
- [Why This Exists](#why-this-exists)
- [What Makes This Different](#what-makes-this-different)
- [The E-LightGBM Engineering Loop](#the-e-lightgbm-engineering-loop)
- [Research Questions](#research-questions)
- [Dataset](#dataset)
- [Feature Dictionary](#feature-dictionary)
- [Methodology](#methodology)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Reproducing Results](#reproducing-results)
- [Evaluation & Metrics](#evaluation--metrics)
- [Roadmap](#roadmap)
- [Ethics & Data Governance](#ethics--data-governance)
- [Theoretical Framework](#theoretical-framework)
- [Related Work](#related-work)
- [Limitations](#limitations)
- [Citing This Work](#citing-this-work)
- [Research Team](#research-team)
- [License](#license)

---

## Overview

The creator economy has become a major source of digital income across short-form video platforms — TikTok, YouTube Shorts, Instagram Reels — but **virality is highly skewed**: only a small fraction of posts ever trend, and most creators invest time, mobile data, and production cost into content with uncertain returns.

**E-LightGBM** is a research project that builds a three-class classifier (`Viral` / `Moderate` / `Low`) to predict content performance **before publication**, using a LightGBM model whose feature selection and weighting are driven by an iterative SHAP-guided loop rather than conventional filter/wrapper feature selection.

The project is grounded in a hybrid dataset: a public creator-performance dataset for baseline scale, fused with primary, ethically-collected data from Ghanaian digital content creators — a population almost entirely absent from existing popularity-prediction literature.

| | |
|---|---|
| **Research sector** | Digital Media & Creator Economy |
| **Core model** | E-LightGBM (engineered LightGBM + SHAP) |
| **Baselines** | Standard LightGBM, XGBoost, Random Forest |
| **Task** | 3-class pre-publication virality classification |
| **Explainability** | TreeSHAP (global + local) |
| **Geography** | Ghana / sub-Saharan Africa |
| **Institution** | Kwame Nkrumah University of Science and Technology (KNUST) |

---

## Why This Exists

Existing creator tools — TubeBuddy, VidIQ, and native platform analytics — are **retrospective and SEO-oriented**: they surface historical metrics, keyword volumes, and tag suggestions *after* a post goes live. They don't give a calibrated, pre-publication probability of virality, and they don't explain which controllable choices would move that probability.

Where machine-learning popularity predictors do exist in the literature, they are trained almost exclusively on **Western, English-language, or East-Asian** datasets, and typically report a single accuracy figure with no per-feature or per-creator explanation. For an individual creator deciding whether to hit "publish," an unexplained label is of little practical use — and a model trained on TikTok trends in Los Angeles or Seoul may simply not transfer to Kumasi.

No existing study combines all of the following:

1. A LightGBM variant whose feature set is **engineered by SHAP attributions**, not just explained by them after the fact.
2. A **pre-publication** virality-prediction framing (rather than post-hoc reporting).
3. **Primary, ethically-collected data from Ghanaian creators.**

That combination is the gap this project addresses.

---

## What Makes This Different

| Existing approach | E-LightGBM |
|---|---|
| SHAP used post-hoc to *explain* a fixed model | SHAP used to *engineer* the model itself — remove, reweight, and re-select features |
| Single accuracy/F1 number reported | Global + local SHAP explanations tied to every prediction |
| Trained on Western/East-Asian platform data | Hybrid dataset including primary Ghanaian creator data |
| Retrospective analytics (after publish) | Pre-publication prediction (before publish) |
| One-shot feature selection | Iterative SHAP-guided re-fit / re-rank / re-prune loop |

---

## The E-LightGBM Engineering Loop

The core methodological contribution is a three-operation loop applied on top of standard LightGBM:

```
┌─────────────────────────────────────────────────────────────────┐
│                      E-LightGBM Engineering Loop                 │
│                                                                   │
│   [R] REMOVE                                                     │
│   Rank all candidate features by mean |TreeSHAP| value on the   │
│   training folds. Prune features whose cumulative SHAP          │
│   contribution falls below a tuned threshold τ.                  │
│                          │                                       │
│                          ▼                                       │
│   [M] MODIFY                                                     │
│   Derive engagement-driven importance scores from SHAP           │
│   attributions and fold them into LightGBM via per-feature       │
│   weighting / monotonicity priors, so high-signal creator         │
│   features are preferred at split time.                          │
│                          │                                       │
│                          ▼                                       │
│   [S] REPLACE                                                    │
│   Replace one-shot filter/wrapper feature selection with an      │
│   iterative loop: re-fit → re-rank by SHAP → re-prune, until      │
│   validation macro-F1 stops improving.                           │
│                          │                                       │
│                          └──── repeat until convergence ─────┐   │
│                                                                │   │
└────────────────────────────────────────────────────────────┘
```

**Why this operation, specifically:** creator-performance features are correlated and partly redundant (likes, shares, and saves co-move). Naive inclusion inflates variance and harms calibration on imbalanced data. SHAP gives a theoretically grounded, model-consistent signal of each feature's marginal contribution — prior work (Marcílio & Eler, 2020) shows SHAP-driven selection can outperform conventional selectors. Using it to drive both removal *and* weighting targets this dataset's specific pathology, rather than chasing a generic performance bump. As a side effect, the loop produces exactly the explanations the project's third research question needs — engineering and interpretability are unified rather than bolted together.

---

## Research Questions

| | Question |
|---|---|
| **RQ1** | Can a SHAP-guided, engagement-weighted LightGBM variant (E-LightGBM) accurately classify content virality *before* publication on a hybrid Ghanaian-creator dataset? |
| **RQ2** | Does E-LightGBM achieve a statistically significant improvement over standard LightGBM, XGBoost, and Random Forest on identical data splits — and by what effect size? |
| **RQ3** | Which controllable content features most strongly drive predicted virality for Ghanaian creators, per global and local SHAP explanations? |

These map onto three objectives: **(1)** build and evaluate E-LightGBM, **(2)** benchmark it rigorously against locked baselines, and **(3)** turn the explanations into concrete creator decision-support guidance.

---

## Dataset

**Tier: Hybrid** — a public dataset for scale, fused with primary field data for local validity.

| Component | Description |
|---|---|
| **Public dataset** | YouTube Trending Video Dataset (Kaggle, maintained through 2023–2024) — used for baseline scale and pre-tuning. |
| **Primary dataset** | Survey + analytics export collected from Ghanaian creators (KNUST student creators, TikTokers, YouTubers, Instagram creators, social-media managers). |
| **Target variable** | Three classes — `Viral` / `Moderate` / `Low` — defined by platform-normalized engagement percentiles, computed *within* platform & follower band to avoid scale bias. |
| **Sample size** | Minimum ≈ 400 labelled records · Average ≈ 800 · Ideal ≥ 1,200 (≥ 60–100 distinct creators). Tree ensembles need hundreds of rows per class for stable SHAP estimates — below ~400, the minority class becomes unreliable. |
| **Fusion strategy** | Align both sources to a shared feature dictionary; train baseline on public data, then validate on primary data; report metrics on a held-out **primary-data test set** (the locally meaningful evaluation). |
| **Collection instrument** | Google Form (creator + content metadata) + structured analytics export template; ODK available for offline capture. |

> ⚠️ **Data availability:** primary creator data is collected under institutional ethics approval and is **not** publicly redistributed in raw form. Aggregated, anonymized derivatives and the full preprocessing pipeline are released for reproducibility — see [Ethics & Data Governance](#ethics--data-governance).

---

## Feature Dictionary

| Feature | Type | Definition |
|---|---|---|
| `hook_quality` | Float 0–1 | Rated strength of the opening 3s / first line (annotated) |
| `thumbnail_quality` | Float 0–1 | Rated thumbnail/cover clarity and appeal (annotated) |
| `caption_quality` | Float 0–1 | Caption informativeness / affect score (annotated) |
| `video_duration` | Int (sec) | Length of the content piece |
| `upload_hour` / `upload_day` | Categorical | Hour-of-day and day-of-week of posting |
| `hashtag_count` | Int | Number of hashtags used |
| `topic_category` | Categorical | Content theme (comedy, education, music, etc.) |
| `content_format` | Categorical | Short video / long video / image / carousel |
| `engagement_rate`, `CTR`, `watch_time`, `reach` | Float | Platform analytics — pre-publication-safe subset flagged for deployment |
| `likes`, `shares`, `saves`, `comments` | Int | Raw interaction counts — used **only** to derive the target label, never as model inputs |
| `performance_class` | Target | `Viral` / `Moderate` / `Low` (percentile-defined within platform & follower band) |

> **Leakage note:** post-hoc engagement counts (likes/shares/saves/comments) define the label and are therefore **excluded** from the pre-publication feature set. Only controllable, pre-publication features feed the deployment model — this is enforced in the preprocessing pipeline, not just stated in prose.

---

## Methodology

### Model selection & baselines

LightGBM is the engineering target because the task is tabular, feature-rich, moderately sized, and class-imbalanced — exactly the regime where leaf-wise gradient boosting with GOSS/EFB is fast and accurate, and where it has the strongest empirical record in popularity prediction. It also pairs naturally with **TreeSHAP** for exact, fast attributions, which the engineering loop depends on.

| # | Model | Role |
|---|---|---|
| 1 | **Standard LightGBM** | Scientific control (locked, un-engineered) |
| 2 | **XGBoost** | Boosting baseline |
| 3 | **Random Forest** | Ensemble baseline |
| — | **E-LightGBM** | Proposed engineered model |

All models train on **identical splits and seed**.

### Comparison protocol

1. **Phase 1 — Lock the baseline.** Build standard LightGBM on a fixed seed and saved splits. Metrics are stored and never recomputed.
2. **Phase 2 — Build E-LightGBM.** Train on the *identical* splits/seed in a separate pipeline.
3. **Phase 3 — Compare.** Evaluate all four models (E-LightGBM, LightGBM, XGBoost, RF) on Accuracy, Macro-F1, AUC-ROC, AUC-PR, and training/inference time over 5-fold stratified cross-validation.

### Statistical significance

**Wilcoxon Signed-Rank Test** on per-fold paired scores (fold results are not assumed normal), reporting the p-value and effect size (e.g., ΔAUC-PR). An improvement is only claimed if **p < 0.05**.

### Computing environment

- **Primary:** Kaggle Notebooks (30 free GPU-hrs/week, persistent datasets)
- **Backup:** Google Colab Pro
- LightGBM / XGBoost / RF train comfortably on CPU or modest GPU at this data scale — no large-scale fine-tuning required.
- Models and CV results are checkpointed after every fold so sessions can resume from saved artifacts.
- **Reproducibility seed:** `SEED = 42`, fixed across split, model initialization, and CV shuffling.

---

## Repository Structure

```
elightgbm-creator-intelligence/
├── data/
│   ├── raw/                  # Untouched source exports (public + primary; gitignored)
│   ├── interim/               # Cleaned, schema-aligned data
│   └── processed/             # Final modeling-ready features (train/val/test splits)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_lightgbm.ipynb     # Locked baseline — do not retrain after lock
│   ├── 04_baseline_xgboost_rf.ipynb
│   ├── 05_elightgbm_engineering.ipynb  # R/M/S loop + Optuna tuning
│   ├── 06_evaluation_significance.ipynb
│   └── 07_shap_explanations.ipynb
├── src/
│   ├── data/                  # Loading, cleaning, fusion, leakage-safe feature builder
│   ├── features/              # Feature dictionary + percentile-based label construction
│   ├── models/
│   │   ├── baseline.py         # Standard LightGBM / XGBoost / RF wrappers
│   │   └── elightgbm.py        # R/M/S engineering loop
│   ├── evaluation/             # Metrics, Wilcoxon test, ablations
│   └── explain/                # SHAP global/local utilities, plotting
├── models/                     # Saved model artifacts + CV fold metrics (locked baselines)
├── reports/
│   ├── figures/                # SHAP beeswarm, waterfall, confusion matrix, ROC/PR
│   └── tables/                 # Baseline-vs-engineered comparison, ablation tables
├── docs/
│   └── proposal/                # Full research proposal (this project's design document)
├── requirements.txt
├── environment.yml
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11
- `pip` or `conda`
- (Optional) Kaggle / Colab account for GPU notebooks

### Installation

```bash
git clone https://github.com/AmassTechHub/elightgbm-creator-intelligence.git
cd elightgbm-creator-intelligence

python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Core dependencies

| Package | Purpose |
|---|---|
| `lightgbm` | Core model + engineered variant |
| `xgboost` | Baseline |
| `scikit-learn` | Random Forest baseline, splits, metrics |
| `shap` | TreeSHAP attributions driving the R/M/S loop |
| `optuna` | Hyperparameter tuning |
| `pandas`, `numpy` | Data wrangling |
| `scipy` | Wilcoxon Signed-Rank significance test |
| `matplotlib`, `seaborn` | Visualizations |

Exact pinned versions live in [`requirements.txt`](./requirements.txt).

---

## Reproducing Results

```bash
# 1. Preprocess and fuse public + primary data
python -m src.data.build_dataset --config configs/dataset.yaml

# 2. Build & lock the baselines (run once — do not re-run after locking)
python -m src.models.baseline --model lightgbm --lock
python -m src.models.baseline --model xgboost
python -m src.models.baseline --model random_forest

# 3. Train E-LightGBM via the SHAP-guided R/M/S loop
python -m src.models.elightgbm --tune --trials 100

# 4. Run evaluation, significance testing, and ablations
python -m src.evaluation.compare --models all --test wilcoxon

# 5. Generate SHAP explanations and figures
python -m src.explain.generate_report --model elightgbm
```

All commands respect `SEED=42` by default; override with `--seed` only for sensitivity analysis, never for the headline comparison.

---

## Evaluation & Metrics

| Metric | Role |
|---|---|
| **Macro-F1** | Primary metric (class-imbalance-aware) |
| **AUC-PR** | Required for imbalanced classification |
| **AUC-ROC** | Secondary discrimination metric |
| Accuracy, Precision, Recall | Supplementary |
| Training / inference time | Efficiency comparison |
| Wilcoxon p-value + ΔAUC-PR | Statistical significance of improvement |

**Planned visualizations:**

1. SHAP summary beeswarm (global feature importance)
2. SHAP waterfall plots (local, per-prediction explanations)
3. Normalized confusion matrix
4. ROC and PR curves for all four models on one figure
5. Baseline-vs-engineered comparison table
6. Ablation table — removing each of R, M, S in turn

---

## Roadmap

- [x] Novelty search and gap confirmation (Google Scholar, June 2026)
- [x] Research design, objectives, and methodology finalized
- [ ] CHRPE ethics submission and approval
- [ ] Literature synthesis table finalized with verified DOIs
- [ ] Primary data collection (post-approval)
- [ ] Public dataset acquisition and cleaning
- [ ] Baseline models built and **locked**
- [ ] E-LightGBM engineering loop implemented + Optuna tuning
- [ ] Full evaluation: 5-fold CV, Wilcoxon test, ablations
- [ ] Manuscript draft in target-journal style
- [ ] Supervisor review, Turnitin / AI-detection check
- [ ] Submission to target journal + Zenodo release

See [`docs/proposal/`](./docs/proposal/) for the full timeline with week-by-week windows.

---

## Ethics & Data Governance

This project collects **new data from human participants** (creators) and therefore requires institutional ethics clearance *before* any collection begins.

| Item | Status / Plan |
|---|---|
| **Ethics body** | KNUST Committee on Human Research, Publications and Ethics (CHRPE) |
| **Application status** | In progress — submitted before data collection |
| **Data type** | Creator-provided content metadata + self-reported analytics; no special-category data |
| **Consent** | Written informed consent via the collection form; participation voluntary, withdrawal permitted at any time |
| **Anonymisation** | Handles/names replaced with random IDs at ingestion; the key is stored separately; only aggregate results are published |
| **Storage & access** | Encrypted cloud storage, access limited to researcher + supervisor; raw key-file kept offline |
| **Cross-border data** | Governed by Ghana's Data Protection Act, 2012; GDPR applies only if EU participants are included (not currently planned) |

> *"This study was approved by the KNUST CHRPE, Reference No. \_\_\_\_. Informed consent was obtained from all participants."* — final ethics statement to be inserted upon approval.

---

## Theoretical Framework

The project is grounded in **Uses & Gratifications Theory (UGT)**, which explains why audiences engage with and share content — to satisfy informational, social, and affective needs. UGT maps directly onto the measurable features used here:

- **Gratification** → `hook_quality`, `topic_category`
- **Social transmission** → `engagement_rate`, `shares`, `saves`
- **Attention** → `watch_time`, `click-through rate`

Within UGT, the emotion-and-arousal mechanism of social transmission (Berger & Milkman, 2012) is the specific sub-mechanism motivating the inclusion of high-arousal content cues as candidate predictors — directly informing which features the SHAP-guided loop is expected to retain.

---

## Related Work

| Citation | Relevance |
|---|---|
| Ke et al. (2017) — *LightGBM* | Seminal model; standard LightGBM baseline |
| Lundberg & Lee (2017) — *SHAP* | Seminal XAI method underpinning the engineering loop |
| Chen & Guestrin (2016) — *XGBoost* | Boosting baseline |
| Breiman (2001) — *Random Forests* | Ensemble baseline |
| Berger & Milkman (2012) — *What Makes Online Content Viral?* | Foundational theory of virality and arousal |
| He et al. (2019) — *Feature construction + LightGBM for SMP* | LightGBM for popularity; no explainable feature loop |
| Kang et al. (2019) — *CatBoost-based SMP framework* | Boosting + user features; Western/Asian data only |
| Hsu et al. (2023) — *Gradient boost tree network* | Feature-heavy boosting; post-hoc, not local XAI |
| Lai et al. (2020) — *HyFea, MM Grand Challenge 2020* | SOTA hybrid features; no creator decision support |
| Xu & Qian (2023) — *Cascade CNN for viral content* | Deep cascade model; heavy, low interpretability |
| Wu et al. (2025) — *Topic popularity on social media* | RF/XGBoost/LightGBM/CatBoost comparison; no African data |
| Marcílio & Eler (2020) — *SHAP as feature selection* | Methodological anchor for E-LightGBM's Replace step |
| Wang et al. (2024) — *SHAP vs. importance-based selection* | Recent comparison on imbalanced data |

Full APA-7 references with DOIs are in [`docs/proposal/`](./docs/proposal/).

**Synthesis in three lines:** gradient-boosted trees dominate this task and justify LightGBM as the engineering target; existing datasets are Western or East-Asian and don't include African creator data; and SHAP is used everywhere to *explain* models but nowhere (in this literature) to *build* them — which is exactly the gap E-LightGBM fills.

---

## Limitations

- **Sample size** constraints on the primary Ghanaian dataset may limit statistical power, especially for the minority "Viral" class.
- **Self-reported analytics** from creators carry potential measurement error relative to platform-verified exports.
- **Platform drift** — algorithm and ranking changes on TikTok/YouTube/Instagram can shift what "virality" looks like over time.
- **Single-country scope** — findings are not assumed to generalize beyond Ghana without a separate cross-country validation.

These are stated explicitly to pre-empt threats to internal, external, and construct validity, and will be revisited honestly once results are in.

---

## Citing This Work

A Zenodo DOI will be minted and linked here on the first tagged release, alongside a data-availability statement. Until then, please cite the repository directly:

```bibtex
@misc{amankwah2026elightgbm,
  author       = {Amankwah, Theophilus},
  title        = {E-LightGBM: An Engineered SHAP-Optimized LightGBM Framework
                  for Early Viral-Content Prediction and Creator Performance
                  Intelligence among Ghanaian Digital Content Creators},
  year         = {2026},
  institution  = {Kwame Nkrumah University of Science and Technology},
  howpublished = {\url{https://github.com/AmassTechHub/elightgbm-creator-intelligence}}
}
```

---

## Research Team

| Role | Name | Contribution |
|---|---|---|
| Lead Researcher | Theophilus Amankwah | Design, modelling, writing |
| Supervisor | Dr. Eric Opoku Osei | Oversight, review, approval |

**Institution:** Department of Computer Science, Kwame Nkrumah University of Science and Technology (KNUST), Kumasi, Ghana

**Contact:** amankwaahtheophilus@gmail.com

---

## License

This project is released under the [MIT License](./LICENSE) for code. Primary research data is governed separately under the ethics plan above and is **not** covered by this license — see [Ethics & Data Governance](#ethics--data-governance).

---

<p align="center">
  <sub>Built as part of an ML research proposal at KNUST · Digital Media & Creator Economy sector</sub>
</p>
