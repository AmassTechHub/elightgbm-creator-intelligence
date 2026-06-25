# E-LightGBM: Creator Intelligence

An explainable machine-learning framework for **early (pre-publication) viral-content prediction** and **creator-performance intelligence** among Ghanaian digital content creators.

E-LightGBM is an engineered variant of LightGBM in which conventional feature selection is **replaced** by a SHAP-guided feature-optimization loop and feature weighting is **modified** using engagement-driven importance scores. The goal is to predict, *before a creator publishes*, whether a planned piece of content is likely to be **Viral**, **Moderate**, or **Low** performing — and to explain *which controllable factors* drive that prediction.

> **Status:** Research prototype / academic project (KNUST, Department of Computer Science). Experiments and primary data collection in progress. Results in this README marked `TBD` are placeholders until experiments are run.

---

## Table of Contents

- [Motivation](#motivation)
- [What makes this novel](#what-makes-this-novel)
- [The E-LightGBM engineering contribution](#the-e-lightgbm-engineering-contribution)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [How to reproduce](#how-to-reproduce)
- [Configuration](#configuration)
- [Results](#results)
- [Explainability outputs](#explainability-outputs)
- [Evaluation protocol](#evaluation-protocol)
- [Ethics and data protection](#ethics-and-data-protection)
- [Roadmap](#roadmap)
- [Citing this work](#citing-this-work)
- [License](#license)
- [Author and acknowledgements](#author-and-acknowledgements)

---

## Motivation

Thousands of creators publish daily on TikTok, YouTube, Instagram, Facebook and X, yet most have no reliable way to estimate how a piece of content will perform *before* investing time, mobile data and production cost into it. Existing tools (TubeBuddy, VidIQ, native analytics) are largely retrospective and SEO-oriented, and machine-learning popularity predictors are trained almost exclusively on Western or East-Asian datasets — so their findings cannot be assumed to transfer to Ghanaian and African creators.

This project develops a **localized, explainable** prediction system trained on a hybrid dataset (public creator-performance data + primary data from Ghanaian creators) that returns a calibrated virality class **and** a SHAP-based explanation of the controllable factors behind it.

---

## What makes this novel

This project does **not** claim that LightGBM, SHAP, or ML-based virality prediction are new in themselves — each is an active research area. The contribution is their specific **combination**:

1. A **SHAP-engineered LightGBM** framework (E-LightGBM).
2. A **pre-publication** virality-prediction framing (controllable features only; no post-publication leakage).
3. A **hybrid dataset** incorporating **primary data from Ghanaian digital content creators**.
4. **Explainable creator-intelligence** recommendations derived from SHAP.
5. A **localized creator-economy context** in Ghana (an under-researched geography).

---

## The E-LightGBM engineering contribution

E-LightGBM applies the **F/M/R/S** engineering framework to standard LightGBM:

| Operation | What changes | Why |
|-----------|--------------|-----|
| **Remove (R)** | Prune the lowest-impact features whose cumulative mean \|TreeSHAP\| contribution falls below a tuned threshold `tau`. | Reduces noise and redundancy among correlated creator features (likes/shares/saves co-move). |
| **Modify (M)** | Re-weight features using engagement-driven importance scores derived from SHAP attributions, folded into LightGBM via per-feature priors. | Lets high-signal, controllable creator features be preferentially used at split time. |
| **Replace (S)** | Replace one-shot filter/wrapper feature selection with an **iterative SHAP-guided feature-optimization loop** that re-fits, re-ranks, and re-prunes until validation macro-F1 stops improving. | Unifies feature selection and interpretability into a single, theoretically grounded mechanism (Marcílio & Eler, 2020). |

**Scientific control:** a *locked*, unmodified LightGBM baseline is built first on fixed splits/seed and never modified again. E-LightGBM is then built in a separate notebook on **identical** splits/seed and compared formally.

---

## Repository structure

```
elightgbm-creator-intelligence/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── config/
│   └── config.yaml            # seeds, paths, hyperparameter ranges
├── data/
│   ├── raw/                   # NOT committed — see Data section
│   ├── interim/               # cleaned, pre-merge
│   └── processed/             # final modelling tables
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_baseline_locked.ipynb        # Phase 1: locked baselines
│   ├── 03_elightgbm_engineering.ipynb  # Phase 2: SHAP-guided loop
│   └── 04_evaluation_and_shap.ipynb    # Phase 3: comparison + SHAP plots
├── src/
│   ├── data/
│   │   ├── load.py
│   │   ├── clean.py
│   │   └── make_dataset.py
│   ├── features/
│   │   ├── build_features.py
│   │   └── shap_feature_loop.py        # the Replace (S) operation
│   ├── models/
│   │   ├── baselines.py                # LightGBM (std), XGBoost, RandomForest
│   │   ├── elightgbm.py                # engineered model
│   │   └── train.py
│   ├── evaluation/
│   │   ├── metrics.py                  # Accuracy, Macro-F1, AUC-ROC, AUC-PR
│   │   ├── significance.py             # Wilcoxon signed-rank + delta
│   │   └── plots.py                    # ROC/PR, confusion matrix, SHAP, ablation
│   └── utils/
│       └── seed.py
├── results/
│   ├── figures/
│   ├── metrics/
│   └── comparison_table.csv
└── tests/
    └── test_smoke.py
```

---

## Installation

Requires **Python 3.11**.

```bash
# 1. Clone
git clone https://github.com/AmassTechHub/elightgbm-creator-intelligence.git
cd elightgbm-creator-intelligence

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Verify
python -c "import lightgbm, xgboost, shap, sklearn; print('environment OK')"
```

A minimal `requirements.txt`:

```
python==3.11
lightgbm==4.3.0
xgboost==2.0.3
scikit-learn==1.4.2
shap==0.45.0
optuna==3.6.1
pandas==2.2.2
numpy==1.26.4
matplotlib==3.8.4
seaborn==0.13.2
pyyaml==6.0.1
jupyter==1.0.0
```

> Pin versions to whatever you actually install, then freeze with `pip freeze > requirements.txt` so the environment is exactly reproducible.

---

## Data

This project uses a **hybrid** dataset:

| Source | Role | Notes |
|--------|------|-------|
| **Public** — YouTube Trending Video Dataset (Kaggle) | Baseline scale / pre-tuning | Current, non-banned engagement dataset. Confirm exact slug + URL before use. |
| **Primary** — Ghanaian creator survey + analytics export | Local contribution, fine-tuning, held-out evaluation | Collected under KNUST ethics clearance. **Not committed to this repo.** |

**Raw and primary data are intentionally not version-controlled** (see `.gitignore`). Primary data is anonymized at ingestion (handles → random IDs; key stored separately and offline).

### Target variable
Three classes — **Viral / Moderate / Low** — defined by platform-normalized engagement percentiles computed *within platform and follower band* to avoid scale bias.

### Leakage control
Post-publication interaction counts (likes, shares, saves, comments) are used **only to derive the label**, never as model inputs. The deployment model consumes only controllable, pre-publication features (hook quality, thumbnail quality, caption quality, duration, upload time, hashtags, topic, format).

---

## How to reproduce

The workflow follows three locked phases. **Run them in order.**

```bash
# Phase 0 — environment
jupyter notebook notebooks/00_environment_check.ipynb

# Phase 1 — build and LOCK baselines (LightGBM std, XGBoost, RandomForest)
python -m src.models.train --stage baseline --config config/config.yaml
#   → writes results/metrics/baseline_*.json  (never overwrite these)

# Phase 2 — build E-LightGBM via the SHAP-guided loop on IDENTICAL splits/seed
python -m src.models.train --stage elightgbm --config config/config.yaml

# Phase 3 — formal comparison, significance test, and plots
python -m src.evaluation.metrics --config config/config.yaml
python -m src.evaluation.significance --config config/config.yaml
python -m src.evaluation.plots --config config/config.yaml
```

All randomness is controlled by a single fixed seed (`SEED = 42`) set in `config/config.yaml` and applied to splitting, model init, and CV shuffling.

---

## Configuration

`config/config.yaml` centralizes everything needed for reproducibility:

```yaml
seed: 42
data:
  public_path: data/processed/public.parquet
  primary_path: data/processed/primary.parquet
  test_size: 0.15
  val_size: 0.15
  split: stratified
cv:
  folds: 5
  repeats: 3
imbalance:
  strategy: class_weight        # preferred over SMOTE; justified in the proposal
model:
  objective: multiclass
  num_class: 3
  early_stopping_rounds: 50
shap_loop:
  tau: 0.01                     # cumulative SHAP-contribution prune threshold
  max_iters: 10
  stop_metric: macro_f1
tuning:
  framework: optuna
  n_trials: 100
```

---

## Results

Mean ± SD over 5-fold stratified cross-validation (3 seeds). **Values are `TBD` until experiments are run** — replace with your real numbers.

| Metric | Baseline LightGBM | E-LightGBM | Δ | p-value | Sig. (p<0.05) | Better? |
|--------|-------------------|------------|---|---------|---------------|---------|
| Accuracy | TBD | TBD | TBD | TBD | TBD | TBD |
| Macro-F1 | TBD | TBD | TBD | TBD | TBD | TBD |
| AUC-ROC | TBD | TBD | TBD | TBD | TBD | TBD |
| AUC-PR | TBD | TBD | TBD | TBD | TBD | TBD |
| Training time (s) | TBD | TBD | TBD | — | — | ~ |

Significance is assessed with the **Wilcoxon signed-rank test** on per-fold paired scores; an improvement is claimed only when `p < 0.05`, with the effect-size delta reported.

---

## Explainability outputs

`notebooks/04_evaluation_and_shap.ipynb` and `src/evaluation/plots.py` produce:

- **SHAP summary (beeswarm)** — global feature importance.
- **SHAP waterfall / force** — local, per-prediction explanations (creator decision support).
- **Confusion matrix** (normalized).
- **ROC and PR curves** for all four models on one figure.
- **Ablation table** — removing each engineering operation (R, M, S) in turn to show its individual contribution.

---

## Evaluation protocol

- **Split:** stratified 70/15/15 train/val/test; held-out primary-data test set for the locally meaningful evaluation.
- **CV:** 5-fold stratified, repeated with 3 seeds for stability.
- **Imbalance:** class weights (justified by AUC-PR on validation rather than SMOTE).
- **Baselines (≥3):** standard LightGBM (control), XGBoost, Random Forest — identical splits/seed.
- **Significance:** Wilcoxon signed-rank + reported delta.

---

## Ethics and data protection

- Primary data is collected only **after** clearance from the relevant KNUST ethics body (CHRPE or the Humanities & Social Sciences route, as advised).
- Participation is voluntary with **written informed consent**; participants may withdraw.
- Identifiers are removed at ingestion; the re-identification key is stored separately and offline.
- Storage is encrypted with access limited to the researcher and supervisor.
- Compliant with Ghana's **Data Protection Act, 2012**.
- No raw or personally identifiable data is committed to this repository.

---

## Roadmap

- [ ] Finalize public dataset slug + license check
- [ ] Obtain ethics clearance; begin primary data collection
- [ ] Phase 1: lock baselines and save metrics
- [ ] Phase 2: implement and tune the SHAP-guided loop
- [ ] Phase 3: full evaluation, significance tests, ablation
- [ ] Reserve a **Zenodo DOI** on first tagged release
- [ ] Add a data-availability statement for the paper

---

## Citing this work

If you use this code or framework, please cite the accompanying proposal/paper (details to follow) and the foundational works:

- Ke, G., et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS 30.
- Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS 30.
- Marcílio, W. E., & Eler, D. M. (2020). *From explanations to feature selection: assessing SHAP values as feature selection mechanism.* SIBGRAPI. https://doi.org/10.1109/SIBGRAPI51738.2020.00053

A `CITATION.cff` file will be added alongside the Zenodo release.

---

## License

Released under the **MIT License** (see `LICENSE`). You may use a different license if your institution requires it.

---

## Author and acknowledgements

**Theophilus Amankwah** — BSc Computer Science, Kwame Nkrumah University of Science and Technology (KNUST), Kumasi, Ghana.
Supervisor: **Dr. Eric Opoku Osei**.

Project brand: **AmassTech Hub**.
