# SHOW — SHAP-Optimized Wrapper Feature Selection for CAD Diagnosis

Reference implementation of **SHOW** (*SHAP Optimized Wrapper*), a two-stage hybrid
feature-selection method for coronary artery disease (CAD) diagnosis. SHOW first builds a
consensus feature ranking from an ensemble of SHAP explainers, then prunes that ranking with
an accuracy-guided sequential forward selection that is re-validated at every step.

The notebook reproduces all tables and figures of the paper on three public heart-disease
data sets with seven classifiers.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-yellowgreen)

---

## Method

```
Raw data ──► preprocessing (drop missing rows, encode categoricals, min-max scaling)

Stage 1 · SHAP ensemble ranking (filter stage)
    SHAP-XGBoost ─┐
    SHAP-RF      ─┼──► mean |SHAP value| per feature per model
    SHAP-SVM     ─┘         │
                            ├──► Feature Rank Table (FRT)
                            └──► Average Rank Table (ART) → ranked feature list r₁ … r_d

Stage 2 · Optimized sequential forward selection (wrapper stage)
    S ← ∅, best ← 0
    for rᵢ in ranked list:
        evaluate S ∪ {rᵢ}: grid search + stratified 10-fold CV
        if accuracy improves: S ← S ∪ {rᵢ}, best ← accuracy
    bias check: re-evaluate the selected set without the top-ranked feature

Output · minimal feature subset + tuned hyper-parameters + full metric set
```

**Key details**

| Component | Setting |
|---|---|
| SHAP explainers | `TreeExplainer` (XGBoost, Random Forest), `KernelExplainer` (SVM, k-means background) |
| Consensus ranking | Mean of the three per-model ranks, sorted ascending (ART) |
| Class imbalance | SMOTE inside every CV fold (never before splitting) |
| Validation | `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` |
| Model selection | Exhaustive `GridSearchCV`, best mean CV **accuracy** |
| Classifiers | XGBoost, Random Forest, SVM (RBF), Decision Tree, Logistic Regression, KNN, MLP |
| Metrics | Accuracy, precision, sensitivity (recall), specificity, F1-score, AUC |
| Anti-leakage | Scaling + SMOTE + classifier wrapped in a single `imblearn` pipeline |

The top-feature bias check guards against the forward-selection artefact where the
highest-ranked feature is kept only because it was evaluated first.

---

## Results

### Best configuration per data set (paper numbers)

| Data set | Predictors | Best baseline (all features) | Best SHOW subset | SHOW accuracy | Δ accuracy |
|---|---:|---|---:|---:|---:|
| Z-Alizadeh Sani | 54 | XGBoost — 93.30 % | 14 features | 93.79 % | +0.49 |
| Cleveland | 13 | XGBoost — 86.52 % | 5 features | 86.52 % | ±0.00 |
| Statlog | 13 | XGBoost — 87.41 % | 5 features | 87.78 % | +0.37 |

### SHOW-selected subsets — `#features / accuracy (%)` per classifier

| Data set | XGBoost | RF | SVM | DT | LR | KNN | MLP |
|---|---|---|---|---|---|---|---|
| Z-Alizadeh Sani | 14 / 93.79 | 14 / 92.85 | 13 / 92.84 | 5 / 90.53 | 13 / 93.31 | 13 / 91.93 | 10 / 93.09 |
| Cleveland | 5 / 86.52 | 6 / 85.83 | 10 / 85.85 | 5 / 85.48 | 5 / 85.17 | 3 / 85.15 | 7 / 86.17 |
| Statlog | 5 / 87.78 | 4 / 86.67 | 3 / 85.93 | 3 / 86.67 | 7 / 86.30 | 4 / 85.93 | 6 / 86.67 |

SHOW typically retains **10–40 % of the original features** while matching or improving
accuracy, which also lowers training and inference time (reported per CV fold).

---

## Repository contents

| Path | Description |
|---|---|
| `SHOWAlgo4.ipynb` | End-to-end implementation (Colab-ready): ranking → selection → evaluation → export |
| `requirements.txt` | Python dependencies |
| `README.md` | This document |

---

## Data sets

The notebook expects local copies of three public data sets, matched by filename pattern:

| Data set | Expected filename | Source |
|---|---|---|
| Z-Alizadeh Sani | `Z-Alizadeh_sani_dataset.xlsx` (or `.csv`) | [UCI #411](https://archive.ics.uci.edu/dataset/411/extention+of+z+alizadeh+sani+dataset) |
| Cleveland | `cleveland_303_with_missing.csv` | [UCI #45](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| Statlog | `statlog.csv` | [UCI #145](https://archive.ics.uci.edu/dataset/145/statlog+heart) |

Requirements for the loaders:

- **Z-Alizadeh Sani** — needs a `Cath` column with values `CAD` / `Normal`. If you use the
  59-feature *extension* of the data set, drop the `LAD`, `LCX` and `RCA` columns first
  (see the note on the UCI page) so only `Cath` remains as the target.
- **Cleveland / Statlog** — CSVs must contain the 13 standard predictors plus a `target`
  column encoded as `0` (normal) and `1` (CAD).

The UCI files are **not committed** to this repository. Download them and place them next
to the notebook (or upload them when prompted in Colab).

---

## Running the notebook

### Google Colab (recommended)

1. Open `SHOWAlgo4.ipynb` in Colab.
2. Run **0 · Setup** to install dependencies.
3. Run **1 · Load the data files** and upload the three data sets when prompted.
4. Run the remaining cells top to bottom.

### Local

```bash
git clone https://github.com/atikzero/SHOW-algorithm.git
cd SHOW-algorithm
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab SHOWAlgo4.ipynb
```

A full run is computationally heavy: every forward-selection step performs a complete
grid search over a 10-fold CV. Results are checkpointed after each data set / classifier
so an interrupted run resumes where it stopped. For a quick smoke test set
`FAST_MODE = True` in the configuration cell (smaller grids, slightly lower scores).

### Configuration (`CONFIGURATION` cell)

| Flag | Default | Effect |
|---|---|---|
| `SEED` | `42` | Global random seed (splits, SMOTE, models) |
| `N_FOLDS` | `10` | Number of stratified CV folds |
| `N_JOBS` | `-1` | CPU cores used by grid search |
| `FAST_MODE` | `False` | Use reduced hyper-parameter grids |
| `USE_DRIVE` | `False` | Mount Google Drive and store checkpoints there |
| `VERBOSE` | `False` | Print every candidate evaluated during forward selection |

---

## Notebook map

| Section | Content | Paper artefacts |
|---|---|---|
| 0 · Setup | Dependencies, imports, configuration | — |
| 1 · Load data | File discovery and upload | — |
| 2 · Data preparation | Cleaning, encoding, summary | Table 3 |
| 3 · Classifiers & grids | Models, grids, metrics, CV pipeline | Eq. 7–11 |
| 4 · Stage 1 — SHAP ranking | SHAP values, importance, FRT/ART | Fig. 2, 5, 6 · Tables 6–10 |
| 5 · Baseline — all features | 7 classifiers on every feature | Table 11 |
| 6 · Stage 2 — forward selection | SHOW algorithm and bias check | Fig. 4 · Algorithm 1 |
| 7 · SHOW results | Selected subsets, metrics, hyper-parameters | Tables 12–16 |
| 8 · ROC curves | All features vs SHOW subsets | Fig. 7 |
| 9 · Timing | Train / test time per fold | Fig. 8 |
| 10 · Comparison | Reproduced vs reported numbers | — |
| 11 · Export | All tables to a single Excel workbook | — |

---

## Outputs

Running the notebook writes to `SHOW_results/`:

- `*.pkl` — checkpoints for rankings, baselines and SHOW subsets
- `SHOW_results.xlsx` — workbook with sheets `Table3_datasets`, `ART_*`, `Table11_all_features`,
  `Table12_SHOW`, `Selected_*`, `Table16_hyperparams`, `Compare_with_paper`

These artefacts are regenerated by the notebook and are git-ignored.

---

## Notes & limitations

- Results are computed on a fixed seed and a fixed CV split; small fluctuations are expected
  on different library versions or hardware.
- SHAP-SVM uses `KernelExplainer` on a 10-point k-means background, which is approximate
  and slower than the tree explainers.
- The ranking stage uses a SMOTE-balanced copy of the data, while all reported metrics are
  produced by pipelines that resample **inside** the CV folds only.

---

## Citation

If you use this code, please cite the corresponding paper (details to be added) and the
data-set sources:

```bibtex
@misc{show_algorithm,
  title  = {SHOW: SHAP-Optimized Wrapper Feature Selection for CAD Diagnosis},
  author = {Atikur Rahman},
  year   = {2026},
  url    = {https://github.com/atikzero/SHOW-algorithm}
}
```

## License

No license has been added yet. Until one is chosen, the code is © the author and all
rights are reserved. Open an issue if you would like to reuse it.
