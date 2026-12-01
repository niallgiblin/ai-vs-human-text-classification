# Stylometry vs. Semantics: AI vs. Human Text Classification & Prevalence Estimation

A leakage-safe applied ML benchmark over **89,095 academic abstracts** comparing five text-representation families — sparse `TF-IDF`, fold-safe `Word2Vec`, fold-safe `Doc2Vec`, frozen `SBERT`, and fold-safe fine-tuned `DistilBERT` — plus stacking and voting ensembles across **28 model configurations**.

Beyond binary classification, the study treats unlabeled-set prevalence estimation as a **probability calibration and label-shift problem**, combining post-hoc sigmoid calibration, SHAP error analysis, McNemar's test, bootstrap confidence intervals, and the Saerens–Latinne–Decaestecker (SLD) EM algorithm.

*Originally completed as an individual project for UCD COMP47990 (Machine Learning with Python).*

---

## Key Finding: Why Frozen Semantic Embeddings Lose to TF-IDF

On this task, the signal separating AI-generated from human-written abstracts is **stylometric and lexical, not semantic**:

- **AI-associated markers** (positive LR weights): formulaic, self-promotional vocabulary (*`within`*, *`involves`*, *`crucial`*, *`innovative`*, *`enhancing`*, *`ensuring`*, *`effectively`*, *`notable`*).
- **Human-associated markers** (negative LR weights): first-person pronouns and natural connectives (*`we`* `-30.56`, *`our`* `-13.94`, *`this paper`* `-10.77`, *`is`* `-9.22`, *`show`* `-9.13`, *`because`* `-6.43`). English stopwords were deliberately retained because function words carry the dominant class signal.

This produces a clear **three-tier ordering**:

> **Fine-tuned DistilBERT (`0.9213`) > Stacked / Sparse TF-IDF (`0.9103` / `0.9077`) > Fold-safe Word2Vec (`0.8675`) > Fold-safe Doc2Vec (`0.8194`) > Frozen SBERT (`0.7732`)**

Frozen `SBERT` (`all-mpnet-base-v2`, `all-MiniLM-L6-v2`) is trained with a contrastive objective to be **invariant to paraphrase-level wording** — which systematically strips out the stylistic cues carrying the AI/Human boundary. Scaling `SBERT` from 12,000 to all **71,276** development rows lifted macro-F1 by only **`+0.0022`** (`0.7732 → 0.7754`), whereas `TF-IDF + LR` jumped **`+0.0278`** (`0.9077 → 0.9355`), confirming a **representation mismatch**, not data scarcity. Allowing transformer weights to update (`distilbert-base-uncased`) recovers the signal and wins the matched-budget benchmark.

---

## Experimental Protocol

- **Dataset:** `100,561` raw labeled abstracts filtered to `>= 15` tokens → **`89,095` rows** (`65.38%` AI / `34.62%` Human; median ~24 words).
- **Splits:** Stratified **`71,276` development / `17,819` untouched holdout** split, plus two unlabeled 1,000-abstract test sets (`test_Abst_A.csv`, `test_Abst_B.csv`).
- **Matched-budget comparison (`n = 12,000`):** Shared 5-fold `StratifiedKFold` splits across all 28 configs so compute-intensive models (`Doc2Vec`, `SBERT`, fine-tuned `DistilBERT`) are evaluated apples-to-apples against sparse baselines.
- **Strict fold safety:** `Word2Vec` and `Doc2Vec` are trained from scratch inside each fold (no transductive leakage); `DistilBERT` is re-initialized per fold. A separate transductive `Doc2Vec` ablation (`0.8194 → 0.8612`) measures the unlabeled-context uplift explicitly rather than hiding it.
- **Two pre-declared objectives:** `macro_f1` for discrimination; calibrated `brier_score` for downstream prevalence estimation (also reporting `balanced_accuracy`, `roc_auc`, and 10-bin `ECE`).

---

## Results Summary

### 1. Matched-Budget 5-Fold Cross-Validation (`n = 12,000`, top row per family)

| Family | Best Configuration | Macro-F1 | ROC-AUC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| Fine-tuned Transformer | `distilbert-base-uncased` (~1.5 epochs / 900 steps per fold) | **0.9213** | 0.9818 | 0.0570 | 0.0469 |
| Hybrid / Ensemble | Stacked ensemble (`TF-IDF` + `Doc2Vec` + `SBERT` → meta-LR) | **0.9103** | 0.9739 | 0.0595 | 0.0169 |
| Sparse Lexical | `TF-IDF word (1,2) + LogisticRegression (C=4.0)` | **0.9077** | 0.9730 | 0.0674 | 0.0685 |
| Sparse (HP Search) | `RandomizedSearchCV` (22 iters, `min_df >= 2`, n-grams `(1,3)`) | **0.9072** | 0.9733 | 0.0608 | 0.0144 |
| Sparse (Calibrated SVM) | `TF-IDF word (1,2) + calibrated LinearSVC (C=0.5)` | **0.9061** | 0.9729 | 0.0610 | 0.0157 |
| Word2Vec (fold-safe) | Skip-gram `Word2Vec 200d` (mean-pooled) + `LogisticRegression` | **0.8675** | 0.9488 | 0.0881 | 0.0440 |
| Doc2Vec (fold-safe) | `Doc2Vec DBOW 200d` (35 epochs) + calibrated `LinearSVC` | **0.8194** | 0.9042 | 0.1274 | 0.0823 |
| Frozen SBERT | `all-mpnet-base-v2` (768d) + calibrated `LinearSVC (C=0.5)` | **0.7732** | 0.8607 | 0.1396 | 0.0209 |

*(Why fold-safe `Word2Vec` beat `Doc2Vec`: with ~9,600 short abstracts per fold and ~24 median tokens, PV-DBOW gets very few prediction events per document vector, whereas skip-gram accumulates gradient signal across every local context window in the corpus.)*

### 2. Untouched Holdout Evaluation (`n = 17,819`) & Calibration

`DistilBERT` was excluded from the deployment shortlist on operational grounds (model size, latency, reproducibility) rather than accuracy. Shortlisted models were fit on dev-fit and calibrated via post-hoc sigmoid calibration on dev-cal:

| Shortlisted Model | Macro-F1 | ROC-AUC | Raw Brier | Calibrated Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Stacked ensemble** (`TF-IDF` + `Doc2Vec` + `SBERT`) | **0.9412** | **0.9868** | **0.0404** | **0.0404** | 0.0069 |
| `TF-IDF word (1,2) + LogisticRegression (C=4.0)` | 0.9376 | 0.9865 | 0.0448 | 0.0415 | **0.0037** |
| `Doc2Vec DBOW 200d + calibrated LinearSVC` | 0.8647 | 0.9444 | 0.0912 | 0.0876 | 0.0085 |
| `SBERT all-mpnet-base-v2 + calibrated LinearSVC` | 0.7961 | 0.8864 | 0.1260 | 0.1260 | 0.0064 |

- **McNemar's test (stacked vs. sparse):** `126` stacked-right / sparse-wrong vs. `70` stacked-wrong / sparse-right (`chi² = 15.43`, `p = 8.55 × 10⁻⁵`).
- **Split deployment recommendation:** Use **sparse `TF-IDF + LR`** for simple, fast, interpretable hard classification (`+0.0036` macro-F1 gap does not justify ensemble overhead); use the **stacked ensemble** when calibrated probabilities drive downstream decisions (lowest Brier `0.0404` out of the box).

![Holdout reliability calibration curves](figures/calibration_curves.png)

![Holdout confusion matrices](figures/holdout_confusion_matrices.png)

### 3. Interpretability & Error Analysis

SHAP feature attribution confirms that errors arise on boundary stylometric cues (formulaic human prose or first-person AI prose) rather than topical blind spots. Holdout accuracy climbs steadily with abstract length (`0.9003` at 11–15 words → `0.9737` at 41+ words) and dips slightly on low type-token ratio (`< 0.80`: `0.9342`) where repetitive human writing mimics AI uniformity.

![SHAP summary plot for sparse TF-IDF logistic regression](figures/shap_summary.png)

![Deployment accuracy by word count and type-token ratio](figures/error_analysis_wc_ttr.png)

### 4. Unlabeled Prevalence Estimation & Prior-Shift Correction (SLD EM)

Because the training set is **65.38% AI** while the unlabeled test files are predominantly human, raw posteriors are pulled toward the source prior. Applying **Saerens–Latinne–Decaestecker (SLD) EM** under the label-shift assumption gives bracketing bounds:

| Test File (`n = 1,000`) | Raw Calibrated Mean P(AI) (95% CI) | SLD Prior-Shift Estimate (95% CI) | Practical Bracket |
| --- | ---: | ---: | --- |
| `test_Abst_A.csv` | `0.2027` (`[0.1823, 0.2231]`) | `0.1043` (`[0.0806, 0.1271]`) | **`[0.104, 0.203]`** |
| `test_Abst_B.csv` | `0.0461` (`[0.0388, 0.0535]`) | `0.0000` *(degenerate fixed point)* | **`[0.000, 0.046]`** |

On `test_Abst_B.csv`, posteriors are already concentrated near `0`, causing SLD to iterate to the zero-prior boundary — reported transparently as a lower bound rather than a literal `0%` claim. The defensible conclusion is that **`test_Abst_A.csv` is materially more AI-like than `test_Abst_B.csv`**, while pinning down exact absolute proportions would require labeled target samples (since SLD corrects label shift `p(y)` but not feature-level domain shift `p(x|y)`).

![Calibrated P(AI) distributions for unlabeled test sets A and B](figures/prevalence_dist.png)

---

## Repository Contents

- [`ai_vs_human_benchmark.ipynb`](ai_vs_human_benchmark.ipynb) — Full executed notebook with all code, tables, plots, SHAP waterfalls, and analysis preserved inline.
- `figures/` — Exported summary plots referenced above.
- `requirements.txt` — Python dependencies required to re-run the notebook.

### Dataset Note & Running Locally

The original UCD coursework CSV files (`ai_hum_text.csv`, `test_Abst_A.csv`, `test_Abst_B.csv`) are not redistributed in this repository. All notebook outputs and plots are saved inline so the full study can be read directly on GitHub.

To re-run on compatible data (`text`, `label` columns in `ai_hum_text.csv` and `text` column in `test_Abst_A.csv` / `test_Abst_B.csv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ai_vs_human_benchmark.ipynb
```
