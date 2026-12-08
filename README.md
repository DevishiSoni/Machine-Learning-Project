# AvatarConnect: Cross-Lingual Emotion Classification (CSCI 3052U Group 23)

## 1. Project Summary

This project evaluates text-based emotion classification across four broad emotion groups (`positive`, `negative`, `ambiguous`, `neutral`) on GoEmotions and tests zero-shot English-to-French cross-lingual transfer. We compare four models: a majority-class benchmark, TF-IDF + Multinomial Naive Bayes, TF-IDF + Logistic Regression, and frozen LaBSE (`sentence-transformers/LaBSE`) + Logistic Regression. On the English test set (`n = 5,027`), `LaBSE + Logistic Regression` achieves the highest Macro-F1 of `0.6332` (`95% CI [0.618, 0.648]`) versus `0.5911` for `TF-IDF + Logistic Regression` and `0.4660` for `TF-IDF + Naive Bayes`, and on zero-shot French evaluation (`n = 503` paired comments) it retains `0.6168` Macro-F1 (a non-significant `0.0316` drop, `95% CI [-0.011, 0.078]`) while `TF-IDF + Logistic Regression` drops by `0.3881` to `0.2150`.

## 2. Environment Setup

- **Python version:** Python `3.13.16` (tested in Google Colab; `requirements.txt` supports Python 3.10–3.13)
- **OS / Hardware tested:**
  - Google Colab (Linux, NVIDIA GPU / CUDA `cu124`)
  - Local Windows / Linux (CPU fallback supported automatically)
- **Install command:**

```bash
pip install -r requirements.txt
```

> `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cu124` for CUDA 12.4 GPU acceleration on Windows/Linux and falls back to PyPI/CPU where CUDA wheels are not used.

## 3. Data Setup

- **English dataset:** [`google-research-datasets/go_emotions`](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Google GoEmotions; Demszky et al., 2020), released under the **CC BY 4.0** International License.
- **French paired dataset:** [`AnasAlokla/multilingual_go_emotions`](https://huggingface.co/datasets/AnasAlokla/multilingual_go_emotions) (publicly hosted on Hugging Face Hub), filtered to `language == "fr"` and paired with the English splits.
- **Download / preparation instructions:** No manual download, authentication token, or Google Drive mount is required. Running `Milestone_6.ipynb` automatically downloads both datasets from Hugging Face Hub, removes cross-split text leakage, maps the 28 fine-grained labels to the 4 emotion groups, and caches LaBSE embeddings and trained artifacts in `./cache/`.

## 4. Main Result Regeneration

- **Exact command (local CLI):**

```bash
jupyter nbconvert --to notebook --execute Milestone_6.ipynb --inplace
```

*(Alternatively, open [`Milestone_6.ipynb`](Milestone_6.ipynb) in JupyterLab, VS Code, or Google Colab and run **Run All**.)*

- **Fixed random seed:** `SEED = 42` (pinned globally for Python `random`, `numpy`, and `torch` / `torch.cuda`).
- **Expected runtime:**
  - **GPU (e.g., Colab T4):** ~5–10 minutes on first run (no `./cache/`); < 1 minute on subsequent runs (with `./cache/`).
  - **CPU:** 60+ minutes on first run (frozen LaBSE encoding); < 1 minute on subsequent runs (with `./cache/`).
- **Output file paths (`./outputs/`):**
  - Main results table: `./outputs/main_results_table.csv`
  - Main results figure: `./outputs/fig_main_results.png`
  - Additional tables & figures:
    - `./outputs/cross_lingual_results.csv` (zero-shot EN vs. FR paired evaluation)
    - `./outputs/paired_differences.csv` (paired bootstrap 95% CIs)
    - `./outputs/per_class_en_vs_fr.csv` (per-class EN vs. FR F1 for LaBSE + LogReg)
    - `./outputs/tuning_summary.csv` & `./outputs/experiment_log.csv` (hyperparameter tuning & 22-run log)
    - `./outputs/french_predictions.csv` & `./outputs/error_analysis_examples.csv`
    - `./outputs/fig_eda_overview.png`, `./outputs/fig_confusion_matrices.png`, `./outputs/fig_learning_curve.png`

## 5. Expected Output

After execution completes, `./outputs/main_results_table.csv` and `./outputs/cross_lingual_results.csv` should match the following metrics:

**English Test Set (`./outputs/main_results_table.csv`, `n = 5,027`):**

```text
Model,Tuned setting,Val macro-F1,Test macro-F1,Test 95% CI,Macro precision,Macro recall,Accuracy,Ambiguous F1,Fit time (s)
Naive benchmark (majority class),-,0.1397,0.1352,"[0.132, 0.139]",0.0926,0.25,0.3706,0.0,0.01
TF-IDF + Naive Bayes,{'alpha': 0.03},0.451,0.466,"[0.451, 0.482]",0.5883,0.4617,0.5673,0.1699,0.04
TF-IDF + Logistic Regression,{'C': 3},0.5841,0.5911,"[0.574, 0.608]",0.6293,0.5771,0.6539,0.3747,1.64
LaBSE + Logistic Regression,{'C': 3},0.6217,0.6332,"[0.618, 0.648]",0.6457,0.6244,0.6742,0.4972,2.08
```

**Zero-Shot English-to-French Evaluation (`./outputs/cross_lingual_results.csv`, `n = 503`):**

```text
Model,English macro-F1,French macro-F1,Drop (EN-FR),Drop 95% CI
LaBSE + Logistic Regression,0.6484,0.6168,0.0316,"[-0.011, 0.078]"
TF-IDF + Logistic Regression,0.6031,0.215,0.3881,"[0.333, 0.443]"
TF-IDF + Naive Bayes,0.4542,0.261,0.1932,"[0.138, 0.246]"
```

## Repository Structure

```text
.
├── Milestone_6.ipynb     # Single self-contained reproducible pipeline
├── README.md
├── requirements.txt      # Python dependencies for local / Colab execution
├── outputs/              # Generated CSV tables and PNG figures
├── milestone-2/          # Dataset selection, EDA, and preprocessing
├── milestone-3/          # Baseline models (Majority Class & TF-IDF + Naive Bayes)
└── milestone-5/          # Development notebooks, error samples, and figures
```
