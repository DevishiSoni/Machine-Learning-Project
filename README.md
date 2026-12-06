# AvatarConnect: Cross-Lingual Emotion Classification - CSCI 3052U Group 23

Our project focuses on the **AvatarConnect - Multilingual 3D AI Avatars for Student Wellness** topic from the Lee Language Lab. We evaluate how accurately emotion classification models identify user emotions from text messages across four broad emotion groups (`positive`, `negative`, `ambiguous`, `neutral`) and how performance transfers zero-shot across languages (English vs. French cross-lingual evaluation).

## Reproducing Results (`Milestone-6.ipynb`)

[`Milestone-6.ipynb`](Milestone-6.ipynb) is a single, self-contained, reproducible notebook that downloads the public Hugging Face datasets directly (`google-research-datasets/go_emotions` and `AnasAlokla/multilingual_go_emotions`), pins `SEED = 42` globally, caches LaBSE embeddings and trained model artifacts in `./cache/`, and regenerates all Milestone 5 tables, figures, and error analyses in `./outputs/` in a single **Run All** execution.

### Option 1: Local Jupyter / CLI Execution

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Milestone-6.ipynb --inplace
```

Or open `Milestone-6.ipynb` in JupyterLab / VS Code and click **Run All**.

### Option 2: Google Colab

1. Upload or open `Milestone-6.ipynb` in Google Colab (no Google Drive mount or manual file uploads required).
2. *(Recommended for faster LaBSE embedding generation)* Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run **Runtime -> Run all**.

### Expected Runtime

| Environment | First Run (No `./cache/`) | Subsequent Runs (With `./cache/`) |
| --- | --- | --- |
| **GPU** (e.g., Colab T4) | ~5-10 minutes | < 1 minute |
| **CPU** | 60+ minutes (frozen LaBSE encoding) | < 1 minute |

> Note: `./cache/` (`*.npy` embeddings, `.joblib` artifacts) is git-ignored so large binaries are not committed; it is built automatically on the first run.

## Generated Outputs Mapping (`./outputs/`)

Running `Milestone-6.ipynb` generates all tables and figures in `./outputs/`, mapped below to the Milestone 5 report:

| Output File (`./outputs/`) | Milestone 5 Report Reference | Description |
| --- | --- | --- |
| `fig_eda_overview.png` | Milestone 2 / EDA Overview | 3-panel GoEmotions overview (examples by group, 28 emotion frequencies, word count boxplot) |
| `tuning_summary.csv` | **Table 1** (Section 4.2) | 6-value hyperparameter grid search summary & selected validation Macro-F1 |
| `main_results_table.csv` | **Table 2** (Section 4.3) | English test set (`n = 5,027`) Macro-F1, 95% bootstrap CI, precision, recall, accuracy, ambiguous F1, fit time |
| `fig_main_results.png` | **Figure 1.0** (Section 4.3) | English test Macro-F1 bar chart with 95% bootstrap confidence intervals |
| `paired_differences.csv` | **Table 3** (Section 4.4) | Paired bootstrap 95% CIs (`LogReg - NaiveBayes`, `LaBSE - LogReg`) |
| `fig_confusion_matrices.png` | **Figures 1.1–1.3** (Sections 4.3, 4.5) | 3-panel row-normalized confusion matrices for NB, TF-IDF LogReg, and LaBSE LogReg |
| `experiment_log.csv` | **Table 4** (Section 4.3) | Full 22-run experiment log (`E001`–`E018` tuning, `E019`–`E022` final evaluation) |
| `fig_learning_curve.png` | **Figure 1.4** (Section 4.6) | Sensitivity analysis across 10%–100% training fractions |
| `cross_lingual_results.csv` | **Table 5** (Section 4.6) | Zero-shot English-to-French paired evaluation (`n = 503`) with drop 95% CIs |
| `french_predictions.csv` | Section 4.6 / Error Analysis | Row-level EN & FR predictions across all 3 trained models on the `n = 503` paired comments |
| `per_class_en_vs_fr.csv` | **Table 6** (Section 4.6) | Per-class F1 comparison (`EN` vs. `FR` and `Change`) for `LaBSE + Logistic Regression` |
| `error_analysis_examples.csv` | Sections 4.5–4.7 | Representative `ambiguous -> neutral` English errors and EN-correct / FR-wrong transfer failures |

## Repository Structure

```text
.
├── .gitignore
├── Milestone-6.ipynb     # Single self-contained reproducible pipeline (Milestone 6)
├── README.md
├── requirements.txt      # Python dependencies for local / Colab execution
├── milestone-2/          # Dataset selection, EDA, visualization, and preprocessing
│   └── notebook.ipynb
├── milestone-3/          # Baseline models (Majority Class & TF-IDF + Multinomial Naive Bayes)
│   ├── milestone-3.ipynb
│   └── milestone_3.ipynb
└── milestone-5/          # Milestone 5 development notebooks, error samples, and figures
    ├── Notebook1_English_Pipeline.ipynb
    ├── Notebook2_French_CrossLingual.ipynb
    ├── milestone-5.ipynb
    ├── milestone-5_Matthew.ipynb
    ├── error_sample.csv
    ├── fig1_confusion_matrices.png
    └── fig2_learning_curve.png
```

## Milestone Overview

- **`Milestone 1`**: Project proposal, team contract, and initial planning documents.
- **`Milestone 2`**: [`milestone-2/notebook.ipynb`](milestone-2/notebook.ipynb) — Google GoEmotions dataset selection, exploratory data analysis, visualization, and text preprocessing.
- **`Milestone 3`**: [`milestone-3/milestone-3.ipynb`](milestone-3/milestone-3.ipynb) and [`milestone-3/milestone_3.ipynb`](milestone-3/milestone_3.ipynb) — Majority Class benchmark and TF-IDF + Multinomial Naive Bayes baseline evaluations.
- **`Milestone 4`**: Intermediate progress reports and hyperparameter exploration drafts.
- **`Milestone 5`**: English training/tuning pipeline ([`Notebook1_English_Pipeline.ipynb`](milestone-5/Notebook1_English_Pipeline.ipynb)), French cross-lingual evaluation ([`Notebook2_French_CrossLingual.ipynb`](milestone-5/Notebook2_French_CrossLingual.ipynb)), French Multilingual GoEmotions cleaning ([`milestone-5.ipynb`](milestone-5/milestone-5.ipynb)), teammate modeling notebook ([`milestone-5_Matthew.ipynb`](milestone-5/milestone-5_Matthew.ipynb)), error analysis sample ([`error_sample.csv`](milestone-5/error_sample.csv)), and figures ([`fig1_confusion_matrices.png`](milestone-5/fig1_confusion_matrices.png), [`fig2_learning_curve.png`](milestone-5/fig2_learning_curve.png)).
- **`Milestone 6`**: [`Milestone-6.ipynb`](Milestone-6.ipynb) — Consolidated, self-contained, reproducible pipeline regenerating all Milestone 5 results, tables, figures, and error analyses in a single execution.
