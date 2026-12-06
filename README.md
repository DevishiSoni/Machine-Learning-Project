# AvatarConnect: Cross-Lingual Emotion Classification - CSCI 3052U Group 23

Our project focuses on the **AvatarConnect - Multilingual 3D AI Avatars for Student Wellness** topic from the Lee Language Lab. We evaluate how accurately emotion classification models identify user emotions from text messages and how performance varies/deteriorates across languages (English vs. French cross-lingual evaluation).

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── milestone-2/          # Dataset selection, EDA, visualization, and preprocessing
│   └── notebook.ipynb
├── milestone-3/          # Baseline models (Majority Class & TF-IDF + Multinomial Naive Bayes)
│   ├── milestone-3.ipynb
│   └── milestone_3.ipynb
├── milestone-5/          # Final modeling, cross-lingual evaluation, and error analysis
│   ├── Notebook1_English_Pipeline.ipynb
│   ├── Notebook2_French_CrossLingual.ipynb
│   ├── milestone-5.ipynb
│   ├── milestone-5_Matthew.ipynb
│   ├── error_sample.csv
│   ├── fig1_confusion_matrices.png
│   └── fig2_learning_curve.png
└── milestone-6/          # Final reproducible pipeline and deliverables (placeholder)
    └── README.md
```

## Milestone Overview

- **`Milestone 1`**: Project proposal, team contract, and initial planning documents.
- **`Milestone 2`**: Contains [`notebook.ipynb`](milestone-2/notebook.ipynb), covering Google GoEmotions dataset selection, exploratory data analysis, visualization, and text preprocessing.
- **`Milestone 3`**: Contains [`milestone-3.ipynb`](milestone-3/milestone-3.ipynb) and [`milestone_3.ipynb`](milestone-3/milestone_3.ipynb), implementing the Naive Majority Class benchmark and TF-IDF + Multinomial Naive Bayes baseline evaluations.
- **`Milestone 4`**: Intermediate progress reports and hyperparameter exploration drafts.
- **`Milestone 5`**: Contains the Milestone 5 English training/tuning pipeline ([`Notebook1_English_Pipeline.ipynb`](milestone-5/Notebook1_English_Pipeline.ipynb)), French cross-lingual evaluation ([`Notebook2_French_CrossLingual.ipynb`](milestone-5/Notebook2_French_CrossLingual.ipynb)), French Multilingual GoEmotions cleaning ([`milestone-5.ipynb`](milestone-5/milestone-5.ipynb)), teammate modeling notebook ([`milestone-5_Matthew.ipynb`](milestone-5/milestone-5_Matthew.ipynb)), error analysis sample ([`error_sample.csv`](milestone-5/error_sample.csv)), and generated figures ([`fig1_confusion_matrices.png`](milestone-5/fig1_confusion_matrices.png), [`fig2_learning_curve.png`](milestone-5/fig2_learning_curve.png)).
- **`Milestone 6`**: The final reproducible pipeline and deliverables.