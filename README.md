# Movie Genre Classifier (Multi‑Label)

An end‑to‑end machine learning workflow to classify **movie plots into multiple genres** using multi‑label text classification. The project demonstrates data cleaning, EDA, TF‑IDF feature extraction, one‑vs‑rest modeling, and robust evaluation with micro/macro metrics.

## 🧰 Tech Stack
- Python (pandas, numpy, scikit‑learn, matplotlib, seaborn)
- Jupyter Notebook

## 📂 Repository Structure
```
.
├── Movie Genre Classifier with Multi-label Output.ipynb  # Main notebook (EDA → preprocessing → modeling → evaluation)
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── data/                                                # (optional) place raw data here or link in notebook
```

> If your dataset is external, add a short note or a download cell in the notebook showing how to fetch it.

## 🚀 Getting Started

### 1) Create and activate a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Launch the notebook
```bash
jupyter notebook "Movie Genre Classifier with Multi-label Output.ipynb"
```
or:
```bash
jupyter lab
```

## 🧪 What the Notebook Covers
- **EDA**: label cardinality/density, per‑genre counts, text length analysis
- **Preprocessing**: lowercasing, punctuation removal, stopwords, optional stemming/lemmatization
- **Features**: TF‑IDF or CountVectorizer with n‑grams
- **Models**: One‑Vs‑Rest with Logistic Regression / Linear SVM / Naive Bayes
- **Evaluation**: micro/macro precision/recall/F1, subset accuracy, hamming loss
- **Interpretability**: most informative features per genre (optional)

## 📊 Example Results (Replace with yours)
```
Metric         Micro-F1   Macro-F1   Hamming Loss
Baseline LR      0.78       0.74         0.11
Linear SVM       0.81       0.77         0.09
```

## 🔄 Reproducibility
- Fix `random_state` where applicable
- Keep dataset path configurable (e.g., `DATA_PATH` variable)
- Document preprocessing/modeling parameters in the notebook

## 📝 License
Released under the **MIT License** (see `LICENSE`).

## 🙌 Acknowledgements
Add dataset source link if applicable (e.g., Kaggle/IMDb/CMU or custom corpus).
