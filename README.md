# Project 04: First Machine Learning Classifier (Titanic Survival)

A supervised machine learning project using Scikit-Learn's `DecisionTreeClassifier` to predict passenger survival on the RMS Titanic, benchmarked against a majority-class baseline and analyzed for overfitting across tree depths `1` through `12`.

## Repository Structure

```text
titanic-ml-classifier/
├── notebooks/
│   └── titanic_classifier.ipynb       # Complete Jupyter/Colab ML pipeline & visualizations
├── src/
│   └── train_classifier.py            # Standalone Python script to train, evaluate & save plots
├── reports/
│   └── results_writeup.md             # Ready-to-submit write-up of results, confusion matrix & limitations
├── images/                            # Generated 150 DPI plots when running train_classifier.py
├── requirements.txt                   # Required Python dependencies
└── README.md                          # Project overview and setup instructions
```

## Problem Definition
> Predict whether a passenger survived from their ticket class (`pclass`), gender (`sex`), age (`age`), and fare (`fare`), where `survived` is the binary target (`0` or `1`) and the remaining columns are input features.

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the standalone classifier script (generates all charts & updates `reports/results_writeup.md`):**
   ```bash
   python src/train_classifier.py
   ```

3. **Or open the Jupyter / Google Colab Notebook:**
   ```bash
   jupyter notebook notebooks/titanic_classifier.ipynb
   ```
