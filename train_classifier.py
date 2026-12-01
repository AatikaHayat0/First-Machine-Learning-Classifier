"""
Project 04: First Machine Learning Classifier (Titanic Survival Prediction)
Trains and evaluates a Decision Tree Classifier on the Titanic dataset, compares it
against a majority-class baseline, analyzes overfitting across tree depths 1..12,
saves diagnostic plots (150 DPI), and generates a clean results write-up.
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
)

# Prevent accidental $...$ math parsing in matplotlib labels
mpl.rcParams["text.parse_math"] = False


def main():
    os.makedirs("images", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    sns.set_theme(style="whitegrid", palette="colorblind")
    mpl.rcParams["text.parse_math"] = False

    # ---------------------------------------------------------
    # Step 1 & 2: Define Prediction & Prepare Data
    # ---------------------------------------------------------
    # Goal: Predict whether a passenger survived from their class, sex, age, and fare.
    # Target: survived (0 = Did Not Survive, 1 = Survived)
    # Features: pclass, sex, age, fare
    raw_df = sns.load_dataset("titanic")
    cols = ["survived", "pclass", "sex", "age", "fare"]
    df = raw_df[cols].dropna().copy()

    # Encode categorical 'sex' column into binary (female = 1, male = 0)
    df["sex"] = (df["sex"] == "female").astype(int)

    X = df.drop(columns=["survived"])
    y = df["survived"]

    print(f"Raw dataset rows: {len(raw_df)} | Clean rows after dropna(): {len(df)}")
    print("Feature columns:", list(X.columns))
    print(f"Overall survival rate: {y.mean():.2%}")

    # ---------------------------------------------------------
    # Step 3: Train / Test Split (80/20, Stratified)
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    # ---------------------------------------------------------
    # Step 4: Set a Majority-Class Baseline
    # ---------------------------------------------------------
    # Always predict the most common class observed in training data
    majority_class = int(y_train.mode()[0])
    baseline_preds = np.full(shape=len(y_test), fill_value=majority_class)
    baseline_acc = accuracy_score(y_test, baseline_preds)
    print(f"Baseline Accuracy (always predicting {majority_class}): {baseline_acc:.4f} ({baseline_acc:.1%})")

    # ---------------------------------------------------------
    # Step 5: Train Decision Tree Classifier (max_depth=4)
    # ---------------------------------------------------------
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    # ---------------------------------------------------------
    # Step 6: Evaluate on Unseen Test Set
    # ---------------------------------------------------------
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    test_acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_mse = mean_squared_error(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"Decision Tree Train Accuracy: {train_acc:.4f} ({train_acc:.1%})")
    print(f"Decision Tree Test Accuracy:  {test_acc:.4f} ({test_acc:.1%})")
    print(f"Lift over Baseline:           +{(test_acc - baseline_acc):.4f} (+{(test_acc - baseline_acc)*100:.1f} percentage points)")
    print(f"Test Probability MSE (Brier): {test_mse:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive (0)", "Survived (1)"]))

    # Feature Importances
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nFeature Importances:")
    print(importances.round(4))

    # Plot 1: Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted: No (0)", "Predicted: Yes (1)"],
        yticklabels=["Actual: No (0)", "Actual: Yes (1)"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix on Test Set (Accuracy = {test_acc:.1%})", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Actual Outcome", fontsize=10)
    ax.set_xlabel("Model Prediction", fontsize=10)
    plt.tight_layout()
    plt.savefig("images/1_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Plot 2: Feature Importances Bar Chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp_sorted = importances.sort_values(ascending=True)
    bars = ax.barh(imp_sorted.index, imp_sorted.values, color="#0072B2", height=0.55)
    ax.set_title("Feature Importance in Titanic Decision Tree (max_depth=4)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Gini Importance Score", fontsize=10)
    ax.set_xlim(0, max(imp_sorted.values) * 1.22)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.1%}", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("images/2_feature_importances.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------
    # Step 7: Test Tree Depth (1 to 12) & Overfitting Analysis
    # ---------------------------------------------------------
    depths = list(range(1, 13))
    train_scores = []
    test_scores = []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
        test_scores.append(accuracy_score(y_test, clf.predict(X_test)))

    best_depth = depths[int(np.argmax(test_scores))]
    best_test_acc = max(test_scores)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(depths, train_scores, marker="o", linewidth=2.2, color="#0072B2", label="Training Accuracy")
    ax.plot(depths, test_scores, marker="s", linewidth=2.2, color="#D55E00", label="Test Accuracy (Unseen Data)")
    ax.axhline(baseline_acc, color="gray", linestyle="--", linewidth=1.4, label=f"Baseline Accuracy ({baseline_acc:.1%})")
    ax.axvline(4, color="#009E73", linestyle=":", linewidth=1.5, label="Chosen Depth (max_depth=4)")
    ax.set_title("Overfitting Curve: Training Accuracy Rises While Test Accuracy Plateaus/Drops", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Maximum Tree Depth (max_depth)", fontsize=10)
    ax.set_ylabel("Accuracy Score", fontsize=10)
    ax.set_xticks(depths)
    ax.set_ylim(0.55, 1.02)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig("images/3_depth_overfitting_curve.png", dpi=150)
    plt.close(fig)

    # Plot 4: Visual Decision Tree Diagram
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        model,
        feature_names=list(X.columns),
        class_names=["Did Not Survive", "Survived"],
        filled=True,
        rounded=True,
        fontsize=8.5,
        ax=ax,
    )
    ax.set_title("Trained Decision Tree Structure (max_depth=4)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("images/4_decision_tree_diagram.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------
    # Step 8: Generate Auto-Populated Results Write-Up
    # ---------------------------------------------------------
    top_feat = importances.index[0]
    top_feat_val = importances.iloc[0]
    second_feat = importances.index[1]
    second_feat_val = importances.iloc[1]

    writeup = f"""# Project 04 Results & Limitations: Titanic Decision Tree Classifier

## 1. Problem Definition
Predict whether a passenger survived the Titanic disaster from their ticket class (`pclass`), gender (`sex`), age (`age`), and fare (`fare`), where `survived` is the binary target (`0 = No`, `1 = Yes`) and the remaining four columns are input features.

---

## 2. Model Performance vs. Baseline
* **Dataset Size:** `{len(df)}` complete passenger records after removing `{len(raw_df) - len(df)}` rows with missing values (`80%` train = `{len(X_train)}` rows, `20%` stratified test = `{len(X_test)}` rows).
* **Majority-Class Baseline Accuracy:** **{baseline_acc:.2%}** (achieved by always predicting class `{majority_class}` — Did Not Survive).
* **Decision Tree Test Accuracy (`max_depth=4`):** **{test_acc:.2%}** (Training Accuracy: **{train_acc:.2%}**).
* **Improvement Over Baseline:** **+{(test_acc - baseline_acc)*100:.1f} percentage points**, confirming that the tree learns meaningful survival patterns rather than guessing randomly.
* **Mean Squared Error (Predicted Probabilities):** **{test_mse:.4f}**.

---

## 3. Confusion Matrix Breakdown (Unseen Test Set, n = {len(X_test)})
| Cell | Count | Meaning |
| :--- | :---: | :--- |
| **True Negatives (TN)** | **{tn}** | Passengers who actually did not survive (`0`) and were correctly predicted as not surviving (`0`). |
| **False Positives (FP)** | **{fp}** | Passengers who actually did not survive (`0`) but were wrongly predicted as surviving (`1`) — Type I error. |
| **False Negatives (FN)** | **{fn}** | Passengers who actually survived (`1`) but were wrongly predicted as not surviving (`0`) — Type II error. |
| **True Positives (TP)** | **{tp}** | Passengers who actually survived (`1`) and were correctly predicted as surviving (`1`). |

---

## 4. Feature Importances & Overfitting Analysis
* **Most Important Features:** `{top_feat}` (**{top_feat_val:.1%}**) and `{second_feat}` (**{second_feat_val:.1%}**) account for the largest share of split decisions, followed by `{importances.index[2]}` (**{importances.iloc[2]:.1%}**) and `{importances.index[3]}` (**{importances.iloc[3]:.1%}**).
* **Overfitting Across Depths (1 to 12):** Training accuracy climbs steadily toward **100%** as `max_depth` increases, whereas test accuracy peaks around moderate depth (`max_depth={best_depth}` at **{best_test_acc:.2%}**) and declines at deeper levels. Very deep trees memorize noise and rare edge cases in the training data (high variance), causing worse generalization on unseen test passengers.

---

## 5. Honest Model Limitations
1. **Small Sample Size (`n = {len(df)}` total, `{len(X_test)}` test):** A test set of `{len(X_test)}` rows means every single misclassified passenger shifts accuracy by ~0.7%, making test metrics somewhat noisy.
2. **Missing Data Removal (`dropna`):** Dropping `{len(raw_df) - len(df)}` rows lacking `age` discards ~20% of the dataset and could introduce subtle selection bias if missing ages were not distributed randomly across ticket classes.
3. **Limited Feature Set:** Important behavioral and social variables—such as family size (`sibsp`, `parch`), cabin deck, and embarkation port—were excluded.
4. **Single Tree Instability:** A single Decision Tree is sensitive to small changes in training splits; ensemble methods like Random Forests or Gradient Boosted Trees typically achieve lower variance and better generalization.
"""
    with open("reports/results_writeup.md", "w", encoding="utf-8") as f:
        f.write(writeup)

    print("\nSaved all charts to images/ and updated reports/results_writeup.md successfully!")


if __name__ == "__main__":
    main()
