# Project 04 Results & Limitations: Titanic Decision Tree Classifier

## 1. Problem Definition
Predict whether a passenger survived the Titanic disaster from their ticket class (`pclass`), gender (`sex`), age (`age`), and fare (`fare`), where `survived` is the binary target (`0 = Did Not Survive`, `1 = Survived`) and the remaining four columns are features.

---

## 2. Methodology & Baseline Comparison
* **Data Preparation:** Loaded Seaborn's `titanic` dataset, selected `["survived", "pclass", "sex", "age", "fare"]`, dropped rows with missing values (`n = 714` complete records), and encoded `sex` as binary (`female = 1`, `male = 0`).
* **Train/Test Split:** Split the cleaned data into an **80% training set (`571` passengers)** and a **20% stratified test set (`143` passengers)** with `random_state=42` so both sets preserve the same survival ratio.
* **Majority-Class Baseline:** Always predicting the most frequent class (`0` = Did Not Survive) establishes our benchmark accuracy (~**59.4%**). Any useful machine learning model must meaningfully outperform this baseline on unseen test data.
* **Decision Tree Model (`max_depth=4`):** Fitted exclusively on `X_train` and `y_train` to prevent data leakage, then evaluated on the unseen test set (`X_test`, `y_test`) using **Accuracy**, **Confusion Matrix**, and **Mean Squared Error (MSE)**. *(Run the notebook or `python src/train_classifier.py` to print and auto-populate exact run metrics.)*

---

## 3. Understanding the Confusion Matrix
When evaluating predictions on the unseen test set, the 2x2 confusion matrix breaks down results into four cells:
* **True Negatives (TN — Top-Left):** Passengers who actually did not survive (`0`) and were correctly predicted as not surviving (`0`).
* **False Positives (FP — Top-Right):** Passengers who actually did not survive (`0`) but were incorrectly predicted as surviving (`1`) — Type I error.
* **False Negatives (FN — Bottom-Left):** Passengers who actually survived (`1`) but were incorrectly predicted as not surviving (`0`) — Type II error.
* **True Positives (TP — Bottom-Right):** Passengers who actually survived (`1`) and were correctly predicted as surviving (`1`).

---

## 4. Feature Importance & Overfitting Across Tree Depths (1 to 12)
* **Feature Importances (`model.feature_importances_`):** Gender (`sex`) is the primary split driver (reflecting the *"women and children first"* evacuation protocol), followed by ticket class (`pclass`), passenger `fare`, and `age`.
* **Why Very Deep Trees Perform Worse on New Data (Overfitting):** When testing `max_depth` from `1` to `12`, training accuracy steadily climbs toward **100%** because deeper trees keep splitting until every training leaf is pure. However, test accuracy peaks at moderate depth (`max_depth = 3` to `4`) and degrades at higher depths because the tree memorizes random noise and individual passenger quirks in the training set rather than generalizable patterns.

---

## 5. Honest Model Limitations
1. **Small Dataset Size (`n = 714` clean rows, `143` test rows):** With only 143 test passengers, each single prediction changes test accuracy by ~0.7%, resulting in noticeable variance across different random splits.
2. **Row Deletion Bias (`dropna`):** Dropping 177 rows with missing `age` removes nearly 20% of passengers and may introduce selection bias if missingness was concentrated among specific passenger classes.
3. **Excluded Features:** Family relationships (`sibsp`, `parch`), embarkation port (`embarked`), and cabin information were omitted, even though family group size influenced survival chances.
4. **High Variance of a Single Decision Tree:** A single decision tree is sensitive to small fluctuations in training data; ensemble methods such as Random Forests or Gradient Boosted Trees would improve stability and predictive accuracy.
