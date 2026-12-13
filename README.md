# E-Commerce Purchase Intention Classifier

An interactive data science and machine learning web application built with **Streamlit** that walks through a complete, leakage-free classification workflow on real e-commerce clickstream data to predict whether an online shopping session will end with a purchase (`Revenue`).

## Author & Links

- **Name:** Eren Kılıç
- **Student Number:** 0515240019
- **Course:** Programming for Data Science — Term Project
- **GitHub Repository:** https://github.com/erenkilic3/term-project
- **Live Streamlit App:** https://term-project-ebjcw8pkiysf77rpmj58vc.streamlit.app

---

## Problem Statement & Dataset

- **Dataset Name:** Online Shoppers Purchasing Intention Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (DOI: `10.24432/C5F88Q`)
- **Creators:** C. Okan Sakar & Yomi Kastro (2018)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size:** 12,330 rows × 18 columns (0 missing values)

### Why This Problem Matters Today
Online retailers spend heavily to acquire website traffic, yet typical e-commerce conversion rates remain relatively low. Predicting purchase intention from live browsing behavior helps e-commerce teams, digital marketers, and UX designers understand what separates buyers from casual browsers and deliver timely, targeted interventions (such as live support or conversion nudges) without giving unnecessary discounts to already-committed buyers.

### Unit of Observation, Target, and Predictors
- **Each row** represents a single, unique user session on an e-commerce website over a one-year period.
- **Target variable:** `Revenue` (`True` = session ended with a purchase [15.47%]; `False` = no purchase [84.53%]).
- **17 Predictive variables:**
  - **10 Numeric:** `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
  - **7 Categorical:** `Month`, `VisitorType`, `Weekend`, and integer-coded nominal IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`)

---

## Application Workflow (6 Tabs)

1. **Data Overview:** Problem motivation, dataset citation, shape, data types, summary statistics (`describe()`), and target class distribution.
2. **Data Visualization:** Interactive scatter plot, histogram, and box plot comparing numeric predictors across `Revenue` classes, each paired with an analytical explanation.
3. **Data Pre-processing:** Missing-value & duplicate audit (0 missing values), numeric correlation analysis + heatmap, `OneHotEncoder` before/after comparison, and scale check (`StandardScaler` before/after comparison with an explicit justification for not scaling Random Forest inputs) plus a data leakage prevention summary.
4. **Feature Importance & Selection:** Leakage-free training-set-only rankings using Random Forest feature importance (all 17 features), Pearson correlation with `Revenue` (numeric features), and Chi-squared independence tests (categorical features), plus an interactive Top-*k* vs. full feature set accuracy comparison.
5. **Classification Model:** Stratified train/test split and a leakage-free scikit-learn `Pipeline` (`ColumnTransformer` + `OneHotEncoder` + `RandomForestClassifier`) with test set accuracy, error rate (`1 - accuracy`), confusion matrix, and classification report displayed beside the model and in the sidebar.
6. **Make a Prediction:** Interactive session input form (plus realistic presets) that passes user input through the exact trained `Pipeline` and displays the predicted class, class probabilities, and test set accuracy/error rate side by side.

---

## Repository Structure

```text
term-project/
├── app.py                                 # Main Streamlit application
├── requirements.txt                       # Python dependencies
├── data/
│   └── online_shoppers_intention.csv      # UCI Online Shoppers dataset
└── README.md                              # Project documentation, references & AI statement
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/erenkilic3/term-project.git
   cd term-project
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # macOS / Linux
   # .venv\Scripts\activate       # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## References

1. Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q (https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
2. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893–6908.
3. Streamlit Documentation: https://docs.streamlit.io
4. scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `RandomForestClassifier`): https://scikit-learn.org/stable/
5. pandas, Matplotlib, Seaborn, and SciPy official documentation.

---

## AI Use Statement

In accordance with the course academic integrity guidelines:

- **AI Tools Used:** Google Gemini (Antigravity coding assistant) and Claude (Anthropic, via Claude Code).
- **Parts Assisted:** Structuring the 6-tab Streamlit layout in `app.py`, writing clean scikit-learn `ColumnTransformer`/`Pipeline` code to ensure leakage-free pre-processing, drafting visualization helper code, and formatting documentation in `README.md`.
- **Claude's Role:** Auditing the finished app against the project instructions, fixing a Tab 2 crash that occurred when the same variable was selected for both scatter-plot axes, and correcting the duplicate-row note in Tab 3 so it is computed from the data.
- **Verification & Ownership:** All dataset exploration metrics, pre-processing decisions (including the scale check and duplicate audit), feature importance rankings, and model evaluation metrics were verified by running the application locally against `data/online_shoppers_intention.csv`, testing every tab and prediction preset in the browser (including the fixed scatter plot after Claude's changes), and reviewing all code to ensure full understanding of every step.
