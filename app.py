import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# -----------------------------------------------------------------------------
# Page Configuration & Global Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Shoppers Purchase Intention Classifier",
    page_icon="🛒",
    layout="wide",
)

sns.set_theme(style="whitegrid", context="notebook")

DATA_PATH = "data/online_shoppers_intention.csv"
UCI_URL = (
    "https://archive.ics.uci.edu/dataset/468/"
    "online+shoppers+purchasing+intention+dataset"
)

NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_COLS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

# Integer-coded nominal IDs and boolean flag treated as categorical strings
STRING_CAST_CAT_COLS = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Weekend",
]

TARGET_COL = "Revenue"

MONTH_ORDER = [
    "Feb",
    "Mar",
    "May",
    "June",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

FEATURE_INFO = [
    ("Administrative", "Predictor (Numeric)", "Number of account/admin pages visited during the session."),
    ("Administrative_Duration", "Predictor (Numeric)", "Total time (seconds) spent on administrative pages."),
    ("Informational", "Predictor (Numeric)", "Number of informational pages (e.g., about/FAQ) visited."),
    ("Informational_Duration", "Predictor (Numeric)", "Total time (seconds) spent on informational pages."),
    ("ProductRelated", "Predictor (Numeric)", "Number of product-related pages visited during the session."),
    ("ProductRelated_Duration", "Predictor (Numeric)", "Total time (seconds) spent on product-related pages."),
    ("BounceRates", "Predictor (Numeric)", "Average Google Analytics bounce rate of pages visited (0.0 to 0.2)."),
    ("ExitRates", "Predictor (Numeric)", "Average Google Analytics exit rate of pages visited (0.0 to 0.2)."),
    ("PageValues", "Predictor (Numeric)", "Average value assigned to pages visited before completing a transaction."),
    ("SpecialDay", "Predictor (Numeric)", "Closeness of the visit date to a special day such as Valentine's or Mother's Day (0 to 1)."),
    ("Month", "Predictor (Categorical)", "Month of the year when the session occurred (10 months present in dataset)."),
    ("OperatingSystems", "Predictor (Categorical ID)", "Integer-coded operating system used by the visitor (8 categories)."),
    ("Browser", "Predictor (Categorical ID)", "Integer-coded web browser used by the visitor (13 categories)."),
    ("Region", "Predictor (Categorical ID)", "Integer-coded geographic region of the session (9 categories)."),
    ("TrafficType", "Predictor (Categorical ID)", "Integer-coded traffic source/referral channel (20 categories)."),
    ("VisitorType", "Predictor (Categorical)", "Visitor category: Returning_Visitor, New_Visitor, or Other."),
    ("Weekend", "Predictor (Categorical / Bool)", "Whether the session took place on a weekend (True / False)."),
    ("Revenue", "Target (Binary)", "Whether the session ended with a purchase transaction (True / False)."),
]

PRESET_SESSIONS = {
    "Typical Session (Dataset Median / Mode)": {
        "Administrative": 1,
        "Administrative_Duration": 7.5,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 18,
        "ProductRelated_Duration": 599.0,
        "BounceRates": 0.003,
        "ExitRates": 0.025,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
        "Month": "May",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "Returning_Visitor",
        "Weekend": "False",
    },
    "High-Intent Holiday Shopper": {
        "Administrative": 4,
        "Administrative_Duration": 140.0,
        "Informational": 1,
        "Informational_Duration": 45.0,
        "ProductRelated": 48,
        "ProductRelated_Duration": 1950.0,
        "BounceRates": 0.002,
        "ExitRates": 0.012,
        "PageValues": 35.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "New_Visitor",
        "Weekend": "True",
    },
    "Quick Single-Page Bounce": {
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 1,
        "ProductRelated_Duration": 0.0,
        "BounceRates": 0.200,
        "ExitRates": 0.200,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
        "Month": "Feb",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "1",
        "VisitorType": "Returning_Visitor",
        "Weekend": "False",
    },
}


# -----------------------------------------------------------------------------
# Cached Data Loading, Splitting & Modeling Helpers
# -----------------------------------------------------------------------------
@st.cache_data
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the Online Shoppers Purchasing Intention CSV dataset."""
    return pd.read_csv(path)


def prepare_features_and_target(df: pd.DataFrame):
    """Separate predictors and target; cast nominal integer/bool codes to string."""
    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    for col in STRING_CAST_CAT_COLS:
        X[col] = X[col].astype(str)
    y = df[TARGET_COL].astype(int)  # 0 = No Purchase, 1 = Purchase
    return X, y


@st.cache_data
def get_train_test_split(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """Create a stratified train/test split to preserve target class balance."""
    X, y = prepare_features_and_target(df)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_rf_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
) -> Pipeline:
    """
    Build a leakage-free scikit-learn Pipeline for Random Forest.
    - Numeric features pass through unscaled (tree splits are scale-invariant).
    - Categorical features are one-hot encoded inside the Pipeline (fit on train only).
    """
    transformers = []
    if numeric_features:
        transformers.append(("num", "passthrough", numeric_features))
    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


@st.cache_resource
def train_main_model(
    df: pd.DataFrame,
    test_size: float = 0.20,
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
):
    """Fit the leakage-free Random Forest pipeline on the training set and evaluate on test."""
    X_train, X_test, y_train, y_test = get_train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    model = build_rf_pipeline(
        NUMERIC_COLS,
        CATEGORICAL_COLS,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    error_rate = 1.0 - accuracy
    f1_purchase = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    report_df = pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Purchase (False)", "Purchase (True)"],
            output_dict=True,
        )
    ).T

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": accuracy,
        "error_rate": error_rate,
        "f1_purchase": f1_purchase,
        "roc_auc": roc_auc,
        "cm": cm,
        "report_df": report_df,
    }


@st.cache_data
def compute_training_feature_importance(
    df: pd.DataFrame,
    test_size: float = 0.20,
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
):
    """
    Compute feature importance strictly on the training set (no data leakage):
    1. Random Forest feature_importances_ aggregated back to the 17 original features.
    2. Pearson correlation with target Revenue for the 10 numeric predictors.
    3. Chi-squared independence test for the 7 categorical predictors.
    """
    res = train_main_model(df, test_size, n_estimators, max_depth, random_state)
    model = res["model"]
    X_train = res["X_train"]
    y_train = res["y_train"]

    # 1. Random Forest importance (aggregated across one-hot columns per original feature)
    ohe = model.named_steps["preprocessor"].named_transformers_["cat"]
    ohe_names = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
    all_encoded_names = NUMERIC_COLS + ohe_names
    raw_importances = model.named_steps["classifier"].feature_importances_

    encoded_df = pd.DataFrame(
        {"Encoded Feature": all_encoded_names, "Importance": raw_importances}
    )

    def map_to_original(enc_name: str) -> str:
        if enc_name in NUMERIC_COLS:
            return enc_name
        for cat_col in CATEGORICAL_COLS:
            if enc_name.startswith(f"{cat_col}_"):
                return cat_col
        return enc_name

    encoded_df["Feature"] = encoded_df["Encoded Feature"].apply(map_to_original)
    rf_agg = (
        encoded_df.groupby("Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_agg["Feature Type"] = rf_agg["Feature"].apply(
        lambda col: "Numeric" if col in NUMERIC_COLS else "Categorical"
    )
    rf_agg["Rank"] = rf_agg.index + 1
    rf_agg["Importance (%)"] = rf_agg["Importance"] * 100.0
    rf_agg = rf_agg[["Rank", "Feature", "Feature Type", "Importance", "Importance (%)"]]

    # 2. Correlation coefficient with target (numeric predictors on train set only)
    corr_series = X_train[NUMERIC_COLS].corrwith(y_train)
    corr_df = pd.DataFrame(
        {
            "Feature": corr_series.index,
            "Pearson r": corr_series.values,
            "Abs |r|": np.abs(corr_series.values),
        }
    ).sort_values("Abs |r|", ascending=False).reset_index(drop=True)
    corr_df["Rank"] = corr_df.index + 1
    corr_df = corr_df[["Rank", "Feature", "Pearson r", "Abs |r|"]]

    # 3. Chi-squared test of independence (categorical predictors on train set only)
    chi_rows = []
    for cat_col in CATEGORICAL_COLS:
        contingency = pd.crosstab(X_train[cat_col], y_train)
        stat, p_val, dof, _ = chi2_contingency(contingency)
        chi_rows.append(
            {
                "Feature": cat_col,
                "Chi-Squared Stat": stat,
                "p-value": p_val,
                "Degrees of Freedom": dof,
                "Significant (p < 0.05)": "Yes" if p_val < 0.05 else "No",
            }
        )
    chi_df = (
        pd.DataFrame(chi_rows)
        .sort_values("Chi-Squared Stat", ascending=False)
        .reset_index(drop=True)
    )
    chi_df["Rank"] = chi_df.index + 1
    chi_df = chi_df[
        [
            "Rank",
            "Feature",
            "Chi-Squared Stat",
            "p-value",
            "Degrees of Freedom",
            "Significant (p < 0.05)",
        ]
    ]

    return rf_agg, encoded_df.sort_values("Importance", ascending=False), corr_df, chi_df


@st.cache_data
def evaluate_top_k_features(
    df: pd.DataFrame,
    ranked_features: tuple[str, ...],
    k: int,
    test_size: float = 0.20,
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
):
    """Train and evaluate a leakage-free Random Forest using only the top-k features."""
    X_train, X_test, y_train, y_test = get_train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    selected = list(ranked_features[:k])
    sel_num = [c for c in selected if c in NUMERIC_COLS]
    sel_cat = [c for c in selected if c in CATEGORICAL_COLS]

    pipe = build_rf_pipeline(
        sel_num,
        sel_cat,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    pipe.fit(X_train[selected], y_train)
    preds = pipe.predict(X_test[selected])
    acc = accuracy_score(y_test, preds)
    return acc, 1.0 - acc, selected


# -----------------------------------------------------------------------------
# Load Data & Train Active Model
# -----------------------------------------------------------------------------
df = load_data()

# Sidebar: Model Configuration + Persistent Model Performance
with st.sidebar:
    st.title("🛒 Classifier Dashboard")
    st.caption("Online Shoppers Purchasing Intention")

    with st.expander("Model Settings", expanded=False):
        split_label = st.selectbox(
            "Train / Test Split",
            options=["80% Train / 20% Test", "70% Train / 30% Test"],
            index=0,
            help="Stratified split with fixed random_state=42.",
        )
        test_size = 0.20 if split_label.startswith("80%") else 0.30

        n_estimators = st.slider(
            "Number of Trees (n_estimators)",
            min_value=50,
            max_value=300,
            value=200,
            step=50,
        )
        depth_option = st.selectbox(
            "Max Tree Depth",
            options=["None (Full Depth)", "10", "15", "20"],
            index=0,
        )
        max_depth = None if depth_option.startswith("None") else int(depth_option)

model_results = train_main_model(
    df,
    test_size=test_size,
    n_estimators=n_estimators,
    max_depth=max_depth,
    random_state=42,
)
majority_baseline = (df[TARGET_COL] == False).mean()  # noqa: E712

with st.sidebar:
    st.divider()
    st.subheader("Model Performance (Test Set)")
    st.caption(
        f"**Random Forest** ({n_estimators} trees) | "
        f"{int((1 - test_size) * 100)}/{int(test_size * 100)} stratified split"
    )
    sb_col1, sb_col2 = st.columns(2)
    sb_col1.metric(
        "Accuracy",
        f"{model_results['accuracy'] * 100:.2f}%",
        delta=f"+{(model_results['accuracy'] - majority_baseline) * 100:.2f}% vs baseline",
    )
    sb_col2.metric(
        "Error Rate",
        f"{model_results['error_rate'] * 100:.2f}%",
        help="Error Rate = 1 - Accuracy on the held-out test set.",
    )
    st.caption(
        f"ROC-AUC: **{model_results['roc_auc']:.3f}** | "
        f"Purchase F1: **{model_results['f1_purchase']:.3f}**"
    )
    st.caption(
        f"Majority-class baseline: **{majority_baseline * 100:.2f}%** "
        "(always predicting No Purchase)."
    )
    st.divider()
    st.markdown(
        "**Data Leakage Check:** All pre-processing (`OneHotEncoder`) and "
        "feature importance scores are fitted strictly on the **training set** "
        "inside a scikit-learn `Pipeline`."
    )


# -----------------------------------------------------------------------------
# Main Header & Navigation Tabs
# -----------------------------------------------------------------------------
st.title("E-Commerce Purchase Intention Classifier")
st.markdown(
    "An interactive data science workflow analyzing **12,330 real online shopping sessions** "
    "to predict whether a visitor will complete a purchase (`Revenue`)."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance & Selection",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)


# =============================================================================
# TAB 1 — DATA OVERVIEW
# =============================================================================
with tab1:
    st.header("1. Data Overview & Problem Definition")

    st.subheader("Problem Statement & Why It Matters Today")
    st.markdown(
        f"""
        - **Dataset:** **Online Shoppers Purchasing Intention Dataset** — sourced from the
          [UCI Machine Learning Repository]({UCI_URL}) (Sakar et al., 2019).
        - **Why it matters today:** Global e-commerce traffic continues to grow, yet digital
          advertising and customer acquisition costs are higher than ever while typical website
          conversion rates remain low (often 2%–15%). Predicting in real time whether an active
          browsing session is likely to result in a purchase enables **e-commerce retailers,
          digital marketing teams, and UX designers** to make smarter decisions — for example,
          offering timely live chat assistance or targeted incentives to undecided visitors while
          avoiding unnecessary margin-eroding discounts for shoppers who are already ready to buy.
        - **What each row represents:** Each of the **{df.shape[0]:,} rows** represents a
          **single, unique user browsing session** recorded on an e-commerce site over a one-year
          period (every row belongs to a different visitor to avoid user-level or campaign bias).
        - **Target variable:** `Revenue` (`True` = session ended with a purchase transaction;
          `False` = session ended without a purchase).
        - **Predictive variables:** **17 session attributes** — 10 numeric behavioral & Google
          Analytics metrics (page counts, durations, bounce/exit rates, page values, special-day
          proximity) and 7 categorical session/technical attributes (`Month`, `VisitorType`,
          `Weekend`, and integer-coded IDs `OperatingSystems`, `Browser`, `Region`, `TrafficType`).
        """
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sessions (Rows)", f"{df.shape[0]:,}")
    m2.metric("Total Columns", f"{df.shape[1]}")
    m3.metric("Predictive Features", "17 (10 Num / 7 Cat)")
    m4.metric("Missing Values", f"{int(df.isnull().sum().sum())}")

    st.divider()
    st.subheader("Target Variable Distribution (`Revenue`)")
    t1_left, t1_right = st.columns([3, 2])

    target_counts = df[TARGET_COL].value_counts().reindex([False, True])
    target_pcts = (target_counts / len(df) * 100.0).round(2)

    with t1_left:
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = ["No Purchase (False)", "Purchase (True)"]
        colors = ["#64748B", "#0EA5E9"]
        bars = ax.bar(labels, target_counts.values, color=colors, width=0.52, edgecolor="white")
        ax.set_title("Class Distribution of Target Variable (Revenue)", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("Number of Sessions")
        ax.set_ylim(0, target_counts.max() * 1.18)
        for bar, count, pct in zip(bars, target_counts.values, target_pcts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 180,
                f"{count:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with t1_right:
        dist_table = pd.DataFrame(
            {
                "Class": labels,
                "Session Count": target_counts.values,
                "Share (%)": target_pcts.values,
            }
        )
        st.dataframe(dist_table, hide_index=True, width="stretch")
        st.markdown(
            """
            **Interpretation:** The dataset exhibits a realistic e-commerce **class imbalance**:
            **84.53%** of sessions end without a purchase (`False`), while **15.47%** convert into
            a completed transaction (`True`). Because of this imbalance, we use a **stratified**
            train/test split in Tab 5 and evaluate our classifier against the **84.53% majority-class
            baseline** alongside confusion matrix metrics.
            """
        )

    st.divider()
    st.subheader("Data Preview")
    preview_rows = st.slider("Number of rows to preview", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(preview_rows), width="stretch")

    st.subheader("Variable Dictionary, Data Types & Summary Statistics")
    sub_dict, sub_types, sub_num, sub_cat = st.tabs(
        [
            "Variable Descriptions",
            "Data Types & Unique Counts",
            "Numeric Summary (describe())",
            "Categorical Summary",
        ]
    )

    with sub_dict:
        dict_df = pd.DataFrame(FEATURE_INFO, columns=["Column", "Role & Type", "Description"])
        st.dataframe(dict_df, hide_index=True, width="stretch")

    with sub_types:
        dtype_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Raw Pandas dtype": df.dtypes.astype(str).values,
                "Modeled As": [
                    "Target (Binary)"
                    if c == TARGET_COL
                    else ("Numeric" if c in NUMERIC_COLS else "Categorical")
                    for c in df.columns
                ],
                "Non-Null Count": df.notnull().sum().values,
                "Missing": df.isnull().sum().values,
                "Unique Values": df.nunique().values,
            }
        )
        st.dataframe(dtype_df, hide_index=True, width="stretch")

    with sub_num:
        st.dataframe(df[NUMERIC_COLS].describe().T.round(4), width="stretch")

    with sub_cat:
        cat_summary = df[CATEGORICAL_COLS].astype(str).describe().T
        st.dataframe(cat_summary, width="stretch")


# =============================================================================
# TAB 2 — DATA VISUALIZATION
# =============================================================================
with tab2:
    st.header("2. Data Visualization")
    st.markdown(
        "Explore how session behavior differs between purchasing (`Revenue = True`) and "
        "non-purchasing (`Revenue = False`) visitors across three chart types: a **scatter plot**, "
        "a **histogram**, and a **box plot**. Use the dropdowns to inspect any numeric feature."
    )

    # --- Chart 1: Scatter Plot ---
    st.subheader("Chart 1: Scatter Plot — Two Numeric Variables Coloured by Revenue")
    sc_ctrl1, sc_ctrl2, sc_ctrl3 = st.columns([2, 2, 2])
    with sc_ctrl1:
        scatter_x = st.selectbox(
            "X-axis variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("ExitRates"),
            key="scatter_x",
        )
    with sc_ctrl2:
        # Exclude the X variable so the same column cannot be plotted on both axes
        # (selecting it twice would create a duplicate column and crash seaborn).
        y_options = [c for c in NUMERIC_COLS if c != scatter_x]
        if st.session_state.get("scatter_y") not in y_options:
            st.session_state["scatter_y"] = (
                "PageValues" if "PageValues" in y_options else y_options[0]
            )
        scatter_y = st.selectbox(
            "Y-axis variable",
            options=y_options,
            key="scatter_y",
        )
    with sc_ctrl3:
        clip_scatter = st.checkbox(
            "Zoom to 99th percentile (reduce extreme outlier stretch)",
            value=False,
            key="clip_scatter",
        )

    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        plot_df = df[[scatter_x, scatter_y, TARGET_COL]].copy()
        if clip_scatter:
            x_cap = plot_df[scatter_x].quantile(0.99)
            y_cap = plot_df[scatter_y].quantile(0.99)
            plot_df = plot_df[(plot_df[scatter_x] <= x_cap) & (plot_df[scatter_y] <= y_cap)]

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        plot_df["Outcome"] = plot_df[TARGET_COL].map({False: "No Purchase", True: "Purchase"})
        sns.scatterplot(
            data=plot_df,
            x=scatter_x,
            y=scatter_y,
            hue="Outcome",
            palette={"No Purchase": "#94A3B8", "Purchase": "#0284C7"},
            alpha=0.55,
            s=28,
            edgecolor="none",
            ax=ax,
        )
        ax.set_title(
            f"{scatter_y} vs. {scatter_x} by Purchase Outcome",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel(scatter_x)
        ax.set_ylabel(scatter_y)
        ax.legend(title="Revenue")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with sc_right:
        pair_corr = df[scatter_x].corr(df[scatter_y])
        x_med_f = df.loc[~df[TARGET_COL], scatter_x].median()
        x_med_t = df.loc[df[TARGET_COL], scatter_x].median()
        y_med_f = df.loc[~df[TARGET_COL], scatter_y].median()
        y_med_t = df.loc[df[TARGET_COL], scatter_y].median()

        st.markdown("#### What This Chart Shows & Means")
        if scatter_x == "ExitRates" and scatter_y == "PageValues":
            st.markdown(
                f"""
                This scatter plot compares each session's average **`ExitRates`** against its
                **`PageValues`**, coloured by whether a purchase occurred (`Revenue`).
                Purchasing sessions (`Blue`) cluster strongly in the **low-ExitRate, positive-PageValue**
                region (median `PageValues` = **{y_med_t:.2f}**, median `ExitRates` = **{x_med_t:.3f}**),
                whereas non-purchasing sessions (`Grey`) lie heavily along `PageValues = 0` and stretch
                up to the maximum `ExitRates` of `0.200`. Because the two classes occupy visibly distinct
                regions (with correlation `r = {pair_corr:.2f}`), combining these features provides strong
                non-linear separation for classification.
                """
            )
        else:
            st.markdown(
                f"""
                This scatter plot displays the relationship between **`{scatter_x}`** and
                **`{scatter_y}`** across all sessions, coloured by `Revenue` (overall Pearson `r = {pair_corr:.2f}`).
                For purchasing sessions, the medians are **{x_med_t:.3f}** (`{scatter_x}`) and
                **{y_med_t:.3f}** (`{scatter_y}`), compared to **{x_med_f:.3f}** and **{y_med_f:.3f}**
                for non-purchasing sessions. Notice where blue (`Purchase`) points separate from or overlap
                with grey (`No Purchase`) points — strong separation indicates high predictive value, while
                heavy overlap means additional features are needed to classify accurately.
                """
            )

    st.divider()

    # --- Chart 2: Histogram ---
    st.subheader("Chart 2: Histogram — Distribution of a Numeric Variable")
    h_ctrl1, h_ctrl2, h_ctrl3 = st.columns([2, 2, 2])
    with h_ctrl1:
        hist_col = st.selectbox(
            "Select numeric variable",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("PageValues"),
            key="hist_col",
        )
    with h_ctrl2:
        hist_split = st.radio(
            "Display mode",
            options=["Split by Revenue", "Overall Distribution"],
            horizontal=True,
            key="hist_split",
        )
    with h_ctrl3:
        hist_bins = st.slider("Number of bins", min_value=10, max_value=60, value=30, step=5)

    h_left, h_right = st.columns([3, 2])
    with h_left:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        if hist_split == "Split by Revenue":
            h_df = df[[hist_col, TARGET_COL]].copy()
            h_df["Outcome"] = h_df[TARGET_COL].map({False: "No Purchase", True: "Purchase"})
            sns.histplot(
                data=h_df,
                x=hist_col,
                hue="Outcome",
                bins=hist_bins,
                palette={"No Purchase": "#94A3B8", "Purchase": "#0284C7"},
                multiple="stack",
                ax=ax,
            )
            ax.set_title(
                f"Distribution of {hist_col} Stacked by Purchase Outcome",
                fontsize=12,
                fontweight="bold",
            )
        else:
            sns.histplot(df[hist_col], bins=hist_bins, color="#0EA5E9", edgecolor="white", ax=ax)
            ax.set_title(f"Overall Distribution of {hist_col}", fontsize=12, fontweight="bold")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Session Count")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with h_right:
        skew_val = df[hist_col].skew()
        zero_pct = (df[hist_col] == 0).mean() * 100.0
        mean_f = df.loc[~df[TARGET_COL], hist_col].mean()
        mean_t = df.loc[df[TARGET_COL], hist_col].mean()

        st.markdown("#### What This Chart Shows & Means")
        if hist_col == "PageValues":
            pos_buy_rate = df.loc[df["PageValues"] > 0, TARGET_COL].mean() * 100.0
            zero_buy_rate = df.loc[df["PageValues"] == 0, TARGET_COL].mean() * 100.0
            st.markdown(
                f"""
                This histogram shows the frequency distribution of **`PageValues`** across all sessions.
                It is heavily **right-skewed** (skewness = **{skew_val:.2f}**) and zero-inflated:
                **{zero_pct:.1f}%** of sessions have `PageValues = 0`, where the purchase rate is only
                **{zero_buy_rate:.1f}%**. As soon as `PageValues > 0`, the purchase rate jumps to
                **{pos_buy_rate:.1f}%** (mean **{mean_t:.2f}** for buyers vs **{mean_f:.2f}** for non-buyers),
                making `PageValues` the single strongest signal for the classifier while also confirming
                that tree-based splits handle this skewness naturally.
                """
            )
        else:
            st.markdown(
                f"""
                This histogram displays how **`{hist_col}`** is distributed across the 12,330 sessions.
                The distribution has a skewness of **{skew_val:.2f}** (**{zero_pct:.1f}%** exact zeros),
                with an average of **{mean_t:.3f}** for purchasing sessions versus **{mean_f:.3f}** for
                non-purchasing sessions. Strong right-skewness and long tails are typical in web clickstream
                behavior and suggest that models robust to skewed distributions (such as Random Forest) are
                well suited to this classification problem.
                """
            )

    st.divider()

    # --- Chart 3: Box Plot Across Target Classes ---
    st.subheader("Chart 3: Box Plot — Comparing a Numeric Variable Across Target Classes")
    b_ctrl1, b_ctrl2 = st.columns([2, 3])
    with b_ctrl1:
        box_col = st.selectbox(
            "Select numeric variable to compare across Revenue",
            options=NUMERIC_COLS,
            index=NUMERIC_COLS.index("ExitRates"),
            key="box_col",
        )
    with b_ctrl2:
        hide_fliers = st.checkbox(
            "Hide extreme outlier dots to zoom in on boxes (IQR)",
            value=False,
            key="hide_fliers",
        )

    b_left, b_right = st.columns([3, 2])
    with b_left:
        b_df = df[[box_col, TARGET_COL]].copy()
        b_df["Outcome"] = b_df[TARGET_COL].map({False: "No Purchase", True: "Purchase"})
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        sns.boxplot(
            data=b_df,
            x="Outcome",
            y=box_col,
            order=["No Purchase", "Purchase"],
            hue="Outcome",
            palette={"No Purchase": "#94A3B8", "Purchase": "#0284C7"},
            legend=False,
            showfliers=not hide_fliers,
            width=0.45,
            ax=ax,
        )
        ax.set_title(
            f"{box_col} Across Purchase Outcomes (Revenue)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Session Outcome (Revenue)")
        ax.set_ylabel(box_col)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with b_right:
        q1_f, med_f, q3_f = df.loc[~df[TARGET_COL], box_col].quantile([0.25, 0.50, 0.75])
        q1_t, med_t, q3_t = df.loc[df[TARGET_COL], box_col].quantile([0.25, 0.50, 0.75])

        st.markdown("#### What This Chart Shows & Means")
        if box_col == "ExitRates":
            st.markdown(
                f"""
                This box plot compares **`ExitRates`** between non-purchasing and purchasing sessions.
                Purchasing sessions have a clearly lower median (**{med_t:.4f}**, IQR: {q1_t:.4f}–{q3_t:.4f})
                and a much tighter spread than non-purchasing sessions (median **{med_f:.4f}**,
                IQR: {q1_f:.4f}–{q3_f:.4f}), which also exhibit many high-exit-rate outliers reaching `0.200`.
                This makes intuitive sense: visitors who stay engaged across deeper funnel pages instead of
                exiting early are far more likely to finish checkout, giving the model a reliable negative indicator.
                """
            )
        else:
            st.markdown(
                f"""
                This box plot compares the median, interquartile range (IQR), and outlier spread of
                **`{box_col}`** across the two target classes. Purchasing sessions show a median of
                **{med_t:.3f}** (IQR: {q1_t:.3f}–{q3_t:.3f}), compared to **{med_f:.3f}**
                (IQR: {q1_f:.3f}–{q3_f:.3f}) for non-purchasing sessions. The shift in medians and
                presence of upper-tail outliers reveal how strongly `{box_col}` separates active buyers
                from casual browsers and why outlier-resilient classifiers perform well here.
                """
            )


# =============================================================================
# TAB 3 — DATA PRE-PROCESSING
# =============================================================================
with tab3:
    st.header("3. Data Pre-processing & Scale Check")
    st.markdown(
        "Before training the classifier, we audit data quality and apply the pre-processing steps "
        "this dataset genuinely requires: **correlation analysis**, **categorical encoding**, and "
        "a **scale check with standardization analysis**."
    )

    st.info(
        "**Data Leakage Prevention Rule:** Exploratory visualizations (like the correlation heatmap) "
        "do not modify model inputs and may use the full dataset. However, every data-dependent "
        "transformation (`OneHotEncoder`, `StandardScaler`) shown below is fitted strictly on the "
        "**training set (`X_train`)** only — and inside a scikit-learn `Pipeline` in Tab 5 — so no "
        "information from the test set leaks into training."
    )

    # --- 3.1 Missing Values & Duplicates ---
    st.subheader("3.1 Missing Values & Duplicate Audit")
    mv_col1, mv_col2 = st.columns([2, 3])
    with mv_col1:
        missing_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": df.isnull().sum().values,
                "Missing (%)": (df.isnull().mean().values * 100.0).round(2),
            }
        )
        st.dataframe(missing_df, hide_index=True, width="stretch", height=250)

    with mv_col2:
        dup_rows = df[df.duplicated()]
        dup_count = len(dup_rows)
        dup_pct = dup_count / len(df) * 100.0
        dup_pr_counts = dup_rows["ProductRelated"].value_counts().sort_index()
        dup_pr_text = ", ".join(
            f"{cnt} with `ProductRelated = {val}`" for val, cnt in dup_pr_counts.items()
        )
        st.success(
            "**Missing Value Finding:** There are **0 missing values** across all 12,330 rows and "
            "18 columns. Therefore, missing value imputation (`SimpleImputer`) is **not required** "
            "for this dataset."
        )
        st.markdown(
            f"""
            **Duplicate Row Check:** We also inspected exact duplicates and found **{dup_count} repeated
            row patterns** (~{dup_pct:.2f}% of rows). Inspection reveals that all of these duplicates are
            immediate bounced sessions with only one or two product pages ({dup_pr_text}),
            `Duration = 0`, `BounceRates = 0.2`, `ExitRates = 0.2`, `PageValues = 0` and
            `Revenue = False`. Because the
            UCI dataset records distinct visitors over a year, different visitors who bounce immediately
            on the same browser/OS naturally produce identical feature rows; we therefore **keep** them
            to preserve true bounce-rate frequencies.
            """
        )

    st.divider()

    # --- 3.2 Correlation Analysis + Heatmap ---
    st.subheader("3.2 Technique 1 — Correlation Analysis & Heatmap (Numeric Predictors)")
    corr_left, corr_right = st.columns([3, 2])
    corr_matrix = df[NUMERIC_COLS].corr()

    with corr_left:
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Correlation Heatmap of Numeric Predictors", fontsize=12, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with corr_right:
        strong_pairs = []
        for i in range(len(NUMERIC_COLS)):
            for j in range(i + 1, len(NUMERIC_COLS)):
                r_val = corr_matrix.iloc[i, j]
                if abs(r_val) >= 0.50:
                    strong_pairs.append(
                        {
                            "Feature A": NUMERIC_COLS[i],
                            "Feature B": NUMERIC_COLS[j],
                            "Pearson r": round(r_val, 3),
                        }
                    )
        strong_df = pd.DataFrame(strong_pairs).sort_values("Pearson r", ascending=False)
        st.markdown("**Strongly Correlated Pairs (`|r| >= 0.50`):**")
        st.dataframe(strong_df, hide_index=True, width="stretch")
        st.markdown(
            """
            **Why we applied it & interpretation:**
            - `BounceRates` and `ExitRates` are very strongly correlated (**r = 0.913**) because
              single-page bounces automatically count as page exits.
            - `ProductRelated` and `ProductRelated_Duration` are strongly correlated (**r = 0.861**),
              and similar count-vs-duration links hold for `Informational` (**0.619**) and
              `Administrative` (**0.602**).
            - **Decision:** Rather than discarding correlated features prematurely, we retain them
              for our **Random Forest** model (decision trees handle multicollinearity naturally without
              matrix-inversion instability) and evaluate feature redundancy directly in Tab 4.
            """
        )

    st.divider()

    # --- 3.3 Categorical Encoding (Before & After) ---
    st.subheader("3.3 Technique 2 — Categorical Variable Encoding (`OneHotEncoder`)")
    st.markdown(
        """
        **Why our dataset needs it:** Scikit-learn classifiers require numeric input arrays, but our
        dataset contains text categories (`Month`, `VisitorType`), a boolean flag (`Weekend`), and
        four integer-coded nominal IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`).
        Treating nominal codes like `Browser = 13` as numeric would falsely imply an order where
        Browser 13 is "larger" than Browser 2. We apply **`OneHotEncoder(handle_unknown='ignore')`**
        inside our modeling `Pipeline` (fitted on `X_train` only).
        """
    )

    X_tr_demo = model_results["X_train"]
    ohe_demo = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe_transformed = ohe_demo.fit_transform(X_tr_demo[CATEGORICAL_COLS])
    ohe_col_names = list(ohe_demo.get_feature_names_out(CATEGORICAL_COLS))
    ohe_preview_df = pd.DataFrame(
        ohe_transformed[:5], columns=ohe_col_names, index=X_tr_demo.index[:5]
    ).astype(int)

    enc_c1, enc_c2 = st.columns(2)
    with enc_c1:
        st.markdown(
            f"**Before Encoding** — 7 raw categorical columns "
            f"(total predictors: **17**)"
        )
        st.dataframe(X_tr_demo[CATEGORICAL_COLS].head(5), width="stretch")

    with enc_c2:
        st.markdown(
            f"**After `OneHotEncoder` (fit on `X_train`)** — **{len(ohe_col_names)}** binary "
            f"indicator columns (total model inputs: **{len(NUMERIC_COLS) + len(ohe_col_names)}**)"
        )
        sample_ohe_cols = [
            c for c in ohe_col_names if c.startswith(("Month_", "VisitorType_", "Weekend_"))
        ][:10]
        st.dataframe(ohe_preview_df[sample_ohe_cols], width="stretch")
        st.caption(
            f"Showing first {len(sample_ohe_cols)} of {len(ohe_col_names)} one-hot columns "
            f"for the same 5 training rows."
        )

    st.divider()

    # --- 3.4 Scale Check & Standardization (Before & After) ---
    st.subheader("3.4 Technique 3 & Scale Check — Value Ranges and Standardization (`StandardScaler`)")

    before_scale_stats = X_tr_demo[NUMERIC_COLS].agg(["min", "mean", "std", "max"]).T
    before_scale_stats["range (max - min)"] = before_scale_stats["max"] - before_scale_stats["min"]

    scaler_demo = StandardScaler()
    scaled_train_arr = scaler_demo.fit_transform(X_tr_demo[NUMERIC_COLS])
    scaled_train_df = pd.DataFrame(scaled_train_arr, columns=NUMERIC_COLS)
    after_scale_stats = scaled_train_df.agg(["min", "mean", "std", "max"]).T

    sc_t1, sc_t2 = st.columns(2)
    with sc_t1:
        st.markdown("**Before Standardization (Raw `X_train` Scales)**")
        st.dataframe(before_scale_stats.round(3), width="stretch")
    with sc_t2:
        st.markdown("**After `StandardScaler` (Z-score, Fit on `X_train` Only)**")
        st.dataframe(after_scale_stats.round(3), width="stretch")

    # Visual comparison of scales before vs after
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    raw_stds = before_scale_stats["std"].sort_values()
    axes[0].barh(raw_stds.index, raw_stds.values, color="#64748B")
    axes[0].set_xscale("log")
    axes[0].set_title("Before Scaling: Feature Std Dev (Log Scale)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Standard Deviation (log scale)")

    scaled_stds = after_scale_stats["std"].reindex(raw_stds.index)
    axes[1].barh(scaled_stds.index, scaled_stds.values, color="#0EA5E9")
    axes[1].set_xlim(0, 1.4)
    axes[1].set_title("After StandardScaler: Feature Std Dev", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Standard Deviation (all = 1.00)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.success(
        """
        **Scale Check Decision for Tab 5:**
        The numeric features live on vastly different scales — `ProductRelated_Duration` spans
        **0 to ~63,974 seconds** (std ≈ 1,914), whereas `BounceRates` and `ExitRates` lie between
        **0.00 and 0.20** (std ≈ 0.049), a **>300,000× range gap**.

        - **Decision:** We **do NOT apply standardization/normalization** in our Tab 5 classification
          pipeline because our chosen model is **Random Forest (`RandomForestClassifier`)**.
        - **Reason:** Decision trees split one feature at a time using rank-order thresholds, so
          Random Forest is **invariant to monotonic feature scaling**. Leaving numeric features in
          their original units preserves interpretability without sacrificing accuracy. *(Note: if we
          instead used a distance-based classifier such as **k-Nearest Neighbors (kNN)**, applying
          `StandardScaler` inside the `Pipeline` would be essential so `ProductRelated_Duration`
          would not dominate Euclidean distances.)*
        """
    )


# =============================================================================
# TAB 4 — FEATURE IMPORTANCE & SELECTION
# =============================================================================
with tab4:
    st.header("4. Feature Importance & Selection")
    st.markdown(
        "To discover which session variables contribute most to predicting `Revenue`, we apply "
        "**three complementary techniques** suited to our mixed data types — **all computed strictly "
        "on the training set (`X_train`, `y_train`) to avoid data leakage**."
    )

    rf_imp_df, encoded_imp_df, corr_imp_df, chi_imp_df = compute_training_feature_importance(
        df,
        test_size=test_size,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )

    # --- 4.1 Random Forest Feature Importance (Primary - all 17 features) ---
    st.subheader("4.1 Primary Method: Random Forest Feature Importance (All 17 Predictors)")
    st.markdown(
        "**Why this technique fits our dataset:** Random Forest `feature_importances_` evaluates "
        "both numeric and one-hot encoded categorical predictors together, handles skewed scales "
        "naturally, and captures non-linear interactions. One-hot indicator importances are summed "
        "back to each original categorical variable for a fair 17-feature ranking."
    )

    rf_col1, rf_col2 = st.columns([3, 2])
    with rf_col1:
        fig, ax = plt.subplots(figsize=(8, 5.6))
        plot_rf = rf_imp_df.sort_values("Importance (%)", ascending=True)
        bar_colors = [
            "#0284C7" if t == "Numeric" else "#F59E0B" for t in plot_rf["Feature Type"]
        ]
        ax.barh(plot_rf["Feature"], plot_rf["Importance (%)"], color=bar_colors)
        ax.set_title(
            "Random Forest Feature Importance (Training Set Only)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Relative Importance (%)")
        for idx, val in enumerate(plot_rf["Importance (%)"]):
            ax.text(val + 0.4, idx, f"{val:.1f}%", va="center", fontsize=8.5)
        ax.set_xlim(0, plot_rf["Importance (%)"].max() * 1.16)
        ax.legend(
            handles=[
                Patch(facecolor="#0284C7", label="Numeric"),
                Patch(facecolor="#F59E0B", label="Categorical (aggregated OHE)"),
            ],
            loc="lower right",
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with rf_col2:
        st.dataframe(
            rf_imp_df.style.format({"Importance": "{:.4f}", "Importance (%)": "{:.2f}%"}),
            hide_index=True,
            width="stretch",
            height=430,
        )

    with st.expander("View Top 15 Individual One-Hot Encoded & Numeric Features"):
        st.dataframe(
            encoded_imp_df.head(15).reset_index(drop=True),
            hide_index=True,
            width="stretch",
        )

    st.divider()

    # --- 4.2 Complementary Methods by Data Type ---
    st.subheader("4.2 Complementary Methods by Data Type (Training Set Only)")
    comp_left, comp_right = st.columns(2)

    with comp_left:
        st.markdown("**A. Correlation Coefficient Analysis (10 Numeric Features vs `Revenue`)**")
        st.caption(
            "Measures linear direction (+ / -) and strength of each numeric predictor with the target."
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        plot_corr = corr_imp_df.sort_values("Pearson r", ascending=True)
        c_colors = ["#0EA5E9" if v >= 0 else "#EF4444" for v in plot_corr["Pearson r"]]
        ax.barh(plot_corr["Feature"], plot_corr["Pearson r"], color=c_colors)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_title("Pearson Correlation with Revenue (Train Set)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Pearson r")
        ax.set_xlim(-0.35, 0.62)
        for idx, val in enumerate(plot_corr["Pearson r"]):
            offset = 0.015 if val >= 0 else -0.015
            ha = "left" if val >= 0 else "right"
            ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            corr_imp_df.style.format({"Pearson r": "{:+.4f}", "Abs |r|": "{:.4f}"}),
            hide_index=True,
            width="stretch",
        )

    with comp_right:
        st.markdown("**B. Chi-Squared Independence Test (7 Categorical Features vs `Revenue`)**")
        st.caption(
            "Tests whether purchase rates differ significantly across categories (suited to nominal features)."
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        plot_chi = chi_imp_df.sort_values("Chi-Squared Stat", ascending=True)
        chi_colors = [
            "#F59E0B" if sig == "Yes" else "#94A3B8"
            for sig in plot_chi["Significant (p < 0.05)"]
        ]
        ax.barh(plot_chi["Feature"], plot_chi["Chi-Squared Stat"], color=chi_colors)
        ax.set_title("Chi-Squared Statistic vs Revenue (Train Set)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Chi-Squared Statistic")
        ax.set_xlim(0, plot_chi["Chi-Squared Stat"].max() * 1.22)
        for idx, val in enumerate(plot_chi["Chi-Squared Stat"]):
            ax.text(val + 5, idx, f"{val:.1f}", va="center", fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            chi_imp_df.style.format({"Chi-Squared Stat": "{:.2f}", "p-value": "{:.2e}"}),
            hide_index=True,
            width="stretch",
        )

    st.divider()

    # --- 4.3 Interpretation & Method Comparison ---
    st.subheader("4.3 Interpretation & Comparison of Rankings")
    top1 = rf_imp_df.iloc[0]
    top2 = rf_imp_df.iloc[1]
    top3 = rf_imp_df.iloc[2]
    top4 = rf_imp_df.iloc[3]
    top5 = rf_imp_df.iloc[4]
    least1 = rf_imp_df.iloc[-1]
    region_p = chi_imp_df.loc[chi_imp_df["Feature"] == "Region", "p-value"].values[0]

    st.markdown(
        f"""
        - **Most important predictors:** **`{top1['Feature']}`** ranks #1 by a wide margin in both
          Random Forest importance (**{top1['Importance (%)']:.1f}%**) and Pearson correlation
          (**r = {corr_imp_df.iloc[0]['Pearson r']:+.3f}**). This directly matches Tab 2's scatter
          plot and histogram: Google Analytics assigns higher page values to pages along the checkout
          funnel, so positive `PageValues` strongly signals purchase intent. It is followed by
          **`{top2['Feature']}`** ({top2['Importance (%)']:.1f}%), **`{top3['Feature']}`**
          ({top3['Importance (%)']:.1f}%), **`{top4['Feature']}`** ({top4['Importance (%)']:.1f}%),
          and **`{top5['Feature']}`** ({top5['Importance (%)']:.1f}%), reflecting active product
          browsing, low abandonment (`ExitRates` r = -0.213), and peak seasonal demand (November).
        - **Least important predictors:** **`{least1['Feature']}`** contributes the smallest share
          ({least1['Importance (%)']:.2f}%), because proximity to a holiday adds little once `Month`
          and browsing engagement are already known. Similarly, in the Chi-squared test, **`Region`**
          is **not statistically significant** (`p = {region_p:.3f} > 0.05`), indicating conversion
          rates do not vary meaningfully by geographic region alone.
        - **Comparing techniques:** All three methods agree on the core purchase drivers
          (`PageValues`, `ExitRates`, `ProductRelated` engagement, `Month`, `TrafficType`). One
          notable difference is that `Region` receives ~5% aggregated Gini importance in Random Forest
          despite being non-significant in the Chi-squared test — a known property of impurity-based
          importance spreading small splits across multi-category one-hot variables.
        - **Why PCA is not used:** We have only 10 interpretable numeric variables alongside 7
          categorical features. Replacing them with principal components would sacrifice business
          interpretability and does not benefit tree-based models like Random Forest.
        """
    )

    st.divider()

    # --- 4.4 Optional Feature Selection Comparison ---
    st.subheader("4.4 Feature Selection Check: Top-k Features vs Full Feature Set")
    ranked_tuple = tuple(rf_imp_df["Feature"].tolist())

    sel_k = st.slider(
        "Compare Random Forest test accuracy using the Top-k features (ranked on training set)",
        min_value=3,
        max_value=len(ranked_tuple),
        value=10,
        step=1,
    )

    acc_5, err_5, _ = evaluate_top_k_features(
        df, ranked_tuple, 5, test_size, n_estimators, max_depth, 42
    )
    acc_k, err_k, selected_k_names = evaluate_top_k_features(
        df, ranked_tuple, sel_k, test_size, n_estimators, max_depth, 42
    )
    acc_all = model_results["accuracy"]
    err_all = model_results["error_rate"]

    fs_comp_df = pd.DataFrame(
        [
            {
                "Feature Set": "Top-5 Features",
                "Feature Count": 5,
                "Test Accuracy": f"{acc_5 * 100:.2f}%",
                "Test Error Rate": f"{err_5 * 100:.2f}%",
            },
            {
                "Feature Set": f"Top-{sel_k} Features (Selected)",
                "Feature Count": sel_k,
                "Test Accuracy": f"{acc_k * 100:.2f}%",
                "Test Error Rate": f"{err_k * 100:.2f}%",
            },
            {
                "Feature Set": "All 17 Features (Final Model)",
                "Feature Count": 17,
                "Test Accuracy": f"{acc_all * 100:.2f}%",
                "Test Error Rate": f"{err_all * 100:.2f}%",
            },
        ]
    )
    st.dataframe(fs_comp_df, hide_index=True, width="stretch")
    st.caption(f"Top-{sel_k} features: {', '.join(selected_k_names)}")
    st.markdown(
        f"**Feature selection decision:** Even the Top-5 predictors achieve **{acc_5 * 100:.2f}%** "
        f"accuracy, confirming that a few core behavioral metrics drive most of the signal. "
        f"Keeping **all 17 features** achieves **{acc_all * 100:.2f}%** accuracy with minimal "
        f"training overhead, so we retain the full feature set in our final Tab 5 Pipeline."
    )


# =============================================================================
# TAB 5 — CLASSIFICATION MODEL
# =============================================================================
with tab5:
    st.header("5. Classification Model (Random Forest Pipeline)")

    m_left, m_right = st.columns([3, 2])

    with m_left:
        st.subheader("Model Choice & Leakage-Free Architecture")
        st.markdown(
            f"""
            - **Chosen Algorithm:** **Random Forest (`RandomForestClassifier`)** with
              `n_estimators = {n_estimators}`, `max_depth = {max_depth}`, and `random_state = 42`.
            - **Why Random Forest over k-Nearest Neighbors (kNN):**
              1. **Mixed & high-dimensional inputs:** After one-hot encoding our 7 categorical
                 features, the model operates on ~75 columns (10 continuous + ~65 sparse binary
                 indicators). Euclidean distance in kNN suffers in sparse high-dimensional spaces,
                 whereas Random Forest naturally selects informative splits at every node.
              2. **Non-linear patterns & skewed outliers:** Session durations reach up to ~64,000
                 seconds and `PageValues` is heavily zero-inflated. Decision tree ensembles handle
                 skewness, outliers, and feature interactions (e.g., `PageValues` × `ExitRates` ×
                 `Month`) robustly.
              3. **Scale invariance (Tab 3 decision):** As established in our Tab 3 Scale Check,
                 Random Forest does not require feature scaling, keeping the pipeline simple and
                 free of unnecessary numeric transformations.
            - **Train / Test Split:** Stratified **{int((1 - test_size) * 100)}% / {int(test_size * 100)}%**
              split (`random_state = 42`): **{len(model_results['X_train']):,} training sessions**
              and **{len(model_results['X_test']):,} test sessions**, preserving the exact 15.47%
              purchase rate in both sets.
            """
        )

        st.markdown("**Leakage-Free scikit-learn `Pipeline`:**")
        st.code(
            f"""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={test_size:.2f}, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", "passthrough", NUMERIC_COLS),  # Scaling not required for Random Forest (Tab 3)
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators={n_estimators}, max_depth={max_depth}, random_state=42
    )),
])

model.fit(X_train, y_train)   # OneHotEncoder & trees learn from training set ONLY
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy""",
            language="python",
        )

    with m_right:
        st.subheader("Test Set Performance")
        perf1, perf2 = st.columns(2)
        perf1.metric(
            "Test Accuracy",
            f"{model_results['accuracy'] * 100:.2f}%",
            delta=f"+{(model_results['accuracy'] - majority_baseline) * 100:.2f}% vs baseline",
        )
        perf2.metric(
            "Test Error Rate",
            f"{model_results['error_rate'] * 100:.2f}%",
            help="Error Rate = 1 - Accuracy",
        )

        perf3, perf4 = st.columns(2)
        perf3.metric("ROC-AUC Score", f"{model_results['roc_auc']:.3f}")
        perf4.metric("Purchase Class F1", f"{model_results['f1_purchase']:.3f}")

        st.markdown("**Confusion Matrix (Test Set)**")
        cm = model_results["cm"]
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No Purchase", "Pred: Purchase"],
            yticklabels=["Actual: No Purchase", "Actual: Purchase"],
            ax=ax,
        )
        ax.set_title("Confusion Matrix on Held-Out Test Set", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        tn, fp, fn, tp = cm.ravel()
        st.caption(
            f"True Negatives: **{tn:,}** | False Positives: **{fp:,}** | "
            f"False Negatives: **{fn:,}** | True Positives: **{tp:,}**"
        )

    st.divider()
    st.subheader("Detailed Classification Report (Test Set)")
    st.dataframe(
        model_results["report_df"].round(4),
        width="stretch",
    )
    st.markdown(
        f"""
        **Honest Performance Summary:** On the unseen test set, the Random Forest pipeline achieves
        **{model_results['accuracy'] * 100:.2f}% accuracy** (**{model_results['error_rate'] * 100:.2f}%
        error rate**) — improving by **+{(model_results['accuracy'] - majority_baseline) * 100:.2f}
        percentage points** over the naive majority-class baseline ({majority_baseline * 100:.2f}%).
        Precision on predicted purchases is strong, while recall on the minority `Purchase` class
        reflects the inherent difficulty of spotting every buyer when only 15.5% of sessions convert.
        """
    )


# =============================================================================
# TAB 6 — MAKE A PREDICTION
# =============================================================================
with tab6:
    st.header("6. Make a Prediction")
    st.markdown(
        "Enter the characteristics of an online shopping session below (or load a realistic "
        "preset scenario) and click **Predict Purchase Intention**. Your input is passed through "
        "the exact same leakage-free `Pipeline` fitted on the training set."
    )

    def apply_preset() -> None:
        selected_preset = PRESET_SESSIONS[st.session_state["preset_choice"]]
        for field_name, field_val in selected_preset.items():
            st.session_state[f"pred_{field_name}"] = field_val

    if "preset_choice" not in st.session_state:
        st.session_state["preset_choice"] = list(PRESET_SESSIONS.keys())[0]
        apply_preset()

    st.selectbox(
        "Quick-fill a sample session preset (you can still customize any value below):",
        options=list(PRESET_SESSIONS.keys()),
        key="preset_choice",
        on_change=apply_preset,
    )

    # Unique sorted options from dataset for categorical IDs
    os_options = sorted(df["OperatingSystems"].astype(str).unique(), key=int)
    browser_options = sorted(df["Browser"].astype(str).unique(), key=int)
    region_options = sorted(df["Region"].astype(str).unique(), key=int)
    traffic_options = sorted(df["TrafficType"].astype(str).unique(), key=int)
    visitor_options = ["Returning_Visitor", "New_Visitor", "Other"]
    weekend_options = ["False", "True"]

    pred_left, pred_right = st.columns([3, 2])

    with pred_left:
        with st.form("prediction_form"):
            st.subheader("Session Input Parameters")

            st.markdown("**Key Engagement & Funnel Metrics**")
            r1c1, r1c2, r1c3 = st.columns(3)
            page_values = r1c1.number_input(
                "PageValues",
                min_value=0.0,
                max_value=400.0,
                step=1.0,
                key="pred_PageValues",
                help="Average Google Analytics page value visited in the session.",
            )
            exit_rates = r1c2.slider(
                "ExitRates",
                min_value=0.0,
                max_value=0.20,
                step=0.002,
                format="%.3f",
                key="pred_ExitRates",
                help="Average exit rate of visited pages (0.000 to 0.200).",
            )
            bounce_rates = r1c3.slider(
                "BounceRates",
                min_value=0.0,
                max_value=0.20,
                step=0.002,
                format="%.3f",
                key="pred_BounceRates",
                help="Average bounce rate of visited pages (0.000 to 0.200).",
            )

            r2c1, r2c2 = st.columns(2)
            product_related = r2c1.number_input(
                "ProductRelated (pages visited)",
                min_value=0,
                max_value=750,
                step=1,
                key="pred_ProductRelated",
            )
            product_duration = r2c2.number_input(
                "ProductRelated_Duration (seconds)",
                min_value=0.0,
                max_value=65000.0,
                step=30.0,
                key="pred_ProductRelated_Duration",
            )

            st.markdown("**Other Browsing Activity**")
            r3c1, r3c2, r3c3 = st.columns(3)
            administrative = r3c1.number_input(
                "Administrative (pages)",
                min_value=0,
                max_value=30,
                step=1,
                key="pred_Administrative",
            )
            admin_duration = r3c2.number_input(
                "Administrative_Duration (sec)",
                min_value=0.0,
                max_value=3500.0,
                step=10.0,
                key="pred_Administrative_Duration",
            )
            special_day = r3c3.slider(
                "SpecialDay (0 to 1)",
                min_value=0.0,
                max_value=1.0,
                step=0.2,
                key="pred_SpecialDay",
            )

            r4c1, r4c2 = st.columns(2)
            informational = r4c1.number_input(
                "Informational (pages)",
                min_value=0,
                max_value=25,
                step=1,
                key="pred_Informational",
            )
            info_duration = r4c2.number_input(
                "Informational_Duration (sec)",
                min_value=0.0,
                max_value=2600.0,
                step=10.0,
                key="pred_Informational_Duration",
            )

            st.markdown("**Session Timing & Technical Context**")
            r5c1, r5c2, r5c3 = st.columns(3)
            month = r5c1.selectbox(
                "Month",
                options=MONTH_ORDER,
                key="pred_Month",
            )
            visitor_type = r5c2.selectbox(
                "VisitorType",
                options=visitor_options,
                key="pred_VisitorType",
            )
            weekend = r5c3.selectbox(
                "Weekend",
                options=weekend_options,
                key="pred_Weekend",
            )

            r6c1, r6c2, r6c3, r6c4 = st.columns(4)
            os_val = r6c1.selectbox(
                "OperatingSystems ID",
                options=os_options,
                key="pred_OperatingSystems",
            )
            browser_val = r6c2.selectbox(
                "Browser ID",
                options=browser_options,
                key="pred_Browser",
            )
            region_val = r6c3.selectbox(
                "Region ID",
                options=region_options,
                key="pred_Region",
            )
            traffic_val = r6c4.selectbox(
                "TrafficType ID",
                options=traffic_options,
                key="pred_TrafficType",
            )

            submitted = st.form_submit_button(
                "Predict Purchase Intention",
                type="primary",
                width="stretch",
            )

    with pred_right:
        st.subheader("Prediction Result & Reliability")

        # Always keep model accuracy and error rate visible right beside the prediction
        rel1, rel2 = st.columns(2)
        rel1.metric("Model Test Accuracy", f"{model_results['accuracy'] * 100:.2f}%")
        rel2.metric("Model Error Rate", f"{model_results['error_rate'] * 100:.2f}%")
        st.caption(
            "Reliability metrics come from the held-out test set (Random Forest Pipeline)."
        )
        st.divider()

        if submitted:
            user_input = pd.DataFrame(
                [
                    {
                        "Administrative": administrative,
                        "Administrative_Duration": admin_duration,
                        "Informational": informational,
                        "Informational_Duration": info_duration,
                        "ProductRelated": product_related,
                        "ProductRelated_Duration": product_duration,
                        "BounceRates": bounce_rates,
                        "ExitRates": exit_rates,
                        "PageValues": page_values,
                        "SpecialDay": special_day,
                        "Month": month,
                        "OperatingSystems": str(os_val),
                        "Browser": str(browser_val),
                        "Region": str(region_val),
                        "TrafficType": str(traffic_val),
                        "VisitorType": visitor_type,
                        "Weekend": str(weekend),
                    }
                ]
            )

            trained_pipeline = model_results["model"]
            pred_class = int(trained_pipeline.predict(user_input)[0])
            pred_proba = trained_pipeline.predict_proba(user_input)[0]
            prob_no_purchase = float(pred_proba[0])
            prob_purchase = float(pred_proba[1])

            if pred_class == 1:
                st.success(
                    f"### Predicted Class: Purchase (`Revenue = True`)\n"
                    f"Estimated purchase probability: **{prob_purchase * 100:.1f}%**"
                )
            else:
                st.warning(
                    f"### Predicted Class: No Purchase (`Revenue = False`)\n"
                    f"Estimated non-purchase probability: **{prob_no_purchase * 100:.1f}%**"
                )

            st.markdown("**Class Probability Breakdown**")
            fig, ax = plt.subplots(figsize=(5, 2.1))
            prob_labels = ["No Purchase (False)", "Purchase (True)"]
            prob_vals = [prob_no_purchase * 100.0, prob_purchase * 100.0]
            bar_cols = ["#94A3B8", "#0284C7"]
            ax.barh(prob_labels, prob_vals, color=bar_cols, height=0.5)
            ax.set_xlim(0, 115)
            ax.set_xlabel("Predicted Probability (%)")
            for idx, val in enumerate(prob_vals):
                ax.text(val + 1.8, idx, f"{val:.1f}%", va="center", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown(
                f"""
                **How this prediction was generated:**
                Your 17 input values were transformed using the exact `ColumnTransformer`
                (`OneHotEncoder` fitted on `X_train`) inside the trained `RandomForestClassifier`
                pipeline — guaranteeing identical pre-processing to the training and test sets.
                """
            )
            with st.expander("Inspect Submitted Input Row"):
                st.dataframe(
                    user_input.T.rename(columns={0: "Value"}).astype(str),
                    width="stretch",
                )
        else:
            st.info(
                "Configure the session parameters on the left (or pick a preset scenario above) "
                "and click **Predict Purchase Intention** to see the predicted outcome and class "
                "probabilities here."
            )
