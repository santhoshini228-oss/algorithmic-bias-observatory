import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide"
)
# ==========================================
# PREMIUM AI DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #0B1120, #111C30, #17243A);
    color: #E5EDF7;
}

/* Main content area */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Main headings */
h1 {
    color: #F8FAFC !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #67E8D0 !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101B2D, #17263C);
    border-right: 1px solid #263B55;
}

[data-testid="stSidebar"] * {
    color: #E5EDF7;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B2A40, #233650);
    border: 1px solid #344B67;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #A8BCD2 !important;
}

[data-testid="stMetricValue"] {
    color: #67E8D0 !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #0D9488, #6366F1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: linear-gradient(90deg, #14B8A6, #818CF8);
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #17263C;
    border: 1px dashed #4FD1C5;
    border-radius: 14px;
    padding: 18px;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #344B67;
    border-radius: 12px;
    overflow: hidden;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #A8BCD2;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #67E8D0 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid #344B67;
}

/* Section separators */
hr {
    border-color: #344B67;
}

/* Download button */
.stDownloadButton button {
    width: 100%;
    min-height: 45px;
}

/* Text */
p, label {
    color: #D3DEEB;
}

</style>
""", unsafe_allow_html=True)

st.title("⚖️ Algorithmic Bias Observatory")

st.write(
    "An AI-powered platform to analyse algorithmic bias, "
    "evaluate fairness and compare machine learning models."
)

POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"


# ==================================================
# FAIRNESS CALCULATION FUNCTION
# ==================================================

def calculate_fairness(actual, predicted, protected_attribute, model_name):

    data = pd.DataFrame({
        "Actual": np.asarray(actual),
        "Predicted": np.asarray(predicted),
        "Group": np.asarray(protected_attribute)
    })

    results = []

    for group, group_data in data.groupby("Group", dropna=False):

        actual_positive = group_data["Actual"] == POSITIVE_LABEL
        predicted_positive = group_data["Predicted"] == POSITIVE_LABEL
        actual_negative = group_data["Actual"] == NEGATIVE_LABEL

        positive_rate = predicted_positive.mean() * 100

        tpr = (
            ((actual_positive) & (predicted_positive)).sum()
            / actual_positive.sum() * 100
            if actual_positive.sum() > 0 else np.nan
        )

        fpr = (
            ((actual_negative) & (predicted_positive)).sum()
            / actual_negative.sum() * 100
            if actual_negative.sum() > 0 else np.nan
        )

        fnr = (
            ((actual_positive) & (~predicted_positive)).sum()
            / actual_positive.sum() * 100
            if actual_positive.sum() > 0 else np.nan
        )

        results.append({
            "Model": model_name,
            "Group": str(group),
            "Records": len(group_data),
            "Positive Prediction Rate (%)": round(positive_rate, 2),
            "TPR (%)": round(tpr, 2) if pd.notna(tpr) else np.nan,
            "FPR (%)": round(fpr, 2) if pd.notna(fpr) else np.nan,
            "FNR (%)": round(fnr, 2) if pd.notna(fnr) else np.nan
        })

    return pd.DataFrame(results)


# ==================================================
# FAIRNESS DISPARITY FUNCTION
# ==================================================

def calculate_disparity(data):

    metrics = [
        "Positive Prediction Rate (%)",
        "TPR (%)",
        "FPR (%)",
        "FNR (%)"
    ]

    results = []

    for model_name, model_data in data.groupby("Model"):

        row = {"Model": model_name}

        for metric in metrics:

            values = model_data[metric].dropna()

            row[metric + " Disparity"] = (
                round(values.max() - values.min(), 2)
                if len(values) >= 2 else np.nan
            )

        results.append(row)

    return pd.DataFrame(results)


# ==================================================
# MODEL PERFORMANCE FUNCTION
# ==================================================

def get_model_metrics(actual, predicted):

    return {
        "Accuracy (%)": round(
            accuracy_score(actual, predicted) * 100, 2
        ),
        "Precision (%)": round(
            precision_score(
                actual, predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0
            ) * 100, 2
        ),
        "Recall (%)": round(
            recall_score(
                actual, predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0
            ) * 100, 2
        ),
        "F1 Score (%)": round(
            f1_score(
                actual, predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0
            ) * 100, 2
        )
    }


# ==================================================
# PDF REPORT FUNCTION
# ==================================================

def generate_pdf_report(
    performance,
    gender_data,
    race_data,
    gender_disparity,
    race_disparity,
    importance
):

    buffer = BytesIO()

    document = SimpleDocTemplate(buffer, pagesize=A4)

    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "Algorithmic Bias Observatory",
            styles["Title"]
        ),
        Paragraph(
            "Fairness Audit Report",
            styles["Heading2"]
        ),
        Spacer(1, 15)
    ]

    def add_table(title, dataframe):

        story.append(
            Paragraph(title, styles["Heading2"])
        )

        if dataframe.empty:
            story.append(
                Paragraph("No data available.", styles["BodyText"])
            )
            return

        clean_df = dataframe.copy().fillna("N/A")

        table_data = [
            clean_df.columns.tolist()
        ] + clean_df.astype(str).values.tolist()

        table = Table(table_data, repeatRows=1)

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.append(table)
        story.append(Spacer(1, 12))

    add_table("Model Performance", performance)
    add_table("Gender Fairness", gender_data)
    add_table("Race Fairness", race_data)
    add_table("Gender Disparity", gender_disparity)
    add_table("Race Disparity", race_disparity)
    add_table("Feature Importance", importance)

    story.append(
        Paragraph(
            "Fairness metrics identify statistical disparities. "
            "They do not independently establish discrimination. "
            "Removing protected attributes does not guarantee fairness "
            "because other features may act as proxies.",
            styles["BodyText"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# 1. DATASET UPLOAD
# ==================================================

st.header("1. Dataset Upload")

uploaded_file = st.file_uploader(
    "Upload adult.data",
    type=["data", "csv"]
)

if uploaded_file is None:
    st.info("Please upload your adult.data file.")
    st.stop()


try:

    columns = [
        "age", "workclass", "fnlwgt", "education",
        "education_num", "marital_status", "occupation",
        "relationship", "race", "sex", "capital_gain",
        "capital_loss", "hours_per_week",
        "native_country", "income"
    ]

    df = pd.read_csv(
        uploaded_file,
        names=columns,
        skipinitialspace=True,
        na_values="?",
        comment="|"
    )

    df["income"] = (
        df["income"]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )

    df = df[
        df["income"].isin([NEGATIVE_LABEL, POSITIVE_LABEL])
    ].copy()

    df.reset_index(drop=True, inplace=True)

    if df.empty or df["income"].nunique() < 2:
        st.error("Dataset does not contain valid income classes.")
        st.stop()

    st.success("Dataset loaded successfully!")


    # ==================================================
    # 2. DATASET OVERVIEW
    # ==================================================

    st.header("2. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Total Features", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)


    # ==================================================
    # 3. INCOME DISTRIBUTION
    # ==================================================

    st.header("3. Income Distribution")

    income_counts = df["income"].value_counts()

    st.bar_chart(income_counts)


    # ==================================================
    # 4. GENDER FAIRNESS ANALYSIS
    # ==================================================

    st.header("4. Gender Fairness Analysis")

    gender_income = pd.crosstab(
        df["sex"],
        df["income"],
        normalize="index"
    ) * 100

    st.dataframe(gender_income.round(2), use_container_width=True)

    st.bar_chart(gender_income)


    # ==================================================
    # 5. RACE FAIRNESS ANALYSIS
    # ==================================================

    st.header("5. Race Fairness Analysis")

    race_income = pd.crosstab(
        df["race"],
        df["income"],
        normalize="index"
    ) * 100

    st.dataframe(race_income.round(2), use_container_width=True)

    st.bar_chart(race_income)


    # ==================================================
    # 6. FAIRNESS OBSERVATION
    # ==================================================

    st.header("6. Fairness Observation")

    if len(gender_income) >= 2:

        gender_rates = gender_income[POSITIVE_LABEL]

        st.metric(
            "Gender Income Rate Difference",
            f"{gender_rates.max() - gender_rates.min():.2f}%"
        )

    if len(race_income) >= 2:

        race_rates = race_income[POSITIVE_LABEL]

        st.metric(
            "Race Income Rate Difference",
            f"{race_rates.max() - race_rates.min():.2f}%"
        )

    st.info(
        "Observed income differences do not independently prove discrimination."
    )


    # ==================================================
    # 7. MACHINE LEARNING MODEL
    # ==================================================

    st.header("7. Machine Learning Model")

    X = df.drop(columns=["income", "sex", "race"])

    y = df["income"]

    audit_data = df[["sex", "race"]]

    train_indices, test_indices = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    audit_train = audit_data.iloc[train_indices].reset_index(drop=True)
    audit_test = audit_data.iloc[test_indices].reset_index(drop=True)

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    random_forest = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    with st.spinner("Training Random Forest..."):

        random_forest.fit(X_train, y_train)

        rf_predictions = random_forest.predict(X_test)


    # ==================================================
    # 7.1 MODEL PERFORMANCE
    # ==================================================

    rf_metrics = get_model_metrics(y_test, rf_predictions)

    st.subheader("Random Forest Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{rf_metrics['Accuracy (%)']:.2f}%")
    c2.metric("Precision", f"{rf_metrics['Precision (%)']:.2f}%")
    c3.metric("Recall", f"{rf_metrics['Recall (%)']:.2f}%")
    c4.metric("F1 Score", f"{rf_metrics['F1 Score (%)']:.2f}%")


    # ==================================================
    # 7.2 CONFUSION MATRIX
    # ==================================================

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        rf_predictions,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL]
    )

    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual <=50K", "Actual >50K"],
            columns=["Predicted <=50K", "Predicted >50K"]
        ),
        use_container_width=True
    )


    # ==================================================
    # 7.3 CLASSIFICATION REPORT
    # ==================================================

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        rf_predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True
    )


    # ==================================================
    # 8. MODEL FAIRNESS EVALUATION
    # ==================================================

    st.header("8. Model Fairness Evaluation")

    gender_fairness_rf = calculate_fairness(
        y_test, rf_predictions, audit_test["sex"], "Random Forest"
    )

    race_fairness_rf = calculate_fairness(
        y_test, rf_predictions, audit_test["race"], "Random Forest"
    )

    st.subheader("Gender Fairness")

    st.dataframe(gender_fairness_rf)

    st.bar_chart(
        gender_fairness_rf.set_index("Group")[
            ["Positive Prediction Rate (%)", "TPR (%)", "FPR (%)"]
        ]
    )

    st.subheader("Race Fairness")

    st.dataframe(race_fairness_rf)

    st.bar_chart(
        race_fairness_rf.set_index("Group")[
            ["Positive Prediction Rate (%)", "TPR (%)", "FPR (%)"]
        ]
    )


    # ==================================================
    # 9. MULTIPLE MODEL COMPARISON
    # ==================================================

    st.header("9. Multiple Machine Learning Model Comparison")

    models = {

        "Random Forest": random_forest,

        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Decision Tree": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(
                random_state=42,
                class_weight="balanced"
            ))
        ])
    }

    comparison_results = []

    model_predictions_by_name = {}

    with st.spinner("Comparing machine learning models..."):

        for model_name, current_model in models.items():

            if model_name != "Random Forest":
                current_model.fit(X_train, y_train)

            model_predictions = current_model.predict(X_test)

            model_predictions_by_name[model_name] = model_predictions

            comparison_results.append({
                "Model": model_name,
                **get_model_metrics(y_test, model_predictions)
            })

    comparison_df = pd.DataFrame(comparison_results)

    st.subheader("Model Performance Comparison")

    st.dataframe(comparison_df)

    st.subheader("Accuracy Comparison")

    st.bar_chart(
        comparison_df.set_index("Model")[["Accuracy (%)"]]
    )

    st.subheader("F1 Score Comparison")

    st.bar_chart(
        comparison_df.set_index("Model")[["F1 Score (%)"]]
    )


    # ==================================================
    # 10. GENDER FAIRNESS COMPARISON
    # ==================================================

    st.header("10. Gender Fairness Comparison Across Models")

    gender_results = []

    for model_name, predictions in model_predictions_by_name.items():

        gender_results.append(
            calculate_fairness(
                y_test, predictions, audit_test["sex"], model_name
            )
        )

    gender_comparison_df = pd.concat(
        gender_results, ignore_index=True
    )

    st.subheader("Gender-wise Fairness Table")

    st.dataframe(gender_comparison_df)

    st.subheader("Gender-wise Positive Prediction Rate")

    st.bar_chart(
        gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )
    )

    st.subheader("Gender-wise True Positive Rate")

    st.bar_chart(
        gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="TPR (%)"
        )
    )

    st.subheader("Gender-wise False Positive Rate")

    st.bar_chart(
        gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="FPR (%)"
        )
    )


    # ==================================================
    # 11. RACE FAIRNESS COMPARISON
    # ==================================================

    st.header("11. Race Fairness Comparison Across Models")

    race_results = []

    for model_name, predictions in model_predictions_by_name.items():

        race_results.append(
            calculate_fairness(
                y_test, predictions, audit_test["race"], model_name
            )
        )

    race_comparison_df = pd.concat(
        race_results, ignore_index=True
    )

    st.subheader("Race-wise Fairness Table")

    st.dataframe(race_comparison_df)

    st.subheader("Race-wise Positive Prediction Rate")

    st.bar_chart(
        race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )
    )

    st.subheader("Race-wise True Positive Rate")

    st.bar_chart(
        race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="TPR (%)"
        )
    )

    st.subheader("Race-wise False Positive Rate")

    st.bar_chart(
        race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="FPR (%)"
        )
    )


    # ==================================================
    # 12. FAIRNESS DISPARITY COMPARISON
    # ==================================================

    st.header("12. Fairness Disparity Comparison")

    gender_disparity = calculate_disparity(gender_comparison_df)

    race_disparity = calculate_disparity(race_comparison_df)

    st.subheader("Gender Fairness Disparity")

    st.dataframe(gender_disparity)

    st.subheader("Race Fairness Disparity")

    st.dataframe(race_disparity)

    st.subheader("Gender Disparity Comparison Chart")

    st.bar_chart(gender_disparity.set_index("Model"))

    st.subheader("Race Disparity Comparison Chart")

    st.bar_chart(race_disparity.set_index("Model"))


    # ==================================================
    # 13. UNDERSTANDING FAIRNESS METRICS
    # ==================================================

    st.header("13. Understanding Fairness Metrics")

    st.markdown("""
    **Demographic Parity**

    Compares positive prediction rates across demographic groups.

    **True Positive Rate (TPR)**

    Percentage of actual high-income records correctly predicted as high income.

    **False Positive Rate (FPR)**

    Percentage of actual low-income records incorrectly predicted as high income.

    **False Negative Rate (FNR)**

    Percentage of actual high-income records incorrectly predicted as low income.

    **Fairness Disparity**

    Difference between the highest and lowest group metric values.
    """)

    st.warning(
        "Fairness metrics identify statistical disparities. "
        "They do not independently establish discrimination. "
        "Removing protected attributes from model inputs does not guarantee "
        "fairness because other features may act as proxies. "
        "Different fairness metrics can also conflict."
    )


    # ==================================================
    # 14. EXPLAINABLE AI
    # ==================================================

    st.header("14. Explainable AI - Feature Importance")

    rf_classifier = random_forest.named_steps["classifier"]

    fitted_preprocessor = random_forest.named_steps["preprocessor"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    importance_values = rf_classifier.feature_importances_

    feature_importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance (%)": importance_values * 100
    }).sort_values(
        "Importance (%)",
        ascending=False
    )

    feature_importance_df["Importance (%)"] = (
        feature_importance_df["Importance (%)"].round(2)
    )

    st.subheader("Feature Importance Table")

    st.dataframe(feature_importance_df, use_container_width=True)

    st.subheader("Top 10 Important Features")

    st.bar_chart(
        feature_importance_df.head(10).set_index("Feature")[
            ["Importance (%)"]
        ]
    )

    st.info(
        "Feature importance shows how the Random Forest uses features. "
        "It does not prove causation or explain individual predictions."
    )


    # ==================================================
    # 15. PDF FAIRNESS AUDIT REPORT
    # ==================================================

    st.header("15. Downloadable PDF Fairness Audit Report")

    pdf_data = generate_pdf_report(
        comparison_df,
        gender_comparison_df,
        race_comparison_df,
        gender_disparity,
        race_disparity,
        feature_importance_df.head(20)
    )

    st.download_button(
        label="Download PDF Fairness Audit Report",
        data=pdf_data,
        file_name="algorithmic_bias_fairness_audit.pdf",
        mime="application/pdf"
    )


    # ==================================================
    # 16. DATASET BIAS ANALYSIS
    # ==================================================

    st.header("16. Dataset Bias Analysis")

    st.write(
        "This section examines how records and income labels "
        "are distributed across demographic groups."
    )

    st.subheader("Gender Group Representation")

    gender_counts = df["sex"].value_counts(dropna=False)

    gender_percentages = (
        df["sex"].value_counts(normalize=True, dropna=False) * 100
    )

    gender_representation = pd.DataFrame({
        "Records": gender_counts,
        "Percentage (%)": gender_percentages.round(2)
    })

    st.dataframe(gender_representation)

    st.bar_chart(gender_representation[["Records"]])

    st.subheader("Race Group Representation")

    race_counts = df["race"].value_counts(dropna=False)

    race_percentages = (
        df["race"].value_counts(normalize=True, dropna=False) * 100
    )

    race_representation = pd.DataFrame({
        "Records": race_counts,
        "Percentage (%)": race_percentages.round(2)
    })

    st.dataframe(race_representation)

    st.bar_chart(race_representation[["Records"]])

    st.subheader("Income Distribution by Gender")

    st.dataframe(gender_income.round(2))

    st.subheader("Income Distribution by Race")

    st.dataframe(race_income.round(2))

    st.info(
        "A smaller group representation may make fairness estimates "
        "less stable. Group size alone does not prove that a model is biased."
    )


    # ==================================================
    # 17. ADVANCED DATA VISUALIZATION
    # ==================================================

    st.header("17. Advanced Data Visualization")

    st.subheader("Age Distribution")

    age_distribution = (
        df["age"]
        .dropna()
        .value_counts()
        .sort_index()
    )

    st.line_chart(age_distribution)

    st.subheader("Hours Worked per Week")

    hours_distribution = (
        df["hours_per_week"]
        .dropna()
        .value_counts()
        .sort_index()
    )

    st.line_chart(hours_distribution)

    st.subheader("Income Distribution by Education")

    education_income = pd.crosstab(
        df["education"],
        df["income"],
        normalize="index"
    ) * 100

    st.dataframe(education_income.round(2))

    st.bar_chart(education_income)

    st.subheader("Income Distribution by Workclass")

    workclass_income = pd.crosstab(
        df["workclass"],
        df["income"],
        normalize="index"
    ) * 100

    st.dataframe(workclass_income.round(2))

    st.bar_chart(workclass_income)

    st.subheader("Model Accuracy and F1 Score")

    st.bar_chart(
        comparison_df.set_index("Model")[
            ["Accuracy (%)", "F1 Score (%)"]
        ]
    )


    # ==================================================
    # 18. BIAS MITIGATION TECHNIQUE
    # ==================================================

    st.header("18. Bias Mitigation Technique")

    st.write(
        "This experiment applies group representation reweighting "
        "to the training records. Protected attributes are used to "
        "calculate training weights but are not model input features."
    )

    # Combine sex and race to create audit groups.
    train_groups = (
        audit_train["sex"].fillna("Missing").astype(str)
        + " | "
        + audit_train["race"].fillna("Missing").astype(str)
    )

    group_counts = train_groups.value_counts()

    # Inverse square-root weighting reduces the influence
    # of group size differences without extreme inverse weights.
    sample_weights = train_groups.map(
        lambda group: 1 / np.sqrt(group_counts[group])
    ).to_numpy(dtype=float)

    # Normalize weights so their average is 1.
    sample_weights = sample_weights / sample_weights.mean()

    st.subheader("Training Group Representation")

    group_summary = pd.DataFrame({
        "Records": group_counts,
        "Training Weight": [
            round(
                sample_weights[train_groups.to_numpy() == group].mean(),
                3
            )
            for group in group_counts.index
        ]
    })

    st.dataframe(group_summary)

    mitigated_model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ])),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    with st.spinner("Training reweighted Random Forest..."):

        mitigated_model.fit(
            X_train,
            y_train,
            classifier__sample_weight=sample_weights
        )

        mitigated_predictions = mitigated_model.predict(X_test)

    st.success("Reweighted model training completed.")

    st.info(
        "Reweighting is an experimental technique. It does not guarantee "
        "fairness improvement and may affect model performance."
    )


    # ==================================================
    # 19. BEFORE VS AFTER FAIRNESS COMPARISON
    # ==================================================

    st.header("19. Before vs After Fairness Comparison")

    original_metrics = get_model_metrics(y_test, rf_predictions)

    mitigated_metrics = get_model_metrics(
        y_test,
        mitigated_predictions
    )

    before_after_performance = pd.DataFrame([
        {"Model": "Original Random Forest", **original_metrics},
        {"Model": "Reweighted Random Forest", **mitigated_metrics}
    ])

    st.subheader("Performance Comparison")

    st.dataframe(before_after_performance)

    st.bar_chart(
        before_after_performance.set_index("Model")[
            ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
        ]
    )

    original_gender_fairness = calculate_fairness(
        y_test,
        rf_predictions,
        audit_test["sex"],
        "Original Random Forest"
    )

    mitigated_gender_fairness = calculate_fairness(
        y_test,
        mitigated_predictions,
        audit_test["sex"],
        "Reweighted Random Forest"
    )

    original_race_fairness = calculate_fairness(
        y_test,
        rf_predictions,
        audit_test["race"],
        "Original Random Forest"
    )

    mitigated_race_fairness = calculate_fairness(
        y_test,
        mitigated_predictions,
        audit_test["race"],
        "Reweighted Random Forest"
    )

    gender_before_after = pd.concat([
        original_gender_fairness,
        mitigated_gender_fairness
    ], ignore_index=True)

    race_before_after = pd.concat([
        original_race_fairness,
        mitigated_race_fairness
    ], ignore_index=True)

    st.subheader("Gender Fairness Before and After")

    st.dataframe(gender_before_after)

    st.bar_chart(
        gender_before_after.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )
    )

    st.subheader("Race Fairness Before and After")

    st.dataframe(race_before_after)

    st.bar_chart(
        race_before_after.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )
    )

    gender_before_disparity = calculate_disparity(
        original_gender_fairness
    )

    gender_after_disparity = calculate_disparity(
        mitigated_gender_fairness
    )

    race_before_disparity = calculate_disparity(
        original_race_fairness
    )

    race_after_disparity = calculate_disparity(
        mitigated_race_fairness
    )

    gender_disparity_comparison = pd.concat([
        gender_before_disparity,
        gender_after_disparity
    ], ignore_index=True)

    race_disparity_comparison = pd.concat([
        race_before_disparity,
        race_after_disparity
    ], ignore_index=True)

    st.subheader("Gender Disparity Before and After")

    st.dataframe(gender_disparity_comparison)

    st.subheader("Race Disparity Before and After")

    st.dataframe(race_disparity_comparison)

    st.warning(
        "A lower disparity in one metric does not automatically mean "
        "the model is fair. Check all metrics and model performance together."
    )


    # ==================================================
    # 20. FINAL PROFESSIONAL DASHBOARD
    # ==================================================

    st.header("20. Final Professional Dashboard")

    st.subheader("Overall Model Performance")

    best_model_row = comparison_df.loc[
        comparison_df["F1 Score (%)"].idxmax()
    ]

    best_model_name = best_model_row["Model"]

    dashboard_col1, dashboard_col2, dashboard_col3 = st.columns(3)

    dashboard_col1.metric(
        "Best F1 Model",
        best_model_name
    )

    dashboard_col2.metric(
        "Best F1 Score",
        f"{best_model_row['F1 Score (%)']:.2f}%"
    )

    dashboard_col3.metric(
        "Dataset Records",
        len(df)
    )

    st.subheader("Model Performance Summary")

    st.dataframe(comparison_df)

    st.subheader("Fairness Summary")

    st.write("Gender disparity across original models:")

    st.dataframe(gender_disparity)

    st.write("Race disparity across original models:")

    st.dataframe(race_disparity)

    st.subheader("Original and Reweighted Model Summary")

    st.dataframe(before_after_performance)

    st.subheader("Bias Indicators")

    gender_gap = (
        gender_fairness_rf["Positive Prediction Rate (%)"].max()
        - gender_fairness_rf["Positive Prediction Rate (%)"].min()
    )

    race_gap = (
        race_fairness_rf["Positive Prediction Rate (%)"].max()
        - race_fairness_rf["Positive Prediction Rate (%)"].min()
    )

    final_col1, final_col2 = st.columns(2)

    final_col1.metric(
        "Random Forest Gender Prediction Rate Gap",
        f"{gender_gap:.2f}%"
    )

    final_col2.metric(
        "Random Forest Race Prediction Rate Gap",
        f"{race_gap:.2f}%"
    )

    st.subheader("Final Project Observations")

    st.write(
        "1. The application analyses demographic representation "
        "in the Adult Census Income dataset."
    )

    st.write(
        "2. Three machine learning models are compared using "
        "accuracy, precision, recall and F1 score."
    )

    st.write(
        "3. Gender and race fairness metrics are calculated "
        "using the held-out test data."
    )

    st.write(
        "4. An experimental reweighting technique is compared "
        "with the original Random Forest model."
    )

    st.write(
        "5. Fairness and predictive performance should be considered "
        "together when evaluating a machine learning system."
    )

    # Download final dashboard summary as CSV.
    final_summary = pd.concat([
        comparison_df,
        before_after_performance
    ], ignore_index=True)

    final_csv = final_summary.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Final Dashboard Summary",
        data=final_csv,
        file_name="algorithmic_bias_final_summary.csv",
        mime="text/csv"
    )

    st.success(
        "Algorithmic Bias Observatory: Sections 1–20 completed!"
    )


except Exception as error:

    st.error("Unable to analyse the dataset.")

    st.exception(error)
