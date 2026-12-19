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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide"
)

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

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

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

        table = Table(
            table_data,
            repeatRows=1
        )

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

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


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

    st.dataframe(
        gender_income.round(2),
        use_container_width=True
    )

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

    st.dataframe(
        race_income.round(2),
        use_container_width=True
    )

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

    X = df.drop(
        columns=["income", "sex", "race"]
    )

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

    accuracy = accuracy_score(y_test, rf_predictions)

    precision = precision_score(
        y_test,
        rf_predictions,
        pos_label=POSITIVE_LABEL,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        rf_predictions,
        pos_label=POSITIVE_LABEL,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        rf_predictions,
        pos_label=POSITIVE_LABEL,
        zero_division=0
    )

    st.subheader("Random Forest Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")

    c2.metric("Precision", f"{precision * 100:.2f}%")

    c3.metric("Recall", f"{recall * 100:.2f}%")

    c4.metric("F1 Score", f"{f1 * 100:.2f}%")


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
        y_test,
        rf_predictions,
        audit_test["sex"],
        "Random Forest"
    )

    race_fairness_rf = calculate_fairness(
        y_test,
        rf_predictions,
        audit_test["race"],
        "Random Forest"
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

                "Accuracy (%)": round(
                    accuracy_score(y_test, model_predictions) * 100, 2
                ),

                "Precision (%)": round(
                    precision_score(
                        y_test,
                        model_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0
                    ) * 100, 2
                ),

                "Recall (%)": round(
                    recall_score(
                        y_test,
                        model_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0
                    ) * 100, 2
                ),

                "F1 Score (%)": round(
                    f1_score(
                        y_test,
                        model_predictions,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0
                    ) * 100, 2
                )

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
                y_test,
                predictions,
                audit_test["sex"],
                model_name
            )
        )

    gender_comparison_df = pd.concat(
        gender_results,
        ignore_index=True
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
                y_test,
                predictions,
                audit_test["race"],
                model_name
            )
        )

    race_comparison_df = pd.concat(
        race_results,
        ignore_index=True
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

    gender_disparity = calculate_disparity(
        gender_comparison_df
    )

    race_disparity = calculate_disparity(
        race_comparison_df
    )

    st.subheader("Gender Fairness Disparity")

    st.dataframe(gender_disparity)

    st.subheader("Race Fairness Disparity")

    st.dataframe(race_disparity)

    st.subheader("Gender Disparity Comparison Chart")

    st.bar_chart(
        gender_disparity.set_index("Model")
    )

    st.subheader("Race Disparity Comparison Chart")

    st.bar_chart(
        race_disparity.set_index("Model")
    )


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

    st.dataframe(
        feature_importance_df,
        use_container_width=True
    )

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

    st.success(
        "Algorithmic Bias Observatory analysis completed successfully!"
    )


except Exception as error:

    st.error("Unable to analyse the dataset.")

    st.exception(error)
