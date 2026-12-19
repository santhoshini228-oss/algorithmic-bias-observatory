import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    make_scorer
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Algorithmic Bias Observatory")

st.write(
    "An AI-powered platform to analyse fairness, "
    "detect demographic disparities and evaluate "
    "machine learning models."
)


# --------------------------------------------------
# 1. DATASET UPLOAD
# --------------------------------------------------

st.header("1. Upload your Adult Census Income Dataset")

uploaded_file = st.file_uploader(
    "Upload adult.data",
    type=["data", "csv"]
)


if uploaded_file is not None:

    columns = [
        "age", "workclass", "fnlwgt", "education",
        "education_num", "marital_status", "occupation",
        "relationship", "race", "sex", "capital_gain",
        "capital_loss", "hours_per_week", "native_country",
        "income"
    ]

    try:

        df = pd.read_csv(
            uploaded_file,
            names=columns,
            skipinitialspace=True,
            na_values="?",
            comment="|"
        )

        # Clean income labels

        df["income"] = (
            df["income"]
            .astype(str)
            .str.strip()
            .str.rstrip(".")
        )

        df = df[
            df["income"].isin(["<=50K", ">50K"])
        ].copy()

        df = df.reset_index(drop=True)

        if df.empty:
            st.error("No valid income records found.")
            st.stop()

        st.success("Dataset loaded successfully!")


        # --------------------------------------------------
        # 2. DATASET OVERVIEW
        # --------------------------------------------------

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


        # --------------------------------------------------
        # 3. INCOME DISTRIBUTION
        # --------------------------------------------------

        st.header("3. Income Distribution")

        income_counts = df["income"].value_counts()

        st.bar_chart(income_counts)


        # --------------------------------------------------
        # 4. GENDER FAIRNESS ANALYSIS
        # --------------------------------------------------

        st.header("4. Gender Fairness Analysis")

        gender_income = pd.crosstab(
            df["sex"],
            df["income"],
            normalize="index"
        ) * 100

        st.write("Income distribution by gender (%)")

        st.dataframe(
            gender_income.round(2),
            use_container_width=True
        )

        st.bar_chart(gender_income)


        # --------------------------------------------------
        # 5. RACE FAIRNESS ANALYSIS
        # --------------------------------------------------

        st.header("5. Race Fairness Analysis")

        race_income = pd.crosstab(
            df["race"],
            df["income"],
            normalize="index"
        ) * 100

        st.write("Income distribution by race (%)")

        st.dataframe(
            race_income.round(2),
            use_container_width=True
        )

        st.bar_chart(race_income)


        # --------------------------------------------------
        # 6. FAIRNESS OBSERVATION
        # --------------------------------------------------

        st.header("6. Fairness Observation")

        if ">50K" in gender_income.columns:

            rates = gender_income[">50K"].dropna()

            if len(rates) >= 2:

                difference = rates.max() - rates.min()

                st.metric(
                    "Gender Income-Rate Difference",
                    f"{difference:.2f}%"
                )

                st.info(
                    "This measures differences in observed "
                    "income labels. It does not prove "
                    "algorithmic discrimination."
                )

        if ">50K" in race_income.columns:

            race_rates = race_income[">50K"].dropna()

            if len(race_rates) >= 2:

                race_difference = (
                    race_rates.max() - race_rates.min()
                )

                st.metric(
                    "Race Income-Rate Difference",
                    f"{race_difference:.2f}%"
                )


        # --------------------------------------------------
        # 7. MACHINE LEARNING MODEL
        # --------------------------------------------------

        st.header("7. Machine Learning Model")

        st.write(
            "Training a Random Forest classifier "
            "to predict income."
        )

        # Keep protected attributes separately for auditing.
        # Do not directly provide sex and race to the models.

        X = df.drop(
            columns=["income", "sex", "race"]
        )

        y = df["income"]

        audit_data = df[["sex", "race"]].copy()

        # Split indices to preserve matching audit records.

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

        audit_test = audit_data.iloc[test_indices].reset_index(
            drop=True
        )

        numerical_features = X.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object"]
        ).columns.tolist()


        # Numerical preprocessing

        numerical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                )
            ]
        )


        # Categorical preprocessing

        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )


        # Combine preprocessing

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numerical_transformer,
                    numerical_features
                ),
                (
                    "cat",
                    categorical_transformer,
                    categorical_features
                )
            ]
        )


        # Random Forest model

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),

                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=42,
                        class_weight="balanced"
                    )
                )
            ]
        )


        # Train Random Forest

        with st.spinner("Training Random Forest model..."):

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)


        # --------------------------------------------------
        # MODEL PERFORMANCE
        # --------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            pos_label=">50K",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label=">50K",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label=">50K",
            zero_division=0
        )

        st.subheader("Random Forest Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

        col4.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )


        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=["<=50K", ">50K"]
        )

        confusion_df = pd.DataFrame(
            cm,
            index=["Actual <=50K", "Actual >50K"],
            columns=[
                "Predicted <=50K",
                "Predicted >50K"
            ]
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )


        # --------------------------------------------------
        # CLASSIFICATION REPORT
        # --------------------------------------------------

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            zero_division=0,
            output_dict=True
        )

        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True
        )


        st.success(
            "Random Forest model trained successfully!"
        )


        # --------------------------------------------------
        # FAIRNESS CALCULATION FUNCTION
        # --------------------------------------------------

        def calculate_fairness(
            actual,
            predicted,
            protected_attribute,
            model_name
        ):

            fairness_results = []

            fairness_data = pd.DataFrame({
                "Actual": np.asarray(actual),
                "Predicted": np.asarray(predicted),
                "Group": np.asarray(protected_attribute)
            })

            for group in sorted(
                fairness_data["Group"].dropna().unique()
            ):

                group_data = fairness_data[
                    fairness_data["Group"] == group
                ]

                actual_positive = (
                    group_data["Actual"] == ">50K"
                )

                predicted_positive = (
                    group_data["Predicted"] == ">50K"
                )

                actual_negative = ~actual_positive

                predicted_negative = ~predicted_positive

                # Demographic parity

                positive_prediction_rate = (
                    predicted_positive.mean() * 100
                )

                # True Positive Rate

                if actual_positive.sum() > 0:

                    tpr = (
                        (
                            actual_positive
                            & predicted_positive
                        ).sum()
                        / actual_positive.sum()
                    ) * 100

                else:
                    tpr = np.nan

                # False Positive Rate

                if actual_negative.sum() > 0:

                    fpr = (
                        (
                            actual_negative
                            & predicted_positive
                        ).sum()
                        / actual_negative.sum()
                    ) * 100

                else:
                    fpr = np.nan

                # False Negative Rate

                if actual_positive.sum() > 0:

                    fnr = (
                        (
                            actual_positive
                            & predicted_negative
                        ).sum()
                        / actual_positive.sum()
                    ) * 100

                else:
                    fnr = np.nan

                fairness_results.append({

                    "Model": model_name,

                    "Group": group,

                    "Records": len(group_data),

                    "Positive Prediction Rate (%)":
                        round(
                            positive_prediction_rate, 2
                        ),

                    "TPR (%)":
                        round(tpr, 2),

                    "FPR (%)":
                        round(fpr, 2),

                    "FNR (%)":
                        round(fnr, 2)

                })

            return pd.DataFrame(fairness_results)


        # --------------------------------------------------
        # 8. FAIRNESS ANALYSIS
        # --------------------------------------------------

        st.header("8. Fairness Analysis")

        st.write(
            "Evaluate Random Forest predictions "
            "across demographic groups."
        )


        # Gender fairness

        st.subheader("Gender Fairness Evaluation")

        gender_fairness = calculate_fairness(
            y_test,
            predictions,
            audit_test["sex"],
            "Random Forest"
        )

        st.dataframe(
            gender_fairness,
            use_container_width=True
        )

        st.bar_chart(
            gender_fairness.set_index("Group")[
                "Positive Prediction Rate (%)"
            ]
        )


        # Race fairness

        st.subheader("Race Fairness Evaluation")

        race_fairness = calculate_fairness(
            y_test,
            predictions,
            audit_test["race"],
            "Random Forest"
        )

        st.dataframe(
            race_fairness,
            use_container_width=True
        )

        st.bar_chart(
            race_fairness.set_index("Group")[
                "Positive Prediction Rate (%)"
            ]
        )


        # --------------------------------------------------
        # 9. MULTIPLE MACHINE LEARNING MODEL COMPARISON
        # --------------------------------------------------

        st.header(
            "9. Multiple Machine Learning Model Comparison"
        )

        st.write(
            "Compare Random Forest, Logistic Regression "
            "and Decision Tree using the same test dataset."
        )


        models = {

            "Random Forest": model,

            "Logistic Regression": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),

                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=42
                        )
                    )
                ]
            ),

            "Decision Tree": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),

                    (
                        "classifier",
                        DecisionTreeClassifier(
                            random_state=42,
                            class_weight="balanced"
                        )
                    )
                ]
            )

        }


        comparison_results = []

        model_predictions_by_name = {}


        with st.spinner(
            "Training and comparing all three models..."
        ):

            for model_name, current_model in models.items():

                if model_name != "Random Forest":

                    current_model.fit(
                        X_train,
                        y_train
                    )

                model_predictions = current_model.predict(
                    X_test
                )

                # Store predictions for fairness evaluation

                model_predictions_by_name[
                    model_name
                ] = model_predictions


                comparison_results.append({

                    "Model": model_name,

                    "Accuracy (%)": round(
                        accuracy_score(
                            y_test,
                            model_predictions
                        ) * 100,
                        2
                    ),

                    "Precision (%)": round(
                        precision_score(
                            y_test,
                            model_predictions,
                            pos_label=">50K",
                            zero_division=0
                        ) * 100,
                        2
                    ),

                    "Recall (%)": round(
                        recall_score(
                            y_test,
                            model_predictions,
                            pos_label=">50K",
                            zero_division=0
                        ) * 100,
                        2
                    ),

                    "F1 Score (%)": round(
                        f1_score(
                            y_test,
                            model_predictions,
                            pos_label=">50K",
                            zero_division=0
                        ) * 100,
                        2
                    )

                })


        comparison_df = pd.DataFrame(
            comparison_results
        )


        # Performance table

        st.subheader("Model Performance Comparison")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )


        # Accuracy chart

        st.subheader("Accuracy Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")[
                "Accuracy (%)"
            ]
        )


        # F1 chart

        st.subheader("F1 Score Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")[
                "F1 Score (%)"
            ]
        )


        # --------------------------------------------------
        # 10. GENDER FAIRNESS COMPARISON
        # --------------------------------------------------

        st.header(
            "10. Gender Fairness Comparison Across Models"
        )

        st.write(
            "Compare gender-wise prediction fairness "
            "across all three machine learning models."
        )


        all_gender_results = []

        for model_name, model_predictions in (
            model_predictions_by_name.items()
        ):

            gender_results = calculate_fairness(
                y_test,
                model_predictions,
                audit_test["sex"],
                model_name
            )

            all_gender_results.append(
                gender_results
            )


        gender_comparison_df = pd.concat(
            all_gender_results,
            ignore_index=True
        )


        st.subheader("Gender-wise Fairness Table")

        st.dataframe(
            gender_comparison_df,
            use_container_width=True
        )


        st.subheader(
            "Gender-wise Positive Prediction Rate"
        )

        gender_chart = gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )

        st.bar_chart(gender_chart)


        st.subheader("Gender-wise True Positive Rate")

        gender_tpr_chart = gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="TPR (%)"
        )

        st.bar_chart(gender_tpr_chart)


        st.subheader("Gender-wise False Positive Rate")

        gender_fpr_chart = gender_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="FPR (%)"
        )

        st.bar_chart(gender_fpr_chart)


        # --------------------------------------------------
        # 11. RACE FAIRNESS COMPARISON
        # --------------------------------------------------

        st.header(
            "11. Race Fairness Comparison Across Models"
        )

        st.write(
            "Compare race-wise prediction fairness "
            "across all three machine learning models."
        )


        all_race_results = []

        for model_name, model_predictions in (
            model_predictions_by_name.items()
        ):

            race_results = calculate_fairness(
                y_test,
                model_predictions,
                audit_test["race"],
                model_name
            )

            all_race_results.append(
                race_results
            )


        race_comparison_df = pd.concat(
            all_race_results,
            ignore_index=True
        )


        st.subheader("Race-wise Fairness Table")

        st.dataframe(
            race_comparison_df,
            use_container_width=True
        )


        st.subheader(
            "Race-wise Positive Prediction Rate"
        )

        race_chart = race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="Positive Prediction Rate (%)"
        )

        st.bar_chart(race_chart)


        st.subheader("Race-wise True Positive Rate")

        race_tpr_chart = race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="TPR (%)"
        )

        st.bar_chart(race_tpr_chart)


        st.subheader("Race-wise False Positive Rate")

        race_fpr_chart = race_comparison_df.pivot(
            index="Group",
            columns="Model",
            values="FPR (%)"
        )

        st.bar_chart(race_fpr_chart)


        # --------------------------------------------------
        # 12. FAIRNESS DISPARITY COMPARISON
        # --------------------------------------------------

        st.header(
            "12. Fairness Disparity Comparison"
        )

        st.write(
            "Measure the difference between the highest "
            "and lowest demographic group rates."
        )


        def calculate_disparity(
            fairness_dataframe,
            attribute_name
        ):

            disparity_results = []

            metrics = [
                "Positive Prediction Rate (%)",
                "TPR (%)",
                "FPR (%)",
                "FNR (%)"
            ]

            for model_name in fairness_dataframe["Model"].unique():

                model_data = fairness_dataframe[
                    fairness_dataframe["Model"] == model_name
                ]

                result = {
                    "Model": model_name
                }

                for metric in metrics:

                    values = model_data[metric].dropna()

                    if len(values) >= 2:

                        disparity = (
                            values.max() - values.min()
                        )

                        result[
                            metric + " Disparity"
                        ] = round(disparity, 2)

                    else:

                        result[
                            metric + " Disparity"
                        ] = np.nan

                disparity_results.append(result)

            return pd.DataFrame(disparity_results)


        # Gender disparity

        st.subheader("Gender Fairness Disparity")

        gender_disparity = calculate_disparity(
            gender_comparison_df,
            "Gender"
        )

        st.dataframe(
            gender_disparity,
            use_container_width=True
        )


        # Race disparity

        st.subheader("Race Fairness Disparity")

        race_disparity = calculate_disparity(
            race_comparison_df,
            "Race"
        )

        st.dataframe(
            race_disparity,
            use_container_width=True
        )


        st.subheader("Gender Disparity Comparison Chart")

        st.bar_chart(
            gender_disparity.set_index("Model")
        )


        st.subheader("Race Disparity Comparison Chart")

        st.bar_chart(
            race_disparity.set_index("Model")
        )


        # --------------------------------------------------
        # 13. FAIRNESS EXPLANATION
        # --------------------------------------------------

        st.header("13. Understanding Fairness Metrics")

        st.markdown(
            """
            **Demographic Parity**

            Measures whether different demographic groups
            receive positive predictions at similar rates.

            **True Positive Rate (TPR)**

            Measures the percentage of actual high-income
            individuals correctly predicted as high-income.

            **False Positive Rate (FPR)**

            Measures the percentage of actual low-income
            individuals incorrectly predicted as high-income.

            **False Negative Rate (FNR)**

            Measures the percentage of actual high-income
            individuals incorrectly predicted as low-income.

            **Fairness Disparity**

            Measures the difference between the highest
            and lowest group metric values.
            """
        )


        st.warning(
            "Fairness metrics identify statistical disparities. "
            "They do not independently establish discrimination. "
            "Removing protected attributes from model inputs "
            "also does not guarantee fairness because other "
            "features may act as proxies."
        )

        # --------------------------------------------------
        # 14. EXPLAINABLE AI (XAI)
        # --------------------------------------------------

        st.header("14. Explainable AI - Feature Importance")

        st.write(
            "Understand which input features influence "
            "the Random Forest income predictions."
        )

        with st.spinner("Calculating feature importance..."):

            importance_result = permutation_importance(
                model,
                X_test,
                y_test,
                scoring=make_scorer(
                f1_score,
                pos_label=">50K",
                zero_division=0
                ),
                n_repeats=5,
                random_state=42,
                n_jobs=-1
            )

        importance_df = pd.DataFrame({
            "Feature": X_test.columns,
            "Importance": importance_result.importances_mean
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.subheader("Feature Importance Table")

        st.dataframe(
            importance_df.round(4),
            use_container_width=True
        )

        st.subheader("Feature Importance Chart")

        st.bar_chart(
            importance_df.set_index("Feature")
        )

        st.info(
            "Permutation importance measures how much "
            "model performance changes when a feature's "
            "values are shuffled. Higher values indicate "
            "greater predictive importance. This does not "
            "prove causation or explain individual predictions."
        )
        # --------------------------------------------------
        # 15. DOWNLOADABLE PDF FAIRNESS AUDIT REPORT
        # --------------------------------------------------

        st.header("15. Downloadable PDF Fairness Audit Report")

        st.write(
            "Generate a PDF report containing dataset "
            "analysis, model performance, fairness results "
            "and Explainable AI findings."
        )

        def generate_fairness_report():

            pdf_buffer = BytesIO()

            document = SimpleDocTemplate(
                pdf_buffer,
                pagesize=A4,
                rightMargin=35,
                leftMargin=35,
                topMargin=35,
                bottomMargin=35
            )

            styles = getSampleStyleSheet()

            story = []

            story.append(
                Paragraph(
                    "Algorithmic Bias Observatory",
                    styles["Title"]
                )
            )

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "AI Fairness Audit Report",
                    styles["Heading1"]
                )
            )

            story.append(Spacer(1, 15))

            story.append(
                Paragraph(
                    "Dataset: UCI Adult Census Income Dataset",
                    styles["Normal"]
                )
            )

            story.append(Spacer(1, 15))

            def add_table(title, dataframe):

                story.append(
                    Paragraph(
                        title,
                        styles["Heading2"]
                    )
                )

                story.append(Spacer(1, 8))

                if dataframe.empty:

                    story.append(
                        Paragraph(
                            "No data available.",
                            styles["Normal"]
                        )
                    )

                    return

                table_data = [
                    [
                        Paragraph(
                            str(column),
                            styles["BodyText"]
                        )
                        for column in dataframe.columns
                    ]
                ]

                for _, row in dataframe.iterrows():

                    table_data.append([
                        Paragraph(
                            str(value),
                            styles["BodyText"]
                        )
                        for value in row
                    ])

                available_width = A4[0] - 70

                column_width = (
                    available_width / len(dataframe.columns)
                )

                report_table = Table(
                    table_data,
                    colWidths=[
                        column_width
                    ] * len(dataframe.columns),
                    repeatRows=1
                )

                report_table.setStyle(
                    TableStyle([
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            colors.lightblue
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            colors.grey
                        ),
                        (
                            "VALIGN",
                            (0, 0),
                            (-1, -1),
                            "TOP"
                        ),
                        (
                            "FONTSIZE",
                            (0, 0),
                            (-1, -1),
                            7
                        ),
                        (
                            "LEFTPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                        (
                            "RIGHTPADDING",
                            (0, 0),
                            (-1, -1),
                            5
                        ),
                    ])
                )

                story.append(report_table)

                story.append(Spacer(1, 15))


            # Dataset overview

            dataset_summary = pd.DataFrame({
                "Metric": [
                    "Total Records",
                    "Total Features",
                    "Missing Values"
                ],
                "Value": [
                    len(df),
                    len(df.columns),
                    int(df.isnull().sum().sum())
                ]
            })

            add_table(
                "1. Dataset Overview",
                dataset_summary
            )


            # Income distribution

            income_summary = (
                df["income"]
                .value_counts()
                .reset_index()
            )

            income_summary.columns = [
                "Income Category",
                "Number of Records"
            ]

            add_table(
                "2. Income Distribution",
                income_summary
            )


            # Model performance

            add_table(
                "3. Machine Learning Model Performance",
                comparison_df
            )


            # Gender fairness

            add_table(
                "4. Gender Fairness Comparison",
                gender_comparison_df
            )


            # Race fairness

            add_table(
                "5. Race Fairness Comparison",
                race_comparison_df
            )


            # Fairness disparity

            add_table(
                "6. Gender Fairness Disparity",
                gender_disparity
            )

            add_table(
                "7. Race Fairness Disparity",
                race_disparity
            )


            # Explainable AI

            add_table(
                "8. Explainable AI - Feature Importance",
                importance_df
            )


            # Responsible AI observations

            story.append(
                Paragraph(
                    "9. Responsible AI Observations",
                    styles["Heading2"]
                )
            )

            story.append(Spacer(1, 8))

            observations = [
                "Fairness metrics identify statistical "
                "differences between demographic groups.",

                "Demographic parity compares positive "
                "prediction rates across groups.",

                "Equal opportunity examines differences "
                "in true positive rates.",

                "Equalized odds considers both true positive "
                "rates and false positive rates.",

                "Statistical disparities do not independently "
                "prove discrimination.",

                "Removing protected attributes from model "
                "inputs does not guarantee fairness because "
                "other features may act as proxies.",

                "Model performance and fairness should be "
                "considered together."
            ]

            for observation in observations:

                story.append(
                    Paragraph(
                        "• " + observation,
                        styles["Normal"]
                    )
                )

                story.append(Spacer(1, 7))


            story.append(Spacer(1, 15))

            story.append(
                Paragraph(
                    "End of Algorithmic Bias Audit Report",
                    styles["Italic"]
                )
            )


            document.build(story)

            pdf_buffer.seek(0)

            return pdf_buffer.getvalue()


        # Generate PDF

        try:

            pdf_report = generate_fairness_report()

            st.download_button(
                label="📄 Download Fairness Audit Report (PDF)",
                data=pdf_report,
                file_name="Algorithmic_Bias_Fairness_Report.pdf",
                mime="application/pdf"
            )

            st.success(
                "Fairness audit report generated successfully!"
            )

        except Exception as pdf_error:

            st.error(
                f"PDF generation failed: {pdf_error}"
            )
        st.success(
            "Algorithmic Bias Observatory analysis completed!"
        )


    except Exception as e:

        st.error(
            f"Unable to analyse the dataset: {e}"
        )


else:

    st.info(
        "Please upload your adult.data file "
        "to begin the analysis."
    )
