import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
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
    "An AI-powered platform to analyse fairness "
    "and detect bias in machine learning models."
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

        # Clean dataset labels
        df["income"] = (
            df["income"]
            .astype(str)
            .str.strip()
            .str.rstrip(".")
        )

        df = df[
            df["income"].isin(["<=50K", ">50K"])
        ].copy()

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
                    "income labels, not proven algorithmic "
                    "discrimination."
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
            "Training a Random Forest model to predict income."
        )

        # Prepare features and target

        X = df.drop(columns=["income"])

        y = df["income"]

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

        # Split dataset

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Train model

        with st.spinner("Training machine learning model..."):

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

        # --------------------------------------------------
        # MODEL PERFORMANCE
        # --------------------------------------------------

        accuracy = accuracy_score(y_test, predictions)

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

        st.subheader("Model Performance")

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
            columns=["Predicted <=50K", "Predicted >50K"]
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
        st.subheader("Section 8: Model Fairness Evaluation")

        def calculate_group_fairness(attribute):
            results = []

            for group in X_test[attribute].dropna().unique():
                mask = X_test[attribute].eq(group).to_numpy()

                actual = y_test.to_numpy()[mask]
                predicted = predictions[mask]

                tn, fp, fn, tp = confusion_matrix(
                    actual,
                    predicted,
                    labels=["<=50K", ">50K"]
                ).ravel()

                total = len(actual)

                results.append({
                    "Group": group,
                    "Test Samples": total,
                    "Positive Prediction Rate (%)":
                        round(np.mean(predicted == ">50K") * 100, 2),
                    "True Positive Rate (%)":
                        round(tp / (tp + fn) * 100, 2)
                        if (tp + fn) > 0 else 0,
                    "False Positive Rate (%)":
                        round(fp / (fp + tn) * 100, 2)
                        if (fp + tn) > 0 else 0,
                    "False Negative Rate (%)":
                        round(fn / (fn + tp) * 100, 2)
                        if (fn + tp) > 0 else 0
                })

            return pd.DataFrame(results)

        st.write("### Gender-wise Fairness Analysis")
        gender_results = calculate_group_fairness("sex")
        st.dataframe(gender_results, use_container_width=True)

        st.write("### Race-wise Fairness Analysis")
        race_results = calculate_group_fairness("race")
        st.dataframe(race_results, use_container_width=True)

        st.write("### Gender Positive Prediction Rate")
        st.bar_chart(
            gender_results.set_index("Group")[
                "Positive Prediction Rate (%)"
            ]
        )

        st.write("### Race Positive Prediction Rate")
        st.bar_chart(
            race_results.set_index("Group")[
                "Positive Prediction Rate (%)"
            ]
        )
        # --------------------------------------------------
        # 9. MULTIPLE MACHINE LEARNING MODEL COMPARISON
        # --------------------------------------------------

        st.header("9. Machine Learning Model Comparison")

        st.write(
            "Compare Random Forest, Logistic Regression "
            "and Decision Tree performance."
        )

        models = {
            "Random Forest": model,
            "Logistic Regression": Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),
            "Decision Tree": Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("classifier", DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced"
                ))
            ])
        }

        comparison_results = []

        for model_name, current_model in models.items():

            if model_name != "Random Forest":
                current_model.fit(X_train, y_train)

            model_predictions = current_model.predict(X_test)

            comparison_results.append({
                "Model": model_name,
                "Accuracy (%)": round(
                    accuracy_score(
                        y_test, model_predictions
                    ) * 100, 2
                ),
                "Precision (%)": round(
                    precision_score(
                        y_test,
                        model_predictions,
                        pos_label=">50K",
                        zero_division=0
                    ) * 100, 2
                ),
                "Recall (%)": round(
                    recall_score(
                        y_test,
                        model_predictions,
                        pos_label=">50K",
                        zero_division=0
                    ) * 100, 2
                ),
                "F1 Score (%)": round(
                    f1_score(
                        y_test,
                        model_predictions,
                        pos_label=">50K",
                        zero_division=0
                    ) * 100, 2
                )
            })

        comparison_df = pd.DataFrame(comparison_results)

        st.subheader("Model Performance Comparison")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")["Accuracy (%)"]
        )

        st.subheader("F1 Score Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")["F1 Score (%)"]
        )
        st.success(
            "Machine Learning Model trained successfully!"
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
