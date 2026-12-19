import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Algorithmic Bias Observatory")
st.write("An AI-powered platform to analyse fairness and detect bias in machine learning models.")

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
            na_values="?"
        )

        st.success("Dataset loaded successfully!")

        st.header("2. Dataset Overview")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", len(df))
        col2.metric("Total Features", len(df.columns))
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("3. Income Distribution")

        income_counts = df["income"].value_counts()
        st.bar_chart(income_counts)

        st.header("4. Gender Fairness Analysis")

        gender_income = pd.crosstab(
            df["sex"],
            df["income"],
            normalize="index"
        ) * 100

        st.write("Income distribution by gender (%)")
        st.dataframe(gender_income)

        st.bar_chart(gender_income)

        st.header("5. Race Fairness Analysis")

        race_income = pd.crosstab(
            df["race"],
            df["income"],
            normalize="index"
        ) * 100

        st.write("Income distribution by race (%)")
        st.dataframe(race_income)

        st.bar_chart(race_income)

        st.header("6. Fairness Observation")

        if ">50K" in gender_income.columns:
            rates = gender_income[">50K"].dropna()

            if len(rates) >= 2:
                difference = rates.max() - rates.min()

                st.metric(
                    "Gender income-rate difference",
                    f"{difference:.2f}%"
                )

                st.info(
                    "This measures differences in observed income "
                    "labels, not proven algorithmic discrimination."
                )

        st.success("Fairness analysis completed!")

    except Exception as e:
        st.error(f"Unable to analyse the dataset: {e}")

else:
    st.info("Please upload your adult.data file to begin the analysis.")
