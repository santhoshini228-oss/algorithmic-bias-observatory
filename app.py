import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Algorithmic Bias Observatory")
st.write("Analyze datasets and identify potential algorithmic bias.")

st.sidebar.header("Navigation")

page = st.sidebar.selectbox(
    "Choose Section",
    [
        "Home",
        "Upload Dataset",
        "Data Analysis",
        "Bias Detection",
        "Fairness Report"
    ]
)

if "data" not in st.session_state:
    st.session_state.data = None

if page == "Home":
    st.header("Welcome")
    st.write(
        "This platform helps analyze datasets "
        "and identify possible fairness issues."
    )

    st.info("Upload a CSV dataset to begin.")

elif page == "Upload Dataset":
    st.header("Upload Dataset")

    file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if file:
        try:
            df = pd.read_csv(file)
            st.session_state.data = df

            st.success("Dataset uploaded successfully!")
            st.dataframe(df.head(20))

            st.write("Rows:", df.shape[0])
            st.write("Columns:", df.shape[1])

        except Exception as e:
            st.error(f"Upload error: {e}")

elif page == "Data Analysis":
    st.header("Dataset Analysis")

    df = st.session_state.data

    if df is not None:
        st.write("Dataset Overview")
        st.dataframe(df.describe(include="all"))

        st.write("Missing Values")
        st.dataframe(df.isnull().sum())

    else:
        st.warning("Please upload a dataset first.")

elif page == "Bias Detection":
    st.header("Bias Detection")

    df = st.session_state.data

    if df is not None:
        column = st.selectbox(
            "Select demographic column",
            df.columns
        )

        st.subheader("Group Distribution")

        counts = df[column].value_counts()
        st.bar_chart(counts)

        st.write("Group counts:")
        st.dataframe(counts)

        st.info(
            "Group distribution alone does not prove "
            "algorithmic discrimination."
        )

    else:
        st.warning("Upload a dataset first.")

elif page == "Fairness Report":
    st.header("Fairness Report")

    df = st.session_state.data

    if df is not None:
        st.write("Dataset Summary")

        report = df.describe(include="all").to_string()

        st.text(report)

        pdf_text = (
            "ALGORITHMIC BIAS OBSERVATORY\n\n"
            "Dataset Summary\n\n" + report
        )

        st.download_button(
            "Download Analysis Report",
            data=pdf_text,
            file_name="fairness_report.txt",
            mime="text/plain"
        )

    else:
        st.warning("Upload a dataset first.")

st.divider()

st.caption(
    "Algorithmic Bias Observatory | "
    "Fairness and Transparency Analysis"
)
