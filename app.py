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


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Algorithmic Bias Observatory",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)
import streamlit as st

st.markdown("""
<style>

/* =========================================
   PREMIUM DARK NAVY + PURPLE + CYAN THEME
========================================= */

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(124, 58, 237, 0.16), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(6, 182, 212, 0.12), transparent 35%),
        linear-gradient(135deg, #080B18 0%, #0D1225 50%, #111A35 100%);
    color: #F1F5F9;
}

/* Main container */

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Headings */

h1 {
    color: #FFFFFF !important;
    font-size: 2.5rem !important;
    font-weight: 850 !important;
    letter-spacing: -1.5px;
}

h2 {
    color: #A78BFA !important;
    font-weight: 750 !important;
}

h3 {
    color: #67E8F9 !important;
    font-weight: 700 !important;
}

/* Paragraphs */

p, label, .stMarkdown {
    color: #CBD5E1;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0B1020 0%,
        #11162B 55%,
        #17132F 100%
    );
    border-right: 1px solid rgba(139, 92, 246, 0.25);
}

[data-testid="stSidebar"] * {
    color: #DCE5F5;
}

/* Sidebar navigation */

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #A5B4FC;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(30, 41, 75, 0.95),
        rgba(37, 31, 75, 0.95)
    );

    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 18px;
    padding: 22px;

    box-shadow:
        0 8px 30px rgba(0, 0, 0, 0.25),
        0 0 15px rgba(124, 58, 237, 0.08);

    transition: all 0.3s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #8B5CF6;
    transform: translateY(-4px);
    box-shadow: 0 10px 30px rgba(139, 92, 246, 0.2);
}

[data-testid="stMetricLabel"] {
    color: #A5B4FC !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #67E8F9 !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

[data-testid="stMetricDelta"] {
    color: #34D399 !important;
}

/* Buttons */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(
        110deg,
        #7C3AED 0%,
        #6366F1 50%,
        #0891B2 100%
    );

    color: white !important;
    border: 1px solid rgba(167, 139, 250, 0.3);
    border-radius: 12px;

    padding: 11px 22px;
    font-weight: 700;

    box-shadow: 0 5px 20px rgba(99, 102, 241, 0.2);

    transition: all 0.25s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: linear-gradient(
        110deg,
        #9333EA,
        #6366F1,
        #06B6D4
    );

    border-color: #67E8F9;
    box-shadow: 0 5px 25px rgba(6, 182, 212, 0.25);
    transform: translateY(-2px);
}

.stDownloadButton button {
    width: 100%;
    min-height: 48px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: rgba(25, 32, 60, 0.8);
    border: 1px dashed #8B5CF6;
    border-radius: 16px;
    padding: 20px;
}

[data-testid="stFileUploader"]:hover {
    border-color: #22D3EE;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    background: #111A30;
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 14px;
    overflow: hidden;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    background: rgba(20, 27, 52, 0.9);
    border-radius: 12px;
    gap: 8px;
    padding: 6px;
}

.stTabs [data-baseweb="tab"] {
    color: #94A3B8;
    font-weight: 650;
    border-radius: 8px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(110deg, #6D28D9, #4338CA) !important;
    color: white !important;
}

/* Input fields */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #151D35 !important;
    color: #F1F5F9 !important;
    border: 1px solid #39466B !important;
    border-radius: 10px !important;
}

/* Alerts */

[data-testid="stAlert"] {
    background: rgba(30, 41, 75, 0.75);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 14px;
    color: #E2E8F0;
}

/* Progress bars */

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #7C3AED, #22D3EE);
}

/* Expanders */

[data-testid="stExpander"] {
    background: rgba(20, 27, 52, 0.85);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 14px;
}

/* Dividers */

hr {
    border-color: rgba(139, 92, 246, 0.25);
}

/* Charts background */

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background: rgba(17, 26, 48, 0.55);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 14px;
    padding: 12px;
}

/* Scrollbar */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #0B1020;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(#7C3AED, #0891B2);
    border-radius: 10px;
}

/* Selection */

::selection {
    background: #7C3AED;
    color: white;
}

/* Footer spacing */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# PREMIUM DASHBOARD HEADER
# =========================================

st.markdown("""
<div style="
    background: linear-gradient(
        120deg,
        rgba(109,40,217,0.22),
        rgba(30,41,75,0.55),
        rgba(8,145,178,0.18)
    );
    border: 1px solid rgba(139,92,246,0.35);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
">

    <div style="
        color: #67E8F9;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 3px;
        margin-bottom: 10px;
    ">
        AI • ETHICS • FAIRNESS • ANALYTICS
    </div>

    <h1 style="
        color: white;
        font-size: 34px;
        margin: 0;
        letter-spacing: -1px;
    ">
        ⚖️ Algorithmic Bias Observatory
    </h1>

    <p style="
        color: #A5B4FC;
        font-size: 15px;
        margin-top: 12px;
        margin-bottom: 0;
    ">
        Intelligent Fairness Auditing & Machine Learning Analytics Platform
    </p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 2. PREMIUM DASHBOARD DESIGN
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #101B2D;
    --navy-light: #192940;
    --emerald: #059669;
    --emerald-light: #D1FAE5;
    --background: #F4F7FB;
    --surface: #FFFFFF;
    --text: #172033;
    --muted: #64748B;
    --border: #E2E8F0;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

/* Main layout */

.block-container {
    max-width: 1600px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid #263B55;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #B8C7DA;
}

/* Main headings */

h1 {
    color: #14243A !important;
    font-size: 2.15rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2 {
    color: #14243A !important;
    font-size: 1.55rem !important;
    font-weight: 750 !important;
    padding-top: 12px;
}

h3 {
    color: #087F68 !important;
    font-size: 1.08rem !important;
    font-weight: 700 !important;
}

/* KPI cards */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 4px 15px rgba(15, 23, 42, 0.045);
    min-height: 115px;
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #087F68 !important;
    font-size: 1.8rem !important;
    font-weight: 800 !important;
}

/* Buttons */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(100deg, #059669, #0D9488);
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 11px 20px;
    font-weight: 650;
    min-height: 42px;
    transition: all 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #047857;
    transform: translateY(-2px);
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #10B981;
    border-radius: 15px;
    padding: 18px;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

/* Charts */

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background: white;
    padding: 12px;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid #DCE5ED;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: white;
    padding: 8px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #64748B;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #047857 !important;
    border-bottom-color: #059669 !important;
}

/* Dividers */

hr {
    border-color: #E2E8F0;
    margin: 25px 0;
}

/* Text */

p, label {
    color: #475569;
}

/* Sidebar navigation radio */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] [role="radio"] {
    background: #192940;
    border-radius: 8px;
    padding: 8px 12px;
}

/* Download */

.stDownloadButton button {
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 4px 25px 4px;">
        <div style="font-size:34px;">⚖️</div>
        <h2 style="color:white !important;margin-bottom:0;">
            Bias Observatory
        </h2>
        <p style="font-size:12px;color:#94A3B8;">
            AI FAIRNESS INTELLIGENCE PLATFORM
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "DASHBOARD NAVIGATION",
        [
            "Overview",
            "Dataset Analysis",
            "Gender Fairness",
            "Race Fairness",
            "Model Performance",
            "Model Comparison",
            "Fairness Evaluation",
            "Explainable AI",
            "Dataset Bias",
            "Advanced Visualization",
            "Bias Mitigation",
            "Before vs After",
            "Final Dashboard",
            "PDF Report"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
    <div style="
        background:#192940;
        padding:15px;
        border-radius:12px;
        margin-top:20px;
    ">
        <p style="color:#34D399;font-weight:700;">
            PROJECT STATUS
        </p>
        <p style="font-size:12px;">
            Algorithmic fairness monitoring
        </p>
        <p style="font-size:11px;color:#94A3B8;">
            Version 2.0 | AI Analytics
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 4. APPLICATION HEADER
# =========================================================

st.markdown("""
<div style="
    background:linear-gradient(110deg,#10243A,#183B50);
    padding:28px 32px;
    border-radius:18px;
    margin-bottom:25px;
">
    <div style="
        color:#6EE7B7;
        font-size:12px;
        font-weight:700;
        letter-spacing:2px;
    ">
        ARTIFICIAL INTELLIGENCE • ETHICAL MACHINE LEARNING
    </div>

    <h1 style="
        color:white !important;
        margin-top:10px;
        margin-bottom:8px;
    ">
        Algorithmic Bias Observatory
    </h1>

    <p style="
        color:#CBD5E1;
        font-size:14px;
        margin-bottom:0;
    ">
        Analyse algorithmic bias, evaluate fairness and compare
        machine learning models through an integrated analytics platform.
    </p>
</div>
""", unsafe_allow_html=True)


POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"


# =========================================================
# 5. FAIRNESS CALCULATION
# =========================================================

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


# =========================================================
# 6. DISPARITY CALCULATION
# =========================================================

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


# =========================================================
# 7. MODEL METRICS
# =========================================================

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


# =========================================================
# 8. PDF REPORT
# =========================================================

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
        pagesize=A4,
        rightMargin=35,
        leftMargin=35
    )

    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "Algorithmic Bias Observatory",
            styles["Title"]
        ),
        Paragraph(
            "Professional Fairness Audit Report",
            styles["Heading2"]
        ),
        Spacer(1, 15)
    ]

    def add_table(title, dataframe):

        story.append(Paragraph(title, styles["Heading2"]))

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
            repeatRows=1,
            hAlign="LEFT"
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#10243A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F5F9")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ]))

        story.append(table)
        story.append(Spacer(1, 12))

    add_table("Model Performance", performance)
    add_table("Gender Fairness", gender_data)
    add_table("Race Fairness", race_data)
    add_table("Gender Disparity", gender_disparity)
    add_table("Race Disparity", race_disparity)
    add_table("Feature Importance", importance)

    story.append(Paragraph(
        "Fairness metrics identify statistical disparities. "
        "They do not independently establish discrimination. "
        "Removing protected attributes does not guarantee fairness "
        "because other features may act as proxies.",
        styles["BodyText"]
    ))

    document.build(story)
    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# 9. DATASET UPLOAD
# =========================================================

st.header("Dataset Upload")

uploaded_file = st.file_uploader(
    "Upload Adult Census Income Dataset",
    type=["data", "csv"]
)

if uploaded_file is None:

    st.info("Upload adult.data to activate the analytics dashboard.")

    st.stop()


# =========================================================
# 10. DATA PROCESSING
# =========================================================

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


    # =====================================================
    # 11. DATASET OVERVIEW
    # =====================================================

    if page in ["Overview", "Dataset Analysis"]:

        st.header("Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Total Features", len(df.columns))
        c3.metric("Missing Values", int(df.isnull().sum().sum()))
        c4.metric("Income Classes", df["income"].nunique())

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Income Distribution")

        st.bar_chart(df["income"].value_counts())

        st.subheader("Dataset Information")

        st.dataframe(
            pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isnull().sum().values
            }),
            use_container_width=True
        )


    # =====================================================
    # 12. GENDER FAIRNESS
    # =====================================================

    gender_income = pd.crosstab(
        df["sex"],
        df["income"],
        normalize="index"
    ) * 100

    if page == "Gender Fairness":

        st.header("Gender Fairness Analysis")

        st.subheader("Income Distribution by Gender")

        st.dataframe(
            gender_income.round(2),
            use_container_width=True
        )

        st.bar_chart(gender_income)

        if POSITIVE_LABEL in gender_income.columns:

            gender_rates = gender_income[POSITIVE_LABEL]

            st.metric(
                "Gender Income Rate Difference",
                f"{gender_rates.max() - gender_rates.min():.2f}%"
            )

        st.info(
            "Observed income differences do not independently prove discrimination."
        )


    # =====================================================
    # 13. RACE FAIRNESS
    # =====================================================

    race_income = pd.crosstab(
        df["race"],
        df["income"],
        normalize="index"
    ) * 100

    if page == "Race Fairness":

        st.header("Race Fairness Analysis")

        st.subheader("Income Distribution by Race")

        st.dataframe(
            race_income.round(2),
            use_container_width=True
        )

        st.bar_chart(race_income)

        if POSITIVE_LABEL in race_income.columns:

            race_rates = race_income[POSITIVE_LABEL]

            st.metric(
                "Race Income Rate Difference",
                f"{race_rates.max() - race_rates.min():.2f}%"
            )

        st.info(
            "Observed income differences do not independently prove discrimination."
        )


    # =====================================================
    # 14. MACHINE LEARNING
    # =====================================================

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

    rf_metrics = get_model_metrics(y_test, rf_predictions)


    # =====================================================
    # 15. MODEL PERFORMANCE
    # =====================================================

    if page == "Model Performance":

        st.header("Random Forest Performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{rf_metrics['Accuracy (%)']:.2f}%")
        c2.metric("Precision", f"{rf_metrics['Precision (%)']:.2f}%")
        c3.metric("Recall", f"{rf_metrics['Recall (%)']:.2f}%")
        c4.metric("F1 Score", f"{rf_metrics['F1 Score (%)']:.2f}%")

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


    # =====================================================
    # 16. MULTIPLE MODEL COMPARISON
    # =====================================================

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

            predictions = current_model.predict(X_test)

            model_predictions_by_name[model_name] = predictions

            comparison_results.append({
                "Model": model_name,
                **get_model_metrics(y_test, predictions)
            })

    comparison_df = pd.DataFrame(comparison_results)

    if page == "Model Comparison":

        st.header("Machine Learning Model Comparison")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")[["Accuracy (%)"]]
        )

        st.subheader("F1 Score Comparison")

        st.bar_chart(
            comparison_df.set_index("Model")[["F1 Score (%)"]]
        )

        st.subheader("Precision and Recall")

        st.bar_chart(
            comparison_df.set_index("Model")[
                ["Precision (%)", "Recall (%)"]
            ]
        )


    # =====================================================
    # 17. FAIRNESS EVALUATION
    # =====================================================

    gender_results = []
    race_results = []

    for model_name, predictions in model_predictions_by_name.items():

        gender_results.append(
            calculate_fairness(
                y_test,
                predictions,
                audit_test["sex"],
                model_name
            )
        )

        race_results.append(
            calculate_fairness(
                y_test,
                predictions,
                audit_test["race"],
                model_name
            )
        )

    gender_comparison_df = pd.concat(
        gender_results,
        ignore_index=True
    )

    race_comparison_df = pd.concat(
        race_results,
        ignore_index=True
    )

    gender_disparity = calculate_disparity(gender_comparison_df)
    race_disparity = calculate_disparity(race_comparison_df)

    if page == "Fairness Evaluation":

        st.header("Fairness Evaluation Across Models")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Gender Fairness",
            "Race Fairness",
            "Gender Disparity",
            "Race Disparity"
        ])

        with tab1:

            st.dataframe(
                gender_comparison_df,
                use_container_width=True
            )

            st.bar_chart(
                gender_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="Positive Prediction Rate (%)"
                )
            )

            st.subheader("True Positive Rate")

            st.bar_chart(
                gender_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="TPR (%)"
                )
            )

            st.subheader("False Positive Rate")

            st.bar_chart(
                gender_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="FPR (%)"
                )
            )

        with tab2:

            st.dataframe(
                race_comparison_df,
                use_container_width=True
            )

            st.bar_chart(
                race_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="Positive Prediction Rate (%)"
                )
            )

            st.subheader("True Positive Rate")

            st.bar_chart(
                race_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="TPR (%)"
                )
            )

            st.subheader("False Positive Rate")

            st.bar_chart(
                race_comparison_df.pivot(
                    index="Group",
                    columns="Model",
                    values="FPR (%)"
                )
            )

        with tab3:

            st.dataframe(
                gender_disparity,
                use_container_width=True
            )

            st.bar_chart(
                gender_disparity.set_index("Model")
            )

        with tab4:

            st.dataframe(
                race_disparity,
                use_container_width=True
            )

            st.bar_chart(
                race_disparity.set_index("Model")
            )


    # =====================================================
    # 18. EXPLAINABLE AI
    # =====================================================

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

    if page == "Explainable AI":

        st.header("Explainable AI - Feature Importance")

        st.dataframe(
            feature_importance_df,
            use_container_width=True
        )

        st.subheader("Top 10 Important Features")

        st.bar_chart(
            feature_importance_df.head(10).set_index("Feature")
        )

        st.info(
            "Feature importance shows how the Random Forest uses features. "
            "It does not prove causation or explain individual predictions."
        )


    # =====================================================
    # 19. DATASET BIAS ANALYSIS
    # =====================================================

    if page == "Dataset Bias":

        st.header("Dataset Bias Analysis")

        st.subheader("Gender Group Representation")

        gender_representation = pd.DataFrame({
            "Records": df["sex"].value_counts(dropna=False),
            "Percentage (%)": (
                df["sex"].value_counts(
                    normalize=True,
                    dropna=False
                ) * 100
            ).round(2)
        })

        st.dataframe(gender_representation)

        st.bar_chart(gender_representation[["Records"]])

        st.subheader("Race Group Representation")

        race_representation = pd.DataFrame({
            "Records": df["race"].value_counts(dropna=False),
            "Percentage (%)": (
                df["race"].value_counts(
                    normalize=True,
                    dropna=False
                ) * 100
            ).round(2)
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


    # =====================================================
    # 20. ADVANCED VISUALIZATION
    # =====================================================

    if page == "Advanced Visualization":

        st.header("Advanced Data Visualization")

        st.subheader("Age Distribution")

        age_distribution = (
            df["age"].dropna().value_counts().sort_index()
        )

        st.line_chart(age_distribution)

        st.subheader("Hours Worked per Week")

        hours_distribution = (
            df["hours_per_week"].dropna().value_counts().sort_index()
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


    # =====================================================
    # 21. BIAS MITIGATION
    # =====================================================

    train_groups = (
        audit_train["sex"].fillna("Missing").astype(str)
        + " | "
        + audit_train["race"].fillna("Missing").astype(str)
    )

    group_counts = train_groups.value_counts()

    sample_weights = train_groups.map(
        lambda group: 1 / np.sqrt(group_counts[group])
    ).to_numpy(dtype=float)

    sample_weights = sample_weights / sample_weights.mean()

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

    if page == "Bias Mitigation":

        st.header("Bias Mitigation Technique")

        st.write(
            "This experiment applies group representation reweighting "
            "to the training records. Protected attributes are used to "
            "calculate training weights but are not model input features."
        )

        group_summary = pd.DataFrame({
            "Records": group_counts
        })

        group_summary["Training Weight"] = [
            round(
                sample_weights[
                    train_groups.to_numpy() == group
                ].mean(),
                3
            )
            for group in group_counts.index
        ]

        st.subheader("Training Group Representation")

        st.dataframe(
            group_summary,
            use_container_width=True
        )

        st.success("Reweighted model training completed.")

        st.info(
            "Reweighting is experimental. It does not guarantee "
            "fairness improvement and may affect model performance."
        )


    # =====================================================
    # 22. BEFORE VS AFTER COMPARISON
    # =====================================================

    original_metrics = get_model_metrics(y_test, rf_predictions)

    mitigated_metrics = get_model_metrics(
        y_test,
        mitigated_predictions
    )

    before_after_performance = pd.DataFrame([
        {
            "Model": "Original Random Forest",
            **original_metrics
        },
        {
            "Model": "Reweighted Random Forest",
            **mitigated_metrics
        }
    ])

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

    if page == "Before vs After":

        st.header("Before vs After Fairness Comparison")

        st.subheader("Performance Comparison")

        st.dataframe(
            before_after_performance,
            use_container_width=True
        )

        st.bar_chart(
            before_after_performance.set_index("Model")[
                ["Accuracy (%)", "Precision (%)",
                 "Recall (%)", "F1 Score (%)"]
            ]
        )

        tab1, tab2 = st.tabs([
            "Gender Fairness",
            "Race Fairness"
        ])

        with tab1:

            st.dataframe(gender_before_after)

            st.bar_chart(
                gender_before_after.pivot(
                    index="Group",
                    columns="Model",
                    values="Positive Prediction Rate (%)"
                )
            )

            st.subheader("Gender Disparity")

            st.dataframe(
                pd.concat([
                    calculate_disparity(original_gender_fairness),
                    calculate_disparity(mitigated_gender_fairness)
                ], ignore_index=True)
            )

        with tab2:

            st.dataframe(race_before_after)

            st.bar_chart(
                race_before_after.pivot(
                    index="Group",
                    columns="Model",
                    values="Positive Prediction Rate (%)"
                )
            )

            st.subheader("Race Disparity")

            st.dataframe(
                pd.concat([
                    calculate_disparity(original_race_fairness),
                    calculate_disparity(mitigated_race_fairness)
                ], ignore_index=True)
            )

        st.warning(
            "A lower disparity in one metric does not automatically mean "
            "the model is fair. Evaluate all metrics together."
        )


    # =====================================================
    # 23. FINAL PROFESSIONAL DASHBOARD
    # =====================================================

    best_model_row = comparison_df.loc[
        comparison_df["F1 Score (%)"].idxmax()
    ]

    gender_gap = (
        gender_comparison_df[
            "Positive Prediction Rate (%)"
        ].max()
        -
        gender_comparison_df[
            "Positive Prediction Rate (%)"
        ].min()
    )

    race_gap = (
        race_comparison_df[
            "Positive Prediction Rate (%)"
        ].max()
        -
        race_comparison_df[
            "Positive Prediction Rate (%)"
        ].min()
    )

    if page in ["Overview", "Final Dashboard"]:

        st.header("Executive Analytics Dashboard")

        st.caption(
            "A consolidated view of model performance and fairness indicators."
        )

        # Executive KPI cards

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Dataset Records",
            f"{len(df):,}"
        )

        c2.metric(
            "Best Performing Model",
            best_model_row["Model"]
        )

        c3.metric(
            "Best F1 Score",
            f"{best_model_row['F1 Score (%)']:.2f}%"
        )

        c4.metric(
            "Income Classes",
            df["income"].nunique()
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Model Performance")

            st.bar_chart(
                comparison_df.set_index("Model")[
                    ["Accuracy (%)", "F1 Score (%)"]
                ]
            )

        with right:

            st.subheader("Income Distribution")

            st.bar_chart(
                df["income"].value_counts()
            )

        st.divider()

        st.subheader("Fairness Indicators")

        f1, f2 = st.columns(2)

        f1.metric(
            "Gender Prediction Rate Gap",
            f"{gender_gap:.2f}%"
        )

        f2.metric(
            "Race Prediction Rate Gap",
            f"{race_gap:.2f}%"
        )

        st.subheader("Model Comparison Summary")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        st.subheader("Gender Fairness Summary")

        st.dataframe(
            gender_disparity,
            use_container_width=True
        )

        st.subheader("Race Fairness Summary")

        st.dataframe(
            race_disparity,
            use_container_width=True
        )

        st.subheader("Original vs Reweighted Model")

        st.dataframe(
            before_after_performance,
            use_container_width=True
        )

        st.divider()

        st.subheader("Final Project Observations")

        st.markdown("""
        - The application analyses demographic representation in the Adult Census Income dataset.
        - Three machine learning models are compared using accuracy, precision, recall and F1 score.
        - Gender and race fairness metrics are calculated using held-out test data.
        - An experimental reweighting technique is compared with the original Random Forest model.
        - Fairness and predictive performance should be considered together.
        """)

        st.warning(
            "Fairness gaps are statistical indicators, not proof of discrimination. "
            "Protected attributes are excluded from model inputs, but proxy features "
            "may still encode demographic information."
        )


    # =====================================================
    # 24. PDF FAIRNESS AUDIT REPORT
    # =====================================================

    pdf_data = generate_pdf_report(
        comparison_df,
        gender_comparison_df,
        race_comparison_df,
        gender_disparity,
        race_disparity,
        feature_importance_df.head(20)
    )

    if page == "PDF Report":

        st.header("Downloadable Fairness Audit Report")

        st.markdown("""
        Generate a professional report containing:

        - Machine learning performance
        - Gender fairness evaluation
        - Race fairness evaluation
        - Fairness disparity comparison
        - Feature importance analysis
        """)

        st.download_button(
            label="Download PDF Fairness Audit Report",
            data=pdf_data,
            file_name="algorithmic_bias_fairness_audit.pdf",
            mime="application/pdf"
        )


    # =====================================================
    # 25. CSV DOWNLOAD
    # =====================================================

    final_summary = pd.concat([
        comparison_df,
        before_after_performance
    ], ignore_index=True)

    final_csv = final_summary.to_csv(
        index=False
    ).encode("utf-8")

    st.sidebar.markdown("---")

    st.sidebar.download_button(
        "⬇ Download Analytics CSV",
        data=final_csv,
        file_name="algorithmic_bias_final_summary.csv",
        mime="text/csv"
    )

    st.sidebar.download_button(
        "⬇ Download PDF Report",
        data=pdf_data,
        file_name="algorithmic_bias_fairness_audit.pdf",
        mime="application/pdf"
    )

    st.markdown("""
    <div style="
        background:#10243A;
        padding:18px;
        border-radius:12px;
        text-align:center;
        margin-top:35px;
    ">
        <p style="
            color:#6EE7B7;
            font-weight:700;
            margin-bottom:5px;
        ">
            ALGORITHMIC BIAS OBSERVATORY
        </p>
        <p style="
            color:#CBD5E1;
            font-size:12px;
            margin-bottom:0;
        ">
            Ethical AI • Machine Learning • Fairness Analytics
        </p>
    </div>
    """, unsafe_allow_html=True)


except Exception as error:

    st.error("Unable to analyse the dataset.")

    st.exception(error)
