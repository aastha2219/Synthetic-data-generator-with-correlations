import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from generator import generate_data, add_noise
from privacy_eval import (
    privacy_score,
    fidelity_score,
    composite_score
)

st.set_page_config(
    page_title="Synthetic Data Benchmark Platform",
    layout="wide"
)

st.title("Privacy-Preserving Synthetic Data Benchmark Platform")

real_data = pd.read_csv("sample_data.csv")

# Sidebar
st.sidebar.header("Configuration")

model_type = st.sidebar.selectbox(
    "Generator Model",
    ["CTGAN", "TVAE"]
)

n_samples = st.sidebar.slider(
    "Rows",
    10,
    1000,
    100
)

apply_noise = st.sidebar.checkbox(
    "Apply Differential Privacy"
)

epsilon = 1.0

if apply_noise:
    epsilon = st.sidebar.slider(
        "Epsilon",
        0.1,
        10.0,
        1.0
    )

st.subheader("Real Dataset")
st.dataframe(real_data.head())

if st.sidebar.button("Generate"):

    synthetic_data = generate_data(
        n_samples,
        model_type
    )

    if apply_noise:
        synthetic_data = add_noise(
            synthetic_data,
            epsilon
        )

    st.subheader("Synthetic Dataset")
    st.dataframe(synthetic_data.head())

    privacy = privacy_score(
        real_data,
        synthetic_data
    )

    fidelity = fidelity_score(
        real_data,
        synthetic_data
    )

    quality = composite_score(
        privacy,
        fidelity
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Privacy Score", round(privacy, 4))
    c2.metric("Fidelity Score", round(fidelity, 4))
    c3.metric("Quality Score", f"{quality}/100")

    # Distribution Fidelity
    st.subheader("Distribution Fidelity")

    numeric_cols = real_data.select_dtypes(include="number").columns
    num_cols_chart = 2
    chart_cols = st.columns(num_cols_chart)

    for i, col in enumerate(numeric_cols):
        fig, ax = plt.subplots(figsize=(6, 4))

        real_data[col].hist(alpha=0.5, bins=15, ax=ax, label="Real", color='blue')
        synthetic_data[col].hist(alpha=0.5, bins=15, ax=ax, label="Synthetic", color='orange')

        ax.set_title(col)
        ax.legend()

        chart_cols[i % num_cols_chart].pyplot(fig)

    # Correlation heatmaps
    st.subheader("Correlation Preservation")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Real Data")
        fig1, ax1 = plt.subplots()
        sns.heatmap(
            real_data.corr(numeric_only=True),
            annot=True,
            ax=ax1
        )
        st.pyplot(fig1)

    with col2:
        st.write("Synthetic Data")
        fig2, ax2 = plt.subplots()
        sns.heatmap(
            synthetic_data.corr(numeric_only=True),
            annot=True,
            ax=ax2
        )
        st.pyplot(fig2)

    csv = synthetic_data.to_csv(index=False)

    st.download_button(
        "Download Synthetic Data",
        csv,
        "synthetic.csv",
        "text/csv"
    )
