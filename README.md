# Synthetic Data Generator for Privacy-Preserving Analytics 🛡️📊

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)

> *“This system generates statistically representative synthetic datasets while preserving privacy by maintaining distributional fidelity and maximizing record-level separation from real samples.”*

## Overview
This project provides a comprehensive end-to-end tool to generate **Privacy-Preserving Synthetic Data**. It uses deep learning models (CTGAN) to learn the underlying distribution of a real dataset and generate entirely new synthetic records. 

To ensure maximum security, a **Differential Privacy Noise Layer (Laplace Noise)** can be applied, granting strong mathematical guarantees against individual identification. 

This repository contains both the training pipelines and an interactive Streamlit application that evaluates the **Utility** vs. **Privacy** trade-offs in real-time.

---

## Features
- **CTGAN Integration**: Robust, state-of-the-art synthetic data generation.
- **Differential Privacy Noise Layer**: Easily inject parameterized Laplace noise ($\epsilon$).
- **Privacy Scoring Mechanism**: Computes the mean Euclidean distance to ensure synthetic records are mathematically distinct from real ones.
- **Distribution Fidelity Visuals**: Real-time distribution histograms to confirm statistical validity.
- **Interactive Web App**: Fully functional Streamlit GUI built for immediate demonstrations.

## Project Structure
```text
synthetic-data-generator/
│
├── app.py                  # Main Streamlit web application
├── train.py                # Script to train the CTGAN model
├── generator.py            # Synthetic generation logic & DP Noise Layer
├── privacy_eval.py         # Logic for privacy score calculations
├── requirements.txt        # Python dependencies
├── sample_data.csv         # Small dataset to test the pipeline
└── models/                 # Directory where the trained model is saved
```

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_GITHUB_USERNAME/synthetic-data-generator.git
   cd synthetic-data-generator
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Train the Base Model
Before you can generate data, you must train the CTGAN model on your dataset. Run:
```bash
python train.py
```
*Note: This might take a few moments depending on the size of your dataset.*

### Step 2: Launch the App
Once `models/ctgan_model.pkl` is created, launch the Streamlit dashboard:
```bash
streamlit run app.py
```

### Step 3: Evaluate & Export
1. View the original data distribution.
2. Select the number of synthetic rows you wish to generate.
3. Toggle the **Differential Privacy** layer and adjust $\epsilon$.
4. Check the **Privacy Score** and visual histograms.
5. Download your generated synthetic dataset directly from the UI!

## License
MIT License
