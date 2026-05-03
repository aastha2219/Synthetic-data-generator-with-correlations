import pandas as pd
from generator import train_model


df = pd.read_csv("sample_data.csv")

categorical_columns = ["Default"]

print("Training CTGAN...")
train_model(df, "CTGAN", categorical_columns)

print("Training TVAE...")
train_model(df, "TVAE", categorical_columns)

print("Done.")
