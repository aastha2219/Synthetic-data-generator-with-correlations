import os
import joblib
import numpy as np
from ctgan import CTGAN, TVAE


MODEL_DIR = "models"


def get_model_path(model_type):
    return f"{MODEL_DIR}/{model_type}.pkl"


def train_model(df, model_type, categorical_columns):
    os.makedirs(MODEL_DIR, exist_ok=True)

    if model_type == "CTGAN":
        model = CTGAN(epochs=300)

    elif model_type == "TVAE":
        model = TVAE(epochs=300)

    else:
        raise ValueError("Unsupported model")

    model.fit(df, categorical_columns)

    joblib.dump(model, get_model_path(model_type))


def load_model(model_type):
    path = get_model_path(model_type)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{model_type} model not trained."
        )

    return joblib.load(path)


def generate_data(n_samples, model_type):
    model = load_model(model_type)
    return model.sample(n_samples)


def add_noise(data, epsilon=1.0):
    noisy = data.copy()

    for col in noisy.select_dtypes(include="number").columns:
        noise = np.random.laplace(
            0,
            1 / epsilon,
            len(noisy)
        )
        noisy[col] += noise

    return noisy
