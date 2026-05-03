import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


def privacy_score(real_data, synthetic_data):
    real = real_data.select_dtypes(include=[np.number])
    synthetic = synthetic_data.select_dtypes(include=[np.number])

    common = real.columns.intersection(
        synthetic.columns
    )

    real = real[common]
    synthetic = synthetic[common]

    distances = euclidean_distances(real, synthetic)

    return float(distances.min(axis=1).mean())


def fidelity_score(real_data, synthetic_data):
    real = real_data.select_dtypes(include=[np.number])
    synthetic = synthetic_data.select_dtypes(include=[np.number])

    common = real.columns.intersection(
        synthetic.columns
    )

    score = 0

    for col in common:
        real_mean = real[col].mean()
        synth_mean = synthetic[col].mean()

        if real_mean != 0:
            score += 1 - abs(real_mean - synth_mean) / abs(real_mean)

    return score / len(common)


def composite_score(privacy, fidelity):
    return round(
        (0.5 * fidelity + 0.5 * (1 / (1 + privacy))) * 100,
        2
    )
