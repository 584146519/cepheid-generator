"""CPU inference for the trained Classical Cepheid generator."""

from pathlib import Path

import numpy as np


def load_model():
    with np.load(Path(__file__).with_name("joint_model.npz"), allow_pickle=False) as archive:
        return dict(archive)


def predict(model, parameters):
    """Return the pulsation period in days and one magnitude curve per band."""
    values = np.asarray(parameters, dtype=np.float64)
    features = ((values - model["input_mean"]) / model["input_std"]).astype(np.float32)

    for index in range(int(model["n_hidden"])):
        features = np.maximum(
            features @ model[f"hidden_{index}_weight"].T + model[f"hidden_{index}_bias"], 0
        )

    log_period = (features @ model["period_weight"].T + model["period_bias"]).item()
    period = 10 ** (log_period * model["log_period_std"].item() + model["log_period_mean"].item())
    curves = features @ model["curve_weight"].T + model["curve_bias"]
    curves = curves.reshape(len(model["bands"]), len(model["phase"]))
    return period, curves * model["curve_std"] + model["curve_mean"]
