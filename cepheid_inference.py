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


def load_error_model():
    with np.load(Path(__file__).with_name("error_model.npz"), allow_pickle=False) as archive:
        return dict(archive)


def load_conservative_nmsd_model():
    with np.load(Path(__file__).with_name("conservative_nmsd_model.npz"), allow_pickle=False) as archive:
        return dict(archive)


def _predict_error_values(model, parameters):
    values = np.asarray(parameters, dtype=np.float32)
    features = (values - model["mean"]) / model["scale"]
    for layer in (0, 2):
        features = np.maximum(features @ model[f"{layer}.weight"].T + model[f"{layer}.bias"], 0)
    return np.exp(features @ model["4.weight"].T + model["4.bias"])


def predict_errors(model, parameters):
    """Return the original MLP error estimates, including its typical NMSD."""
    estimates = _predict_error_values(model, parameters)
    return dict(zip(model["outputs"].tolist(), estimates.tolist()))


def predict_conservative_nmsd(model, parameters):
    """Return the conservative NMSD estimate for one set of parameters."""
    return _predict_error_values(model, parameters).item()
