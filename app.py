def predict(inputs):
    output = model(inputs)
    period = output[:, 0]
    curves = output[:, 1:].reshape(-1, 3, 400)
    return period, curves
