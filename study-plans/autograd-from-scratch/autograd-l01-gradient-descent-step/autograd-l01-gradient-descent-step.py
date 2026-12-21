import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    values = np.asarray(values)
    gradients = np.asarray(gradients)
    theta = values - learning_rate *gradients
    delta_L = -learning_rate*sum(g*g for g in gradients)
    return [theta, delta_L]
