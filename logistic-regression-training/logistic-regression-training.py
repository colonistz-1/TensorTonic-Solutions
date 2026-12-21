import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    m, n= X.shape
    w = np.zeros((n))
    b = 0.0
    eps = 1e-15
    for step in range(steps):
        logit = X @ w + b
        y_pred = _sigmoid(logit)

        xentropyloss = -1 * np.mean(
            y * np.log(y_pred + eps) + (1-y)*np.log(1-y_pred + eps)
        )

        error = y_pred - y
        gradient_w = (1/m) * X.T @ error
        gradient_b = (1/m)  * np.sum(error)
        w -= lr * gradient_w
        b -= lr*gradient_b

    return (w,b)