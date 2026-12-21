import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    X = np.asarray(X)
    X_centered = X - np.mean(X, axis=0)
    n_samples = X.shape[0]
    cov = (X_centered.T @ X_centered) / (n_samples - 1)
    return cov