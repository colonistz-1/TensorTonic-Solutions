import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    X, y =  np.asarray(X), np.asarray(y)
    theta_best = np.linalg.inv(X.T @ X) @ X.T @ y

    return theta_best