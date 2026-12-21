import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    x_new = np.asarray(x)
    sig = 1 / (1 + np.exp(-x_new))
    return sig