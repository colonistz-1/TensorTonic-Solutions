import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    X = np.asarray(X)
    X_centered = X - X.mean(axis=0)
    U,s,Vt = np.linalg.svd(X_centered)
    Wk =Vt[:k].T
    XkD = X_centered @ Wk
    return XkD