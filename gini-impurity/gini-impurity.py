import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    # Write code here
    def gini(labels):
        if labels.size == 0:
            return 0

        _, counts = np.unique(labels, return_counts=True)
        prob = counts / labels.size
        return (1.0 - np.sum(prob**2))
        
    y_left, y_right = np.asarray(y_left), np.asarray(y_right)
    n = y_left.size + y_right.size
    if n == 0:
        return 0

    gini_left = gini(y_left)
    gini_right = gini(y_right)
    
    return ((y_left.size / (y_left.size+y_right.size)) * gini_left) + (y_right.size / (y_left.size+y_right.size) * gini_right)