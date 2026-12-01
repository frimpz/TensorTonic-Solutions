import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    x = np.array(X)
    x_c = x - np.mean(x, axis=0, keepdims=True)
    N = x.shape[0]

    cov_mat = (x_c.T@x_c)/(N-1)

    return cov_mat

    