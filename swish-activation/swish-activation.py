import numpy as np

def _sig(x: np.float64):
    return 1 / (1 + np.power(np.e, -1*x))

def swish(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x = np.array(x)
    return x*_sig(x)
    
    