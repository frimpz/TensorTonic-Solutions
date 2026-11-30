import math
import numpy as np


def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """

    x = np.array(x)
    
    x1 = x/np.sqrt(2)
    x2 = x/2

    step1 = np.vectorize(math.erf)

    results = x2 * (1 + step1(x1))

    return results
    
    
    