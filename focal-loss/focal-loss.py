import numpy as np

def focal_loss(p: list, y: list, gamma: float = 2.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    p = np.array(p)
    y = np.array(y)

    left = -1 * (np.power(1-p, gamma)) * (y*np.log(p))
    right = np.power(p, gamma) * (1-y) * np.log(1-p)

    result = left - right

    return result.mean()