import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x = np.array(x)

    _max = np.max(x, axis=-1, keepdims=True)
    top = np.exp(x - _max)
    down = np.sum(top, axis=-1, keepdims=True)

    res = top/down

    return res