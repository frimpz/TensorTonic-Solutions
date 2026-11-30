import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """

    a = np.array(a)
    b = np.array(b)
    y = np.array(y)

    if a.ndim > 1:
        d_1 = np.linalg.norm(a-b, ord=2, axis=1)
    else:
        d_1 = np.linalg.norm(a-b, ord=2, axis=0)

    l_1 = y*np.power(d_1,2) + (1-y)*np.power(np.maximum(0, margin-d_1), 2)

    if reduction == "mean":
        return l_1.mean()
    return l_1.sum()