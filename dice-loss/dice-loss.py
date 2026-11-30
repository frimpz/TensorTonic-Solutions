import numpy as np

def dice_loss(p: list, y: list, eps: float = 1e-8) -> float:
    """
    Returns the loss as a float.
    """

    p = np.array(p)
    y = np.array(y)

    num = 2 * np.sum((p*y)) + eps
    denom = np.sum(p) + np.sum(y) + eps

    Dice = num/denom

    return 1-Dice

    