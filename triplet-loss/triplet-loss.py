import numpy as np

def triplet_loss(anchor: list, positive: list, negative: list, margin: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    anchor = np.array(anchor)
    positive = np.array(positive)
    negative = np.array(negative)

    if anchor.ndim == 1:
        anchor = anchor.reshape((1, anchor.shape[0]))
        positive = positive.reshape((1, positive.shape[0]))
        negative = negative.reshape((1, negative.shape[0]))
    
    d_ap = np.linalg.norm(anchor - positive, ord=2, axis=1) ** 2
    d_an = np.linalg.norm(anchor - negative, ord=2, axis=1) ** 2

    l_i = np.maximum(0, (d_ap-d_an) + margin)

    return l_i.mean()

    