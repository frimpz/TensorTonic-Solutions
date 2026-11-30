import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here

    pred_prob = [y_pred[cnt][ind] for cnt, ind in enumerate(y_true)]
    
    pred_prob = np.array(pred_prob)
    y_true = np.array(y_true)

    L_i = np.log(pred_prob)

    L = - 1 * np.mean(L_i)

    return L

    