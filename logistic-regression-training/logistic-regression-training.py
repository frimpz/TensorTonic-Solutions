import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def get_probability(X: np.ndarray, w: np.ndarray, b: np.float64):
    return X@w + b

def get_grad_w(X: np.ndarray, p: np.ndarray, y: np.ndarray, N: int):
    return (X.T @ (p-y))/ N

def get_grad_b(p: np.ndarray, y: np.ndarray):
    return np.mean(p-y)
    
def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    dim = X.shape
    w = np.zeros(dim[1], dtype=np.float64)
    b = np.float64(0.0)

    for _step in range(steps):
        p = _sigmoid(get_probability(X, w, b))

        grad_w = get_grad_w(X, p, y, dim[0])
        grad_b = get_grad_b(p, y)

        w = w - lr*grad_w
        b = b - lr*grad_b

    return (w, b)
    

    
    