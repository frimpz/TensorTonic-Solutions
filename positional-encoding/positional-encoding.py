import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pos = np.arange(seq_len)
    pos = pos.reshape(seq_len, 1)

    hiden_dim = np.arange(d_model)
    hiden_dim = hiden_dim.reshape(1, d_model)

    exponent = (2 * (hiden_dim // 2)) / d_model
    denom = np.power(base, exponent)

    pe = np.where(hiden_dim%2==0, np.sin(pos/denom), np.cos(pos/denom))
    return pe