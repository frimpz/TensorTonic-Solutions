import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """

    x = np.array(x)
    
    if rng:
        nums = rng.random(x.shape) 
    else: 
        nums = np.random.random(x.shape)

    scale = np.array(1/(1-p))
    dropout_pattern = np.where(nums>=p, scale, 0)

    
    output = x * dropout_pattern
    
    return (output, dropout_pattern)

    
    