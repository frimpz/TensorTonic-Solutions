import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    a = np.array(a)
    b = np.array(b)

    a_dot_b = np.dot(a,b)
    a_norm = np.linalg.norm(a, ord=2)
    b_norm = np.linalg.norm(b, ord=2)

    if a_norm == 0 or b_norm == 0:
        return 0.0
    return a_dot_b/(a_norm*b_norm)