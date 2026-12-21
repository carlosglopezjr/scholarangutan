import numpy as np
from numpy import linalg as LA

def cosine_similarity(a:list[float], b:list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match.")
    num = np.dot(a,b)
    denom = LA.norm(a,2) * LA.norm(b,2)

    if denom == 0:
        raise ValueError("Cosine similarity requires nonzero vectors.")

    return num / denom

