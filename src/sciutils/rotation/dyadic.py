import numpy as np


def dyadic(vec1, vec2):
    vec1 = np.asarray(vec1).reshape(3)
    vec2 = np.asarray(vec2).reshape(3)
    return np.outer(vec1, vec2)
