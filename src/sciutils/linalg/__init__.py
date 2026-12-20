import numpy as np


def cross(a, b):
    c0 = a[1] * b[2] - a[2] * b[1]
    c1 = a[2] * b[0] - a[0] * b[2]
    c2 = a[0] * b[1] - a[1] * b[0]
    result = np.empty(3)
    result[0] = c0
    result[1] = c1
    result[2] = c2
    return result
