import numpy as np


def mat_from_dual(dual):
    dual = np.asarray(dual).reshape(3)
    return np.array([
        [0.0, -dual[2], dual[1]],
        [dual[2], 0.0, -dual[0]],
        [-dual[1], dual[0], 0.0],
    ])


def dual_from_mat(mat):
    mat = np.asarray(mat).reshape(3, 3)
    return np.array([mat[2, 1], mat[0, 2], mat[1, 0]])
