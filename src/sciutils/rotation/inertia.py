import numpy as np

from sciutils.rotation.dyadic import dyadic


def cal_I_shift(vec):
    vec = np.asarray(vec).reshape(3)
    out = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            out[i, j] = np.sum(vec ** 2) * (i == j) - vec[i] * vec[j]
    return out


def cal_I_eq(vec1, vec2=None):
    vec1 = np.asarray(vec1).reshape(3)
    if vec2 is None:
        vec2 = vec1
    else:
        vec2 = np.asarray(vec2).reshape(3)
    d = dyadic(vec1, vec2)
    return np.trace(d) * np.eye(3) - d


def cal_I_mat(I_prnc, I_prdc):
    I_prnc = np.asarray(I_prnc).reshape(3)
    I_prdc = np.asarray(I_prdc).reshape(3)
    return np.array([
        [I_prnc[0], I_prdc[2], I_prdc[1]],
        [I_prdc[2], I_prnc[1], I_prdc[0]],
        [I_prdc[1], I_prdc[0], I_prnc[2]],
    ])
