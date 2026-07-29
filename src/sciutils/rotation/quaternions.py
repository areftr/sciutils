import numpy as np


def quat2rotm(q):
    q = np.asarray(q).reshape(-1)
    a, b, c, d = q
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c],
        [2 * b * c + 2 * a * d, a * a - b * b + c * c - d * d, 2 * c * d - 2 * a * b],
        [2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a - b * b - c * c + d * d],
    ])


def quat_crossmat(vec):
    vec = np.asarray(vec).reshape(-1)
    a, b, c = vec
    return np.array([
        [0.0, c, -b, a],
        [-c, 0.0, a, b],
        [b, -a, 0.0, c],
        [-a, -b, -c, 0.0],
    ])


def quat_vec2mat(vec):
    vec = np.asarray(vec).reshape(-1)
    a, b, c, d = vec
    return np.array([
        [a, -b, -c, -d],
        [b, a, -d, c],
        [c, d, a, -b],
        [d, -c, b, a],
    ])
