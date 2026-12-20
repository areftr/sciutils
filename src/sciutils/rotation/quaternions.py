import numpy as np


def quat2rotm(q):
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(q))
    if n < 2.0 * np.finfo(float).eps:
        a, b, c, d = 1.0, 0.0, 0.0, 0.0
    else:
        a, b, c, d = (q / n).tolist()
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * b * c - 2 * a * d, 2 * b * d + 2 * a * c],
        [2 * b * c + 2 * a * d, a * a - b * b + c * c - d * d, 2 * c * d - 2 * a * b],
        [2 * b * d - 2 * a * c, 2 * c * d + 2 * a * b, a * a - b * b - c * c + d * d],
    ])


def rotm2quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = np.float64(0.25 * s)
        x = np.float64((R[2, 1] - R[1, 2]) / s)
        y = np.float64((R[0, 2] - R[2, 0]) / s)
        z = np.float64((R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = np.float64((R[2, 1] - R[1, 2]) / s)
        x = np.float64(0.25 * s)
        y = np.float64((R[0, 1] + R[1, 0]) / s)
        z = np.float64((R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = np.float64((R[0, 2] - R[2, 0]) / s)
        x = np.float64((R[0, 1] + R[1, 0]) / s)
        y = np.float64(0.25 * s)
        z = np.float64((R[1, 2] + R[2, 1]) / s)
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = np.float64((R[1, 0] - R[0, 1]) / s)
        x = np.float64((R[0, 2] + R[2, 0]) / s)
        y = np.float64((R[1, 2] + R[2, 1]) / s)
        z = np.float64(0.25 * s)
    quat = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(quat))
    if n < 2.0 * np.finfo(float).eps:
        result = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return result
    result = quat / n
    return result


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
