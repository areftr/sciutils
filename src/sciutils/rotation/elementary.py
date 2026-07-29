import numpy as np


def Rx(angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])


def Ry(angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])


def Rz(angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


_R_FUN = {"x": Rx, "y": Ry, "z": Rz}


def R_from_seq(rotSeq_charArray):
    seq = rotSeq_charArray.lower()

    def R(*angles):
        out = np.eye(3)
        for axis, angle in zip(seq, angles):
            out = out @ _R_FUN[axis](angle)
        return out

    return R
