import numpy as np

from sciutils.rotation.elementary import R_from_seq


def rotation_chain_mark(angle_rad):
    R = R_from_seq("xyz")(angle_rad, angle_rad / 2.0, 0.0)
    return float(np.trace(R))
