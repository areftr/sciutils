import numpy as np
import pytest

from rotation import (
    R_from_seq,
    Rx,
    Ry,
    Rz,
    cal_I_eq,
    cal_I_mat,
    cal_I_shift,
    dual_from_mat,
    dyadic,
    mat_from_dual,
    quat2rotm,
    quat_crossmat,
    quat_vec2mat,
)

RTOL = 1e-7
ATOL = 1e-9


@pytest.fixture
def golden():
    angle1 = 0.3
    angle2 = -0.7
    angle3 = 1.1
    q = np.array([0.6, 0.2, -0.3, 0.7])
    q = q / np.linalg.norm(q)
    omega = np.array([0.1, -0.4, 0.8])
    vec1 = np.array([0.2, -0.5, 0.9])
    vec2 = np.array([-0.3, 0.7, 0.1])
    I_prnc = np.array([1.2, 2.3, 3.4])
    I_prdc = np.array([0.1, 0.2, 0.3])
    return {
        "angle1": angle1,
        "angle2": angle2,
        "angle3": angle3,
        "q": q,
        "omega": omega,
        "vec1": vec1,
        "vec2": vec2,
        "I_prnc": I_prnc,
        "I_prdc": I_prdc,
        "Rx": np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.955336489125606, -0.2955202066613395],
            [0.0, 0.2955202066613395, 0.955336489125606],
        ]),
        "Ry": np.array([
            [0.7648421872844885, 0.0, -0.644217687237691],
            [0.0, 1.0, 0.0],
            [0.644217687237691, 0.0, 0.7648421872844885],
        ]),
        "Rz": np.array([
            [0.4535961214255773, -0.8912073600614354, 0.0],
            [0.8912073600614354, 0.4535961214255773, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        "R_xyz_val": np.array([
            [0.346929449654899, -0.681632986593423, -0.644217687237691],
            [0.7650475783754858, 0.6030043987602139, -0.226026321249623],
            [0.5425330955655644, -0.4144419943291985, 0.7306816499355124],
        ]),
        "quat2rotm": np.array([
            [-0.1836734693877552, -0.979591836734694, -0.08163265306122452],
            [0.7346938775510204, -0.08163265306122447, -0.6734693877551021],
            [0.653061224489796, -0.1836734693877551, 0.7346938775510206],
        ]),
        "quat_crossmat": np.array([
            [0.0, 0.3, -0.2, 0.1],
            [-0.3, 0.0, 0.1, 0.2],
            [0.2, -0.1, 0.0, 0.3],
            [-0.1, -0.2, -0.3, 0.0],
        ]),
        "quat_vec2mat": np.array([
            [0.1, -0.2, -0.3, -0.4],
            [0.2, 0.1, -0.4, 0.3],
            [0.3, 0.4, 0.1, -0.2],
            [0.4, -0.3, 0.2, 0.1],
        ]),
        "dyadic": np.array([
            [-0.06, 0.14, 0.02],
            [0.15, -0.35, -0.05],
            [-0.27, 0.63, 0.09],
        ]),
        "cal_I_shift": np.array([
            [1.06, 0.1, -0.18],
            [0.1, 0.85, 0.45],
            [-0.18, 0.45, 0.29],
        ]),
        "cal_I_eq": np.array([
            [-0.26, -0.14, -0.02],
            [-0.15, 0.03, 0.05],
            [0.27, -0.63, -0.41],
        ]),
        "cal_I_mat": np.array([
            [1.2, 0.3, 0.2],
            [0.3, 2.3, 0.1],
            [0.2, 0.1, 3.4],
        ]),
        "mat_from_dual": np.array([
            [0.0, -0.8, -0.4],
            [0.8, 0.0, -0.1],
            [0.4, 0.1, 0.0],
        ]),
        "dual_from_mat": np.array([0.1, -0.4, 0.8]),
    }


def test_elementary_rotations(golden):
    np.testing.assert_allclose(Rx(golden["angle1"]), golden["Rx"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(Ry(golden["angle2"]), golden["Ry"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(Rz(golden["angle3"]), golden["Rz"], rtol=RTOL, atol=ATOL)


def test_R_from_seq(golden):
    R_xyz = R_from_seq("xyz")
    out = R_xyz(golden["angle1"], golden["angle2"], golden["angle3"])
    np.testing.assert_allclose(out, golden["R_xyz_val"], rtol=RTOL, atol=ATOL)


def test_quat2rotm_row_and_column(golden):
    np.testing.assert_allclose(quat2rotm(golden["q"]), golden["quat2rotm"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(quat2rotm(golden["q"].reshape(1, 4)), golden["quat2rotm"], rtol=RTOL, atol=ATOL)


def test_quat_mats(golden):
    np.testing.assert_allclose(
        quat_crossmat([0.1, 0.2, 0.3]),
        golden["quat_crossmat"],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        quat_vec2mat([0.1, 0.2, 0.3, 0.4]),
        golden["quat_vec2mat"],
        rtol=RTOL,
        atol=ATOL,
    )


def test_dyadic(golden):
    np.testing.assert_allclose(dyadic(golden["vec1"], golden["vec2"]), golden["dyadic"], rtol=RTOL, atol=ATOL)


def test_inertia(golden):
    np.testing.assert_allclose(cal_I_shift(golden["vec1"]), golden["cal_I_shift"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        cal_I_eq(golden["vec1"], golden["vec2"]),
        golden["cal_I_eq"],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(cal_I_eq(golden["vec1"]), golden["cal_I_shift"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        cal_I_mat(golden["I_prnc"], golden["I_prdc"]),
        golden["cal_I_mat"],
        rtol=RTOL,
        atol=ATOL,
    )


def test_dual(golden):
    np.testing.assert_allclose(mat_from_dual(golden["omega"]), golden["mat_from_dual"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        dual_from_mat(golden["mat_from_dual"]),
        golden["dual_from_mat"],
        rtol=RTOL,
        atol=ATOL,
    )
