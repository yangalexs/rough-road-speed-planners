"""Original geometry, parameters and matrices used by the symmetric predictor."""

from __future__ import annotations

import numpy as np

L1 = 1.784

L2 = 1.633

SEAT_LX = 0.20

ICORD_2009 = dict(
    mc=1354.0,
    J=1406.9,
    muf=59.0,
    mur=59.0,
    ms=80.0,
    kt_f=190e3,
    kt_r=190e3,
    ct_f=50.0,
    ct_r=50.0,
    ksf_f=15e3,
    ksf_r=15e3,
    csf_f=900.0,
    csf_r=900.0,
    ks=10.5e3,
    cs=1000.0,
    l1=L1,
    l2=L2,
    lsx=SEAT_LX,
)

def _add_link_spring(K: np.ndarray, a_i: np.ndarray, a_j: np.ndarray, k: float) -> None:
    K += k * (
        np.outer(a_i, a_i) + np.outer(a_j, a_j)
        - np.outer(a_i, a_j) - np.outer(a_j, a_i)
    )

def _add_link_damper(C: np.ndarray, a_i: np.ndarray, a_j: np.ndarray, c: float) -> None:
    C += c * (
        np.outer(a_i, a_i) + np.outer(a_j, a_j)
        - np.outer(a_i, a_j) - np.outer(a_j, a_i)
    )

def _add_ground_spring(K: np.ndarray, KQ: np.ndarray, a_i: np.ndarray, k: float, q_index: int) -> None:
    K += k * np.outer(a_i, a_i)
    KQ[:, q_index] += k * a_i

def _add_ground_damper(C: np.ndarray, CQ: np.ndarray, a_i: np.ndarray, c: float, q_index: int) -> None:
    C += c * np.outer(a_i, a_i)
    CQ[:, q_index] += c * a_i

def _finalize_state_space(model) -> None:
    n = model.n
    q = model.q_dim
    model.MinvK = model.M_inv @ model.K
    model.MinvC = model.M_inv @ model.C
    model.MinvKQ = model.M_inv @ model.KQ
    model.MinvCQ = model.M_inv @ model.CQ

    Z = np.zeros((n, n), float)
    I = np.eye(n, dtype=float)
    model.A_ss = np.block([
        [Z, I],
        [-model.MinvK, -model.MinvC],
    ])
    model.B_ss = np.block([
        [np.zeros((n, 2 * q), float)],
        [np.hstack([model.MinvKQ, model.MinvCQ])],
    ])

class FullCarSeat7DOF:
    """
    DOF = [zc, theta, zufl, zufr, zurl, zurr, zs]
    Road inputs Q = [z_fl, z_fr, z_rl, z_rr], Qd likewise.
    """

    def __init__(self, params=None):
        p = dict(ICORD_2009)
        if params is not None:
            p.update(params)

        mc = p["mc"]
        J = p["J"]
        muf = p["muf"]
        mur = p["mur"]
        ms = p["ms"]

        kt_f = p["kt_f"]
        kt_r = p["kt_r"]
        ct_f = p["ct_f"]
        ct_r = p["ct_r"]

        ksf_f = p["ksf_f"]
        ksf_r = p["ksf_r"]
        csf_f = p["csf_f"]
        csf_r = p["csf_r"]

        ks = p["ks"]
        cs = p["cs"]
        l1 = p["l1"]
        l2 = p["l2"]
        lsx = p["lsx"]

        n = 7
        self.n = n
        self.q_dim = 4
        self.seat_idx = 6

        self.M = np.zeros((n, n), float)
        self.C = np.zeros((n, n), float)
        self.K = np.zeros((n, n), float)
        self.KQ = np.zeros((n, 4), float)
        self.CQ = np.zeros((n, 4), float)

        self.M[0, 0] = mc
        self.M[1, 1] = J
        self.M[2, 2] = muf
        self.M[3, 3] = muf
        self.M[4, 4] = mur
        self.M[5, 5] = mur
        self.M[6, 6] = ms

        e_zc = np.array([1, 0, 0, 0, 0, 0, 0], float)
        e_th = np.array([0, 1, 0, 0, 0, 0, 0], float)
        e_ufl = np.array([0, 0, 1, 0, 0, 0, 0], float)
        e_ufr = np.array([0, 0, 0, 1, 0, 0, 0], float)
        e_url = np.array([0, 0, 0, 0, 1, 0, 0], float)
        e_urr = np.array([0, 0, 0, 0, 0, 1, 0], float)
        e_s = np.array([0, 0, 0, 0, 0, 0, 1], float)

        a_bf = e_zc + l1 * e_th
        a_br = e_zc - l2 * e_th
        a_bs = e_zc + lsx * e_th

        _add_link_spring(self.K, a_bf, e_ufl, ksf_f)
        _add_link_spring(self.K, a_bf, e_ufr, ksf_f)
        _add_link_spring(self.K, a_br, e_url, ksf_r)
        _add_link_spring(self.K, a_br, e_urr, ksf_r)

        _add_link_damper(self.C, a_bf, e_ufl, csf_f)
        _add_link_damper(self.C, a_bf, e_ufr, csf_f)
        _add_link_damper(self.C, a_br, e_url, csf_r)
        _add_link_damper(self.C, a_br, e_urr, csf_r)

        _add_link_spring(self.K, a_bs, e_s, ks)
        _add_link_damper(self.C, a_bs, e_s, cs)

        _add_ground_spring(self.K, self.KQ, e_ufl, kt_f, 0)
        _add_ground_spring(self.K, self.KQ, e_ufr, kt_f, 1)
        _add_ground_spring(self.K, self.KQ, e_url, kt_r, 2)
        _add_ground_spring(self.K, self.KQ, e_urr, kt_r, 3)

        _add_ground_damper(self.C, self.CQ, e_ufl, ct_f, 0)
        _add_ground_damper(self.C, self.CQ, e_ufr, ct_f, 1)
        _add_ground_damper(self.C, self.CQ, e_url, ct_r, 2)
        _add_ground_damper(self.C, self.CQ, e_urr, ct_r, 3)

        self.M_inv = np.linalg.inv(self.M)
        _finalize_state_space(self)
