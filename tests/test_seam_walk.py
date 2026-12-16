"""Analytic tests of spin_crossing_mlp.seam_walk (numpy only; no PySCF, no MACE).

Temporary checkpoint folders go under $SEAM_WALK_TEST_TMP if it is set, else the system temp dir.

What is tested:
 (i)   three analytic surfaces with an MECP known independently:
       - a 9-D pair of quadratic surfaces; MECP solved by a separate Lagrange-multiplier
         method (bisection on the multiplier of the convex combination);
       - a 6-D non-quadratic pair (cubic+quartic mean surface, curved seam) with the MECP
         constructed analytically (x* is a stationary point of a strictly convex Lagrangian,
         which makes it the unique global MECP);
       - a rotation-invariant 4-atom pair (12 Cartesian coordinates, translations and rotations
         projected out); MECP solved in distance space by the same multiplier bisection.
       The walker must report "converged" and reach the known MECP within 0.01 A.
 (ii)  a 6-D surface with one stiff in-seam direction and an initial Hessian 5x too soft along
       it: the walker converges; a start near the MECP with a 20x too soft Hessian: a merit rise
       is rejected and a reversed step shrinks the trust radius.
 (iii) the returned best point is the best by the stated rule, not the last point.
 (iv)  stop after k evaluations (budget, and a crash inside evaluate) and resume from the
       checkpoint: the same final point as an uninterrupted run.
 (v)   evaluations that raise, or return ok=False, are rejected and shrink the trust radius;
       a failed start point gives status "failed".
 (vi)  a checkpoint of a different run (other run id, other x0, other parameters, other initial
       Hessian under the same run id) is refused and left unchanged.
Tests of single rules (each fails on the defect named):
 - convergence uses the ACTUAL step (fails if the next proposed step, or no step, is tested);
 - the model's full step is also tested when the trust radius cut the step;
 - the gap term of g_eff (fails if g_eff = T g1 only) and a unit test of the g_eff formula;
 - a converged point ranks first as the best point;
 - the merit rejection is needed: on a double-well seam the default walk reaches the lower
   crossing, and with the merit rejection and the reversal shrink switched off (parameters
   only) it ends at the other, higher crossing;
 - the second-order gap correction is needed: on a bent seam the uncorrected walk holds the gap
   near 1 kcal/mol for several steps and the corrected walk does not (fails if the correction is
   removed or its sign is flipped);
 - a predicted merit rise is never evaluated;
 - |dg| = 0 and wrong-length gradients of a failed evaluation do not stop the walk;
 - resume accepts a recomputed initial Hessian that differs in the last bits, refuses a really
   different one, and gives the same final point;
 - stop_check stops with status budget_exhausted and the walk resumes to the same point.
"""
import hashlib
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

# numpy 2.x on macOS (Accelerate BLAS) prints "divide by zero / overflow / invalid value encountered
# in matmul" for ordinary finite products. test_matmul_warning_is_spurious checks one such product
# against einsum. The filter hides only that message, only on macOS.
if sys.platform == "darwin":
    warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

from spin_crossing_mlp import seam_walk as swc

B2A = swc.BOHR2ANG
KCAL = swc.HARTREE2KCAL
QUIET = None            # walker log function in the tests (None = silent)


def _tmpdir(tag):
    base = os.environ.get("SEAM_WALK_TEST_TMP") or tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="seamwalk_%s_" % tag, dir=base)


def _rot(n, rng):
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    return Q * np.sign(np.diag(R))


class Surface:
    """Base: subclasses define eg(xb) -> (e1, e2, g1, g2) in Hartree and Hartree/Bohr, xb in Bohr."""
    calls = 0

    def evaluate(self, x_ang):
        self.calls += 1
        e1, e2, g1, g2 = self.eg(np.asarray(x_ang, float) / B2A)
        return {"ok": True, "e1": e1, "e2": e2, "g1": g1, "g2": g2,
                "record": {"call": self.calls}}

    def check_gradients(self, xb, h=1e-5):
        _, _, g1, g2 = self.eg(xb)
        for gi, idx in ((g1, 0), (g2, 1)):
            num = np.zeros_like(xb)
            for j in range(xb.size):
                d = np.zeros_like(xb)
                d[j] = h
                num[j] = (self.eg(xb + d)[idx] - self.eg(xb - d)[idx]) / (2 * h)
            assert np.max(np.abs(num - gi)) < 1e-7, "analytic gradient of state %d is wrong" % (idx + 1)


def convex_combination_mecp(H1, a, c1, H2, b, c2):
    """Independent MECP of E1 = 1/2 (x-a)H1(x-a) + c1 and E2 = 1/2 (x-b)H2(x-b) + c2 (both convex,
    each minimum below the other surface). KKT: (1-w) grad E1 + w grad E2 = 0 and E1 = E2;
    w in [0, 1] found by bisection on f(w) = E1(x(w)) - E2(x(w)), which increases with w."""
    def x_of(w):
        M = (1 - w) * H1 + w * H2
        return np.linalg.solve(M, (1 - w) * H1 @ a + w * H2 @ b)

    def f(w):
        x = x_of(w)
        return (0.5 * (x - a) @ H1 @ (x - a) + c1) - (0.5 * (x - b) @ H2 @ (x - b) + c2)

    lo, hi = 0.0, 1.0
    assert f(lo) < 0 < f(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    w = 0.5 * (lo + hi)
    return x_of(w), w


class QuadPair(Surface):
    """(i) 9-D pair of quadratic surfaces."""

    def __init__(self, seed=11, n=9):
        rng = np.random.default_rng(seed)
        R1, R2 = _rot(n, rng), _rot(n, rng)
        self.H1 = R1 @ np.diag(rng.uniform(0.08, 0.5, n)) @ R1.T
        self.H2 = R2 @ np.diag(rng.uniform(0.08, 0.5, n)) @ R2.T
        self.a = rng.normal(size=n) * 0.3
        d = rng.normal(size=n)
        self.b = self.a + 0.8 * d / np.linalg.norm(d)
        self.c1, self.c2 = 0.0, 0.002
        self.xstar, self.w = convex_combination_mecp(self.H1, self.a, self.c1, self.H2, self.b, self.c2)

    def eg(self, x):
        d1, d2 = x - self.a, x - self.b
        return (0.5 * d1 @ self.H1 @ d1 + self.c1, 0.5 * d2 @ self.H2 @ d2 + self.c2,
                self.H1 @ d1, self.H2 @ d2)


class CurvedPair(Surface):
    """(i) 6-D non-quadratic pair with a curved seam and an analytically constructed MECP.
    E1 = M + D/2, E2 = M - D/2, z = x - x*,
      D(z) = u.z + 1/2 z.C.z                      (gap; seam = {D = 0}, curved by C)
      M(z) = m0 - lam* u.z + sum_i k_i phi(v_i.z),  phi(q) = q^2/2 + beta q^3/3 + gamma q^4/4.
    grad(M + lam* D)(0) = 0 and D(0) = 0, so x* is a KKT point with multiplier lam*. With
    beta^2 < 3 gamma, phi'' >= 1 - beta^2/(3 gamma) > 0, and min_i k_i (1 - beta^2/(3 gamma))
    > lam* ||C||, so M + lam* D is strictly convex: x* is its only stationary point and, for any
    seam point z (D(z) = 0), M(z) = (M + lam* D)(z) > (M + lam* D)(0) = M(0). So x* is the unique
    global MECP, known without running any optimizer."""

    def __init__(self, seed=5, n=6, lam=0.8, beta=0.4, gamma=0.2, c_norm=0.04):
        rng = np.random.default_rng(seed)
        R, V = _rot(n, rng), _rot(n, rng)
        self.u = 0.12 * R[:, 0]
        S = rng.normal(size=(n, n))
        S = 0.5 * (S + S.T)
        self.C = c_norm * S / np.linalg.norm(S, 2)
        self.V = V
        self.k = rng.uniform(0.06, 0.4, n)
        self.lam, self.beta, self.gamma = lam, beta, gamma
        assert beta ** 2 < 3 * gamma
        assert self.k.min() * (1 - beta ** 2 / (3 * gamma)) > lam * c_norm
        self.xstar = rng.normal(size=n) * 0.5
        self.m0 = -0.3

    def eg(self, x):
        z = x - self.xstar
        q = self.V.T @ z
        b, g = self.beta, self.gamma
        phi = q ** 2 / 2 + b * q ** 3 / 3 + g * q ** 4 / 4
        dphi = q + b * q ** 2 + g * q ** 3
        M = self.m0 - self.lam * self.u @ z + self.k @ phi
        gM = -self.lam * self.u + self.V @ (self.k * dphi)
        D = self.u @ z + 0.5 * z @ self.C @ z
        gD = self.u + self.C @ z
        return M + 0.5 * D, M - 0.5 * D, gM + 0.5 * gD, gM - 0.5 * gD


class TetraPair(Surface):
    """(i) 4 atoms, 12 Cartesian coordinates, energies depend only on the 6 distances:
    E1 = sum 1/2 k1 (r - a)^2, E2 = sum 1/2 k2 (r - b)^2 + c. Rotation and translation invariant.
    MECP in distance space by the same multiplier bisection (diagonal Hessians)."""
    PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        base = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.4, 2.7, 0.0], [1.3, 1.0, 2.6]])
        Pa = base + rng.normal(size=(4, 3)) * 0.05
        Pb = base + rng.normal(size=(4, 3)) * 0.25
        self.a = self.dist(Pa)
        self.b = self.dist(Pb)
        self.k1 = rng.uniform(0.15, 0.5, 6)
        self.k2 = rng.uniform(0.15, 0.5, 6)
        self.c = 0.1 * 0.5 * float(self.k1 @ (self.b - self.a) ** 2)
        self.rstar, self.w = convex_combination_mecp(np.diag(self.k1), self.a, 0.0,
                                                     np.diag(self.k2), self.b, self.c)
        self.x0b = (Pa + rng.normal(size=(4, 3)) * 0.15).reshape(-1)

    def dist(self, P):
        return np.array([np.linalg.norm(P[i] - P[j]) for i, j in self.PAIRS])

    def eg(self, x):
        P = x.reshape(4, 3)
        r = self.dist(P)
        dr1 = self.k1 * (r - self.a)
        dr2 = self.k2 * (r - self.b)
        g1 = np.zeros((4, 3))
        g2 = np.zeros((4, 3))
        for m, (i, j) in enumerate(self.PAIRS):
            e = (P[i] - P[j]) / r[m]
            g1[i] += dr1[m] * e
            g1[j] -= dr1[m] * e
            g2[i] += dr2[m] * e
            g2[j] -= dr2[m] * e
        e1 = 0.5 * float(self.k1 @ (r - self.a) ** 2)
        e2 = 0.5 * float(self.k2 @ (r - self.b) ** 2) + self.c
        return e1, e2, g1.reshape(-1), g2.reshape(-1)


class StiffPair(Surface):
    """(ii) 6-D surface, MECP at z = 0, one stiff in-seam direction (e1, curvature 0.4 Ha/Bohr^2).
    E1 = M + D/2, E2 = M - D/2, D = u.z + 1/2 z.C.z (u = 0.1 e0), M = -lam* u.z + 1/2 z.K.z.
    K + lam* C is positive definite, so z = 0 is the unique global MECP (same argument as above)."""

    def __init__(self):
        n = 6
        self.u = np.zeros(n)
        self.u[0] = 0.1
        self.K = np.diag([0.10, 0.40, 0.08, 0.06, 0.10, 0.07])
        self.C = np.diag([0.0, 0.03, 0.03, -0.02, 0.02, 0.03])
        self.lam = 0.3
        self.xstar = np.zeros(n)
        # the wrong preconditioner: the seam modes e1..e5, stiff one 5x too soft
        self.V = np.eye(n)[:, 1:]
        self.ev = np.array([0.40 / 5.0, 0.08, 0.06, 0.10, 0.07])
        self.z0 = np.array([0.02, 0.15, 0.30, -0.25, 0.20, -0.30])

    def eg(self, x):
        z = x - self.xstar
        M = -self.lam * self.u @ z + 0.5 * z @ self.K @ z
        gM = -self.lam * self.u + self.K @ z
        D = self.u @ z + 0.5 * z @ self.C @ z
        gD = self.u + self.C @ z
        return M + 0.5 * D, M - 0.5 * D, gM + 0.5 * gD, gM - 0.5 * gD


class DoubleWellSeam(Surface):
    """6-D, flat seam z0 = 0 (D = 0.1 z0), and on the seam a tilted double well along z2:
      M = -lam u.z + w(z2) + 1/2 sum_{i != 2} k_i z_i^2,  w(z) = h ((z/c)^2 - 1)^2 + tilt z.
    The two LOCAL MECPs are z = zA e2 and z = zB e2, where zA < zmid < zB are the three real roots
    of w'(z) = 0 (numpy.roots of the cubic; no walker code). On the seam the Lagrange condition
    along z0 holds with multiplier lam at z0 = 0, so both are crossing points; w(zA) < w(zB),
    so A is the lower one."""

    def __init__(self, h=0.002, c=0.06, tilt=0.015, lam=0.3):
        self.u = np.zeros(6)
        self.u[0] = 0.1
        self.k = np.array([0.3, 0.2, 0.0, 0.15, 0.25, 0.18])
        self.h, self.c, self.tilt, self.lam = h, c, tilt, lam
        r = np.roots([4 * h / c ** 4, 0.0, -4 * h / c ** 2, tilt])
        r = np.sort(r.real[np.abs(r.imag) < 1e-12])
        assert r.size == 3
        self.zA, self.zmid, self.zB = (float(v) for v in r)
        self.xA = np.zeros(6)
        self.xA[2] = self.zA
        self.xB = np.zeros(6)
        self.xB[2] = self.zB
        self.xstar = self.xA
        self.x0b = np.array([0.0, 0.02, -1.4 * c, -0.02, 0.01, 0.02])

    def w(self, z):
        return self.h * ((z / self.c) ** 2 - 1) ** 2 + self.tilt * z

    def dw(self, z):
        return 4 * self.h / self.c ** 2 * z * ((z / self.c) ** 2 - 1) + self.tilt

    def eg(self, x):
        z = np.asarray(x, float)
        M = -self.lam * self.u @ z + self.w(z[2]) + 0.5 * self.k @ (z * z)
        gM = -self.lam * self.u + self.k * z
        gM[2] += self.dw(z[2])
        D = self.u @ z
        return M + 0.5 * D, M - 0.5 * D, gM + 0.5 * self.u, gM - 0.5 * self.u


class BentSeam(Surface):
    """6-D, strongly curved seam: D = u.z + 1/2 z.C.z with C = cc on the 5 tangent directions,
    M = -lam u.z + 1/2 z.K.z. K + lam C is positive definite, so z = 0 is the unique global MECP
    (same argument as CurvedPair; asserted in __init__). The start lies ON the seam, 0.85 A
    from the MECP, so the walk makes several steps at the 0.12 A cap, and each tangent step
    re-opens the gap by about 1/2 t.C.t (about 1 kcal/mol) unless the step is corrected."""

    def __init__(self, cc=0.08, lam=0.5, kt=0.05):
        self.u = np.zeros(6)
        self.u[0] = 0.1
        self.C = np.diag([0.0, cc, cc, cc, cc, cc])
        self.K = np.diag([0.3, kt, kt * 1.2, kt * 0.9, kt * 1.1, kt * 1.3])
        self.lam = lam
        assert np.all(np.linalg.eigvalsh(self.K + lam * self.C) > 0)
        self.xstar = np.zeros(6)
        zt = np.array([1.0, 0.8, -0.6, 0.5, -0.7]) * 0.8
        self.x0b = np.concatenate([[-0.5 * cc * (zt @ zt) / 0.1], zt])     # D(x0) = 0

    def eg(self, z):
        z = np.asarray(z, float)
        M = -self.lam * self.u @ z + 0.5 * z @ self.K @ z
        gM = -self.lam * self.u + self.K @ z
        D = self.u @ z + 0.5 * z @ self.C @ z
        gD = self.u + self.C @ z
        return M + 0.5 * D, M - 0.5 * D, gM + 0.5 * gD, gM - 0.5 * gD


def scripted(rows):
    """evaluate(x, eval_index) that ignores x. rows[k-1] = (gap_ha, e_mean_ha, dg, gm) with dg and
    gm in Hartree/Angstrom (converted to Hartree/Bohr here, as PySCF would give them); the last
    row is repeated."""
    def ev(x_ang, eval_index):
        gap, em, dg, gm = rows[min(eval_index, len(rows)) - 1]
        dg = np.asarray(dg, float)
        gm = np.asarray(gm, float)
        return {"e1": em + 0.5 * gap, "e2": em - 0.5 * gap,
                "g1": (gm + 0.5 * dg) * B2A, "g2": (gm - 0.5 * dg) * B2A}
    return ev


def _unit(n, idx, val=1.0):
    v = np.zeros(n)
    v[idx] = val
    return v


def _run_scripted(rows, n, max_evals, params):
    d = _tmpdir("scripted")
    try:
        P = {"project_tr": False}
        P.update(params)
        return swc.SeamWalker(scripted(rows), np.zeros(n), d, params=P, pass_eval_index=True,
                              log=QUIET).run(max_evals)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------
def _run(surf, x0_ang, tag, max_evals=80, **kw):
    d = _tmpdir(tag)
    try:
        res = swc.walk(surf.evaluate, x0_ang, d, max_evals, log=QUIET, **kw)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return res


def _check_actual_step(res, label=""):
    """The step values of the convergence test are those of the ACTUAL step that reached the
    last accepted point (its x minus the x of the point it started from)."""
    H = {e["eval"]: e for e in res["history"]}
    last = H[res["last"]["eval"]]
    if last["kind"] == "start":
        return
    d = np.asarray(last["x_ang"]) - np.asarray(H[last["from_eval"]]["x_ang"])
    v = last["conv"]["values"]
    assert abs(v["step_max_ang"] - float(np.max(np.abs(d)))) < 1e-12, label
    assert abs(v["step_rms_ang"] - float(np.sqrt(np.mean(d * d)))) < 1e-12, label


def _assert_at(res, xstar_ang, tol_ang=0.01, label=""):
    assert res["status"] == "converged", "%s: status %s (%s)" % (label, res["status"], res["reason"])
    err = float(np.max(np.abs(res["last"]["x_ang"] - xstar_ang)))
    assert err < tol_ang, "%s: max |x - x*| = %.2e A" % (label, err)
    _check_actual_step(res, label)
    assert res["best"]["eval"] == res["last"]["eval"] and res["best_is_converged"], label
    return err


def _independent_best(history, best_gap_tol_ha):
    cands = [e for e in history if e.get("accepted")]

    def key(e):
        if (e.get("conv") or {}).get("all"):
            return (0, e["g_in_kcal_ang"], 0.0)
        if abs(e["gap_ha"]) < best_gap_tol_ha:
            return (1, e["g_in_kcal_ang"], 0.0)
        return (2, abs(e["gap_ha"]), e["g_in_kcal_ang"])
    return min(cands, key=key)["eval"]


# ------------------------------------------------------------------------------------------
def test_matmul_warning_is_spurious():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(9, 9))
    D = np.diag(rng.uniform(0.08, 0.5, 9))
    P = A @ D @ A.T
    assert np.all(np.isfinite(P))
    assert np.max(np.abs(P - np.einsum("ij,jk,lk->il", A, D, A))) < 1e-12


def test_gradients_of_test_surfaces():
    rng = np.random.default_rng(0)
    for s in (QuadPair(), CurvedPair()):
        s.check_gradients(s.xstar + rng.normal(size=s.xstar.size) * 0.3)
    t = TetraPair()
    t.check_gradients(t.x0b)
    st = StiffPair()
    st.check_gradients(st.z0)
    dw = DoubleWellSeam()
    dw.check_gradients(dw.x0b)
    bs = BentSeam()
    bs.check_gradients(bs.x0b)
    # the two local MECPs of the double well are stationary on the seam, and A is lower
    for xs in (dw.xA, dw.xB):
        assert abs(dw.dw(xs[2])) < 1e-12
    assert dw.w(dw.zA) < dw.w(dw.zB)


def test_i_quadratic_9d():
    s = QuadPair()
    rng = np.random.default_rng(1)
    x0 = (s.xstar + 0.4 * rng.normal(size=9) / 3.0) * B2A
    res = _run(s, x0, "quad", params={"project_tr": False})
    err = _assert_at(res, s.xstar * B2A, label="quadratic 9-D")
    e1, e2, _, _ = s.eg(s.xstar)
    assert abs(res["last"]["e_mean_ha"] - 0.5 * (e1 + e2)) < 1e-6
    print("    quadratic 9-D: converged in %d evaluations, max |x - x*| = %.1e A, |gap| = %.1e Ha"
          % (res["n_evals"], err, abs(res["last"]["gap_ha"])))


def test_i_curved_nonquadratic_6d_both_gap_models():
    s = CurvedPair()
    rng = np.random.default_rng(2)
    x0 = (s.xstar + rng.normal(size=6) * 0.25) * B2A
    med = {}
    for so in (True, False):
        res = _run(s, x0, "curved%d" % so, params={"project_tr": False, "gap_second_order": so})
        err = _assert_at(res, s.xstar * B2A, label="curved 6-D (second-order gap %s)" % so)
        med[so] = float(np.median([abs(e["gap_ha"]) for e in res["history"]
                                   if e.get("ok") and 3 <= e["eval"] <= 10]))
        print("    curved 6-D, second-order gap correction %-5s: converged in %d evaluations, "
              "max |x - x*| = %.1e A, median |gap| at evaluations 3-10 %.1e Ha"
              % (so, res["n_evals"], err, med[so]))
    # the correction must make the gap smaller (fails if its sign is flipped)
    assert med[True] < 0.5 * med[False], med


def test_i_rotation_invariant_tetra():
    s = TetraPair()
    x0 = s.x0b * B2A
    res = _run(s, x0, "tetra", params={"project_tr": True})
    assert res["status"] == "converged", res["reason"]
    r = s.dist(res["last"]["x_ang"].reshape(4, 3) / B2A)
    err = float(np.max(np.abs(r - s.rstar))) * B2A
    assert err < 0.01, "tetra: max |r - r*| = %.2e A" % err
    # the walker must not move the centroid (translations are projected out)
    shift = np.abs(res["last"]["x_ang"].reshape(4, 3).mean(0) - x0.reshape(4, 3).mean(0)).max()
    assert shift < 1e-8, "centroid moved by %.1e A" % shift
    print("    rotation-invariant 4 atoms: converged in %d evaluations, max |r - r*| = %.1e A, "
          "centroid shift %.1e A" % (res["n_evals"], err, shift))


def test_ii_stiff_direction_with_soft_preconditioner():
    # a 6-D surface with one stiff in-seam direction and an initial Hessian 5x too soft along it:
    # the walker still converges to the MECP
    s = StiffPair()
    x0 = s.z0 * B2A
    res = _run(s, x0, "stiff", max_evals=40, params={"project_tr": False},
               init_modes=s.V, init_mode_k_ha_bohr2=s.ev)
    _assert_at(res, s.xstar * B2A, label="stiff 6-D")


def test_ii_b_merit_rise_is_rejected_and_reversal_shrinks():
    # the same stiff surface, a start close to the MECP and an initial Hessian 20x too soft
    # (0.02 Hartree/Bohr^2): the first trial overshoots, the merit rises -> rejected and the radius
    # shrinks; a later accepted step reverses direction -> the radius shrinks again.
    s = StiffPair()
    x0 = np.array([0.0, 0.03, 0.02, 0.0, 0.0, 0.0]) * B2A
    res = _run(s, x0, "rise", max_evals=40, params={"project_tr": False},
               init_hess_ha_bohr2=np.eye(6) * 0.02)
    rose = [e for e in res["history"] if "merit rose" in e["why"]]
    assert rose and all((not e["accepted"]) and e["trust_after_ang"] < e["trust_ang"] for e in rose)
    rev = [e for e in res["history"] if "reversed" in str(e.get("trust_note", ""))]
    assert rev and all(e["accepted"] and e["cos_prev"] < -0.5 and e["trust_after_ang"] < e["trust_ang"]
                       for e in rev)
    err = _assert_at(res, s.xstar * B2A, label="stiff, soft start")
    print("    merit rose at eval %s (rejected, trust %.4f->%.4f A); reversal shrink at eval %s "
          "(cos %s); converged in %d evaluations, max |x - x*| = %.1e A"
          % ([e["eval"] for e in rose], rose[0]["trust_ang"], rose[0]["trust_after_ang"],
             [e["eval"] for e in rev], ["%.2f" % e["cos_prev"] for e in rev], res["n_evals"], err))


def test_iii_best_point_is_best_not_last():
    # a scripted evaluator: eval 2 is the best point by the stated rule, eval 3 is accepted
    # (lower merit) but has a larger in-seam gradient; the budget stops the walk at eval 3.
    dgv = np.zeros(6)
    dgv[0] = 0.1
    script = [(1e-3, 0.0, 0.010), (0.0, -1e-4, 0.001), (0.0, -2e-4, 0.005)]   # gap, e_mean, |g_in|

    def ev(x_ang, eval_index):
        gap, em, gin = script[eval_index - 1]
        gm = np.zeros(6)
        gm[1] = gin
        return {"e1": em + gap / 2, "e2": em - gap / 2, "g1": gm + dgv / 2, "g2": gm - dgv / 2}

    d = _tmpdir("best")
    try:
        w = swc.SeamWalker(ev, np.zeros(6), d, params={"project_tr": False}, pass_eval_index=True,
                           log=QUIET)
        res = w.run(max_evals=3)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    acc = [e["accepted"] for e in res["history"]]
    assert acc == [True, True, True], acc
    assert res["status"] == "budget_exhausted"
    assert res["best"]["eval"] == 2 and res["last"]["eval"] == 3
    assert not np.allclose(res["best"]["x_ang"], res["last"]["x_ang"])
    assert _independent_best(res["history"], res["params"]["best_gap_tol_ha"]) == 2
    # and on a real walk the reported best equals the independent ranking of the history
    s = CurvedPair()
    r2 = _run(s, (s.xstar + 0.3) * B2A, "best2", max_evals=12, params={"project_tr": False})
    assert r2["best"]["eval"] == _independent_best(r2["history"], r2["params"]["best_gap_tol_ha"])
    print("    scripted: best = eval 2 (|g_in| %.3f kcal/mol/A), last = eval 3 (|g_in| %.3f); "
          "real walk: best = eval %d of %d"
          % (res["best"]["g_in_kcal_ang"], res["last"]["g_in_kcal_ang"], r2["best"]["eval"],
             r2["n_evals"]))


class _Crash(KeyboardInterrupt):
    pass


def test_iv_resume_gives_same_final_point():
    s = CurvedPair()
    rng = np.random.default_rng(7)
    x0 = (s.xstar + rng.normal(size=6) * 0.25) * B2A
    P = {"project_tr": False}
    da, db, dc = _tmpdir("resA"), _tmpdir("resB"), _tmpdir("resC")
    try:
        ra = swc.SeamWalker(s.evaluate, x0, da, params=P, log=QUIET).run(80)
        # (a) budget stop after 5 evaluations, then a NEW walker object resumes
        rb1 = swc.SeamWalker(s.evaluate, x0, db, params=P, log=QUIET).run(5)
        assert rb1["status"] == "budget_exhausted" and rb1["n_evals"] == 5
        rb = swc.SeamWalker(s.evaluate, x0, db, params=P, log=QUIET).run(80)
        # (c) a crash (KeyboardInterrupt) inside the 8th evaluation, then resume
        calls = {"n": 0}

        def crashing(x):
            calls["n"] += 1
            if calls["n"] == 8:
                raise _Crash("simulated kill during evaluation 8")
            return s.evaluate(x)
        try:
            swc.SeamWalker(crashing, x0, dc, params=P, log=QUIET).run(80)
            raise AssertionError("the crash did not propagate")
        except _Crash:
            pass
        assert swc.peek_checkpoint(dc)["n_evals"] == 7
        rc = swc.SeamWalker(s.evaluate, x0, dc, params=P, log=QUIET).run(80)
    finally:
        for d in (da, db, dc):
            shutil.rmtree(d, ignore_errors=True)
    assert ra["status"] == "converged"
    for r, name in ((rb, "budget resume"), (rc, "crash resume")):
        assert r["status"] == ra["status"] and r["n_evals"] == ra["n_evals"], name
        assert [e["accepted"] for e in r["history"]] == [e["accepted"] for e in ra["history"]], name
        assert np.array_equal(r["last"]["x_ang"], ra["last"]["x_ang"]), name
        assert np.array_equal(r["best"]["x_ang"], ra["best"]["x_ang"]), name
        for ea, eb in zip(ra["history"], r["history"]):
            for k in ("gap_ha", "e_mean_ha", "trust_after_ang", "ratio", "pred_ha", "x_ang"):
                assert ea.get(k) == eb.get(k), (name, ea["eval"], k)
    print("    uninterrupted: %d evaluations; resumed after a budget stop at 5 and after a crash in "
          "evaluation 8: identical final point (bit for bit) and identical history"
          % ra["n_evals"])


def test_v_failed_evaluations_are_rejected_and_shrink_trust():
    s = QuadPair()
    rng = np.random.default_rng(4)
    x0 = (s.xstar + 0.4 * rng.normal(size=9) / 3.0) * B2A
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated solver crash (collapse guard)")
        out = s.evaluate(x)
        if calls["n"] == 5:
            out["ok"] = False
            out["error"] = "simulated active-space check failure"
        return out

    d = _tmpdir("flaky")
    try:
        res = swc.SeamWalker(flaky, x0, d, params={"project_tr": False}, log=QUIET).run(80)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    H = {e["eval"]: e for e in res["history"]}
    for k, word in ((3, "raised RuntimeError"), (5, "active-space check failure")):
        e = H[k]
        assert e["ok"] is False and e["accepted"] is False, e
        assert word in e["why"], e["why"]
        assert e["trust_after_ang"] < e["trust_ang"], (k, e["trust_ang"], e["trust_after_ang"])
        assert abs(e["trust_after_ang"] - max(0.005, 0.5 * min(e["trust_ang"], e["step_ang"]))) < 1e-15
        assert H[k + 1]["from_eval"] == e["from_eval"], "the current point moved after a failure"
    assert res["status"] == "converged", res["reason"]
    _assert_at(res, s.xstar * B2A, label="flaky quadratic")
    # a failed START point gives status "failed" and no step
    d = _tmpdir("badstart")
    try:
        r2 = swc.SeamWalker(lambda x: {"ok": False, "error": "no"}, x0, d,
                            params={"project_tr": False}, log=QUIET).run(10)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert r2["status"] == "failed" and r2["n_evals"] == 1 and r2["best"] is None
    # every trial fails -> the radius falls to the floor, then 3 failures at the floor -> "stalled"
    calls = {"n": 0}

    def only_start(x):
        calls["n"] += 1
        if calls["n"] == 1:
            return s.evaluate(x)
        return {"ok": False, "error": "simulated active-space check failure"}

    d = _tmpdir("stall")
    try:
        r3 = swc.SeamWalker(only_start, x0, d, params={"project_tr": False}, log=QUIET).run(50)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert r3["status"] == "stalled", r3["status"]
    tail = r3["history"][-3:]
    assert all(e["trust_ang"] == 0.005 and not e["accepted"] for e in tail)
    assert r3["last"]["eval"] == 1 and r3["best"]["eval"] == 1
    trusts = [e["trust_ang"] for e in r3["history"][1:]]
    print("    raised at eval 3 and ok=False at eval 5: both rejected, trust %.4f->%.4f and "
          "%.4f->%.4f A; walk still converged in %d evaluations; failed start -> status failed; "
          "all trials failing -> status stalled after %d evaluations (trust %s A)"
          % (H[3]["trust_ang"], H[3]["trust_after_ang"], H[5]["trust_ang"], H[5]["trust_after_ang"],
             res["n_evals"], r3["n_evals"], ", ".join("%.4f" % t for t in trusts)))


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_vi_mismatched_checkpoint_is_refused():
    s = QuadPair()
    x0 = (s.xstar + 0.1) * B2A
    d = _tmpdir("mismatch")
    try:
        swc.SeamWalker(s.evaluate, x0, d, params={"project_tr": False}, run_id="run-A",
                       log=QUIET).run(3)
        npz, js = os.path.join(d, swc.CKPT_NPZ), os.path.join(d, swc.CKPT_JSON)
        before = (_sha(npz), _sha(js))
        attempts = {
            "other run id": dict(x0=x0, run_id="run-B", params={"project_tr": False}),
            "other x0 (automatic run id)": dict(x0=x0 + 0.01, run_id=None, params={"project_tr": False}),
            "same run id, other parameters": dict(x0=x0, run_id="run-A",
                                                  params={"project_tr": False, "trust_max_ang": 0.2}),
            # the walker's own x0 and initial-Hessian checks (same run id)
            "same run id, other x0": dict(x0=x0 + 0.01, run_id="run-A", params={"project_tr": False}),
            "same run id, other initial Hessian": dict(x0=x0, run_id="run-A",
                                                       params={"project_tr": False},
                                                       hess=np.eye(9) * 0.6),
        }
        refused = []
        for name, a in attempts.items():
            try:
                swc.SeamWalker(s.evaluate, a["x0"], d, params=a["params"], run_id=a["run_id"],
                               init_hess_ha_bohr2=a.get("hess"), log=QUIET).run(10)
            except swc.CheckpointMismatchError:
                refused.append(name)
        assert refused == list(attempts), refused
        assert (_sha(npz), _sha(js)) == before, "a refused walker changed the checkpoint"
        # the original run still resumes
        r = swc.SeamWalker(s.evaluate, x0, d, params={"project_tr": False}, run_id="run-A",
                           log=QUIET).run(4)
        assert r["n_evals"] == 4
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("    refused: %s; checkpoint unchanged; the original run resumed" % "; ".join(refused))


def test_history_fields():
    s = CurvedPair()
    r = _run(s, (s.xstar + 0.2) * B2A, "fields", max_evals=6, params={"project_tr": False})
    need = ["eval", "kind", "x_ang", "ok", "accepted", "why", "e1_ha", "e2_ha", "gap_kcal",
            "g_in_kcal_ang", "dF_raw_ha_bohr", "dF_trproj_ha_bohr", "dF_trproj_kcal_ang",
            "geff_max_ha_ang", "step_ang", "trust_ang", "trust_after_ang", "cos_prev",
            "merit_cur_ha", "merit_trial_ha", "pred_ha", "ared_ha", "ratio", "penalty_per_ha",
            "record", "gap_model", "gap_corr_dropped", "tangent_scale", "step_limited_by_radius",
            "radius_shrunk_before_eval"]
    trial = [e for e in r["history"] if e["kind"] == "trial"][0]
    missing = [k for k in need if k not in trial]
    assert not missing, missing
    assert trial["accepted"] in (True, False) and isinstance(trial["why"], str) and trial["why"]


# ------------------------------------------------------------------------------------------
# tests of single rules: each fails on the defect named in its comment
# ------------------------------------------------------------------------------------------
def test_geff_formula_and_fields_at_zero_dg():
    """Unit test of seam_quantities: g_eff = 140 (E1 - E2)(g1 - g2) + T g1 (gradients in Ha/A),
    with and without removal of translations/rotations; T g1 = T g_mean; |dg| = 0 still gives
    e_mean."""
    rng = np.random.default_rng(21)
    x = rng.normal(size=12) * 1.5
    g1 = rng.normal(size=12) * 0.05
    g2 = rng.normal(size=12) * 0.05
    e1, e2 = -1.0, -1.0 - 4e-5
    for project in (False, True):
        q = swc.seam_quantities(x, e1, e2, g1, g2, project, 140.0)
        dg = g1 - g2
        if project:
            Q = swc.tr_basis(x)
            assert Q.shape[1] == 6
            dgp = dg - Q @ (Q.T @ dg)
            basis = np.column_stack([Q, dgp / np.linalg.norm(dgp)])
        else:
            dgp = dg
            basis = (dg / np.linalg.norm(dg))[:, None]
        Qb, _ = np.linalg.qr(basis)
        T = np.eye(12) - Qb @ Qb.T
        expect = 140.0 * (e1 - e2) * dgp + T @ g1
        assert np.max(np.abs(q["geff"] - expect)) < 1e-14, project
        assert np.max(np.abs(T @ g1 - T @ (0.5 * (g1 + g2)))) < 1e-14
        assert abs(q["ndg"] - np.linalg.norm(dgp)) < 1e-14
        assert abs(q["ndg_raw"] - np.linalg.norm(dg)) < 1e-14
    q0 = swc.seam_quantities(x, e1, e2, g1, g1.copy(), True, 140.0)
    assert q0["ok"] is False and q0["e_mean"] == 0.5 * (e1 + e2) and q0["ndg_raw"] == 0.0


def test_geff_gap_term_blocks_convergence():
    """|gap| = 4e-5 Ha (< 5e-5) with |dg| = 0.17 Ha/A in ONE component: the gap part of g_eff is
    140 x 4e-5 x 0.17 = 9.5e-4 > 7e-4 Ha/A, so only the max test fails (rms 3.9e-4 passes).
    A walker with g_eff = T g1 only reports converged at eval 2."""
    dg = _unit(6, 0, 0.17)
    res = _run_scripted([(4e-5, 0.0, dg, np.zeros(6))], 6, 3, {})
    h2 = res["history"][1]
    assert h2["accepted"], h2["why"]
    cv = h2["conv"]
    expect = 140.0 * 4e-5 * 0.17
    assert abs(cv["values"]["geff_max_ha_ang"] - expect) < 1e-12
    assert expect > 7e-4 and cv["values"]["geff_rms_ha_ang"] < 5e-4
    f = cv["flags"]
    assert f["gap"] and f["geff_rms"] and f["step_max"] and f["step_rms"] and f["model_step"], f
    assert not f["geff_max"] and not cv["all"]
    assert res["status"] == "budget_exhausted", res["status"]
    print("    |gap| 4e-5 Ha, |dg| 0.17 Ha/A: max |g_eff| %.2e > 7e-4 Ha/A -> not converged"
          % cv["values"]["geff_max_ha_ang"])


def test_step_test_uses_actual_step():
    """Eval 2 is reached by an accepted step of 0.028 A and has zero gap and an in-seam gradient
    of 1e-5 Ha/A: it must NOT converge (the actual step is above 4e-3 A). Eval 3 (a step of
    6e-6 A) converges. A walker that tests the NEXT proposed step, or no step, converges at 2."""
    dg = _unit(6, 0, 0.17)
    rows = [(0.0, 0.0, dg, _unit(6, 1, 0.05)), (0.0, -1e-3, dg, _unit(6, 1, 1e-5))]
    res = _run_scripted(rows, 6, 6, {})
    H = res["history"]
    h2 = H[1]
    assert h2["accepted"] and not h2["step_limited_by_radius"], h2["why"]
    d = np.asarray(h2["x_ang"]) - np.asarray(H[0]["x_ang"])
    assert abs(h2["conv"]["values"]["step_max_ang"] - float(np.max(np.abs(d)))) < 1e-15
    assert h2["conv"]["values"]["step_max_ang"] > 4e-3
    f = h2["conv"]["flags"]
    assert f["gap"] and f["geff_max"] and f["geff_rms"] and not f["step_max"], f
    assert not h2["conv"]["all"]
    assert res["status"] == "converged" and res["n_evals"] == 3, (res["status"], res["n_evals"])
    _check_actual_step(res)
    print("    eval 2: actual step %.4f A -> not converged; eval 3: step %.1e A -> converged"
          % (h2["conv"]["values"]["step_max_ang"], res["last"]["conv"]["values"]["step_max_ang"]))


def test_model_step_tested_when_radius_cuts_step():
    """Trust radius 0.005 A (the floor), initial Hessian 0.004 Ha/Bohr^2.
    The step to eval 2 lies ON the radius (0.005 A over 5 coordinates: max 2.2e-3 A, rms 2.0e-3
    A; both pass). At eval 2 the gap is 0 and g_eff (4e-4 Ha/A along a soft direction) passes,
    but the model's own full step from eval 2 is about 0.02 A, so the model-step test must fail
    there."""
    u = np.array([0, 1, 1, 1, 1, 1.0]) / np.sqrt(5)
    v = np.array([0, 1, -1, 0, 0, 0.0]) / np.sqrt(2)
    dg = _unit(6, 0, 0.17)
    rows = [(0.0, 0.0, dg, 0.01 * u), (0.0, -5e-5, dg, 4e-4 * v)]
    res = _run_scripted(rows, 6, 2, {"trust0_ang": 0.005, "trust_min_ang": 0.005,
                                     "b0_ha_bohr2": 0.004})
    h2 = res["history"][1]
    assert h2["accepted"] and h2["tr_case"] == "boundary" and h2["step_limited_by_radius"], h2
    cv = h2["conv"]
    f = cv["flags"]
    assert f["gap"] and f["geff_max"] and f["geff_rms"] and f["step_max"] and f["step_rms"], f
    assert not f["model_step"] and cv["values"]["model_step_max_ang"] > 4e-3, cv
    assert not cv["all"] and res["status"] == "budget_exhausted"
    print("    step on the radius: actual step max %.1e A passes, model's full step max %.1e A "
          "fails -> not converged" % (cv["values"]["step_max_ang"], cv["values"]["model_step_max_ang"]))


def test_best_prefers_converged_point():
    """Eval 2: gap 0.4 kcal/mol, |g_in| 0.3 kcal/mol/A, not converged. Eval 3: converged, with
    |g_in| 0.6 kcal/mol/A. A rule by |g_in| alone would rank eval 2 first; eval 3 must be best."""
    n = 6
    dg = _unit(n, 0, 0.3)
    w = np.array([0, 1, 1, 1, 1, 1.0]) / np.sqrt(5)
    rows = [(3.2e-3, 0.0, dg, _unit(n, 1, 1e-3)),
            (0.4 / KCAL, 0.0, dg, (0.3 / KCAL) * w),
            (1e-5, 0.0, dg, (0.6 / KCAL) * w)]
    res = _run_scripted(rows, n, 6, {})
    H = res["history"]
    assert [e["accepted"] for e in H] == [True, True, True], [e["why"] for e in H]
    assert res["status"] == "converged" and res["n_evals"] == 3, res["reason"]
    h2, h3 = H[1], H[2]
    assert abs(h2["gap_kcal"]) < 0.5 and h2["g_in_kcal_ang"] < h3["g_in_kcal_ang"]
    assert not h2["conv"]["all"] and h3["conv"]["all"]
    assert res["best"]["eval"] == 3 and res["best_is_converged"]
    tol = res["params"]["best_gap_tol_ha"]

    def first_version_key(e):
        return (0, e["g_in_kcal_ang"]) if abs(e["gap_ha"]) < tol else (1, abs(e["gap_ha"]))
    assert min(H, key=first_version_key)["eval"] == 2
    assert _independent_best(H, tol) == 3
    print("    eval 2 (gap %.2f kcal/mol, |g_in| %.2f) vs converged eval 3 (|g_in| %.2f): best = eval 3"
          % (h2["gap_kcal"], h2["g_in_kcal_ang"], h3["g_in_kcal_ang"]))


def test_failed_evaluation_edge_cases():
    """|dg| = 0 at a trial and ok=False with gradients of the wrong length are
    rejected like any failed evaluation, and the walk goes on. A start point with |dg| = 0 gives
    status failed."""
    s = QuadPair()
    rng = np.random.default_rng(4)
    x0 = (s.xstar + 0.4 * rng.normal(size=9) / 3.0) * B2A
    calls = {"n": 0}

    def odd(x):
        calls["n"] += 1
        out = s.evaluate(x)
        if calls["n"] == 3:
            out["g2"] = np.array(out["g1"], float).copy()
        if calls["n"] == 5:
            out = {"ok": False, "e1": -1.0, "e2": -1.0, "g1": [0.0], "g2": [0.0],
                   "error": "simulated failure with short gradients"}
        return out

    def zero_dg(x):
        out = s.evaluate(x)
        out["g2"] = np.array(out["g1"], float).copy()
        return out
    d1, d2 = _tmpdir("odd"), _tmpdir("zerodg")
    try:
        res = swc.SeamWalker(odd, x0, d1, params={"project_tr": False}, log=QUIET).run(80)
        r2 = swc.SeamWalker(zero_dg, x0, d2, params={"project_tr": False}, log=QUIET).run(5)
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)
    H = {e["eval"]: e for e in res["history"]}
    assert H[3]["ok"] is False and not H[3]["accepted"] and "gap direction undefined" in H[3]["why"]
    assert H[3]["e_mean_ha"] is not None
    assert H[5]["ok"] is False and not H[5]["accepted"], H[5]
    _assert_at(res, s.xstar * B2A, label="odd evaluations")
    assert r2["status"] == "failed" and r2["best"] is None
    assert r2["history"][0]["e_mean_ha"] is not None


def test_predicted_merit_rise_is_never_evaluated():
    """An example (dE = 0, |dg| = 0.17 Ha/A, trust 0.12 A, g_in = -0.02 Ha/A, B 0.2
    along the tangent and 1.8 along x1, A = 0.7 u u + 1.0 (x1 u + u x1)). A model with only the
    1/2 t.A.t gap term predicts a merit change of -1.5e-3 Ha (a rise). The
    full quadratic gap model closes the gap (|c| < 1e-12) and the prediction is positive. With
    B = 100 along x1 no step of radius 0.12 A is predicted to lower the merit: the radius is
    shrunk BEFORE any evaluation."""
    d = _tmpdir("negpred")
    try:
        w = swc.SeamWalker(lambda x: None, np.zeros(6), d, params={"project_tr": False}, log=QUIET)
        w._init_fresh()
        dg = _unit(6, 0, 0.17)
        gm = _unit(6, 1, -0.02)
        w.cur = {"eval": 1, "x": np.zeros(6), "e1": -1.0, "e2": -1.0,
                 "g1": gm + 0.5 * dg, "g2": gm - 0.5 * dg}            # internal units, Ha/A
        A = np.zeros((6, 6))
        A[1, 1] = 0.7
        A[0, 1] = A[1, 0] = 1.0
        w.A = A
        w.B = np.diag([1.8, 0.2, 5.0, 5.0, 5.0, 5.0])
        w.trust = 0.12
        t = _unit(6, 1, 0.1)                     # the Newton tangent step (|t| < 0.12)
        corr_old = -0.5 * float(t @ A @ t) / 0.17
        s_old = corr_old * _unit(6, 0) + t
        pred_L_old = -(float(gm @ t) + 0.5 * float(s_old @ w.B @ s_old))
        c_old = 0.17 * corr_old + 0.5 * float(s_old @ A @ s_old)
        pred_old = pred_L_old + 1000.0 * (0.0 - 0.5 * c_old ** 2)
        assert pred_old < -1e-3, pred_old
        prop = w._propose()
        s = prop["s"]
        c_new = 0.17 * prop["alpha_tot"] + 0.5 * float(s @ A @ s)
        assert prop["pred"] > 0.0 and abs(c_new) < 1e-12, (prop["pred"], c_new)
        assert prop["gap_model"].startswith("second order") and prop["pre_shrinks"] == []
        w.B = np.diag([100.0, 0.2, 5.0, 5.0, 5.0, 5.0])
        w.kappa = 1000.0
        w.trust = 0.12
        prop2 = w._propose()
        noise = w.p["merit_noise_ha"]
        assert prop2["pred"] > -noise and prop2["pre_shrinks"] and prop2["trust"] < 0.12, prop2
        assert all(pp[1] <= -noise for pp in prop2["pre_shrinks"])
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("    reduced gap model: predicted %.2e Ha (a rise); full model %.2e Ha with |gap model| "
          "%.0e; stiff case: radius %s -> %.3f A before any evaluation"
          % (pred_old, prop["pred"], abs(c_new), [round(pp[0], 4) for pp in prop2["pre_shrinks"]],
             prop2["trust"]))


def test_merit_rejection_is_needed_double_well():
    """Double-well seam (two local MECPs, A lower than B). Default settings: the first trial jumps
    over the barrier to a point with a HIGHER merit, is rejected, and the walk reaches A.
    With the merit rejection and the reversal shrink switched off by parameters only
    (eta_accept = -1e30, reverse_cos = -2) the same walk ends at B, the higher crossing point.
    The reversal shrink alone switched off still reaches A (it is not needed on this surface)."""
    s = DoubleWellSeam()
    x0 = s.x0b * B2A
    on = _run(s, x0, "dwon", params={"project_tr": False})
    off = _run(s, x0, "dwoff", params={"project_tr": False, "eta_accept": -1e30, "reverse_cos": -2.0})
    rev_off = _run(s, x0, "dwrev", params={"project_tr": False, "reverse_cos": -2.0})
    errA = _assert_at(on, s.xA * B2A, label="double well, default settings")
    assert any("merit rose" in e["why"] for e in on["history"])
    errB = _assert_at(off, s.xB * B2A, label="double well, guards off")
    assert float(np.max(np.abs(off["last"]["x_ang"] - s.xA * B2A))) > 0.05
    assert on["last"]["e_mean_ha"] < off["last"]["e_mean_ha"]
    _assert_at(rev_off, s.xA * B2A, label="double well, reversal shrink off")
    print("    default: lower crossing A (max |x - xA| %.1e A, %d rejected); guards off: higher "
          "crossing B (max |x - xB| %.1e A, E_mean %.2f kcal/mol higher)"
          % (errA, sum(1 for e in on["history"] if e["kind"] == "trial" and not e["accepted"]),
             errB, (off["last"]["e_mean_ha"] - on["last"]["e_mean_ha"]) * KCAL))


def test_gap_correction_is_needed_bent_seam():
    """Bent seam, start on the seam 0.85 A from the MECP. Without the second-order correction the
    gap at accepted evaluations 3-7 stays at 0.68-1.18 kcal/mol; with it, below 0.05 kcal/mol.
    Both converge to the MECP. Fails if the correction is removed, if its sign is flipped, or if a
    final clip removes the correction when the tangent step lies on the radius."""
    s = BentSeam()
    x0 = s.x0b * B2A
    r_on = _run(s, x0, "benton", params={"project_tr": False})
    r_off = _run(s, x0, "bentoff", params={"project_tr": False, "gap_second_order": False})
    _assert_at(r_on, s.xstar * B2A, label="bent seam, correction on")
    _assert_at(r_off, s.xstar * B2A, label="bent seam, correction off")
    g_on = [abs(e["gap_kcal"]) for e in r_on["history"] if e.get("accepted")][2:7]
    g_off = [abs(e["gap_kcal"]) for e in r_off["history"] if e.get("accepted")][2:7]
    assert len(g_on) == 5 and len(g_off) == 5
    assert min(g_off) > 0.5, g_off
    assert max(g_on) < 0.05, g_on
    print("    |gap| at accepted evaluations 3-7: without correction %s kcal/mol, with %s"
          % (" ".join("%.2f" % g for g in g_off), " ".join("%.3f" % g for g in g_on)))


def test_resume_with_recomputed_initial_hessian():
    """Resume with an initial Hessian rebuilt from modes with other signs and 1e-15 noise (what
    another BLAS library can return): accepted, the STORED initial Hessian is used, and the final
    point equals the uninterrupted run bit for bit. A really different Hessian (curvatures x 1.01)
    under the same run id is refused."""
    s = StiffPair()
    x0 = s.z0 * B2A
    P = {"project_tr": False}
    rng = np.random.default_rng(3)
    V2 = s.V * np.where(rng.random(s.V.shape[1]) < 0.5, -1.0, 1.0)
    V2 = V2 + 1e-15 * rng.normal(size=s.V.shape)
    da, db = _tmpdir("rhA"), _tmpdir("rhB")
    try:
        ra = swc.SeamWalker(s.evaluate, x0, da, params=P, run_id="rh", init_modes=s.V,
                            init_mode_k_ha_bohr2=s.ev, log=QUIET).run(40)
        r1 = swc.SeamWalker(s.evaluate, x0, db, params=P, run_id="rh", init_modes=s.V,
                            init_mode_k_ha_bohr2=s.ev, log=QUIET).run(3)
        assert r1["status"] == "budget_exhausted"
        with np.load(os.path.join(db, swc.CKPT_NPZ)) as z:
            B0_stored = np.array(z["B0"])
        w = swc.SeamWalker(s.evaluate, x0, db, params=P, run_id="rh", init_modes=V2,
                           init_mode_k_ha_bohr2=s.ev, log=QUIET)
        diff = w.B0_resume_diff
        assert diff < 1e-12 and np.array_equal(w.B0, B0_stored)
        rb = w.run(40)
        try:
            swc.SeamWalker(s.evaluate, x0, db, params=P, run_id="rh", init_modes=s.V,
                           init_mode_k_ha_bohr2=s.ev * 1.01, log=QUIET).run(40)
            raise AssertionError("a different initial Hessian was accepted")
        except swc.CheckpointMismatchError:
            pass
    finally:
        shutil.rmtree(da, ignore_errors=True)
        shutil.rmtree(db, ignore_errors=True)
    assert ra["status"] == "converged" and rb["status"] == "converged"
    assert rb["n_evals"] == ra["n_evals"]
    assert np.array_equal(rb["last"]["x_ang"], ra["last"]["x_ang"])
    assert [e["accepted"] for e in rb["history"]] == [e["accepted"] for e in ra["history"]]
    print("    recomputed initial Hessian differs by %.1e Ha/A^2 -> resumed with the stored one; "
          "same final point; curvatures x 1.01 refused" % diff)


def test_stop_check_stops_and_resumes():
    """stop_check (for example a time-limit check) stops before evaluation 4 with the resumable
    status budget_exhausted; a new walker resumes to the same final point."""
    s = CurvedPair()
    rng = np.random.default_rng(7)
    x0 = (s.xstar + rng.normal(size=6) * 0.25) * B2A
    P = {"project_tr": False}
    da, db = _tmpdir("stopA"), _tmpdir("stopB")
    try:
        ra = swc.SeamWalker(s.evaluate, x0, da, params=P, log=QUIET).run(80)
        r1 = swc.SeamWalker(s.evaluate, x0, db, params=P, log=QUIET).run(
            80, stop_check=lambda k: "time limit (test)" if k == 4 else None)
        r2 = swc.SeamWalker(s.evaluate, x0, db, params=P, log=QUIET).run(80)
    finally:
        shutil.rmtree(da, ignore_errors=True)
        shutil.rmtree(db, ignore_errors=True)
    assert r1["status"] == "budget_exhausted" and r1["n_evals"] == 3, (r1["status"], r1["n_evals"])
    assert "stopped before evaluation 4" in r1["reason"]
    assert r2["n_evals"] == ra["n_evals"] and np.array_equal(r2["last"]["x_ang"], ra["last"]["x_ang"])
