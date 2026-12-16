"""A walker that finds a minimum-energy crossing point (MECP) of two potential energy surfaces.

Pure numpy. The walker knows nothing about quantum chemistry: the caller gives it a function
`evaluate(x)` that returns the two energies and the two gradients at a geometry x.

----------------------------------------------------------------------------------------------
1. UNITS
----------------------------------------------------------------------------------------------
Outside (what the caller passes and receives):
  * coordinates x: Angstrom, a flat array of length n (n = 3 x number of atoms for a molecule);
  * evaluate(x) returns energies in Hartree and gradients in Hartree/Bohr (what PySCF gives).
Inside: length Angstrom, energy Hartree, gradient Hartree/Angstrom, Hessian Hartree/Angstrom^2;
gradients are converted once, right after evaluate():  g[Ha/A] = g[Ha/Bohr] / 0.529177210903.
The convergence thresholds of Harvey's method as published in MECPro (section 5) are in Angstrom
and Hartree/Angstrom, so no hidden conversion is needed. History records also give: gap in
kcal/mol, gradient norms in kcal/mol/A, |dF| (the norm of the gradient difference) in
Hartree/Bohr and kcal/mol/A.

----------------------------------------------------------------------------------------------
2. THE evaluate() CONTRACT
----------------------------------------------------------------------------------------------
evaluate(x_ang) -> dict with
  "ok"     : bool. False = a failed or rejected evaluation (for example, the active-space check
             failed). Missing key = True.
  "e1","e2": energies of state 1 and state 2 (Hartree). The gap is e1 - e2.
  "g1","g2": gradients (Hartree/Bohr), flat, length n.
  "error"  : optional text; why the evaluation failed.
  "record" : optional JSON-serializable dict; stored as is in the history entry.
Any other key is ignored. If evaluate() raises an Exception, the evaluation counts as failed
(the walker does not stop). KeyboardInterrupt and SystemExit are NOT caught: they stop the walk,
and the checkpoint written after the previous evaluation lets the walk resume exactly.
Gradients of the wrong length are dropped (stored as NaN), also when ok is False.
With pass_eval_index=True the walker calls evaluate(x_ang, eval_index=k), k = 1, 2, ...

----------------------------------------------------------------------------------------------
3. THE STEP
----------------------------------------------------------------------------------------------
Harvey, Aschi, Schwarz, Koch (Theor. Chem. Acc. 1998, 99, 95-99) combine two vectors:
  f = (E1 - E2) (g1 - g2)            (drives the two energies together)
  g = g1 - [(g1.x1)] x1, x1 = (g1 - g2)/|g1 - g2|   (gradient with the gap direction removed)
and take one BFGS step on g_eff = c f + g  (c = 140 in MECPro, see section 5). g_eff is not
the gradient of any single function, so a BFGS update built from it mixes the gap part and the
in-seam part, and a merit-function ratio test (section 4) has no function to test. This walker
therefore uses a trust-region sequential quadratic programming (SQP) step with a composite step
(Byrd-Omojokun type; Nocedal & Wright, Numerical Optimization, 2nd ed., 2006, chapter 18); see
also Sicilia, Blancafort, Bearpark, Robb, J. Chem. Theory Comput. 2008, 4, 257, and Bearpark,
Robb, Schlegel, Chem. Phys. Lett. 1994, 223, 269. The MECP is the minimum of
E_mean = (E1 + E2)/2 on the seam E1 - E2 = 0 (on the seam, E1 = E2 = E_mean, so this is the
same point as Harvey's).
At the current accepted point:
  dE  = E1 - E2,  dg = g1 - g2 with translations/rotations removed,  x1 = dg/|dg|,
  T   = projector onto the tangent space (removes x1 and the 6 translations/rotations),
  g_in = T g_mean  = the in-seam gradient (identical to T g1 and to T g2),
  lam = -(g_mean . x1)/|dg|  = least-squares Lagrange multiplier, so that
        grad L = g_mean + lam dg = g_in  (L = E_mean + lam (E1 - E2)).
  (a) normal step   n = alpha x1, alpha = -dE/|dg|  (Newton step on the linear gap), limited to
                    |alpha| <= 0.8 x trust radius.
  (b) tangent step  t = the solution of  min  (g_in + T B n).t + 1/2 t.B.t  over t in the
                    tangent space with |t| <= sqrt(trust^2 - alpha^2) (exact solution of the
                    trust-region subproblem by eigen-decomposition and bisection).
  (c) second-order gap correction: the tangent step moves along a curved seam and re-opens the
                    gap. With A the Hessian of E1 - E2, estimated by symmetric rank-one (SR1)
                    updates from the observed changes of dg, and t fixed, the gap model along the
                    normal direction is the quadratic
                      c(a) = dE + |dg| a + 1/2 (a x1 + t).A.(a x1 + t)
                           = [dE + 1/2 t.A.t] + a [|dg| + x1.A.t] + a^2 [1/2 x1.A.x1],
                    and a2 = its root nearest zero. The correction is corr = a2 - (-dE/|dg|),
                    limited to 0.5 x |t|; the normal step becomes alpha + corr. If
                    (alpha + corr)^2 + |t|^2 > radius^2, the tangent step is scaled down
                    (bisection) until the whole step fits in the radius. The linear step is kept
                    (corr = 0) when x1.A.t < -1/2 |dg| or when the quadratic has no real root. If
                    the model with the correction predicts a merit RISE larger than
                    merit_noise_ha and the step without it predicts less of a rise, the
                    correction is dropped for that step. Switch off with gap_second_order=False.
                    A starts at zero, so the first step is linear.
  B = quasi-Newton Hessian of the Lagrangian L, updated after every valid evaluation with
      Powell's damped BFGS formula (Nocedal & Wright procedure 18.2), so B stays positive
      definite. The update uses y = grad L(x_new; lam_new) - grad L(x_old; lam_new); this
      includes the curvature of the seam itself.
      Initial B: from supplied seam-Hessian modes,
      B0 = V diag(max(|k|, k_floor)) V^T + k_rest (1 - V V^T), k_rest = median of the floored
      |k|; or a full matrix; or a scalar b0 times the identity (default 0.5 Hartree/Bohr^2).
  Translations and rotations are projected out of every step (project_tr=True; switch off
  for abstract test surfaces that are not molecules).

----------------------------------------------------------------------------------------------
4. MERIT FUNCTION AND TRUST RADIUS
----------------------------------------------------------------------------------------------
Merit at iteration k (augmented Lagrangian, multiplier lam_k of the current point):
      phi_k(x) = E_mean(x) + lam_k (E1 - E2)(x) + kappa/2 (E1 - E2)(x)^2 .
Predicted decrease from the quadratic model (B for L, linear gap + 1/2 s.A.s for the gap);
actual decrease from the trial evaluation; ratio = actual / predicted.
kappa (the penalty weight, 1/Hartree) starts at penalty0_per_ha (default 1000) and only grows:
if the model part of L rises while the gap part falls, kappa is raised to twice the value that
keeps the predicted decrease at least half of kappa x the predicted gap decrease (Nocedal &
Wright, eq. 18.36, written for the squared gap).
Acceptance of a valid trial:
  * a step whose predicted change is <= -merit_noise_ha (the model itself predicts a merit
    rise) is never evaluated. First the step without the gap correction is tried (section 3c);
    if its prediction is still <= -merit_noise_ha, the trust radius is shrunk by trust_shrink
    WITHOUT an evaluation and the step is built again (history field
    radius_shrunk_before_eval). Only if this happens at the floor radius does the walker stop
    with status failed.
  * if |predicted change| is below merit_noise_ha (default 1e-6 Hartree = 0.0006 kcal/mol, an
    estimate of the energy noise of a tPBE solve, not a measured value): accept if the merit
    rose by less than merit_noise_ha; the trust radius does not change (ratio = None);
  * otherwise accept if ratio >= eta_accept (default 1e-4). A trial whose merit rises
    (ratio < 0) is therefore always rejected.
Trust radius update (lengths in Angstrom; the step length is the Euclidean norm of the whole
3N step):
  * failed evaluation, or rejected trial:      trust = max(floor, shrink x min(trust, |s|))
  * accepted, and the cosine between this step and the previous accepted step is below
    reverse_cos (default -0.5, an angle above 120 degrees):
                                               trust = max(floor, shrink x min(trust, |s|))
  * accepted, ratio < eta_low (0.25):          trust = max(floor, shrink x |s|)
  * accepted, ratio > eta_high (0.75) and |s| >= 0.8 x trust (the step was limited by the
    radius):                                   trust = min(cap, grow x trust)
  * otherwise: unchanged.
Defaults: trust0 0.08 A, floor 0.005 A, cap 0.12 A, shrink 0.5, grow 1.5.

----------------------------------------------------------------------------------------------
5. CONVERGENCE TEST (all six must hold at an accepted point)
----------------------------------------------------------------------------------------------
  |E1 - E2|                    < gap_tol_ha           default 5e-5  Hartree
  max |g_eff_i|                < geff_max_tol_ha_ang  default 7e-4  Hartree/Angstrom
  rms  g_eff                   < geff_rms_tol_ha_ang  default 5e-4  Hartree/Angstrom
  max |d_i|  of the ACTUAL step that reached this point   < step_max_tol_ang  default 4e-3 A
  rms  d     of the same step                             < step_rms_tol_ang  default 2.5e-3 A
  model step: if the trust radius cut the step that reached this point (tangent step on the
             radius, normal step cut to 0.8 x radius, gap correction cut, or total step cut),
             the actual step says nothing about how far the model still wants to move. In that
             case the model's own FULL step from this point (Newton gap step + correction +
             Newton tangent step with the updated B, no radius) must ALSO meet the same max and
             rms limits. If the step was not cut, the actual step is the model's full step from
             the previous point (as in MECPro, where the step is not cut by a trust radius),
             and this sixth test is not applied.
  g_eff = perp_factor x (E1 - E2) x (g1 - g2) + T g1, gradients in Hartree/Angstrom,
  (g1 - g2) with translations/rotations removed when project_tr is True,
  perp_factor default 140 (units 1/Hartree), rms = sqrt(mean of squares over all n components).
Source of the five thresholds and the factor 140: MECPro (github.com/DanielEss-lab/mecpro),
README "[Cutoffs]": max_grad 0.0007, rms_grad 0.0005, max_chg 0.004, rms_chg 0.0025,
energy_diff 0.00005, with coordinates in Angstrom and gradients in Hartree/Angstrom; MECPro
states that it follows a program by J. N. Harvey.
The convergence test uses the step that actually moved the walker to the current point, not the
next proposed step. The start point cannot be declared converged (there is no step yet).

----------------------------------------------------------------------------------------------
6. BEST POINT
----------------------------------------------------------------------------------------------
Candidates: every ACCEPTED point (the start point and every accepted trial).
Rank (lowest first):  key = (0, |g_in|)        if the point passed all convergence tests
                      key = (1, |g_in|)        else if |E1 - E2| < best_gap_tol_ha
                      key = (2, |E1 - E2|, |g_in|)  otherwise
The walk stops at its first converged point, so when the status is "converged" the best point IS
the converged point. When the status is not "converged", the best point is only "the accepted
point with the lowest in-seam gradient among those within best_gap_tol_ha of the seam"; it is NOT
a converged MECP. best_gap_tol_ha default = 0.5 kcal/mol. |g_in| = 2-norm of the in-seam gradient
T g_mean. Ranking uses |g_in| and not |g_eff|: with the factor 140, the gap part of g_eff at a
0.5 kcal/mol gap is about 20 kcal/mol/A for |dF| = 0.09 Hartree/Bohr, so |g_eff| would rank
mostly by the gap again. The result returns BOTH the best point and the last accepted point, and
"best_is_converged".

----------------------------------------------------------------------------------------------
7. STATUS
----------------------------------------------------------------------------------------------
  converged         the tests of section 5 hold at the last accepted point;
  budget_exhausted  max_evals evaluations were made (the start point counts as 1), or the
                    caller's stop_check (an argument of run(), for example a time limit)
                    asked to stop before the next evaluation. This status is the only one that
                    a later call resumes (with a larger max_evals if the budget was used);
  stalled           stall_steps (default 3) trials in a row, made with the trust radius at its
                    floor, were rejected or failed (an acceptance resets the count);
  failed            the start point failed, or |dg| is zero at the current point, or another
                    error inside the walker (the reason is stored).
There is no barrier, asymptote or reference energy anywhere in this module.

----------------------------------------------------------------------------------------------
8. CHECKPOINT AND RESUME
----------------------------------------------------------------------------------------------
After every evaluation the full state is written to <checkpoint_dir>/walk_ckpt.npz (arrays and
the state as a JSON string; this file is the one used to resume) and then to
<checkpoint_dir>/walk_ckpt.json (the same state, readable, plus the sha256 of the npz).
Both are written to a temporary file first and then renamed. The state holds a run id: the
sha256 of this module's version text, x0, every walker parameter (max_evals excepted), the
initial Hessian (rounded to 9 significant digits of its largest element, so that a 1-ulp
difference from another BLAS library does not change the id, except with a probability of
about 1e-4 per run) and an optional caller label; or a run id given by the caller. A walker that
finds a checkpoint with a different run id, different parameters, a different x0 (bit for bit),
or an initial Hessian that differs from the recomputed one by more than B0_REL_TOL (1e-9) x its
largest element, raises CheckpointMismatchError in its constructor and writes nothing. Within
that tolerance the walker uses the initial Hessian STORED in the checkpoint. Resuming repeats
exactly the steps that the uninterrupted run would make (same floating-point state, JSON floats
round-trip exactly; the current Hessian B and the SR1 matrix A are always read from the
checkpoint).

----------------------------------------------------------------------------------------------
9. HISTORY (one entry per evaluation, in the result and in the checkpoint)
----------------------------------------------------------------------------------------------
eval, kind (start/trial), x_ang, ok, accepted, why, e1_ha, e2_ha, e_mean_ha, gap_ha, gap_kcal,
g_in_kcal_ang (in-seam gradient norm), dF_raw_ha_bohr (|g1 - g2|, nothing removed),
dF_trproj_ha_bohr and dF_trproj_kcal_ang (|g1 - g2| with the 6 translations/rotations removed;
this is the |dg| the walker uses; equal to the raw value when project_tr is False),
geff_max_ha_ang, geff_rms_ha_ang, step_ang (norm of the trial step), step_max_ang,
step_rms_ang, normal_ang, tangent_ang, gap_corr_ang, gap_model, gap_corr_dropped,
tangent_scale (section 3c), step_limited_by_radius (section 5), radius_shrunk_before_eval
(section 4: [radius, predicted change] pairs), trust_ang (radius used), trust_after_ang,
cos_prev, merit_cur_ha, merit_trial_ha, pred_ha, ared_ha, ratio, penalty_per_ha, lam, conv (the
values and flags of section 5, accepted points only), best_eval, record (from evaluate), error,
wall_s.

Usage::

    from spin_crossing_mlp.seam_walk import walk
    res = walk(evaluate, x0_ang, "walk_checkpoints", max_evals=60)
    res["status"], res["best"]["x_ang"]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

CORE_VERSION = "spin_crossing_mlp.seam_walk 1.0"
HARTREE2KCAL = 627.5094740631
BOHR2ANG = 0.529177210903
B0_REL_TOL = 1e-9          # allowed difference of a recomputed initial Hessian on resume (section 8)
GAP_SLOPE_MIN_FRAC = 0.5   # keep the linear gap step if |dg| + x1.A.t < this x |dg| (section 3c)

CONVERGED = "converged"
BUDGET = "budget_exhausted"
STALLED = "stalled"
FAILED = "failed"
RUNNING = "running"
TERMINAL = (CONVERGED, STALLED, FAILED)

CKPT_NPZ = "walk_ckpt.npz"
CKPT_JSON = "walk_ckpt.json"

DEFAULT_PARAMS = {
    # convergence test (section 5): values from MECPro, units Hartree, Angstrom, Hartree/Angstrom
    "gap_tol_ha": 5e-5,
    "geff_max_tol_ha_ang": 7e-4,
    "geff_rms_tol_ha_ang": 5e-4,
    "step_max_tol_ang": 4e-3,
    "step_rms_tol_ang": 2.5e-3,
    "perp_factor_per_ha": 140.0,
    # best point (section 6)
    "best_gap_tol_ha": 0.5 / HARTREE2KCAL,
    # trust radius (section 4)
    "trust0_ang": 0.08,
    "trust_min_ang": 0.005,
    "trust_max_ang": 0.12,
    "trust_shrink": 0.5,
    "trust_grow": 1.5,
    "eta_accept": 1e-4,
    "eta_low": 0.25,
    "eta_high": 0.75,
    "reverse_cos": -0.5,
    "stall_steps": 3,
    "normal_frac": 0.8,
    # merit (section 4)
    "penalty0_per_ha": 1000.0,
    "merit_noise_ha": 1e-6,
    # model (section 3)
    "gap_second_order": True,
    "gap_corr_max_frac": 0.5,
    "b0_ha_bohr2": 0.5,
    "mode_k_floor_ha_bohr2": 0.004,
    "project_tr": True,
}


class CheckpointMismatchError(RuntimeError):
    """A checkpoint in the directory belongs to a different run (or different parameters)."""


class WalkerError(RuntimeError):
    """The walker cannot continue (for example |dg| = 0 at the current point)."""


# ------------------------------------------------------------------------------------------
# small numerical helpers
# ------------------------------------------------------------------------------------------
def _rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.mean(v * v))) if v.size else 0.0


def _f(v):
    """numpy scalar -> python float (None stays None); exact for float64."""
    return None if v is None else float(v)


def _jsonable(obj):
    """Convert numpy containers/scalars to plain python so json.dumps works."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return repr(obj)


def tr_basis(x_ang):
    """Orthonormal basis (n x r, r <= 6) of infinitesimal translations and rotations of the
    Cartesian geometry x (flat, length 3N). Rotations about the centroid; together with the
    translations they span the same space as rotations about the centre of mass."""
    X = np.asarray(x_ang, float).reshape(-1, 3)
    nat = X.shape[0]
    r = X - X.mean(axis=0)
    D = np.zeros((3 * nat, 6))
    for k in range(3):
        D[k::3, k] = 1.0
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        D[:, 3 + k] = np.cross(e, r).reshape(-1)
    U, S, _ = np.linalg.svd(D, full_matrices=False)
    if S.size == 0 or S.max() <= 0:
        return np.zeros((3 * nat, 0))
    rank = int(np.sum(S > 1e-10 * S.max()))
    return U[:, :rank]


def complement_basis(Q, n):
    """Orthonormal basis of the orthogonal complement of the columns of Q (n x k)."""
    if Q.shape[1] == 0:
        return np.eye(n)
    U, S, _ = np.linalg.svd(Q, full_matrices=True)
    rank = int(np.sum(S > 1e-10 * S.max())) if S.size else 0
    return U[:, rank:]


def solve_tr_subproblem(Bz, gz, radius):
    """Exact solution of  min g.p + 1/2 p.B.p  subject to |p| <= radius  (B symmetric).
    Returns (p, case). case: zero / newton / boundary / hard."""
    m = gz.size
    if m == 0 or radius <= 0.0:
        return np.zeros(m), "zero"
    w, U = np.linalg.eigh(0.5 * (Bz + Bz.T))
    a = U.T @ gz
    na = float(np.linalg.norm(a))
    if na == 0.0 and w[0] >= 0.0:
        return np.zeros(m), "zero"
    if w[0] > 0.0:
        p = -a / w
        if float(np.linalg.norm(p)) <= radius:
            return U @ p, "newton"
    lo = max(0.0, -float(w[0]))
    # hard case: no gradient component along the lowest eigenvector(s) of an indefinite B
    if w[0] <= 0.0:
        low = w <= w[0] + 1e-12 * max(1.0, abs(float(w[0])))
        if float(np.linalg.norm(a[low])) <= 1e-12 * max(1.0, na):
            d = w + lo
            p = np.zeros(m)
            p[~low] = -a[~low] / d[~low]
            pl = float(np.linalg.norm(p))
            if pl <= radius:
                j = int(np.argmax(low))
                p[j] += math.sqrt(max(radius * radius - pl * pl, 0.0))
                return U @ p, "hard"

    def plen(nu):
        d = w + nu
        if np.any(d <= 0.0):
            return float("inf")
        return float(np.linalg.norm(a / d))

    hi = max(lo, na / radius - float(w[0])) + 1e-300
    while plen(hi) > radius:            # safety; the bound above already gives plen(hi) <= radius
        hi = 2.0 * hi + 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if plen(mid) > radius:
            lo = mid
        else:
            hi = mid
    p = -a / (w + hi)
    return U @ p, "boundary"


def damped_bfgs(B, s, y):
    """Powell-damped BFGS update of a Hessian approximation (keeps B positive definite).
    Returns (B_new, theta) ; theta = None if the update was skipped."""
    Bs = B @ s
    sBs = float(s @ Bs)
    if not (sBs > 1e-14 * float(s @ s)) or float(s @ s) == 0.0:
        return B, None
    sy = float(s @ y)
    theta = 1.0 if sy >= 0.2 * sBs else 0.8 * sBs / (sBs - sy)
    r = theta * y + (1.0 - theta) * Bs
    sr = float(s @ r)
    if not sr > 0.0:
        return B, None
    Bn = B - np.outer(Bs, Bs) / sBs + np.outer(r, r) / sr
    return 0.5 * (Bn + Bn.T), theta


def sr1_update(A, s, y, r_tol=1e-8):
    """Symmetric rank-one update (for the Hessian of E1 - E2, which may be indefinite).
    Skipped when |s.(y - A s)| < r_tol |s| |y - A s| (Nocedal & Wright eq. 6.26)."""
    r = y - A @ s
    sr = float(s @ r)
    nr = float(np.linalg.norm(r))
    if nr == 0.0 or abs(sr) < r_tol * float(np.linalg.norm(s)) * nr:
        return A, False
    An = A + np.outer(r, r) / sr
    return 0.5 * (An + An.T), True


def seam_quantities(x_ang, e1, e2, g1_ang, g2_ang, project_tr, perp_factor):
    """Seam geometry at one point (all in Hartree, Angstrom, Hartree/Angstrom)."""
    n = x_ang.size
    gm = 0.5 * (g1_ang + g2_ang)
    dg = g1_ang - g2_ang
    dE = float(e1 - e2)
    e_mean = 0.5 * float(e1 + e2)
    ndg_raw = float(np.linalg.norm(dg))
    Qtr = tr_basis(x_ang) if project_tr else np.zeros((n, 0))
    dgp = dg - Qtr @ (Qtr.T @ dg)
    ndg = float(np.linalg.norm(dgp))
    if not ndg > 1e-12:
        return {"ok": False, "ndg": ndg, "ndg_raw": ndg_raw, "dE": dE, "e_mean": e_mean}
    x1 = dgp / ndg
    Z = complement_basis(np.column_stack([Qtr, x1]), n)
    g_in = Z @ (Z.T @ gm)
    lam = -float(gm @ x1) / ndg
    geff = perp_factor * dE * dgp + g_in
    return {"ok": True, "gm": gm, "dg": dg, "dgp": dgp, "dE": dE, "ndg": ndg,
            "ndg_raw": ndg_raw, "x1": x1, "Z": Z, "g_in": g_in, "lam": lam, "geff": geff,
            "e_mean": e_mean}


def _hessian_for_id(B0_ang):
    """Initial Hessian rounded to 9 significant digits of its largest element (section 8)."""
    B = np.asarray(B0_ang, dtype=float)
    s = float(np.max(np.abs(B))) if B.size else 0.0
    if not (s > 0.0 and math.isfinite(s)):
        return np.ascontiguousarray(B, dtype="<f8")
    q = np.round(B / s, 9) + 0.0                      # + 0.0 turns -0.0 into 0.0
    return np.ascontiguousarray(q, dtype="<f8")


def make_run_id(x0_ang, params, B0_ang=None, label=""):
    h = hashlib.sha256()
    h.update(CORE_VERSION.encode())
    h.update(np.ascontiguousarray(np.asarray(x0_ang, dtype="<f8")).tobytes())
    h.update(json.dumps(_jsonable(params), sort_keys=True).encode())
    if B0_ang is not None:
        h.update(_hessian_for_id(B0_ang).tobytes())
    h.update(str(label).encode())
    return h.hexdigest()[:32]


def peek_checkpoint(checkpoint_dir):
    """Return the state dict stored in <dir>/walk_ckpt.npz, or None if there is none."""
    p = os.path.join(checkpoint_dir, CKPT_NPZ)
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return json.loads(str(z["state_json"]))


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path, text):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------
# the walker
# ------------------------------------------------------------------------------------------
class SeamWalker:
    """See the module docstring. Typical use:

        w = SeamWalker(evaluate, x0_ang, checkpoint_dir, params={...}, init_modes=V,
                       init_mode_k_ha_bohr2=k)
        result = w.run(max_evals=40)
    """

    def __init__(self, evaluate, x0_ang, checkpoint_dir, params=None, run_id=None,
                 run_label="", init_modes=None, init_mode_k_ha_bohr2=None,
                 init_hess_ha_bohr2=None, on_decision=None, pass_eval_index=False, log=print):
        self.evaluate = evaluate
        self.on_decision = on_decision
        self.pass_eval_index = bool(pass_eval_index)
        self.log = log
        self.dir = os.path.abspath(checkpoint_dir)
        p = dict(DEFAULT_PARAMS)
        for k, v in (params or {}).items():
            if k not in DEFAULT_PARAMS:
                raise ValueError("unknown walker parameter %r" % k)
            p[k] = v
        for k in ("gap_second_order", "project_tr"):
            p[k] = bool(p[k])
        p["stall_steps"] = int(p["stall_steps"])
        for k in DEFAULT_PARAMS:
            if k not in ("gap_second_order", "project_tr", "stall_steps"):
                p[k] = float(p[k])
        if not (0.0 < p["trust_min_ang"] <= p["trust0_ang"] <= p["trust_max_ang"]):
            raise ValueError("need 0 < trust_min <= trust0 <= trust_max")
        if not (0.0 < p["trust_shrink"] < 1.0 and p["trust_grow"] >= 1.0):
            raise ValueError("need 0 < trust_shrink < 1 and trust_grow >= 1")
        if not (0.0 < p["normal_frac"] < 1.0):
            raise ValueError("need 0 < normal_frac < 1")
        self.p = p
        x0 = np.asarray(x0_ang, float).reshape(-1).copy()
        if p["project_tr"] and x0.size % 3 != 0:
            raise ValueError("project_tr=True needs 3N coordinates")
        self.n = x0.size
        self.x0 = x0
        self.B0 = self._initial_hessian(init_modes, init_mode_k_ha_bohr2, init_hess_ha_bohr2)
        self.run_id = run_id if run_id is not None else make_run_id(x0, p, self.B0, run_label)
        self.run_id = str(self.run_id)
        # refuse a foreign checkpoint BEFORE anything is written
        st = peek_checkpoint(self.dir) if os.path.isdir(self.dir) else None
        if st is None and os.path.exists(os.path.join(self.dir, CKPT_JSON)):
            raise CheckpointMismatchError("%s has %s but no %s; refusing to start over it"
                                          % (self.dir, CKPT_JSON, CKPT_NPZ))
        if st is not None:
            if st.get("run_id") != self.run_id:
                raise CheckpointMismatchError(
                    "checkpoint in %s belongs to run %s, not %s; refusing to resume or overwrite"
                    % (self.dir, st.get("run_id"), self.run_id))
            if _jsonable(st.get("params")) != _jsonable(self.p):
                raise CheckpointMismatchError("checkpoint in %s has different walker parameters"
                                              % self.dir)
            with np.load(os.path.join(self.dir, CKPT_NPZ), allow_pickle=False) as z:
                x0_ck = np.array(z["x0"])
                B0_ck = np.array(z["B0"])
            self._check_x0_B0(x0_ck, B0_ck)
            self.B0 = B0_ck                     # the copy the run started with (section 8)
        self._loaded = False

    def _check_x0_B0(self, x0_ck, B0_ck):
        """x0 must be equal bit for bit; B0 within B0_REL_TOL x its largest element."""
        if x0_ck.shape != self.x0.shape or not np.array_equal(x0_ck, self.x0):
            raise CheckpointMismatchError("checkpoint x0 in %s differs from this run's x0"
                                          % self.dir)
        if B0_ck.shape != self.B0.shape:
            raise CheckpointMismatchError("checkpoint initial Hessian in %s has shape %s, not %s"
                                          % (self.dir, B0_ck.shape, self.B0.shape))
        diff = float(np.max(np.abs(B0_ck - self.B0))) if B0_ck.size else 0.0
        scale = float(np.max(np.abs(self.B0))) if self.B0.size else 0.0
        allowed = B0_REL_TOL * max(scale, 1e-300)
        if not diff <= allowed:
            raise CheckpointMismatchError(
                "checkpoint initial Hessian in %s differs from this run's by %.3e Ha/A^2 "
                "(allowed %.3e)" % (self.dir, diff, allowed))
        self.B0_resume_diff = diff

    # -------------------------------------------------------------------------------------
    def _initial_hessian(self, modes, mode_k, hess):
        n = self.n
        c = 1.0 / BOHR2ANG ** 2                      # Ha/Bohr^2 -> Ha/A^2
        if hess is not None:
            H = np.asarray(hess, float).reshape(n, n)
            return 0.5 * (H + H.T) * c
        if modes is not None:
            V = np.asarray(modes, float)
            k = np.asarray(mode_k, float).reshape(-1)
            if V.shape[0] != n or V.shape[1] != k.size:
                raise ValueError("init_modes must be n x m and init_mode_k length m")
            if not np.allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-6):
                raise ValueError("init_modes columns are not orthonormal")
            kk = np.maximum(np.abs(k), self.p["mode_k_floor_ha_bohr2"])
            k_rest = float(np.median(kk))
            B = V @ np.diag(kk) @ V.T + k_rest * (np.eye(n) - V @ V.T)
            return 0.5 * (B + B.T) * c
        return np.eye(n) * self.p["b0_ha_bohr2"] * c

    def _say(self, msg):
        if self.log is not None:
            self.log(msg)

    # -------------------------------------------------------------------------------------
    def _call_evaluate(self, x, k):
        """Returns (ok, why, e1, e2, g1_ang, g2_ang, record, error, raw, wall)."""
        t0 = time.time()
        raw = None
        try:
            if self.pass_eval_index:
                raw = self.evaluate(x.copy(), eval_index=k)
            else:
                raw = self.evaluate(x.copy())
        except Exception as exc:                     # KeyboardInterrupt/SystemExit pass through
            return (False, "evaluation raised %s: %s" % (type(exc).__name__, exc),
                    None, None, None, None, None, "%s: %s" % (type(exc).__name__, exc), None,
                    time.time() - t0)
        wall = time.time() - t0
        if not isinstance(raw, dict):
            return (False, "evaluation returned %s, not a dict" % type(raw).__name__,
                    None, None, None, None, None, None, raw, wall)
        record = _jsonable(raw.get("record")) if raw.get("record") is not None else None
        err = raw.get("error")
        err = None if err is None else str(err)
        try:
            e1 = float(raw["e1"])
            e2 = float(raw["e2"])
            g1 = np.asarray(raw["g1"], float).reshape(-1) / BOHR2ANG
            g2 = np.asarray(raw["g2"], float).reshape(-1) / BOHR2ANG
        except Exception as exc:
            if raw.get("ok", True):
                return (False, "evaluation result incomplete (%s)" % exc, None, None, None,
                        None, record, err, raw, wall)
            return (False, "evaluation failed: %s" % (err or "ok=False"), None, None, None,
                    None, record, err, raw, wall)
        bad_len = g1.size != self.n or g2.size != self.n
        if not raw.get("ok", True):
            # a failed evaluation may carry gradients of any length; keep only usable ones
            return (False, "evaluation failed: %s" % (err or "ok=False"), e1, e2,
                    None if bad_len else g1, None if bad_len else g2, record, err, raw, wall)
        if bad_len:
            return (False, "gradient length %d/%d != %d" % (g1.size, g2.size, self.n),
                    e1, e2, None, None, record, err, raw, wall)
        if not (np.isfinite(e1) and np.isfinite(e2) and np.all(np.isfinite(g1))
                and np.all(np.isfinite(g2))):
            return (False, "non-finite energy or gradient", e1, e2, g1, g2, record, err,
                    raw, wall)
        return (True, "", e1, e2, g1, g2, record, err, raw, wall)

    def _q(self, x, e1, e2, g1, g2):
        return seam_quantities(x, e1, e2, g1, g2, self.p["project_tr"],
                               self.p["perp_factor_per_ha"])

    def _point_fields(self, q, e1, e2):
        ok = q["ok"]
        return {"e1_ha": _f(e1), "e2_ha": _f(e2), "e_mean_ha": _f(q["e_mean"]),
                "gap_ha": _f(q["dE"]), "gap_kcal": _f(q["dE"] * HARTREE2KCAL),
                "g_in_kcal_ang": _f(np.linalg.norm(q["g_in"]) * HARTREE2KCAL) if ok else None,
                "dF_raw_ha_bohr": _f(q["ndg_raw"] * BOHR2ANG),
                "dF_trproj_ha_bohr": _f(q["ndg"] * BOHR2ANG),
                "dF_trproj_kcal_ang": _f(q["ndg"] * HARTREE2KCAL),
                "geff_max_ha_ang": _f(np.max(np.abs(q["geff"]))) if ok else None,
                "geff_rms_ha_ang": _f(_rms(q["geff"])) if ok else None}

    def _best_key(self, entry):
        gap = abs(entry["gap_ha"])
        gin = entry["g_in_kcal_ang"]
        if (entry.get("conv") or {}).get("all"):
            return [0, gin, 0.0]
        if gap < self.p["best_gap_tol_ha"]:
            return [1, gin, 0.0]
        return [2, gap, gin]

    def _merit(self, lam, kappa, e_mean, dE):
        return e_mean + lam * dE + 0.5 * kappa * dE * dE

    def _conv_values(self, q, step, step_limited=False, model_step=None, model_note=""):
        p = self.p
        vals = {"gap_abs_ha": abs(q["dE"]),
                "geff_max_ha_ang": float(np.max(np.abs(q["geff"]))),
                "geff_rms_ha_ang": _rms(q["geff"]),
                "step_max_ang": float(np.max(np.abs(step))),
                "step_rms_ang": _rms(step),
                "model_step_max_ang": (None if model_step is None
                                       else float(np.max(np.abs(model_step)))),
                "model_step_rms_ang": None if model_step is None else _rms(model_step)}
        if not step_limited:
            model_ok = True
        elif model_step is None:
            model_ok = False
        else:
            model_ok = (vals["model_step_max_ang"] < p["step_max_tol_ang"]
                        and vals["model_step_rms_ang"] < p["step_rms_tol_ang"])
        flags = {"gap": vals["gap_abs_ha"] < p["gap_tol_ha"],
                 "geff_max": vals["geff_max_ha_ang"] < p["geff_max_tol_ha_ang"],
                 "geff_rms": vals["geff_rms_ha_ang"] < p["geff_rms_tol_ha_ang"],
                 "step_max": vals["step_max_ang"] < p["step_max_tol_ang"],
                 "step_rms": vals["step_rms_ang"] < p["step_rms_tol_ang"],
                 "model_step": bool(model_ok)}
        return {"values": vals, "flags": flags, "step_limited_by_radius": bool(step_limited),
                "model_step_note": (model_note if step_limited else
                                    "not applied: the step was not cut by the trust radius"),
                "all": bool(all(flags.values()))}

    # -------------------------------------------------------------------------------------
    def _second_order_alpha(self, q, t):
        """Root nearest zero of the quadratic gap model c(a) (section 3c), t fixed.
        Returns (a, note); a is None when the linear step must be kept."""
        A = self.A
        x1, ndg, dE = q["x1"], q["ndg"], q["dE"]
        At = A @ t
        a2 = 0.5 * float(x1 @ A @ x1)
        a1 = ndg + float(x1 @ At)
        a0 = dE + 0.5 * float(t @ At)
        if not a1 >= GAP_SLOPE_MIN_FRAC * ndg:
            return None, "linear (x1.A.t = %.3e changes the gap slope by more than half)" % (
                a1 - ndg)
        disc = a1 * a1 - 4.0 * a2 * a0
        if not disc >= 0.0:
            return None, "linear (the quadratic gap model has no real root)"
        return -2.0 * a0 / (a1 + math.sqrt(disc)), "second order"

    def _gap_correction(self, q, t, tn, alpha_lin):
        """(corr, clipped, note) for the tangent step t (section 3c)."""
        if not (self.p["gap_second_order"] and tn > 0.0):
            return 0.0, False, "linear"
        a2nd, note = self._second_order_alpha(q, t)
        if a2nd is None:
            return 0.0, False, note
        raw = a2nd - alpha_lin
        cmax = self.p["gap_corr_max_frac"] * tn
        corr = float(np.clip(raw, -cmax, cmax))
        return corr, bool(corr != raw), note

    def _assemble(self, q, alpha, t, tn, corr, T, kappa0):
        """Total step, predicted changes and the penalty weight for one candidate step."""
        p = self.p
        x1, ndg, dE, gm = q["x1"], q["ndg"], q["dE"], q["gm"]
        B, A = self.B, self.A
        alpha_tot = alpha
        total_clipped = False
        if corr != 0.0:
            amax = math.sqrt(max(T * T - tn * tn, 0.0))
            a = alpha + corr
            if abs(a) > amax * (1.0 + 1e-9):          # _candidate leaves room; rounding only
                alpha_tot = math.copysign(amax, a)
                total_clipped = True
            else:
                alpha_tot = a
        s = alpha_tot * x1 + t
        pred_L = -(float(gm @ t) + 0.5 * float(s @ B @ s))
        c_model = dE + ndg * alpha_tot
        if p["gap_second_order"]:
            c_model += 0.5 * float(s @ A @ s)
        pred_c = 0.5 * (dE * dE - c_model * c_model)
        kappa = kappa0
        if pred_L < 0.0 and pred_c > 0.0:
            k_req = -2.0 * pred_L / pred_c
            if kappa < k_req:
                kappa = 2.0 * k_req
        return {"s": s, "alpha_tot": alpha_tot, "total_clipped": total_clipped,
                "pred_L": pred_L, "pred_c": pred_c, "kappa": kappa,
                "pred": pred_L + kappa * pred_c}

    def _model_step(self, q):
        """The model's own FULL step at point q (no trust radius; section 5): the Newton step on
        the gap, the gap correction, and the Newton step of the tangent model with the current B.
        Returns (step, note); step is None if the tangent model is not positive definite."""
        x1, ndg, dE, gm, Z = q["x1"], q["ndg"], q["dE"], q["gm"], q["Z"]
        B = self.B
        alpha_lin = -dE / ndg
        gz = Z.T @ (gm + B @ (alpha_lin * x1))
        Bz = Z.T @ B @ Z
        Bz = 0.5 * (Bz + Bz.T)
        if not (np.all(np.isfinite(Bz)) and np.all(np.isfinite(gz))):
            return None, "model step undefined (non-finite model)"
        if gz.size:
            w, U = np.linalg.eigh(Bz)
            if not w[0] > 0.0:
                return None, "model step undefined (tangent Hessian not positive definite)"
            t = Z @ (-(U @ ((U.T @ gz) / w)))
        else:
            t = np.zeros(self.n)
        tn = float(np.linalg.norm(t))
        corr, _, note = self._gap_correction(q, t, tn, alpha_lin)
        return (alpha_lin + corr) * x1 + t, "full model step at this point (%s gap model)" % note

    def _candidate(self, q, T, kappa0):
        """The composite step for trust radius T (section 3), with and without the gap
        correction; the version with the larger predicted merit decrease is returned."""
        p = self.p
        x1, ndg, dE, gm, Z = q["x1"], q["ndg"], q["dE"], q["gm"], q["Z"]
        B, A = self.B, self.A
        alpha_lin = -dE / ndg
        nmax = p["normal_frac"] * T
        alpha = float(np.clip(alpha_lin, -nmax, nmax))
        nvec = alpha * x1
        rad_t = math.sqrt(max(T * T - alpha * alpha, 0.0))
        gz = Z.T @ (gm + B @ nvec)
        Bz = Z.T @ B @ Z
        if not (np.all(np.isfinite(Bz)) and np.all(np.isfinite(gz)) and np.all(np.isfinite(A))):
            raise WalkerError("non-finite model Hessian or gradient; cannot propose a step")
        tz, tr_case = solve_tr_subproblem(Bz, gz, rad_t)
        t = Z @ tz
        tn = float(np.linalg.norm(t))
        corr, corr_clipped, gap_model = self._gap_correction(q, t, tn, alpha_lin)
        t_scale = 1.0
        if corr != 0.0 and (alpha + corr) ** 2 + tn * tn > T * T:
            # Leave room for the correction inside the radius (section 3c). Without this, a
            # tangent step ON the radius leaves sqrt(T^2 - |t|^2) = |alpha| for the normal part,
            # and a final clip would remove the whole correction. The tangent step is scaled by the largest f in [0, 1] with
            # (alpha + corr(f t))^2 + f^2 |t|^2 <= T^2 (bisection; f = 0 always fits because
            # |alpha| <= normal_frac x T).
            def excess(f):
                cf = self._gap_correction(q, f * t, f * tn, alpha_lin)[0]
                return (alpha + cf) ** 2 + (f * tn) ** 2 - T * T
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if excess(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            t_scale = lo
            t = t_scale * t
            tn = float(np.linalg.norm(t))
            corr, corr_clipped, gap_model = self._gap_correction(q, t, tn, alpha_lin)
            gap_model += "; tangent step scaled by %.4f to leave room for the correction" % t_scale
        cand = self._assemble(q, alpha, t, tn, corr, T, kappa0)
        dropped = False
        if cand["pred"] <= -p["merit_noise_ha"] and corr != 0.0:
            plain = self._assemble(q, alpha, t, tn, 0.0, T, kappa0)
            if plain["pred"] > cand["pred"]:
                gap_model += ("; correction %.2e A dropped: with it the model predicted a merit "
                              "rise of %.2e Ha, without it %.2e Ha"
                              % (corr, -cand["pred"], -plain["pred"]))
                corr, corr_clipped, dropped, cand = 0.0, False, True, plain
        step_limited = bool(alpha != alpha_lin or tr_case in ("boundary", "hard")
                            or t_scale < 1.0 or corr_clipped or cand["total_clipped"])
        cand.update(alpha_lin=alpha_lin, alpha=alpha, corr=corr, corr_clipped=corr_clipped,
                    gap_model=gap_model, gap_corr_dropped=dropped, step_limited=step_limited,
                    t_norm=tn, t_scale=t_scale, tr_case=tr_case, trust=T)
        return cand

    def _propose(self):
        p = self.p
        c = self.cur
        q = self._q(c["x"], c["e1"], c["e2"], c["g1"], c["g2"])
        if not q["ok"]:
            raise WalkerError("|dg| = %.3e at the current point; gap direction undefined"
                              % q["ndg"])
        kappa0 = self.kappa
        noise = p["merit_noise_ha"]
        floor = p["trust_min_ang"]
        T = self.trust
        pre_shrinks = []
        while True:
            cand = self._candidate(q, T, kappa0)
            if cand["pred"] > -noise:
                break
            # the model itself predicts a merit rise for this radius: shrink the radius
            # WITHOUT an evaluation (section 4) and build the step again
            if T <= floor * (1.0 + 1e-12):
                raise WalkerError("the model predicts a merit rise of %.3e Ha even at the floor "
                                  "radius %.4f A (section 4)" % (-cand["pred"], T))
            pre_shrinks.append([T, cand["pred"]])
            T = max(floor, p["trust_shrink"] * T)
        self.trust = T
        self.kappa = cand["kappa"]
        cand["q"] = q
        cand["pre_shrinks"] = pre_shrinks
        return cand

    # -------------------------------------------------------------------------------------
    def _start(self):
        k = 1
        x = self.x0.copy()
        ok, why, e1, e2, g1, g2, rec, err, raw, wall = self._call_evaluate(x, k)
        self.n_evals = 1
        entry = {"eval": k, "kind": "start", "x_ang": x.tolist(), "ok": bool(ok),
                 "accepted": False, "why": why, "record": rec, "error": err, "wall_s": wall,
                 "trust_ang": self.trust, "trust_after_ang": self.trust}
        self._store_eval(k, x, e1, e2, g1, g2)
        if ok:
            q = self._q(x, e1, e2, g1, g2)
            entry.update(self._point_fields(q, e1, e2))
            if not q["ok"]:
                ok = False
                entry["ok"] = False
                entry["why"] = "start point: |dg| = %.3e, gap direction undefined" % q["ndg"]
        if ok:
            entry["accepted"] = True
            entry["why"] = "start point"
            self.cur = {"eval": k, "x": x, "e1": e1, "e2": e2, "g1": g1, "g2": g2}
            self.best_eval = k
            self.best_key = self._best_key(entry)
            self.status = RUNNING
            self.reason = ""
        else:
            self.status = FAILED
            self.reason = "start point evaluation failed: %s" % entry["why"]
        entry["best_eval"] = self.best_eval
        self.history.append(entry)
        self._say("[walk] eval %d START %s" % (k, self._line(entry)))
        if self.on_decision is not None:
            self.on_decision(entry, raw)
        self._save()

    def _line(self, e):
        if not e.get("ok"):
            return "FAILED (%s)" % e.get("why")
        txt = "gap=%+.4f kcal/mol g_in=%.3f kcal/mol/A |dF|(tr removed)=%.5f Ha/Bohr E_mean=%.8f" % (
            e["gap_kcal"], e["g_in_kcal_ang"], e["dF_trproj_ha_bohr"], e["e_mean_ha"])
        return txt

    def _store_eval(self, k, x, e1, e2, g1, g2):
        n = self.n
        nanv = np.full(n, np.nan)
        self.X_hist.append(np.asarray(x, float).copy())
        self.G1_hist.append(nanv.copy() if g1 is None else np.asarray(g1, float) * BOHR2ANG)
        self.G2_hist.append(nanv.copy() if g2 is None else np.asarray(g2, float) * BOHR2ANG)
        self.E_hist.append([np.nan if e1 is None else e1, np.nan if e2 is None else e2])

    # -------------------------------------------------------------------------------------
    def _step_once(self):
        p = self.p
        prop = self._propose()
        k = self.n_evals + 1
        c = self.cur
        s = prop["s"]
        x_t = c["x"] + s
        snorm = float(np.linalg.norm(s))
        cos_prev = None
        if self.prev_step is not None and snorm > 0.0:
            npv = float(np.linalg.norm(self.prev_step))
            if npv > 0.0:
                cos_prev = float(s @ self.prev_step) / (snorm * npv)
        ok, why, e1, e2, g1, g2, rec, err, raw, wall = self._call_evaluate(x_t, k)
        self.n_evals = k
        self._store_eval(k, x_t, e1, e2, g1, g2)
        q = prop["q"]
        lam, kappa = q["lam"], prop["kappa"]
        merit_cur = self._merit(lam, kappa, q["e_mean"], q["dE"])
        entry = {"eval": k, "kind": "trial", "x_ang": x_t.tolist(), "ok": bool(ok),
                 "accepted": False, "why": why, "record": rec, "error": err, "wall_s": wall,
                 "step_ang": snorm, "step_max_ang": float(np.max(np.abs(s))),
                 "step_rms_ang": _rms(s), "normal_ang": abs(prop["alpha_tot"]),
                 "tangent_ang": prop["t_norm"], "gap_corr_ang": abs(prop["corr"]),
                 "gap_model": prop["gap_model"], "gap_corr_dropped": prop["gap_corr_dropped"],
                 "tangent_scale": prop["t_scale"],
                 "normal_truncated": bool(prop["alpha"] != prop["alpha_lin"]),
                 "step_limited_by_radius": prop["step_limited"],
                 "radius_shrunk_before_eval": prop["pre_shrinks"],
                 "tr_case": prop["tr_case"], "trust_ang": prop["trust"], "cos_prev": cos_prev,
                 "merit_cur_ha": merit_cur, "merit_trial_ha": None, "pred_ha": prop["pred"],
                 "ared_ha": None, "ratio": None, "penalty_per_ha": kappa, "lam": lam,
                 "from_eval": c["eval"]}
        accepted = False
        ratio = None
        qt = None
        if ok:
            qt = self._q(x_t, e1, e2, g1, g2)
            entry.update(self._point_fields(qt, e1, e2))
            if not qt["ok"]:
                ok = False
                entry["ok"] = False
                why = "|dg| = %.3e at the trial point; gap direction undefined" % qt["ndg"]
        if ok:
            merit_t = self._merit(lam, kappa, qt["e_mean"], qt["dE"])
            ared = merit_cur - merit_t
            pred = prop["pred"]
            entry["merit_trial_ha"] = merit_t
            entry["ared_ha"] = ared
            noise = p["merit_noise_ha"]
            if abs(pred) < noise:                     # pred <= -noise is refused in _propose
                accepted = ared >= -noise
                why = ("predicted merit change %.2e Ha is below the noise level %.1e Ha; merit "
                       "change %+.2e Ha -> %s" % (pred, noise, -ared,
                                                  "accepted" if accepted else "rejected"))
            else:
                ratio = ared / pred
                accepted = ratio >= p["eta_accept"]
                if accepted:
                    why = "ratio %.3f >= %.1e" % (ratio, p["eta_accept"])
                elif ared < 0.0:
                    why = "merit rose by %.2e Ha (ratio %.3f)" % (-ared, ratio)
                else:
                    why = "ratio %.3e below %.1e" % (ratio, p["eta_accept"])
            entry["ratio"] = ratio
            # curvature information from every VALID trial (accepted or rejected)
            s_act = x_t - c["x"]
            lam_t = qt["lam"]
            y = (qt["gm"] + lam_t * qt["dg"]) - (q["gm"] + lam_t * q["dg"])
            self.B, theta = damped_bfgs(self.B, s_act, y)
            entry["bfgs_theta"] = theta
            if p["gap_second_order"]:
                self.A, used = sr1_update(self.A, s_act, qt["dg"] - q["dg"])
                entry["sr1_used"] = bool(used)
        entry["why"] = why
        if not ok and "e1_ha" not in entry and e1 is not None and e2 is not None:
            entry.update({"e1_ha": _f(e1), "e2_ha": _f(e2), "gap_ha": _f(e1 - e2),
                          "gap_kcal": _f((e1 - e2) * HARTREE2KCAL),
                          "note": "energies of a failed evaluation; not used by the walker"})
        # ---- trust radius
        T = self.trust
        floor, cap, shrink = p["trust_min_ang"], p["trust_max_ang"], p["trust_shrink"]
        trust_note = "unchanged"
        if not ok or not accepted:
            T = max(floor, shrink * min(T, snorm))
            trust_note = "shrunk (%s)" % ("failed evaluation" if not ok else "rejected")
        else:
            reversal = cos_prev is not None and cos_prev < p["reverse_cos"]
            if reversal:
                T = max(floor, shrink * min(T, snorm))
                trust_note = "shrunk (step reversed direction, cos %.3f < %.2f)" % (
                    cos_prev, p["reverse_cos"])
            elif ratio is not None and ratio < p["eta_low"]:
                T = max(floor, shrink * snorm)
                trust_note = "shrunk (ratio %.3f < %.2f)" % (ratio, p["eta_low"])
            elif (ratio is not None and ratio > p["eta_high"]
                  and snorm >= 0.8 * prop["trust"]):
                T = min(cap, p["trust_grow"] * T)
                trust_note = "grown (ratio %.3f > %.2f, step at the radius)" % (
                    ratio, p["eta_high"])
        T = min(max(T, floor), cap)
        at_floor = prop["trust"] <= floor * (1.0 + 1e-12)
        self.trust = T
        entry["trust_after_ang"] = T
        entry["trust_note"] = trust_note
        if accepted:
            self.n_floor_bad = 0
            self.prev_step = s.copy()
            self.cur = {"eval": k, "x": x_t, "e1": e1, "e2": e2, "g1": g1, "g2": g2}
            entry["accepted"] = True
            # section 5: B and A already hold this trial's update; the actual step s is
            # always tested, and the model's full step too when the radius cut s
            mstep, mnote = (self._model_step(qt) if prop["step_limited"] else (None, ""))
            conv = self._conv_values(qt, s, prop["step_limited"], mstep, mnote)
            entry["conv"] = conv
            key = self._best_key(entry)
            if self.best_key is None or key < self.best_key:
                self.best_key = key
                self.best_eval = k
            if conv["all"]:
                self.status = CONVERGED
                self.reason = "all convergence tests hold at eval %d" % k
        else:
            if at_floor:
                self.n_floor_bad += 1
            if self.n_floor_bad >= p["stall_steps"]:
                self.status = STALLED
                self.reason = ("%d trials in a row at the trust floor %.4f A were rejected or "
                               "failed" % (self.n_floor_bad, floor))
        entry["n_floor_bad"] = self.n_floor_bad
        entry["best_eval"] = self.best_eval
        self.history.append(entry)
        self._say("[walk] eval %d %s %s | step %.4f A (n %.4f t %.4f) trust %.4f->%.4f "
                  "cos %s ratio %s | %s"
                  % (k, "ACCEPT" if accepted else "REJECT", self._line(entry), snorm,
                     entry["normal_ang"], entry["tangent_ang"], prop["trust"], T,
                     "n/a" if cos_prev is None else "%+.3f" % cos_prev,
                     "n/a" if ratio is None else "%.3f" % ratio, entry["why"]))
        if self.on_decision is not None:
            self.on_decision(entry, raw)

    # -------------------------------------------------------------------------------------
    def _state_dict(self):
        return {"core_version": CORE_VERSION, "run_id": self.run_id, "params": self.p,
                "n": self.n, "n_evals": self.n_evals, "status": self.status,
                "reason": self.reason, "trust_ang": self.trust, "penalty_per_ha": self.kappa,
                "n_floor_bad": self.n_floor_bad, "best_eval": self.best_eval,
                "best_key": self.best_key,
                "cur": (None if self.cur is None else
                        {"eval": self.cur["eval"], "e1": self.cur["e1"], "e2": self.cur["e2"]}),
                "has_prev_step": self.prev_step is not None,
                "history": self.history, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                      time.gmtime())}

    def _save(self):
        os.makedirs(self.dir, exist_ok=True)
        st = _jsonable(self._state_dict())
        state_json = json.dumps(st, sort_keys=True)
        n = self.n
        arrays = {
            "state_json": np.array(state_json),
            "x0": self.x0, "B0": self.B0, "B": self.B, "A": self.A,
            "cur_x": self.cur["x"] if self.cur is not None else np.zeros(0),
            "cur_g1": self.cur["g1"] if self.cur is not None else np.zeros(0),
            "cur_g2": self.cur["g2"] if self.cur is not None else np.zeros(0),
            "prev_step": self.prev_step if self.prev_step is not None else np.zeros(0),
            "X_hist_ang": np.asarray(self.X_hist, float).reshape(-1, n),
            "G1_hist_ha_bohr": np.asarray(self.G1_hist, float).reshape(-1, n),
            "G2_hist_ha_bohr": np.asarray(self.G2_hist, float).reshape(-1, n),
            "E_hist_ha": np.asarray(self.E_hist, float).reshape(-1, 2),
        }
        npz = os.path.join(self.dir, CKPT_NPZ)
        tmp = "%s.tmp.%d" % (npz, os.getpid())
        with open(tmp, "wb") as fh:                   # a file handle: np.savez adds no suffix
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, npz)
        st["npz_sha256"] = _sha256_file(npz)
        _atomic_write_text(os.path.join(self.dir, CKPT_JSON),
                           json.dumps(st, indent=1, sort_keys=True))

    def _load(self):
        npz = os.path.join(self.dir, CKPT_NPZ)
        with np.load(npz, allow_pickle=False) as z:
            st = json.loads(str(z["state_json"]))
            arr = {k: np.array(z[k]) for k in z.files if k != "state_json"}
        if st["run_id"] != self.run_id:                         # checked in __init__ too
            raise CheckpointMismatchError("run id changed between construction and load")
        self._check_x0_B0(arr["x0"], arr["B0"])                  # checked in __init__ too
        self.B0 = arr["B0"]
        self.n_evals = int(st["n_evals"])
        self.status = st["status"]
        self.reason = st["reason"]
        self.trust = float(st["trust_ang"])
        self.kappa = float(st["penalty_per_ha"])
        self.n_floor_bad = int(st["n_floor_bad"])
        self.best_eval = st["best_eval"]
        self.best_key = st["best_key"]
        self.history = st["history"]
        self.B = arr["B"]
        self.A = arr["A"]
        self.prev_step = arr["prev_step"] if st["has_prev_step"] else None
        if st["cur"] is None:
            self.cur = None
        else:
            self.cur = {"eval": int(st["cur"]["eval"]), "x": arr["cur_x"],
                        "e1": float(st["cur"]["e1"]), "e2": float(st["cur"]["e2"]),
                        "g1": arr["cur_g1"], "g2": arr["cur_g2"]}
        self.X_hist = [r for r in arr["X_hist_ang"]]
        self.G1_hist = [r for r in arr["G1_hist_ha_bohr"]]
        self.G2_hist = [r for r in arr["G2_hist_ha_bohr"]]
        self.E_hist = [list(r) for r in arr["E_hist_ha"]]
        self._say("[walk] RESUMED run %s at eval %d (status %s, trust %.4f A; recomputed initial "
                  "Hessian differs from the stored one by %.2e Ha/A^2; the stored one is used)"
                  % (self.run_id, self.n_evals, self.status, self.trust,
                     getattr(self, "B0_resume_diff", 0.0)))

    def _init_fresh(self):
        self.n_evals = 0
        self.status = RUNNING
        self.reason = ""
        self.trust = self.p["trust0_ang"]
        self.kappa = self.p["penalty0_per_ha"]
        self.n_floor_bad = 0
        self.best_eval = None
        self.best_key = None
        self.history = []
        self.B = self.B0.copy()
        self.A = np.zeros((self.n, self.n))
        self.prev_step = None
        self.cur = None
        self.X_hist, self.G1_hist, self.G2_hist, self.E_hist = [], [], [], []

    # -------------------------------------------------------------------------------------
    def run(self, max_evals, stop_check=None):
        """Walk until converged / stalled / failed, or until max_evals evaluations in total
        (the start point counts as 1). stop_check (optional, not part of the run id): called
        as stop_check(k) before trial evaluation k; a non-empty text stops the walk with status
        budget_exhausted (resumable) and that text in the reason. Returns result()."""
        max_evals = int(max_evals)
        if max_evals < 1:
            raise ValueError("max_evals must be >= 1")
        if not self._loaded:
            if os.path.exists(os.path.join(self.dir, CKPT_NPZ)):
                self._load()
            else:
                self._init_fresh()
                self._start()
            self._loaded = True
        if self.status == BUDGET:
            self.status = RUNNING
            self.reason = ""
        while self.status == RUNNING:
            if self.n_evals >= max_evals:
                self.status = BUDGET
                self.reason = "max_evals = %d evaluations used" % max_evals
                self._save()
                break
            why_stop = stop_check(self.n_evals + 1) if stop_check is not None else None
            if why_stop:
                self.status = BUDGET
                self.reason = "stopped before evaluation %d: %s" % (self.n_evals + 1, why_stop)
                self._save()
                break
            try:
                self._step_once()
            except WalkerError as exc:
                self.status = FAILED
                self.reason = str(exc)
            self._save()
        self._say("[walk] END status=%s evals=%d best=eval %s last accepted=eval %s (%s)"
                  % (self.status, self.n_evals, self.best_eval,
                     None if self.cur is None else self.cur["eval"], self.reason))
        return self.result()

    def _entry(self, k):
        for e in self.history:
            if e["eval"] == k:
                return e
        return None

    def _point_summary(self, k):
        if k is None:
            return None
        e = self._entry(k)
        keys = ("eval", "x_ang", "e1_ha", "e2_ha", "e_mean_ha", "gap_ha", "gap_kcal",
                "g_in_kcal_ang", "dF_raw_ha_bohr", "dF_trproj_ha_bohr", "dF_trproj_kcal_ang",
                "geff_max_ha_ang", "geff_rms_ha_ang", "conv", "record")
        out = {kk: e.get(kk) for kk in keys}
        out["x_ang"] = np.asarray(self.X_hist[k - 1], float).copy()
        return out

    def result(self):
        last_eval = None if self.cur is None else self.cur["eval"]
        best = self._point_summary(self.best_eval)
        return {"status": self.status, "reason": self.reason, "run_id": self.run_id,
                "n_evals": self.n_evals, "params": dict(self.p),
                "best": best,
                "last": self._point_summary(last_eval),
                "best_is_converged": bool(best is not None
                                          and (best.get("conv") or {}).get("all")),
                "best_key": self.best_key,
                "last_evaluated_eval": self.n_evals,
                "trust_ang": self.trust, "penalty_per_ha": self.kappa,
                "history": self.history,
                "checkpoint": {"npz": os.path.join(self.dir, CKPT_NPZ),
                               "json": os.path.join(self.dir, CKPT_JSON)}}


def walk(evaluate, x0_ang, checkpoint_dir, max_evals, **kw):
    """Convenience wrapper: SeamWalker(evaluate, x0_ang, checkpoint_dir, **kw).run(max_evals)."""
    return SeamWalker(evaluate, x0_ang, checkpoint_dir, **kw).run(max_evals)
