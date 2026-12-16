"""Landau-Zener hop weight and the estimator of the rate ratio R = k_ML / k_tPBE.

Definitions (paper eqs 2 and 3; SI section on the rate ratio):

    R = I_ML / I_tPBE,
    I_X = integral dq  delta(Delta_X(q)) phi(g_X(q)) exp(-beta E_mean,X(q)) chi(r),
    phi(g) = g P(g),
    P(g) = integral_0^inf 2t exp(-t^2) [1 - exp(-2c(g)/t)] dt,
    c(g) = 2 pi H_SO^2 / (g sqrt(2 k_B T))                         (atomic units),

with g the mass-weighted norm of the gap gradient, g = (sum_A |dDelta/dx_A|^2 / m_A)^(1/2).

The estimator uses frames of ML dynamics held near the ML seam by a gap restraint, in windows of r (the distance
from Fe to the farthest C). Each frame is moved to first order onto a seam along a straight line:

    lambda_X = (grad E_mean,X . grad Delta_X) / |grad Delta_X|^2,
    1. D_b   = < exp(beta lambda_ML Delta_ML) phi(g_ML) >   over the saved frames of window b in bin b;
    2. E~_i  = E_mean,tPBE,i - lambda_tPBE,i Delta_tPBE,i       (projected tPBE mean energy of rate frame i);
    3. J_i   = |grad Delta_ML,i . grad Delta_tPBE,i| / |grad Delta_tPBE,i|^2;
    4. w_i   = J_i exp(-beta (E~_i - E_ML,i)) phi(g_tPBE,i);
    5. U_b   = sum_j n_jb u_jb / sum_j n_jb  (u_jb: mean of w_i over the rate frames of replica j in bin b;
                                                n_jb: number of saved frames of replica j in D_b);
    6. bin weights from ML records only: Z_1 = 1, Z_(j+1)/Z_j = p_j / p'_(j+1), N_b = Z_b x (fraction of the
       records of window b that lie in bin b); p_j and p'_(j+1) are the fractions of the records of windows j
       and j+1 in their shared range of r;
    7. R = sum_b N_b D_b / sum_b N_b U_b;  per bin, R_b = D_b / U_b.

Units: energies in kcal/mol inside the estimator; tPBE energies in Hartree and gradients in Hartree/Bohr on input;
ML energies in eV and ML gradients (gradients, not forces) in eV/Angstrom on input.

The confidence interval of the paper (a bootstrap over replicas) is not part of this module.
"""
from __future__ import annotations

import math

import numpy as np

from . import constants as C

# Gauss-Legendre rule in s = t/c: 32 points on [0, 2^-12] and on each [2^k, 2^(k+1)], k = -12 ... 29.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def _s_rule():
    edges = [0.0] + [2.0 ** k for k in range(-12, 31)]
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (b - a) * _GL_X + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * _GL_W)
    return np.concatenate(xs), np.concatenate(ws)


_S_NODES, _S_WEIGHTS = _s_rule()


def beta(temperature=C.TEMPERATURE_K):
    """1 / (k_B T) in mol/kcal."""
    return 1.0 / (C.KB_KCAL * float(temperature))


def kT_hartree(temperature=C.TEMPERATURE_K):
    """k_B T in Hartree."""
    return C.KB_KCAL * float(temperature) / C.HARTREE_TO_KCAL


def hop_probability(c):
    """P for a coupling parameter c > 0 (double passage, thermal flux average). Number or array.

    With t = c s the integral becomes integral_0^inf 2 c^2 s exp(-c^2 s^2) [1 - exp(-2/s)] ds, which is
    evaluated with the composite Gauss-Legendre rule above (the rule of the calculations in the paper).
    """
    c_arr = np.asarray(c, dtype=float)
    flat = c_arr.reshape(-1)
    if flat.size and not (np.all(np.isfinite(flat)) and np.all(flat > 0.0)):
        raise ValueError("c must be finite and positive")
    out = np.empty(flat.shape, dtype=float)
    s = _S_NODES[None, :]
    with np.errstate(over="ignore", under="ignore"):
        for i0 in range(0, flat.size, 1024):
            cc = flat[i0:i0 + 1024][:, None]
            h = 2.0 * cc * cc * s * np.exp(-(cc * s) ** 2) * (-np.expm1(-2.0 / s))
            out[i0:i0 + 1024] = h @ _S_WEIGHTS
    if c_arr.shape == ():
        return float(out[0])
    return out.reshape(c_arr.shape)


def coupling_parameter(g_au, h_so_cm=C.H_SO_CM, temperature=C.TEMPERATURE_K):
    """c(g) = 2 pi H_SO^2 / (g sqrt(2 k_B T)), all in atomic units; g in Hartree/(Bohr electron-mass^0.5)."""
    h = float(h_so_cm) / C.HARTREE_TO_CM
    return 2.0 * math.pi * h * h / (np.asarray(g_au, dtype=float) * math.sqrt(2.0 * kT_hartree(temperature)))


def hop_weight(g_au, h_so_cm=C.H_SO_CM, temperature=C.TEMPERATURE_K):
    """phi(g) = g P(c(g)), the Landau-Zener hop weight of one seam geometry (atomic units)."""
    g = np.asarray(g_au, dtype=float)
    return g * hop_probability(coupling_parameter(g, h_so_cm, temperature))


def weak_coupling_hop_weight(h_so_cm=C.H_SO_CM, temperature=C.TEMPERATURE_K):
    """The limit of phi(g) for weak coupling (c -> 0): 2 sqrt(pi) x 2 pi H_SO^2 / sqrt(2 k_B T), a constant."""
    h = float(h_so_cm) / C.HARTREE_TO_CM
    return 2.0 * math.sqrt(math.pi) * 2.0 * math.pi * h * h / math.sqrt(2.0 * kT_hartree(temperature))


def mass_weighted_norm(gradient_au, symbols, masses_amu=None):
    """g = sqrt(sum_atoms |grad_A|^2 / m_A), gradient in Hartree/Bohr with shape (n_atoms, 3), masses in amu.

    Returns g in atomic units (Hartree / (Bohr electron-mass^0.5)).
    """
    masses = C.MASSES_AMU if masses_amu is None else masses_amu
    g = np.asarray(gradient_au, dtype=float).reshape(-1, 3)
    m = np.array([masses[s] for s in symbols], dtype=float) * C.AMU_TO_ME
    if m.size != g.shape[0]:
        raise ValueError("one mass per atom is needed")
    return float(np.sqrt(np.sum(np.sum(g * g, axis=1) / m)))


def restraint_line_constant(eps_kcal=C.GAP_RESTRAINT_EPS_KCAL, k_ev_inv=C.GAP_RESTRAINT_K_EV_INV,
                            temperature=C.TEMPERATURE_K):
    """L = 2 eps + (2 pi / (beta k))^(1/2) in kcal/mol: the integral of the gap restraint
    s(Delta) = exp[-1/2 beta k max(0, |Delta| - eps)^2] over Delta. L cancels in R."""
    k_kcal = float(k_ev_inv) / C.EV_TO_KCAL
    return 2.0 * float(eps_kcal) + math.sqrt(2.0 * math.pi / (beta(temperature) * k_kcal))


def _lambda(grad_mean, grad_gap):
    d = np.asarray(grad_gap, dtype=float).reshape(-1)
    m = np.asarray(grad_mean, dtype=float).reshape(-1)
    nd2 = float(d @ d)
    if not nd2 > 0.0:
        raise ValueError("the gap gradient is zero")
    return float(m @ d) / nd2, nd2


def ml_frame_term(gap_ev, grad_gap_ev_ang, grad_energy_ev_ang, symbols, h_so_cm=C.H_SO_CM,
                  temperature=C.TEMPERATURE_K):
    """exp(beta lambda_ML Delta_ML) phi(g_ML) of one saved ML frame (step 1).

    gap_ev: Delta_ML (eV); grad_gap_ev_ang: gradient of Delta_ML; grad_energy_ev_ang: gradient of E_ML (eV/A).
    """
    b = beta(temperature)
    gd = np.asarray(grad_gap_ev_ang, dtype=float) * C.EV_TO_KCAL
    gm = np.asarray(grad_energy_ev_ang, dtype=float) * C.EV_TO_KCAL
    lam, _ = _lambda(gm, gd)
    d_kcal = float(gap_ev) * C.EV_TO_KCAL
    ev_ang_to_au = C.BOHR_TO_ANG / C.HARTREE_TO_EV
    g_ml = mass_weighted_norm(np.asarray(grad_gap_ev_ang, dtype=float) * ev_ang_to_au, symbols)
    return float(math.exp(b * lam * d_kcal) * hop_weight(g_ml, h_so_cm, temperature))


def tpbe_frame_weight(e_singlet_ha, e_triplet_ha, grad_singlet_au, grad_triplet_au, e_ml_ev, grad_gap_ml_ev_ang,
                      symbols, h_so_cm=C.H_SO_CM, temperature=C.TEMPERATURE_K):
    """The tPBE weight w_i of one rate frame (steps 2-4) and its parts.

    e_ml_ev: E_ML of the frame with the ML energy zero applied (eV), on the same absolute scale as the tPBE energies.
    Returns a dict: gap_kcal (Delta_tPBE), lambda_tpbe, e_proj_minus_ml_kcal (E~_tPBE - E_ML), J, g_tpbe_au,
    phi_tpbe, log_weight and weight.
    """
    b = beta(temperature)
    au_to_kcal_ang = C.HARTREE_TO_EV * C.EV_TO_KCAL / C.BOHR_TO_ANG
    gS = np.asarray(grad_singlet_au, dtype=float).reshape(-1, 3)
    gT = np.asarray(grad_triplet_au, dtype=float).reshape(-1, 3)
    d_t = (float(e_singlet_ha) - float(e_triplet_ha)) * C.HARTREE_TO_EV * C.EV_TO_KCAL
    em_ha = 0.5 * (float(e_singlet_ha) + float(e_triplet_ha))
    delta_e = (em_ha * C.HARTREE_TO_EV - float(e_ml_ev)) * C.EV_TO_KCAL
    gd_t = (gS - gT) * au_to_kcal_ang
    gm_t = 0.5 * (gS + gT) * au_to_kcal_ang
    lam_t, nd2 = _lambda(gm_t, gd_t)
    proj = delta_e - lam_t * d_t
    gd_ml = np.asarray(grad_gap_ml_ev_ang, dtype=float).reshape(-1) * C.EV_TO_KCAL
    J = abs(float(gd_ml @ gd_t.reshape(-1))) / nd2
    g_t = mass_weighted_norm(gS - gT, symbols)
    phi_t = float(hop_weight(g_t, h_so_cm, temperature))
    log_w = (math.log(J) if J > 0 else -math.inf) - b * proj + math.log(phi_t)
    return {"gap_kcal": d_t, "lambda_tpbe": lam_t, "e_proj_minus_ml_kcal": proj, "J": J, "g_tpbe_au": g_t,
            "phi_tpbe": phi_t, "log_weight": log_w, "weight": math.exp(log_w)}


def bin_weights(n_total, n_lower_overlap, n_upper_overlap, n_in_bin):
    """N_b from ML records only (step 6). Inputs are counts per window, in window order:

    n_total[w]          records of window w that enter the estimate;
    n_lower_overlap[w]  of those, records in the range window w shares with window w-1 (unused for w = 0);
    n_upper_overlap[w]  of those, records in the range window w shares with window w+1 (unused for the last);
    n_in_bin[w]         of those, records in bin w.
    """
    tot = np.asarray(n_total, dtype=float)
    lo = np.asarray(n_lower_overlap, dtype=float)
    hi = np.asarray(n_upper_overlap, dtype=float)
    inb = np.asarray(n_in_bin, dtype=float)
    if np.any(tot <= 0):
        raise ValueError("every window needs records")
    Z = np.ones(tot.size)
    for w in range(1, tot.size):
        p_hi = hi[w - 1] / tot[w - 1]
        p_lo = lo[w] / tot[w]
        if not (p_hi > 0 and p_lo > 0):
            raise ValueError("windows %d and %d share no records" % (w - 1, w))
        Z[w] = Z[w - 1] * p_hi / p_lo
    return Z * inb / tot


def tpbe_bin_term(weights, replica_of_frame, saved_frames_of_replica):
    """U_b of one bin (step 5): sum_j n_jb u_jb / sum_j n_jb over the replicas j with at least one rate frame.

    weights: w_i of the rate frames in the bin; replica_of_frame: the replica of each rate frame;
    saved_frames_of_replica: dict replica -> n_jb (saved frames of that replica in D_b).
    """
    sums, counts = {}, {}
    for w, j in zip(weights, replica_of_frame):
        sums[j] = sums.get(j, 0.0) + float(w)
        counts[j] = counts.get(j, 0) + 1
    num = sum(float(saved_frames_of_replica[j]) * sums[j] / counts[j] for j in sums)
    den = sum(float(saved_frames_of_replica[j]) for j in sums)
    if not den > 0:
        raise ValueError("no replica of this bin has both a rate frame and saved frames")
    return num / den


def rate_ratio(N, D, U):
    """R = sum_b N_b D_b / sum_b N_b U_b (step 7), with R_b = D_b / U_b and the shares of each bin
    in the numerator (pi_b) and the denominator (tau_b)."""
    N = np.asarray(N, dtype=float)
    D = np.asarray(D, dtype=float)
    U = np.asarray(U, dtype=float)
    num = float(np.sum(N * D))
    den = float(np.sum(N * U))
    return {"R": num / den, "R_b": D / U, "pi_b": N * D / num, "tau_b": N * U / den}


def kish_ess(values):
    """Kish effective sample size (sum w)^2 / sum w^2."""
    v = np.asarray(values, dtype=float)
    return float(np.sum(v) ** 2 / np.sum(v * v)) if v.size else float("nan")


def factor_of_two_shift(temperature=C.TEMPERATURE_K):
    """The constant shift of the ML mean energy (kcal/mol) that changes R by a factor of two: ln 2 / beta."""
    return math.log(2.0) / beta(temperature)
