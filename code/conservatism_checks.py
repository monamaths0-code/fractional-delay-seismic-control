"""Checks added in the second review round (Reviewer 2, comment 1): limit of the smallness
condition (H5) on long time intervals and conservatism of the robustness gain (Section 6.8).

1. Largest final time Theta for which (H5) holds.
2. Kernel p_E(t) = t^(varsigma-1) ||P_E(t)|| of the model problem and the refined constants
   Pi_1(Theta) = int_0^Theta p_E dt,   Pi_2(Theta) = (int_0^Theta p_E^2 dt)^(1/2)      (p = 2).
3. Robustness gains: Theorem 4.4, the same with the sharp Hoelder constant, Theorem 4.6, refined gain.
4. Computed ratios for the shifted record and for a perturbation that is the worst case for the
   linear part of the model, on [0, 15] and for the complete El Centro record (Theta = 101, 53.74 s).

Run after numerics_elcentro.py (about 2 minutes).
Output: ../results/conservatism_checks.json and ../data/processed/table_refined_gain_elcentro.csv
"""
import csv, json, math, os, time
import numpy as np, torch

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "numerics_elcentro.py")).read()
__file__ = os.path.join(here, "numerics_elcentro.py")
exec(src[:src.index("v1 = torch.tensor(eq1)")])      # P, P2, Solver, record data, tscale, l2t, ...
ROOT = os.path.abspath(os.path.join(here, ".."))
out = {}
rho = P["rho"]; a_, c_, cg = P["a"], P["c"], P["c_g"]
UE = 1.0 / (1 + a_ * math.pi ** 2); UP = UE / math.gamma(rho)        # Upsilon_E, Upsilon_P (Upsilon = 1)

# ------------------------------------------------------------------ 1. admissible horizon under (H5)
def gamma_H5(cJ, Theta):                              # gamma_1 = gamma_2 of (H5); cJ is the key "zeta" of the code
    return UE * cg + 2 * cJ * UE * Theta ** rho / math.gamma(rho + 1)
def theta_max(cJ):                                    # (H5) holds if and only if Theta < theta_max
    return (math.gamma(rho + 1) * (1 - UE * cg) / (2 * cJ * UE)) ** (1 / rho)
rec_len = float(tr[-1])
out["H5_horizon"] = dict(
    smooth_example=dict(c_J=0.1, Theta=4.0, gamma=gamma_H5(0.1, 4.0), Theta_max=theta_max(0.1)),
    seismic_example=dict(c_J=0.01, Theta=15.0, gamma=gamma_H5(0.01, 15.0), Theta_max=theta_max(0.01),
                         Theta_max_seconds=theta_max(0.01) * tscale),
    complete_record=dict(length_seconds=rec_len, Theta=rec_len / tscale, gamma_for_Theta_101=gamma_H5(0.01, 101.0)))
print("H5 horizon", json.dumps(out["H5_horizon"], indent=1), flush=True)

# ------------------------------------------------------------------ 2. kernel of the model problem
def G_kernel(tau, rho, xlo=-30.0, xhi=60.0, dx=0.1, chunk=20000):
    """G(tau) = tau^(rho-1) E_{rho,rho}(-tau^rho) for 1 < rho < 2, the inverse Laplace transform of 1/(s^rho + 1):
    residues at the two poles exp(+-i pi/rho) plus the integral along the branch cut (trapezoidal rule in log u)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    u = np.exp(np.arange(xlo, xhi + dx / 2, dx)); ur = u ** rho
    dens = u * ur / (ur * ur + 2 * ur * math.cos(math.pi * rho) + 1.0)
    res = np.empty_like(tau)
    for i in range(0, len(tau), chunk):
        tt = tau[i:i + chunk]
        cut = math.sin(math.pi * rho) / math.pi * dx * (np.exp(-np.outer(tt, u)) @ dens)
        pole = -(2.0 / rho) * np.exp(tt * math.cos(math.pi / rho)) * np.cos(tt * math.sin(math.pi / rho) + math.pi / rho)
        res[i:i + chunk] = pole + cut
    return res
def G_series(tau, rho, K=80):                         # power series of the Mittag-Leffler function (check for small tau)
    return tau ** (rho - 1) * sum((-tau ** rho) ** k / math.gamma(rho * k + rho) for k in range(K))
out["kernel_check_against_series"] = max(abs(G_kernel(np.array([x]), rho)[0] - G_series(x, rho)) for x in [0.05, 0.3, 1.0, 2.0, 3.5])
print("kernel: max. difference to the power series", out["kernel_check_against_series"], flush=True)

NMODES = 400                                          # modes in the supremum that gives the operator norm
nn_ = np.arange(1, NMODES + 1); lam = (nn_ * math.pi) ** 2
Ediag = 1 + a_ * lam; om2 = c_ ** 2 * lam / Ediag; sig = om2 ** (1 / rho)
dt, T_END, dtau = 1e-3, 200.0, 5e-4
tgrid = np.arange(0.0, T_END + dt / 2, dt)
tau_grid = np.arange(0.0, sig.max() * T_END + 1.0, dtau)
t0 = time.time(); Gtab = G_kernel(tau_grid, rho); Gtab[0] = 0.0
print("kernel table: %d points, %.1f s" % (len(tau_grid), time.time() - t0), flush=True)
def kmode(j, t):                                      # k_n(t) = t^(rho-1) E_{rho,rho}(-omega_n^2 t^rho) / (1 + a lambda_n), n = j + 1
    return om2[j] ** (1 / rho - 1) * np.interp(sig[j] * t, tau_grid, Gtab) / Ediag[j]
pE = np.zeros_like(tgrid); arg = np.zeros(len(tgrid), dtype=int)
for j in range(NMODES):
    kj = np.abs(kmode(j, tgrid)); upd = kj > pE; pE[upd] = kj[upd]; arg[upd] = j + 1
cum1 = np.concatenate([[0.0], np.cumsum(0.5 * (pE[1:] + pE[:-1])) * dt])
cum2 = np.concatenate([[0.0], np.cumsum(0.5 * (pE[1:] ** 2 + pE[:-1] ** 2)) * dt])
Pi1 = lambda Th: float(np.interp(Th, tgrid, cum1)); Pi2 = lambda Th: math.sqrt(float(np.interp(Th, tgrid, cum2)))
tail1 = pE[-1] * T_END / rho; tail2 = pE[-1] ** 2 * T_END / (2 * rho + 1)      # p_E(t) <= C t^(-rho-1) for large t
Pi1_inf = Pi1(T_END) + tail1; Pi2_inf = math.sqrt(Pi2(T_END) ** 2 + tail2)
cH = math.sqrt(1 / (2 * rho - 1))                     # sharp Hoelder constant c_{p,varsigma} for p = 2
out["kernel"] = dict(modes_in_supremum=NMODES, max_pE=float(pE.max()), t_at_max=float(tgrid[pE.argmax()]),
                     largest_mode_attaining_supremum=int(arg.max()),
                     growth_bound_holds=bool(np.all(pE[1:] <= UP * tgrid[1:] ** (rho - 1) * (1 + 1e-9))),
                     Pi1={str(Th): Pi1(Th) for Th in [4.0, 15.0, 101.0]}, Pi2={str(Th): Pi2(Th) for Th in [4.0, 15.0, 101.0]},
                     Pi1_limit=Pi1_inf, Pi2_limit=Pi2_inf, hoelder_constant=cH,
                     Pi1_general_bound={str(Th): UE * Th ** rho / math.gamma(rho + 1) for Th in [4.0, 15.0, 101.0]},
                     Pi2_general_bound={str(Th): cH * UP * Th ** (rho - 0.5) for Th in [4.0, 15.0, 101.0]})
print("kernel", json.dumps(out["kernel"], indent=1), flush=True)

# ------------------------------------------------------------------ 3. gains (p = 2, ||D|| = 1)
def ML(beta, z):                                      # one-parameter Mittag-Leffler function, moderate z > 0
    return sum(z ** k / math.gamma(beta * k + 1) for k in range(200) if beta * k + 1 < 170)
def gains(cJ, Theta):
    g2 = gamma_H5(cJ, Theta); base = UP * Theta ** (rho - 0.5)
    LJ = ML(rho, 2 * cJ * UE * Theta ** rho); nl = UE * cg * LJ
    g2s = UE * cg + 2 * cJ * Pi1(Theta)
    return dict(gamma2=g2, gain_thm44=base / (1 - g2) if g2 < 1 else None,
                gain_thm44_sharp_hoelder=cH * base / (1 - g2) if g2 < 1 else None,
                Lambda_J=LJ, nonlocal_factor_thm46=nl, gain_thm46=LJ * base / (1 - nl) if nl < 1 else None,
                Pi1=Pi1(Theta), Pi2=Pi2(Theta), gamma2_refined=g2s, gain_refined=Pi2(Theta) / (1 - g2s))
out["gains"] = dict(smooth_Theta_4=gains(0.1, 4.0), seismic_Theta_15=gains(0.01, 15.0), complete_record_Theta_101=gains(0.01, 101.0),
                    all_Theta=dict(gamma_refined_cJ_0p1=UE * cg + 0.2 * Pi1_inf, gamma_refined_cJ_0p01=UE * cg + 0.02 * Pi1_inf,
                                   gain_refined_cJ_0p1=Pi2_inf / (1 - UE * cg - 0.2 * Pi1_inf),
                                   gain_refined_cJ_0p01=Pi2_inf / (1 - UE * cg - 0.02 * Pi1_inf),
                                   largest_cJ_with_refined_condition=(1 - UE * cg) / (2 * Pi1_inf)))
print("gains", json.dumps(out["gains"], indent=1), flush=True)

# ------------------------------------------------------------------ 4. computed ratios with the ABM solver
def forcing(solver, shift=0.0):                       # El Centro record on the grid of a solver, as in the paper
    return PGA_ND / pga * np.interp(solver.t * tscale - shift, tr, ar, left=0.0, right=0.0)
def state_gap(s, Ya, ga, Yb, gb):                     # sup norm on [-tau, Theta] of the difference of two states
    return float(torch.max(torch.cat([s.l2norm_t(Ya - Yb), torch.sqrt(torch.sum((ga - gb) ** 2)).unsqueeze(0)])))
def worst_linear_direction(s):
    """Disturbance d with ||d||_{L2} = 1 that maximizes the state at t = Theta for the linear part of the model
    (c_J = 0, c_g = 0): top eigenvector of the Gram matrix of the functions <1, e_n> k_n(Theta - t)."""
    t = s.t; K = np.array([s.S["m_n"][j] * kmode(j, s.p["Theta"] - t) for j in range(s.p["N"])])
    Gm = (K[:, 1:] @ K[:, 1:].T + K[:, :-1] @ K[:, :-1].T) * 0.5 * s.p["h"]
    wv, V = np.linalg.eigh(Gm); d = V[:, -1] @ K
    return d / l2t(d, s.p["h"]), math.sqrt(wv[-1])
def ratios(Theta, h, eps_list=(0.02, 0.05, 0.1, 0.2, 0.4, 0.8)):
    p = dict(P2); p.update(Theta=Theta, h=h); s = Solver(p)
    e1, e2 = forcing(s, 0.0), forcing(s, SHIFT); mu0 = torch.zeros(s.M + 1)
    res = dict(Theta=Theta, h=h, steps=s.M, seconds=Theta * tscale)
    with torch.no_grad():
        Yb, gb = s.solve(mu0, torch.tensor(e1), iters=60, tol=1e-13); nrm = s.l2norm_t(Yb).numpy()
        res.update(sup_norm_uncontrolled=float(s.supnorm(Yb, gb)), peak_uncontrolled=float((Yb @ s.Phi.T).abs().max()),
                   sup_norm_last_tenth=float(nrm[int(0.9 * s.M):].max()))
        rows = []
        for eps in eps_list:
            Yp, gp = s.solve(mu0, torch.tensor(e1 + eps * (e2 - e1)), iters=60, tol=1e-13)
            dw = l2t(eps * (e2 - e1), h); d = state_gap(s, Yp, gp, Yb, gb); rows.append([eps, dw, d, d / dw])
        res["rows_shifted_record"] = rows; res["ratio_shifted_record"] = max(r[3] for r in rows)
        dstar, lin_gain = worst_linear_direction(s); res["gain_linear_part"] = lin_gain; wrows = []
        for amp in (0.1, 1.0):
            Yp, gp = s.solve(mu0, torch.tensor(e1 + amp * dstar), iters=60, tol=1e-13)
            d = state_gap(s, Yp, gp, Yb, gb); wrows.append([amp, d, d / amp])
        res["rows_worst_case_linear"] = wrows; res["ratio_worst_case_linear"] = max(r[2] for r in wrows)
    return res
t0 = time.time()
out["ratios_Theta_15"] = ratios(15.0, 0.05)
print("ratios, Theta = 15", json.dumps(out["ratios_Theta_15"], indent=1), round(time.time() - t0, 1), flush=True)
out["ratios_Theta_101"] = ratios(101.0, 0.05)
print("ratios, Theta = 101", json.dumps(out["ratios_Theta_101"], indent=1), round(time.time() - t0, 1), flush=True)
out["ratios_Theta_101_h_0p025"] = ratios(101.0, 0.025, eps_list=(0.2,))
print("ratios, Theta = 101, h = 0.025", json.dumps(out["ratios_Theta_101_h_0p025"], indent=1), round(time.time() - t0, 1), flush=True)

json.dump(out, open(os.path.join(ROOT, "results", "conservatism_checks.json"), "w"), indent=2)
G15, G101 = out["gains"]["seismic_Theta_15"], out["gains"]["complete_record_Theta_101"]
R15, R101 = out["ratios_Theta_15"], out["ratios_Theta_101"]
with open(os.path.join(ROOT, "data", "processed", "table_refined_gain_elcentro.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "Theta_15", "Theta_101"])
    for name, key in [("gamma_2 of (H5)", "gamma2"), ("gain of Theorem 4.4", "gain_thm44"),
                      ("gain of Theorem 4.4 with the sharp Hoelder constant", "gain_thm44_sharp_hoelder"),
                      ("gain of Theorem 4.6", "gain_thm46"), ("Pi_1", "Pi1"), ("Pi_2", "Pi2"),
                      ("refined gamma_2", "gamma2_refined"), ("refined gain", "gain_refined")]:
        w.writerow([name, G15[key], G101[key]])
    w.writerow(["computed ratio, shifted record", R15["ratio_shifted_record"], R101["ratio_shifted_record"]])
    w.writerow(["computed ratio, worst case of the linear part", R15["ratio_worst_case_linear"], R101["ratio_worst_case_linear"]])
print("done", round(time.time() - t0, 1))
