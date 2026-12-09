"""Two checks for the neural-operator test of Section 6.9 (NumPy only, a few seconds).

1. How linear is the map  u -> xi^u - xi^0  (control-induced part of the state)?
   The DeepONet of operator_surrogate_test.py has a linear branch network, so the surrogate is linear in u.
   The state equation is nonlinear in xi, but the term -c_J tanh(xi(t - tau)) is weak for c_J = 0.01.
   Measure:  || Z(u) - 2 Z(u/2) || / || Z(u) ||,  Z(u) = xi^u - xi^0,  discrete L2 norm in time and space,
   for the 100 test inputs of operator_surrogate_test.py and for the control of the direct method.
   Section 6.9 states the result for the test inputs: the relative L2 distance is below 3e-5.
2. Error of the surrogate at the computed controls.
   Section 6.9 states the relative L2 error of the predicted STATE at the computed controls (6.2-6.3 %);
   this number is stored in operator_surrogate_test.json. Here the same error is expressed relative to the
   control-induced part, together with the norm ratios that explain why it is larger than on the test
   inputs (the controlled state is small), and the gap between the predicted and the verified costs.

The solver below is a NumPy re-implementation of the modal ABM scheme of numerics.py (same weights, same
quadrature, same fixed-point iteration for the nonlocal term), so that this check runs without PyTorch.
It is validated first: it must reproduce the stored cost of the direct method.

Run after numerics_elcentro.py and operator_surrogate_test.py.
Output: ../results/surrogate_checks.json
"""
import json, math, os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(here, ".."))

# ------------------------------------------------------------------ model of the seismic example (Table 2)
RHO, A_, C_, CG, CJ = 1.6, 0.1, 1.0, 0.1, 0.01          # order, Sobolev coefficient, wave speed, c_g, c_J
T1NL, TAU = 2.0, 0.2                                    # nonlocal point t_1, state delay
N, NW, A0, RU, UMAX = 8, 64, 0.05, 1e-4, 10.0           # modes, grid points, history amplitude, R_u, control bound
THETA, H = 15.0, 0.05

n = np.arange(1, N + 1); lam = (n * math.pi) ** 2
Ed = 1 + A_ * lam; om2 = C_ ** 2 * lam / Ed
w = (np.arange(NW) + 0.5) / NW
Phi = math.sqrt(2) * np.sin(np.outer(w, n * math.pi)); Wq = Phi.T / NW
m_n = Wq @ np.ones(NW); b_n = Wq @ np.exp(-((w - 0.5) / 0.1) ** 2)
phi_n = Wq @ (A0 * np.sin(math.pi * w))
tscale = math.sqrt(om2[0]) * 1.5 / (2 * math.pi)        # seconds per model time unit (T_1 = 1.5 s)

rec = np.loadtxt(os.path.join(ROOT, "data", "raw", "elcentro_NS.txt"))
tr, ar = rec[:, 0], rec[:, 1]; pga = np.abs(ar).max()
M = int(round(THETA / H)); t = np.arange(M + 1) * H
v1 = 4.0 / pga * np.interp(t * tscale, tr, ar, left=0.0, right=0.0)      # El Centro record in model units

# ------------------------------------------------------------------ ABM scheme (Diethelm-Ford-Freed), order RHO
mm = np.arange(M + 1, dtype=float)
Bw = (H ** RHO / math.gamma(RHO + 1)) * ((mm + 1) ** RHO - mm ** RHO)
Aw = (H ** RHO / math.gamma(RHO + 2)) * ((mm + 2) ** (RHO + 1) + mm ** (RHO + 1) - 2 * (mm + 1) ** (RHO + 1))
A0w = (H ** RHO / math.gamma(RHO + 2)) * (mm ** (RHO + 1) - (mm - RHO) * (mm + 1) ** RHO)
Ad = H ** RHO / math.gamma(RHO + 2)
dtau, i1 = int(round(TAU / H)), int(round(T1NL / H))

def rhs(y, ydel, u, v):
    return -om2 * y + (Wq @ (-CJ * np.tanh(Phi @ ydel)) + b_n * u - m_n * v) / Ed

def solve(mu, kappa):
    """Modal coefficients (M+1, N) of the state for the control mu (zero control history) and the record v1."""
    dk = int(round(kappa / H))
    u = np.concatenate([np.zeros(dk), mu[:M + 1 - dk]]) if dk > 0 else mu
    g = np.zeros(N)
    for _ in range(80):                                  # fixed-point iteration for g = c_g E^{-1} xi(t_1)
        y0 = phi_n + g
        Y = np.zeros((M + 1, N)); F = np.zeros((M + 1, N))
        Y[0] = y0; F[0] = rhs(y0, y0, u[0], v1[0])
        for k in range(M):
            kd = k + 1 - dtau; ydel = Y[kd] if kd >= 0 else y0
            pred = y0 + Bw[k::-1] @ F[:k + 1]
            hist = A0w[k] * F[0] + (Aw[k - 1::-1] @ F[1:k + 1] if k >= 1 else 0.0)
            Y[k + 1] = y0 + hist + Ad * rhs(pred, ydel, u[k + 1], v1[k + 1])
            F[k + 1] = rhs(Y[k + 1], ydel, u[k + 1], v1[k + 1])
        gnew = CG * Y[i1] / Ed
        if np.max(np.abs(gnew - g)) < 1e-14: break
        g = gnew
    return Y

cost = lambda Y, mu: H * np.sum(np.sum(Y ** 2, axis=1) + RU * mu ** 2)
nrm = np.linalg.norm
out = {}

# ------------------------------------------------------------------ 0. validation against the stored results
stored = json.load(open(os.path.join(ROOT, "results", "results_elcentro.json")))
ctrl = np.load(os.path.join(ROOT, "results", "elcentro_controls.npz"), allow_pickle=False)
mu0 = np.zeros(M + 1); Y0 = solve(mu0, 0.0)
J0, Jd = cost(Y0, mu0), cost(solve(ctrl["mu_direct"], 0.1), ctrl["mu_direct"])
out["validation"] = dict(J_uncontrolled=J0, J_uncontrolled_stored=stored["oc"]["J_uncontrolled"],
                         J_direct=Jd, J_direct_stored=stored["oc"]["J_direct"])
assert abs(J0 - stored["oc"]["J_uncontrolled"]) < 1e-8 and abs(Jd - stored["oc"]["J_direct"]) < 1e-8, "solver check failed"
print("validation", json.dumps(out["validation"], indent=1), flush=True)

# ------------------------------------------------------------------ 1. linearity of u -> xi^u - xi^0
def lin_dev(u, kappa=0.0):
    Z = solve(u, kappa) - Y0; Zh = solve(0.5 * u, kappa) - Y0
    return float(nrm(Z - 2 * Zh) / nrm(Z))

def random_inputs(nsamp, seed):                          # the generator of operator_surrogate_test.py
    rng = np.random.default_rng(seed); j = np.arange(M // 2 + 1); U = np.zeros((nsamp, M + 1))
    for i in range(nsamp):
        s = np.fft.irfft(np.fft.rfft(rng.standard_normal(M + 1)) * (1.0 + j) ** (-rng.uniform(0.0, 2.5)), M + 1)
        s = s + 0.3 * rng.standard_normal() * np.std(s)
        U[i] = rng.uniform(0.05, 1.0) * UMAX * s / np.abs(s).max()
    return U

dev = np.array([lin_dev(u) for u in random_inputs(100, 2)])              # seed 2 = the 100 test inputs
out["linearity"] = dict(measure="||Z(u) - 2 Z(u/2)|| / ||Z(u)||, Z(u) = xi^u - xi^0",
                        test_inputs=dict(n=100, max=float(dev.max()), median=float(np.median(dev))),
                        control_of_direct_method=lin_dev(ctrl["mu_direct"], 0.1))
print("linearity", json.dumps(out["linearity"], indent=1), flush=True)

# ------------------------------------------------------------------ 2. surrogate error at the computed controls
test = json.load(open(os.path.join(ROOT, "results", "operator_surrogate_test.json")))
sc = np.load(os.path.join(ROOT, "results", "operator_surrogate_controls.npz"), allow_pickle=False)
rows = {}
for kap in ("0.0", "0.1", "0.3"):
    Ys = solve(sc["mu_kappa_" + kap], float(kap)); r = test["delays"][kap]
    e_state = r["rel_L2_error_state_at_computed_control"]                # || prediction - Ys || / || Ys ||
    rows[kap] = dict(rel_L2_error_state=e_state,
                     rel_L2_error_control_part=e_state * float(nrm(Ys) / nrm(Ys - Y0)),
                     norm_control_part_over_state=float(nrm(Ys - Y0) / nrm(Ys)),
                     norm_uncontrolled_over_controlled=float(nrm(Y0) / nrm(Ys)),
                     predicted_cost_below_verified=1 - r["J_predicted"] / r["J_verified_ABM"])
out["computed_controls"] = dict(test_rel_L2_error_control_part=test["test_rel_L2_control_part"],
                                test_rel_L2_error_state=test["test_rel_L2_state"], delays=rows)
print("computed controls", json.dumps(out["computed_controls"], indent=1), flush=True)

json.dump(out, open(os.path.join(ROOT, "results", "surrogate_checks.json"), "w"), indent=2)
print("done")
