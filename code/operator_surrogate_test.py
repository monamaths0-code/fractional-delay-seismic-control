"""Feasibility test added in the second review round (Reviewer 2, comment 2), Section 6.9:
a neural operator (DeepONet) as a surrogate of the state equation inside the optimization loop.

Seismic example of Section 6 (El Centro record, Theta = 15).
1. Training data: ABM solutions for random admissible actuator inputs u(t) = mu(t - kappa).
2. DeepONet for the control-induced part of the state, Z(u) = Y(u) - Y(0)
   (linear branch network, because the control enters the state equation linearly; nonlinear trunk network in time).
3. Optimal control with the DeepONet in the loop for the three control delays of Table 7
   (same parameterization, optimizer and number of iterations as the direct method).
4. Verification of every computed control with the classical ABM solver.

Run after numerics_elcentro.py (about 7 minutes on a CPU).
Output: ../results/operator_surrogate_test.json, ../results/operator_surrogate_controls.npz
        and ../data/processed/table_operator_surrogate_elcentro.csv
"""
import csv, json, math, os, time
import numpy as np, torch

here = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(here, "..", "results")
src = open(os.path.join(here, "numerics_elcentro.py")).read()
__file__ = os.path.join(here, "numerics_elcentro.py")
exec(src[:src.index("v1 = torch.tensor(eq1)")])      # P2, Solver, sol2, eq1, ...
N_TRAIN, N_TEST, P_BASIS, WIDTH, NF = 1000, 100, 200, 128, 40
ITERS_TRAIN, BATCH = 8000, 250
out = dict(n_train=N_TRAIN, n_test=N_TEST, basis_functions=P_BASIS, training_iterations=ITERS_TRAIN)
M, N, h, umax, rho_u = sol2.M, P2["N"], P2["h"], P2["umax"], P2["rho_u"]
v1 = torch.tensor(eq1); mu0 = torch.zeros(M + 1)
P0 = dict(P2); P0["kappa"] = 0.0; sol0 = Solver(P0)      # solver without delay: its input is the actuator input u itself

# ------------------------------------------------------------------ 1. training data from the ABM solver
def random_inputs(nsamp, seed):
    """Random admissible inputs |u| <= umax: filtered white noise with a random spectral decay and a random amplitude."""
    rng = np.random.default_rng(seed); j = np.arange(M // 2 + 1); U = np.zeros((nsamp, M + 1))
    for i in range(nsamp):
        s = np.fft.irfft(np.fft.rfft(rng.standard_normal(M + 1)) * (1.0 + j) ** (-rng.uniform(0.0, 2.5)), M + 1)
        s = s + 0.3 * rng.standard_normal() * np.std(s)
        U[i] = rng.uniform(0.05, 1.0) * umax * s / np.abs(s).max()
    return U
t0 = time.time()
with torch.no_grad():
    Y0, g0 = sol0.solve(mu0, v1); J0 = float(sol0.cost(Y0, mu0))
    solve_many = lambda U: torch.stack([sol0.solve(torch.tensor(u), v1)[0] for u in U])
    U_tr, U_te = random_inputs(N_TRAIN, 1), random_inputs(N_TEST, 2)
    Y_tr, Y_te = solve_many(U_tr), solve_many(U_te)
t_data = time.time() - t0
out.update(J_uncontrolled=J0, time_training_data=t_data, abm_solves=N_TRAIN + N_TEST + 1)
print("data: %d ABM solves in %.1f s" % (N_TRAIN + N_TEST + 1, t_data), flush=True)

# ------------------------------------------------------------------ 2. DeepONet
X_tr, X_te = torch.tensor(U_tr) / umax, torch.tensor(U_te) / umax
Z_tr, Z_te = Y_tr - Y0, Y_te - Y0
zs = float(Z_tr.std())
class DeepONet(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.branch = torch.nn.Linear(M + 1, P_BASIS * N, bias=False)
        s.k = torch.arange(1, NF + 1).double() * math.pi
        s.trunk = torch.nn.Sequential(torch.nn.Linear(2 * NF + 1, WIDTH), torch.nn.Tanh(),
                                      torch.nn.Linear(WIDTH, WIDTH), torch.nn.Tanh(), torch.nn.Linear(WIDTH, P_BASIS))
        s.tt = torch.tensor(sol2.t).unsqueeze(1) / P2["Theta"]
    def basis(s):
        return s.trunk(torch.cat([s.tt, torch.sin(s.k * s.tt), torch.cos(s.k * s.tt)], 1))        # (M+1, P_BASIS)
    def forward(s, x, T=None):
        T = s.basis() if T is None else T
        B = s.branch(x).reshape(-1, N, P_BASIS)                                                      # (batch, N, P_BASIS)
        return zs * torch.einsum("bnp,kp->bkn", B, T)                                                # (batch, M+1, N)
torch.manual_seed(0)
net = DeepONet(); nparam = sum(p.numel() for p in net.parameters())
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[3500, 5500, 7000], gamma=0.3)
rng = np.random.default_rng(0); t0 = time.time(); hist = []
rel = lambda A, B: float(torch.linalg.norm(A - B) / torch.linalg.norm(B))
for it in range(ITERS_TRAIN):
    idx = torch.tensor(rng.choice(N_TRAIN, BATCH, replace=False))
    opt.zero_grad(); loss = torch.mean((net(X_tr[idx]) - Z_tr[idx]) ** 2) / zs ** 2; loss.backward(); opt.step(); sched.step()
    if it % 500 == 0 or it == ITERS_TRAIN - 1:
        with torch.no_grad(): e_te = rel(net(X_te), Z_te)
        hist.append((it, float(loss.detach()), e_te)); print(it, float(loss.detach()), "test error:", e_te, round(time.time() - t0, 1), flush=True)
t_train = time.time() - t0
with torch.no_grad():
    Zp_te = net(X_te)
    out.update(parameters=nparam, time_training=t_train,
               test_rel_L2_control_part=rel(Zp_te, Z_te), test_rel_L2_state=rel(Zp_te + Y0, Y_te),
               test_max_abs_error=float((Zp_te - Z_te).abs().max()), training_history=hist)
print("DeepONet: %d parameters, training %.1f s, test errors" % (nparam, t_train), out["test_rel_L2_control_part"], out["test_rel_L2_state"], flush=True)

# ------------------------------------------------------------------ 3./4. optimal control with the DeepONet in the loop
with torch.no_grad(): Tb = net.basis()
for q in net.parameters(): q.requires_grad_(False)
stored = json.load(open(os.path.join(here, "..", "results", "results_elcentro.json")))
ctrl = np.load(os.path.join(here, "..", "results", "elcentro_controls.npz"))
hist_direct = ctrl["hist_direct"]; Jbest = stored["oc"]["J_direct"]
def delayed(mu, dk):                                    # u(t_k) = mu(t_k - kappa), zero control history
    return torch.cat([torch.zeros(dk), mu[:M + 1 - dk]]) if dk > 0 else mu
rows = {}; controls = {}
for kap in [0.0, 0.1, 0.3]:
    pk = dict(P2); pk["kappa"] = kap; sk = Solver(pk); dk = sk.dkap
    def cost_surrogate(mu):
        Y = Y0 + net(delayed(mu, dk).unsqueeze(0) / umax, Tb)[0]
        return h * torch.sum(torch.sum(Y ** 2, dim=1) + rho_u * mu ** 2)
    z = torch.zeros(M + 1, requires_grad=True); opt_ = torch.optim.Adam([z], lr=5e-2); t0 = time.time()
    for it in range(500):                               # as in train_direct, with the DeepONet instead of the ABM solver
        opt_.zero_grad(); mu = umax * torch.tanh(z); Jc = cost_surrogate(mu); Jc.backward(); opt_.step()
    t_opt = time.time() - t0
    with torch.no_grad():
        mu_s = umax * torch.tanh(z); J_pred = float(cost_surrogate(mu_s))
        Y_s, g_s = sk.solve(mu_s, v1); J_true = float(sk.cost(Y_s, mu_s))                           # verification with ABM
        Yu, _ = sk.solve(mu0, v1); Ju = float(sk.cost(Yu, mu0))
        Zs = net(delayed(mu_s, dk).unsqueeze(0) / umax, Tb)[0]
    rows[str(kap)] = dict(time_500_iterations=t_opt, J_predicted=J_pred, J_verified_ABM=J_true, J_uncontrolled=Ju,
                          reduction_verified=1 - J_true / Ju, peak_verified=float((Y_s @ sk.Phi.T).abs().max()),
                          max_control=float(mu_s.abs().max()), rel_L2_error_state_at_computed_control=rel(Zs + Y0, Y_s),
                          J_nn_solver_paper=stored["delay"][str(kap)]["J"], ratio_to_nn_solver_paper=J_true / stored["delay"][str(kap)]["J"])
    controls[str(kap)] = mu_s
    print("kappa = %.1f: 500 iterations in %.2f s; J predicted %.6f, verified with ABM %.6f (%.2f%% reduction); paper (NN solver) %.6f"
          % (kap, t_opt, J_pred, J_true, 100 * (1 - J_true / Ju), stored["delay"][str(kap)]["J"]), flush=True)
out["delays"] = rows
t_sur_it = float(np.mean([r["time_500_iterations"] for r in rows.values()])) / 500

# ------------------------------------------------------------------ 5. reference: ABM-based loop on the same computer
first = lambda hist_, target: next((i + 1 for i, v in enumerate(hist_) if v <= target), None)
z2 = torch.zeros(M + 1, requires_grad=True); opt2 = torch.optim.Adam([z2], lr=5e-2); ts = []; hd = []
for it in range(60):
    t0 = time.time(); opt2.zero_grad(); mu = umax * torch.tanh(z2)
    Y, g = sol2.solve(mu, v1, iters=2); Jc = sol2.cost(Y, mu); Jc.backward(); opt2.step(); ts.append(time.time() - t0); hd.append(float(Jc.detach()))
t_abm_it = float(np.mean(ts[5:])); J01 = rows["0.1"]["J_verified_ABM"]
out.update(time_per_surrogate_iteration=t_sur_it, time_per_abm_iteration_this_computer=t_abm_it,
           speedup_per_iteration=t_abm_it / t_sur_it, J_direct_paper=Jbest, ratio_verified_to_direct_kappa01=J01 / Jbest,
           direct_iterations_to_reach_surrogate_cost=first(hist_direct, J01),
           direct_iterations_to_reach_1p01_best=first(hist_direct, 1.01 * Jbest),
           max_abs_diff_direct_history_first_60=float(np.max(np.abs(np.array(hd) - hist_direct[:60]))),
           offline_time=t_data + t_train, offline_cost_in_abm_iterations=(t_data + t_train) / t_abm_it)
out["break_even_problems"] = out["offline_cost_in_abm_iterations"] / out["direct_iterations_to_reach_surrogate_cost"]
# warm start: ABM-based iterations needed from the surrogate control (kappa = 0.1) to reach 1.01 x best cost
z3 = torch.atanh(torch.clamp(controls["0.1"] / umax, -1 + 1e-9, 1 - 1e-9)).clone().requires_grad_(True)
opt3 = torch.optim.Adam([z3], lr=5e-3); hw = []
for it in range(15):
    opt3.zero_grad(); mu = umax * torch.tanh(z3); Y, g = sol2.solve(mu, v1, iters=2); Jc = sol2.cost(Y, mu); Jc.backward(); opt3.step(); hw.append(float(Jc.detach()))
out.update(warm_start_cost_history=hw, warm_start_iterations_to_1p01_best=first(hw, 1.01 * Jbest))
np.savez(os.path.join(OUTDIR, "operator_surrogate_controls.npz"), t=sol2.t, **{"mu_kappa_" + k: v.numpy() for k, v in controls.items()})
json.dump(out, open(os.path.join(OUTDIR, "operator_surrogate_test.json"), "w"), indent=2)
with open(os.path.join(here, "..", "data", "processed", "table_operator_surrogate_elcentro.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kappa", "J_predicted_DeepONet", "J_verified_ABM", "reduction_verified", "peak_verified", "J_ABM_in_the_loop_Table7"])
    for k, r in rows.items():
        w.writerow([k, r["J_predicted"], r["J_verified_ABM"], r["reduction_verified"], r["peak_verified"], r["J_nn_solver_paper"]])
print(json.dumps({k: v for k, v in out.items() if k not in ("training_history",)}, indent=1))
