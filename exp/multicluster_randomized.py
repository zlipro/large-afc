"""Two-cluster experiment (Sec. VI-B, Fig. mc control results) with the randomized distributed controller.

Same setup as exp/multicluster_afc.py (Random-100, 2 clusters, 2/5/10/20 bridging nodes, leaders
[47, 40, 28, 29, 34] all in cluster A, gain 40, dt 0.01 -> Delta t = 0.4, 3000 steps, 100 random
initial configurations), but each follower draws one of its clusters uniformly at every step and
scales its input by C_i (Algorithm 1). This is src.control.multicluster_afc_distributed, vectorized
over runs; `check_reference` verifies the equivalence with identical random draws.

The deterministic mean dynamics (multicluster_afc_global) is run from the same initial configurations
for comparison. Two errors are recorded per step:
  * tracking error      ||Z - P||_F                       (as src.control.tracking_error)
  * equilibrium distance ||Pi_{range(Omega_ff)} (Z_f - P_f)||_F, the distance to the set of follower
    equilibria P_f + ker(Omega_ff). It equals the follower tracking error if Omega_ff > 0, and
    separates "converged to a flexed formation" from "not converged" when it is singular.

Usage:  PYTHONPATH=. python exp/multicluster_randomized.py [--runs 100] [--steps 3000]
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla
import yaml

CFG = yaml.safe_load(open("configs/multicluster_afc.yaml"))
OVERLAPS = CFG["experiment"]["overlaps"]
GAIN, DT = float(CFG["control"]["gain"]), float(CFG["control"]["dt"])
H_STEP = GAIN * DT                                     # Delta t = 0.4
LEADERS = [47, 40, 28, 29, 34]                         # as in exp/multicluster_afc.py
COLORS = list(CFG["line_colors"].values())
OUT = "results/mc_randomized"


def load(ov):
    # the 10 trial files per overlap are identical (same geometry and stress matrices), use trial 0
    d = np.load(f"results/stress_mats/mc-overlap-{ov}_000.npy", allow_pickle=True).item()
    P = d["nominal_config"].T                          # (N, D)
    N = P.shape[0]
    subs = [list(s) for s in d["subgraph_glb_idx"]]
    Hs = np.zeros((len(subs), N, N))
    for c, (idx, S) in enumerate(zip(subs, d["stress_mat_list"])):
        Hs[c][np.ix_(idx, idx)] = S
    clusters_of = [[c for c, s in enumerate(subs) if i in s] for i in range(N)]
    C = np.array([len(x) for x in clusters_of])
    tab = np.zeros((N, C.max()), int)
    for i, cl in enumerate(clusters_of):
        tab[i, :len(cl)] = cl
    return dict(P=P, N=N, D=P.shape[1], subs=subs, stress=d["stress_mat_list"], Hs=Hs, C=C, tab=tab,
                Om=Hs.sum(0), clusters_of=clusters_of)


# ----------------------------------------------------------------------------- dynamics
def step_random(Z, m, F, sel):
    """Z: (R, N, D); sel: (R, N) index into each node's cluster list. Leaders are handled by caller."""
    Y = np.matmul(m["Hs"][None], Z[:, None])           # (R, nc, N, D)
    cid = m["tab"][np.arange(m["N"])[None], sel]       # (R, N)
    U = np.take_along_axis(Y, cid[:, None, :, None], axis=1)[:, 0] * m["C"][None, :, None]
    Z = Z.copy()
    Z[:, F] -= H_STEP * U[:, F]
    return Z


def step_mean(Z, m, F):
    Z = Z.copy()
    Z[:, F] -= H_STEP * np.matmul(m["Om"][None], Z)[:, F]
    return Z


def simulate(m, Z0, steps, rng, mode):
    N, P = m["N"], m["P"]
    L = np.array(LEADERS); F = np.setdiff1d(np.arange(N), L)
    Off = m["Om"][np.ix_(F, F)]
    ev, V = np.linalg.eigh(Off)
    Vr = V[:, ev > 1e-8 * ev[-1]]                      # range(Omega_ff)
    Z = Z0.copy()
    trk = np.zeros((len(Z0), steps + 1)); eq = np.zeros_like(trk)

    def record(k, Z):
        E = Z - P[None]
        trk[:, k] = np.linalg.norm(E, axis=(1, 2))
        EF = E[:, F]
        eq[:, k] = np.linalg.norm(np.einsum("fk,rfd->rkd", Vr, EF), axis=(1, 2))

    record(0, Z)
    for k in range(steps):
        if mode == "random":
            sel = np.floor(rng.random((len(Z), N)) * m["C"][None]).astype(int)
            Z = step_random(Z, m, F, sel)
        else:
            Z = step_mean(Z, m, F)
        Z[:, L] = P[L]                                 # leaders fixed at target (as both src controllers)
        record(k + 1, Z)
    return trk, eq


# ----------------------------------------------------------------------------- spectral quantities
def spectra(m):
    N, D, Om, C = m["N"], m["D"], m["Om"], m["C"]
    L = np.array(LEADERS); F = np.setdiff1d(np.arange(N), L)
    # E[H^T H] = sum_i sum_{c ni i} C_i r_ci r_ci^T,  r_ci = row i of embedded Omega_c
    def EHH(rows, cols):
        E = np.zeros((len(cols), len(cols)))
        for i in rows:
            for c in m["clusters_of"][i]:
                r = m["Hs"][c][i, cols]
                E += C[i] * np.outer(r, r)
        return E

    def gen_g(E, M):
        ev, V = np.linalg.eigh(M)
        R = V[:, ev > 1e-8 * ev[-1]]
        return sla.eigh(R.T @ E @ R, R.T @ M @ R, eigvals_only=True)[-1], R

    ev = np.linalg.eigvalsh(Om)
    g, _ = gen_g(EHH(range(N), np.arange(N)), Om)
    Off = Om[np.ix_(F, F)]
    Eff = EHH(F, F)
    gf, Rf = gen_g(Eff, Off)
    M = np.eye(len(F)) - 2 * H_STEP * Off + H_STEP ** 2 * Eff
    rho_ms = np.linalg.eigvalsh(Rf.T @ M @ Rf)[-1]     # per-step factor of E||e||^2 on range(Omega_ff)
    evf = np.linalg.eigvalsh(Off)
    return dict(lam_D2=ev[D + 1], lam_max=ev[-1], lam_ff=evf[0], n_null_ff=int((evf < 1e-8 * evf[-1]).sum()),
                g=g, two_over_g=2 / g, g_f=gf, two_over_gf=2 / gf, rho_ms=rho_ms,
                rho_mean=max(abs(1 - H_STEP * evf[evf > 1e-8 * evf[-1]][[0, -1]])))


# ----------------------------------------------------------------------------- equivalence checks
def check_reference(m, n_steps=20):
    from src.control import multicluster_afc_distributed, multicluster_afc_global
    N, P = m["N"], m["P"]
    L = np.array(LEADERS); F = np.setdiff1d(np.arange(N), L)
    Z0 = 5 * np.random.default_rng(123).random((N, m["D"]))
    np.random.seed(7)
    ref = multicluster_afc_distributed(P.T.copy(), m["subs"], LEADERS, m["stress"], max_itr=n_steps,
                                       dt=DT, gain=GAIN, init_config=Z0.T.copy())
    np.random.seed(7)
    Z = Z0[None].copy()
    for _ in range(n_steps):
        sel = np.zeros((1, N), int)
        for i in F:                                    # Agent.step draws only for followers, in index order
            sel[0, i] = np.random.randint(m["C"][i])
        Z = step_random(Z, m, F, sel); Z[:, L] = P[L]
    e_rand = np.abs(Z[0] - ref[:, :, -1].T).max() / np.abs(Z).max()
    refg = multicluster_afc_global(P.T.copy(), m["subs"], LEADERS, m["stress"], init_config=Z0.T.copy(),
                                   max_itr=n_steps, dt=DT, gain=GAIN)
    Z = Z0[None].copy()
    for _ in range(n_steps):
        Z = step_mean(Z, m, F); Z[:, L] = P[L]
    e_mean = np.abs(Z[0] - refg[:, :, -1].T).max() / np.abs(Z).max()
    return e_rand, e_mean


# ----------------------------------------------------------------------------- plotting
def band(ax, t, X, color, ls="-", lw=1.5, fill=True, label=None):
    ax.plot(t, X.mean(0), color=color, ls=ls, lw=lw, label=label)
    if fill:
        lo, hi = np.percentile(X, [5, 95], axis=0)
        ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)


def plot(res, steps, path):
    t = np.arange(steps + 1) * DT                      # same time axis as exp/multicluster_afc.py
    fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    ax = axs[0]
    for ov, col in zip(OVERLAPS, COLORS):
        band(ax, t, res[ov]["random"][0], col, label=f"{ov} bridges")
        ax.plot(t, res[ov]["mean"][0].mean(0), color="k", ls=":", lw=1.0)
    ax.plot([], [], color="k", ls=":", lw=1.0, label="mean dynamics")
    ax.set_title("(a) tracking error, randomized vs mean dynamics", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    for ov, col in zip(OVERLAPS, COLORS):
        band(ax, t, res[ov]["random"][1], col)
        ax.plot(t, res[ov]["mean"][1].mean(0), color="k", ls=":", lw=1.0)
    band(ax, t, res[OVERLAPS[0]]["random"][0], COLORS[0], ls="--")
    ax.plot(t, res[OVERLAPS[0]]["mean"][0].mean(0), color="k", ls=":", lw=1.0)
    ax.annotate("2 bridges: tracking error", xy=(t[-1] * 0.55, res[OVERLAPS[0]]["random"][0][:, -1].mean()),
                xytext=(0, 6), textcoords="offset points", fontsize=7, color="#333")
    ax.annotate("2 bridges: distance to equilibria", xy=(t[-1] * 0.45, 1.5e-1), fontsize=7, color="#333")
    ax.set_title("(b) distance to the follower equilibrium set", fontsize=9)
    for ax in axs:
        ax.set_yscale("log"); ax.set_xlabel("t = k dt"); ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axs[0].set_ylabel("error (mean, 5-95% band)")
    fig.tight_layout()
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--steps", type=int, default=CFG["control"]["max_itr"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    lines = [f"Delta t = gain*dt = {H_STEP}, runs = {a.runs}, steps = {a.steps}, leaders = {LEADERS}"]
    res = {}
    for ov in OVERLAPS:
        m = load(ov)
        e_rand, e_mean = check_reference(m)
        sp = spectra(m)
        rng = np.random.default_rng(a.seed)
        Z0 = 5 * rng.random((a.runs, m["N"], m["D"]))  # shared initial configurations
        t0 = time.time()
        res[ov] = {"random": simulate(m, Z0, a.steps, rng, "random"),
                   "mean": simulate(m, Z0, a.steps, rng, "mean")}
        np.savez(f"{OUT}/errors_ov{ov}.npz", trk_random=res[ov]["random"][0], eq_random=res[ov]["random"][1],
                 trk_mean=res[ov]["mean"][0], eq_mean=res[ov]["mean"][1])
        tr, tm = res[ov]["random"][0][:, -1], res[ov]["mean"][0][:, -1]
        er = res[ov]["random"][1][:, -1]
        lines.append(
            f"bridges={ov:2d}  ref-check rand {e_rand:.1e} mean {e_mean:.1e} | "
            f"lam_D2={sp['lam_D2']:.3e} lam_max={sp['lam_max']:.3f} lam_min(Om_ff)={sp['lam_ff']:.3e} "
            f"null(Om_ff)={sp['n_null_ff']} | 2/g={sp['two_over_g']:.3f} 2/g_f={sp['two_over_gf']:.3f} "
            f"rho_ms={sp['rho_ms']:.5f} rho_mean={sp['rho_mean']:.5f} | final trk rand mean {tr.mean():.2e} "
            f"[{tr.min():.1e},{tr.max():.1e}] det mean {tm.mean():.2e} | final eq-dist rand {er.mean():.2e} "
            f"| {time.time() - t0:.0f}s")
        print(lines[-1], flush=True)
    plot(res, a.steps, f"{OUT}/two_cluster_randomized")
    open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
