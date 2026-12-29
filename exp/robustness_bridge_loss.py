"""Robustness test: progressive loss of bridging agents in a two-cluster Random-100 formation.

Randomized distributed AFC (each agent picks one of its active clusters uniformly at random at every
step and scales its input by C_i, exactly as src/control.py::Agent.step), Delta t = gain*dt = 0.4.

Phases (overlap-10 stress set results/stress_mats/mc-overlap-10_000.npy, alpha=1.5, beta=1, gamma=0.1):
  0  10 bridges                     nominal
  1  5 bridges commit to cluster A  they leave B: every B-edge incident to them is removed in both
                                    directions (the B-only agents drop their terms to them); they use A
                                    only (C_i = 1, compensation 1)
  2  3 more bridges commit to B     same, mirrored (they leave A); 2 bridges left < D+1 = 3
  3  last 2 bridges leave           all neighbours drop their terms to them; they freeze and are
                                    excluded from the errors and the eigen-analysis

Removing a relative term z_i - z_j from agent i's input means zeroing omega_ij and adding it back on
the diagonal (rows keep summing to zero, i.e. translation invariance is kept, stress equilibrium is not).

Metrics: formation error = distance to the nearest affine image of the target,
min_{A,b} ||Z - (A P + b 1^T)||_F, over all active agents (ensemble error) and per current cluster
(cluster A / B error); eigenvalues of the mean matrix E[H] per phase and the Theorem's g, 2/g.

Usage:  PYTHONPATH=. python exp/robustness_bridge_loss.py [--runs 10] [--steps 1000] [--replot]
        --replot redraws the error figures from the saved *_errors.npy without simulating.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla

DATA = "results/stress_mats/mc-overlap-10_000.npy"
OUT = "results/robustness"
GAIN, DT = 40.0, 0.01                      # Delta t = 0.4, as in configs/multicluster_afc.yaml
LEADERS = [47, 40, 28, 29, 34]             # the VI-B leader set (leader variant only)
COL = {"global": "#333333", "A": "#257de0", "B": "#f47230"}
LS = {"global": "-", "A": "--", "B": ":"}


# ----------------------------------------------------------------------------- phase construction
def embed(Oc, idx, N):
    H = np.zeros((N, N))
    H[np.ix_(idx, idx)] = Oc
    return H


def drop_edges(H, i, js):
    """Remove the relative terms between node i and nodes js in both rows (diagonal compensated)."""
    for j in js:
        if j == i:
            continue
        for a, b in ((i, j), (j, i)):
            H[a, a] += H[a, b]
            H[a, b] = 0.0


def build_phases(stress_list, subs, N, seed=0):
    A, B = map(list, subs)
    bridges = sorted(set(A) & set(B))
    rng = np.random.default_rng(seed)
    order = list(rng.permutation([b for b in bridges if b != 47]))
    order = [47] + order                   # leader 47 (a bridge) commits to A first, so it never "leaves"
    to_A, to_B, leave = order[:5], order[5:8], order[8:]

    H = [embed(stress_list[0], A, N), embed(stress_list[1], B, N)]
    member = [set(A), set(B)]
    active = np.ones(N, bool)
    phases = [dict(name="0: 10 bridges", H=[h.copy() for h in H], member=[set(m) for m in member],
                   active=active.copy())]

    def commit(nodes, keep):
        lose = 1 - keep
        for i in nodes:
            drop_edges(H[lose], i, list(member[lose]))
            H[lose][i, :] = 0.0; H[lose][:, i] = 0.0
            member[lose].discard(i)

    commit(to_A, 0)
    phases.append(dict(name="1: 5 commit to A", H=[h.copy() for h in H], member=[set(m) for m in member],
                       active=active.copy()))
    commit(to_B, 1)
    phases.append(dict(name="2: 3 commit to B", H=[h.copy() for h in H], member=[set(m) for m in member],
                       active=active.copy()))
    for i in leave:
        for c in range(2):
            if i in member[c]:
                drop_edges(H[c], i, list(member[c]))
                H[c][i, :] = 0.0; H[c][:, i] = 0.0
                member[c].discard(i)
        active[i] = False
    phases.append(dict(name="3: last 2 leave", H=[h.copy() for h in H], member=[set(m) for m in member],
                       active=active.copy()))
    for ph in phases:
        ph["C"] = np.array([sum(i in m for m in ph["member"]) for i in range(N)])
        ph["clusters_of"] = [[c for c in range(2) if i in ph["member"][c]] for i in range(N)]
    return phases, dict(bridges=bridges, to_A=to_A, to_B=to_B, leave=leave)


# ----------------------------------------------------------------------------- dynamics
def step(Z, ph, rng, frozen, sel=None):
    """One randomized distributed step. Z: (N, D). Agent i picks cluster c uniformly among its active
    clusters and moves by -Dt * C_i * (H_c Z)_i (identical to Agent.step with gain compensation)."""
    N = Z.shape[0]
    Y = [h @ Z for h in ph["H"]]
    C = ph["C"]
    if sel is None:
        k = np.floor(rng.random(N) * np.maximum(C, 1)).astype(int)
    else:
        k = sel
    U = np.zeros_like(Z)
    for i in range(N):
        if frozen[i] or C[i] == 0:
            continue
        c = ph["clusters_of"][i][k[i]]
        U[i] = C[i] * Y[c][i]
    return Z - GAIN * DT * U


def affine_residual(Z, P, idx):
    """min_{A,b} ||Z_idx - (P_idx A + 1 b^T)||_F   (rows = agents)."""
    idx = np.asarray(sorted(idx))
    X = np.hstack([P[idx], np.ones((len(idx), 1))])
    coef, *_ = np.linalg.lstsq(X, Z[idx], rcond=None)
    return np.linalg.norm(Z[idx] - X @ coef)


def simulate(phases, P, steps, seed, leaders=()):
    rng = np.random.default_rng(seed)
    N, D = P.shape
    Z = 5 * rng.random((N, D))
    Z[list(leaders)] = P[list(leaders)]
    err = {k: [] for k in ("global", "A", "B")}
    snaps = []
    for ph in phases:
        frozen = ~ph["active"].copy()
        frozen[list(leaders)] = True
        act = np.flatnonzero(ph["active"])
        for _ in range(steps):
            Z = step(Z, ph, rng, frozen)
            err["global"].append(affine_residual(Z, P, act))
            for c, key in enumerate("AB"):
                err[key].append(affine_residual(Z, P, ph["member"][c] & set(act)))
        snaps.append(Z.copy())
    return {k: np.array(v) for k, v in err.items()}, snaps


# ----------------------------------------------------------------------------- spectral analysis
def mean_matrices(ph, N):
    M = np.zeros((N, N)); EHH = np.zeros((N, N))
    for i in range(N):
        for c in ph["clusters_of"][i]:
            r = ph["H"][c][i]
            M[i] += r                                   # (1/C_i) * C_i * r
            EHH += ph["C"][i] * np.outer(r, r)
    return M, EHH


def spectral_row(ph, N, D, leaders=()):
    M, EHH = mean_matrices(ph, N)
    keep = np.flatnonzero(ph["active"] & ~np.isin(np.arange(N), list(leaders)))
    if not leaders:
        keep = np.flatnonzero(ph["active"])
    Mk, Ek = M[np.ix_(keep, keep)], EHH[np.ix_(keep, keep)]
    asym = np.abs(Mk - Mk.T).max()
    ev, V = np.linalg.eigh(0.5 * (Mk + Mk.T))
    lmax = ev[-1]; tol = 1e-8 * lmax
    nz = int((np.abs(ev) < tol).sum())
    row = dict(phase=ph["name"], n=len(keep), asym=asym, lmin=ev[0], lmax=lmax, n_zero=nz,
               lam_D2=ev[D + 1] if not leaders else ev[0], n_neg=int((ev < -tol).sum()))
    if ev[0] >= -tol:
        R = V[:, ev > tol]
        g = sla.eigh(R.T @ Ek @ R, R.T @ (0.5 * (Mk + Mk.T)) @ R, eigvals_only=True)[-1]
        row.update(g=g, two_over_g=2 / g, dt_ok=GAIN * DT < 2 / g)
    else:
        row.update(g=np.nan, two_over_g=np.nan, dt_ok=None)
    return row


# ----------------------------------------------------------------------------- equivalence check
def check_against_reference(stress_list, subs, P, n_steps=30):
    """Our vectorized step vs src.control.multicluster_afc_distributed (same RNG draw order)."""
    from src.control import multicluster_afc_distributed
    N, D = P.shape
    Z0 = 5 * np.random.default_rng(123).random((D, N))
    np.random.seed(7)
    ref = multicluster_afc_distributed(P.T.copy(), [list(s) for s in subs], [], stress_list,
                                       max_itr=n_steps, dt=DT, gain=GAIN, init_config=Z0.copy())
    phases, _ = build_phases(stress_list, subs, N)
    ph = phases[0]
    np.random.seed(7)
    Z = Z0.T.copy()
    for _ in range(n_steps):
        sel = np.array([np.random.randint(len(ph["clusters_of"][i])) for i in range(N)])
        Z = step(Z, ph, None, np.zeros(N, bool), sel=sel)
    return np.abs(Z - ref[:, :, -1].T).max() / np.abs(Z).max()


# ----------------------------------------------------------------------------- plots
def plot_errors(all_err, steps, names, path, title):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    t = np.arange(1, all_err[0]["global"].shape[0] + 1)
    for key, lab in (("global", "ensemble error"), ("A", "cluster A error"), ("B", "cluster B error")):
        E = np.array([e[key] for e in all_err])
        med = np.median(E, 0)
        ax.fill_between(t, E.min(0), E.max(0), color=COL[key], alpha=0.15, lw=0)
        ax.plot(t, med, color=COL[key], ls=LS[key], lw=2, label=lab)
    for p in range(1, len(names)):
        ax.axvline(p * steps, color="#999999", lw=0.8)
    for p, nm in enumerate(names):
        ax.text((p + 0.5) * steps, 1.02, "Phase " + nm, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8.5, color="#444444")
    ax.set_yscale("log")
    ax.set_xlim(0, len(names) * steps)
    ax.set_xlabel("step k  (Δt = 0.4)")
    ax.set_ylabel("formation error")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.6)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


def plot_snapshots(snaps, phases, info, P, path, leaders=()):
    fig, axes = plt.subplots(1, len(snaps), figsize=(3.0 * len(snaps), 3.0))
    for ax, Z, ph in zip(axes, snaps, phases):
        act = ph["active"]
        Aonly = [i for i in ph["member"][0] - ph["member"][1] if act[i]]
        Bonly = [i for i in ph["member"][1] - ph["member"][0] if act[i]]
        both = [i for i in ph["member"][0] & ph["member"][1] if act[i]]
        ax.scatter(*Z[Aonly].T, s=10, color=COL["A"], label="A")
        ax.scatter(*Z[Bonly].T, s=10, color=COL["B"], label="B")
        ax.scatter(*Z[both].T, s=40, marker="X", color="#333333", label="bridge")
        gone = np.flatnonzero(~act)
        if len(gone):
            ax.scatter(*Z[gone].T, s=40, marker="x", color="#999999", label="left")
        if leaders:
            ax.scatter(*Z[list(leaders)].T, s=70, facecolors="none", edgecolors="k", lw=1, label="leader")
        ax.set_title(ph["name"], fontsize=9)
        ax.set_aspect("equal", "datalim"); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def error_title(variant, runs):
    return (f"Random-100, 2 clusters, randomized distributed AFC, {variant} "
            f"(median and range of {runs} runs)")


def replot():
    d = np.load(DATA, allow_pickle=True).item()
    phases, _ = build_phases(d["stress_mat_list"], [list(s) for s in d["subgraph_glb_idx"]],
                             d["nominal_config"].shape[1])
    names = [ph["name"] for ph in phases]
    for variant in ("leaderless", "leaders"):
        r = np.load(f"{OUT}/bridge_loss_{variant}_errors.npy", allow_pickle=True).item()
        plot_errors(r["err"], r["steps"], names, f"{OUT}/bridge_loss_{variant}",
                    error_title(variant, len(r["err"])))
        print(f"wrote {OUT}/bridge_loss_{variant}.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--replot", action="store_true", help="redraw error figures from saved data")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.replot:
        return replot()

    d = np.load(DATA, allow_pickle=True).item()
    P = d["nominal_config"].T                   # (N, D)
    subs = [list(s) for s in d["subgraph_glb_idx"]]
    S = d["stress_mat_list"]
    N, D = P.shape

    rel = check_against_reference(S, subs, P)
    print(f"vectorized step vs src.control.multicluster_afc_distributed (30 steps, same draws): rel diff {rel:.1e}")

    phases, info = build_phases(S, subs, N)
    print(f"bridges {info['bridges']}\n  commit to A (phase 1): {info['to_A']}\n  commit to B (phase 2): "
          f"{info['to_B']}\n  leave (phase 3): {info['leave']}")

    lines = []
    for variant, leaders in (("leaderless", ()), ("leaders", tuple(LEADERS))):
        rows = [spectral_row(ph, N, D, leaders) for ph in phases]
        hdr = (f"\n[{variant}] mean matrix E[H] per phase"
               + (" (all active agents)" if not leaders else " (follower block, leaders grounded)"))
        print(hdr); lines.append(hdr)
        h2 = (f"{'phase':<18}{'n':>4}{'|M-M^T|':>9}{'lam_min':>11}{'#neg':>5}{'#zero':>6}"
              f"{'lam_D+2' if not leaders else 'lam_1(ff)':>11}{'lam_max':>9}{'g':>8}{'2/g':>8}  Dt<2/g")
        print(h2); lines.append(h2)
        for r in rows:
            s = (f"{r['phase']:<18}{r['n']:>4}{r['asym']:>9.0e}{r['lmin']:>11.2e}{r['n_neg']:>5}{r['n_zero']:>6}"
                 f"{r['lam_D2']:>11.2e}{r['lmax']:>9.3f}{r['g']:>8.3f}{r['two_over_g']:>8.3f}  {r['dt_ok']}")
            print(s); lines.append(s)

        all_err, snaps0 = [], None
        for run in range(args.runs):
            err, snaps = simulate(phases, P, args.steps, seed=1000 + run, leaders=leaders)
            all_err.append(err)
            if run == 0:
                snaps0 = snaps
        names = [ph["name"] for ph in phases]
        plot_errors(all_err, args.steps, names, f"{OUT}/bridge_loss_{variant}",
                    error_title(variant, args.runs))
        plot_snapshots(snaps0, phases, info, P, f"{OUT}/bridge_loss_{variant}_snapshots", leaders)

        h3 = f"[{variant}] formation error at the end of each phase: median [min, max] over {args.runs} runs"
        print(h3); lines.append(h3)
        for p, nm in enumerate(names):
            k = (p + 1) * args.steps - 1
            parts = []
            for key in ("ensemble", "A", "B"):
                v = np.array([e["global" if key == "ensemble" else key][k] for e in all_err])
                parts.append(f"{key}={np.median(v):.2e} [{v.min():.1e},{v.max():.1e}]")
            s = f"  {nm:<18}" + "  ".join(parts)
            print(s); lines.append(s)
        np.save(f"{OUT}/bridge_loss_{variant}_errors.npy", dict(err=all_err, rows=rows, info=info,
                                                                   steps=args.steps), allow_pickle=True)
    with open(f"{OUT}/summary.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
