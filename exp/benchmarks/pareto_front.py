"""
Sparsity / convergence trade-off benchmark: edge count vs lambda_{D+2}/lambda_max (lambda_max normalised to 1).

Methods (all configured in configs/benchmarks/pareto.yaml):
  ours, gamma sweep : P2 at fixed alpha (default 0.5, plus a few smaller alphas), gamma swept
  ours, alpha sweep : P2 at fixed gamma, alpha swept from 0.5 up to ~alpha_sat
  Wang 2025         : ADMM Alg. 2 (prescribed mu) and Alg. 3, kappa swept, uniform edge costs, tight tolerance
  Xiao 2022         : MISDP (cutting planes), beta swept, uniform edge cost; only for small N
  Yang 2019, Li 2026: one point each

Usage (repo root):
  python exp/benchmarks/pareto_front.py bench --config configs/benchmarks/pareto.yaml [--cases random-8] [--seeds 0-49]
                                              [--jobs 8] [--force]
  python exp/benchmarks/pareto_front.py plot  --config configs/benchmarks/pareto.yaml
One CSV per (case, seed) is written to <output_dir>/pareto_<case>_s<seed>.csv. Seeds whose CSV exists are skipped
unless --force; a CSV is written as .part and renamed only when the seed completes.
Long-run protection (config `limits`): every MOSEK solve has a time limit, every Wang run has wang.max_time, and with
--jobs each (case, seed) runs in its own process that is killed after limits.seed_timeout seconds.
"""
import os, sys, time, argparse, csv
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import warnings
warnings.filterwarnings("ignore", message=".*Argument sub[ij] in putaijlist64.*")
import numpy as np
import yaml

FIELDS = ["config", "N", "D", "seed", "method", "param_name", "param", "edges", "lam_ratio", "cond", "resid",
          "min_eig", "valid", "runtime", "solver", "status"]


def metrics(Om, P, tol=1e-5):
    """Identical metrics for every method; Omega normalised to lambda_max = 1."""
    from src.utils.utils import detect_num_edges
    D, N = P.shape
    if Om is None or not np.all(np.isfinite(Om)):
        return None
    Om = 0.5 * (Om + Om.T)
    ev = np.linalg.eigvalsh(Om)
    if ev[-1] <= 0:
        return None
    On, evn = Om / ev[-1], ev / ev[-1]
    Pbar = np.vstack([P, np.ones((1, N))])
    resid = float(np.abs(On @ Pbar.T).max())
    lam = float(evn[D + 1])
    return dict(edges=detect_num_edges(On, tol), lam_ratio=lam, cond=(1 / lam) if lam > 0 else float("inf"),
                resid=resid, min_eig=float(evn[0]),
                valid=bool(resid <= 1e-6 and evn[0] >= -1e-8 and lam > 0))


def parse_seeds(spec):
    """'0-49' / '3,5,7-9' / list / int -> sorted list of ints."""
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, (list, tuple)):
        return sorted({int(x) for x in spec})
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-"); out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def case_seeds(case):
    return parse_seeds(case["seeds"]) if "seeds" in case else list(range(int(case["n_seeds"])))


# ----------------------------------------------------------------------------------------------- bench
def run_case(case, seed, cfg, out_dir, only=None):
    import cvxpy as cp
    import src.utils.geometry as geometry
    from src import stress
    from src.sota import yang2019, li2026, xiao2022
    from src.sota.wang2025 import wang2025_admm
    from src.hparam_thresholds import compute_thresholds

    name, N = case["name"], int(case["num_nodes"])
    np.random.seed(seed)                                          # same convention as benchmark.run_case
    P = geometry.random_config(N, playground_size=float(case["radius"]))
    D = P.shape[0]
    path = os.path.join(out_dir, f"pareto_{name}_s{seed}.csv")
    lim = cfg.get("limits", {})
    mosek_params = {"MSK_DPAR_OPTIMIZER_MAX_TIME": float(lim.get("solve_time", 900))}
    if lim.get("mosek_threads"):
        mosek_params["MSK_IPAR_NUM_THREADS"] = int(lim["mosek_threads"])
    sdp_kwargs = dict(solver="MOSEK", mosek_params=mosek_params)
    done = set()   # (method, param) rows already in the CSV; only used in fill-in mode (only = "wang" / "ours_gs")
    if only and os.path.exists(path):
        done = {(r["method"], float(r["param"])) for r in csv.DictReader(open(path)) if r["method"].startswith(only)}
        fh = open(path, "a", newline="")
        wr = csv.DictWriter(fh, FIELDS)
    else:
        fh = open(path + ".part", "w", newline="")          # renamed to path once the seed completes
        wr = csv.DictWriter(fh, FIELDS); wr.writeheader()

    def emit(method, pname, pval, Om, t, solver, status="ok"):
        m = metrics(Om, P) or dict(edges=None, lam_ratio=None, cond=None, resid=None, min_eig=None, valid=False)
        wr.writerow(dict(config=name, N=N, D=D, seed=seed, method=method, param_name=pname, param=pval,
                         runtime=round(t, 4), solver=solver, status=status, **m))
        fh.flush()
        lam = "None" if m["lam_ratio"] is None else f"{m['lam_ratio']:.4f}"
        print(f"[{name} s{seed}] {method:14s} {pname}={pval!s:8s} edges={m['edges']!s:6s} lam={lam:8s} "
              f"valid={m['valid']} t={t:.2f}s {status}", flush=True)

    ours = cfg["ours"]
    beta = float(ours.get("beta", 1.0))
    if only == "wang":                                   # fill-in mode: skip everything except missing Wang kappas
        ours, cfg = {}, {"wang": cfg.get("wang", {})}
    elif only == "ours_gs":                              # fill-in mode: only missing gamma-sweep points
        ours, cfg = {"beta": beta, "gamma_sweep": ours.get("gamma_sweep")}, {}

    # thresholds (alpha_c, alpha_bar, alpha_sat) -- also caps the alpha sweep
    th = None
    if not only and (ours.get("alpha_sweep", {}).get("cap_at_alpha_sat", True) or ours.get("thresholds", True)):
        t0 = time.perf_counter()
        try:
            th, st = compute_thresholds(P, mosek_params=mosek_params), "ok"
        except Exception as e:                           # e.g. time limit: alpha sweep is then not capped
            th, st = None, f"error: {str(e)[:80]}"
        tt = time.perf_counter() - t0
        for k in ("alpha_c", "alpha_bar", "alpha_sat"):
            wr.writerow(dict(config=name, N=N, D=D, seed=seed, method="threshold", param_name=k,
                             param=th[k] if th else None, runtime=round(tt, 4), solver="MOSEK", status=st))
        fh.flush()

    # analytical baselines
    bl = cfg.get("baselines", {})
    for key, fn in (("yang2019", yang2019.sparse_nullspace_recon), ("li2026", li2026.vertex_additions)):
        if bl.get(key):
            t0 = time.perf_counter()
            try:
                Om, st = fn(P), "ok"
            except Exception as e:
                Om, st = None, f"error: {str(e)[:80]}"
            emit(key, "-", "-", Om, time.perf_counter() - t0, "-", st)

    # Xiao 2022 MISDP (small N only)
    xc = cfg.get("xiao", {})
    if xc.get("enabled") and N <= int(xc.get("max_nodes", 8)) and seed < int(xc.get("max_seed", 10 ** 9)):
        for b in xc["betas"]:
            t0 = time.perf_counter()
            try:
                Om = xiao2022.misdp_cutting_plane(P, solver=cp.MOSEK, mu=float(xc.get("mu", 0.1)), beta=float(b),
                                                  uniform_cost=bool(xc.get("uniform_cost", True)),
                                                  mio_gap=float(xc.get("mio_gap", 0.01)),
                                                  time_limit=float(xc.get("time_limit", 30)),
                                                  max_iter=int(xc.get("max_iter", 60)))
                st = "ok"
            except Exception as e:
                Om, st = None, f"error: {str(e)[:80]}"
            emit("xiao2022", "beta", b, Om, time.perf_counter() - t0, "MISDP (MOSEK)", st)

    # Wang 2025 ADMM
    wc = cfg.get("wang", {})
    if wc.get("enabled"):
        eps = float(wc.get("eps", 1e-8))
        cmax = 1.0 if wc.get("uniform_costs", True) else float(wc.get("c_max", 2.0))
        for alg in wc.get("algorithms", [2, 3]):
            for kp in wc["kappas"]:
                if (f"wang_alg{alg}", float(kp)) in done:
                    continue
                t0 = time.perf_counter()
                Om, info = wang2025_admm(P, prescribed=(int(alg) == 2), kappa=float(kp), mu=float(wc.get("mu", 1.0)),
                                         c_min=1.0, c_max=cmax, eps_pri=eps, eps_dual=eps,
                                         max_iter=int(wc.get("max_iter", 10 ** 6)),
                                         max_time=float(wc.get("max_time", 900)), return_info=True)
                emit(f"wang_alg{alg}", "kappa", kp, Om, time.perf_counter() - t0, f"ADMM(eps={eps:g})",
                     "converged" if info["converged"] else f"not converged ({info['iterations']} it)")

    # ours: gamma sweep(s) at fixed alpha
    gs = ours.get("gamma_sweep")
    if gs:
        for a in gs["alphas"]:
            tag = "ours_gs" if float(a) == 0.5 else f"ours_gs_a{float(a):g}"
            for g in gs["gammas"]:
                if (tag, float(g)) in done:
                    continue
                t0 = time.perf_counter()
                if float(g) >= beta:
                    # gamma = beta: Omega + beta UU^T >= beta I and Omega <= beta I leave the single feasible point
                    # Omega = beta (I - UU^T) = beta QQ^T (complete graph, ratio 1) for every alpha; no SDP needed.
                    U = np.linalg.qr(np.vstack([P, np.ones((1, N))]).T)[0]
                    Om = beta * (np.eye(N) - U @ U.T)
                    emit(tag, "gamma", g, Om, time.perf_counter() - t0, "closed form", "beta*QQ^T")
                    continue
                try:
                    Om, prob, _ = stress._solve_stress_sdp(P, dict(alpha=float(a), beta=beta, gamma=float(g)),
                                                           solve_kwargs=sdp_kwargs)
                    st = prob.status
                except Exception as e:
                    Om, st = None, f"error: {str(e)[:80]}"
                emit(tag, "gamma", g, Om, time.perf_counter() - t0, "MOSEK", st)

    # ours: alpha sweep at fixed gamma
    asw = ours.get("alpha_sweep")
    if asw:
        alphas = [float(x) for x in asw["alphas"]]
        if th is not None and asw.get("cap_at_alpha_sat", True):
            alphas = sorted(set([x for x in alphas if x < th["alpha_sat"]] + [round(1.01 * th["alpha_sat"], 4)]))
        for al in alphas:
            t0 = time.perf_counter()
            try:
                Om, prob, _ = stress._solve_stress_sdp(P, dict(alpha=al, beta=beta,
                                                               gamma=float(asw.get("gamma", 0.1))),
                                                       solve_kwargs=sdp_kwargs)
                st = prob.status
            except Exception as e:
                Om, st = None, f"error: {str(e)[:80]}"
            emit("ours_as", "alpha", al, Om, time.perf_counter() - t0, "MOSEK", st)
    fh.close()
    if not only:
        os.replace(path + ".part", path)


def main_bench(a, cfg):
    out_dir = cfg["experiment"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    only = set(a.cases.split(",")) if a.cases else None
    tasks = []
    for case in cfg["cases"]:
        if only and case["name"] not in only:
            continue
        for seed in (parse_seeds(a.seeds) if a.seeds else case_seeds(case)):
            done = os.path.exists(os.path.join(out_dir, f"pareto_{case['name']}_s{seed}.csv"))
            if done and not a.force and not a.only:
                continue
            tasks.append((case, int(seed)))
    print(f"{len(tasks)} (case, seed) tasks to run", flush=True)
    if a.jobs > 1:
        return run_parallel(a, cfg, tasks, out_dir)
    from src import stress
    stress.optimize_stress(np.random.rand(2, 10), dict(alpha=1.0, beta=1, gamma=0.1))   # warm-up
    for case, seed in tasks:
        t0 = time.perf_counter()
        run_case(case, seed, cfg, out_dir, only=a.only)
        print(f"=== {case['name']} seed {seed} done in {time.perf_counter() - t0:.0f}s", flush=True)


def run_parallel(a, cfg, tasks, out_dir):
    """One subprocess per (case, seed), at most a.jobs at a time, each killed after limits.seed_timeout seconds.
    Runtimes are not reported in the trade-off figure, so running seeds concurrently does not bias it."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    lim = cfg.get("limits", {})
    timeout = float(lim.get("seed_timeout", 4 * 3600))
    nthr = str(int(lim.get("blas_threads", 2)))
    env = {**os.environ, "OMP_NUM_THREADS": nthr, "OPENBLAS_NUM_THREADS": nthr, "MKL_NUM_THREADS": nthr}
    log_dir = os.path.join(out_dir, "logs"); os.makedirs(log_dir, exist_ok=True)
    tasks = sorted(tasks, key=lambda t: -int(t[0]["num_nodes"]))          # longest cases first
    status = {}

    def one(task):
        case, seed = task
        name = case["name"]
        cmd = [sys.executable, os.path.abspath(__file__), "bench", "--config", a.config, "--cases", name,
               "--seeds", str(seed), "--force"] + (["--only", a.only] if a.only else [])
        t0 = time.perf_counter()
        with open(os.path.join(log_dir, f"{name}_s{seed}.log"), "w") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
                st = "ok" if rc == 0 else f"exit {rc}"
            except subprocess.TimeoutExpired:
                st = f"KILLED after {timeout:.0f}s"
        status[task[0]["name"], seed] = st
        print(f"=== {name} seed {seed}: {st} in {time.perf_counter() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(one, tasks))
    bad = {k: v for k, v in status.items() if v != "ok"}
    print(f"finished {len(status)} tasks, {len(bad)} not ok" + (f": {bad}" if bad else ""), flush=True)


# ----------------------------------------------------------------------------------------------- plot
STYLE = {   # method -> (label, colour, marker, line)
    "ours_gs": ("Ours, γ sweep (α = 0.5)", "#c0392b", "o", "-"),
    "ours_gs_a0.45": ("Ours, γ sweep (α = 0.45)", "#e67e22", "s", "-"),
    "ours_gs_a0.25": ("Ours, γ sweep (α = 0.25)", "#8e44ad", "^", "-"),
    "ours_gs_a0": ("Ours, γ sweep (α = 0)", "#2c3e50", "v", "-"),
    "ours_as": ("Ours, α sweep (γ = 0.1)", "#1f4e9c", "o", "-"),
    "wang_alg2": ("Wang 2025 Alg. 2 (κ sweep)", "#2a9d8f", "^", "--"),
    "wang_alg3": ("Wang 2025 Alg. 3 (κ sweep)", "#9b59b6", "v", "--"),
    "xiao2022": ("Xiao 2022, MISDP (β sweep)", "#b8860b", "h", "--"),
    "yang2019": ("Yang 2019", "#444444", "*", ""),
    "li2026": ("Li 2026", "#444444", "P", ""),
}
PRESETS = {
    "main": ["ours_gs", "ours_as", "wang_alg2", "wang_alg3", "xiao2022", "yang2019", "li2026"],
    "alpha": ["ours_gs", "ours_gs_a0.45", "ours_gs_a0.25", "ours_gs_a0"],
}


def load_results(out_dir):
    import glob
    import pandas as pd
    files = [f for f in glob.glob(os.path.join(out_dir, "pareto_*_s*.csv")) if os.path.getsize(f) > 0]
    if not files:
        return None
    return pd.concat(pd.read_csv(f) for f in files)


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


def aggregate(df, alpha_grid=()):
    """Median and interquartile range over seeds per (method, swept value). The last alpha-sweep point of each seed
    (1.01 alpha_sat, a different value per seed) is pooled as 'sat'. Values reached by fewer than half of the seeds
    of that method are dropped, so every plotted median is over at least half of the seeds."""
    d = df[(df.method != "threshold") & df.edges.notna()].copy()
    d["edges"] = d.edges.astype(float); d["lam_ratio"] = d.lam_ratio.astype(float)
    d["valid"] = d.valid.astype(str) == "True"; d["param"] = d.param.astype(str)
    grid = {f"{float(x):g}" for x in alpha_grid}
    def off_grid(v):
        try:
            return f"{float(v):g}" not in grid
        except ValueError:
            return False
    d = d.reset_index(drop=True)
    d.loc[((d.method == "ours_as") & d.param.map(off_grid)).to_numpy(), "param"] = "sat"
    agg = (d.groupby(["config", "N", "method", "param"])
             .agg(e_med=("edges", "median"), e_lo=("edges", q25), e_hi=("edges", q75),
                  l_med=("lam_ratio", "median"), l_lo=("lam_ratio", q25), l_hi=("lam_ratio", q75),
                  t_med=("runtime", "median"), valid=("valid", "all"), seeds=("seed", "nunique"))
             .reset_index())
    nmax = agg.groupby(["config", "method"]).seeds.transform("max")
    return agg[agg.seeds >= 0.5 * nmax].reset_index(drop=True)


def plot_preset(agg, th, series, out, note_validity, xlims=None, bare=False):
    """bare=True: no titles, axis labels, legend or footnote (tick labels kept) for manual labelling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    configs = list(agg.sort_values("N").config.unique())
    fig, axes = plt.subplots(1, len(configs), figsize=(5.4 * len(configs), 3.8), squeeze=False)
    for ax, c in zip(axes[0], configs):
        d = agg[agg.config == c]
        nseed = int(d.seeds.max())
        for key in series:
            lab, col, mk, ls = STYLE[key]
            s = d[d.method == key].sort_values(["e_med", "l_med"])
            if s.empty:
                continue
            top = 3 if key == "ours_gs" else 0          # draw our gamma sweep above the others
            if ls:
                ax.plot(s.e_med, s.l_med, ls=ls, color=col, lw=1.4, alpha=0.9, zorder=2 + top)
            if nseed > 1:
                ax.errorbar(s.e_med, s.l_med, xerr=[s.e_med - s.e_lo, s.e_hi - s.e_med],
                            yerr=[s.l_med - s.l_lo, s.l_hi - s.l_med], fmt="none", ecolor=col, alpha=0.3,
                            lw=0.9, zorder=1)
            for valid, face in ((True, col), (False, "white")):
                sv = s[s.valid == valid]
                if not sv.empty:
                    ax.scatter(sv.e_med, sv.l_med, marker=mk, s=70 if not ls else 28, facecolor=face,
                               edgecolor=col, linewidth=1.1, zorder=3 + top,
                               label=lab if valid or s.valid.sum() == 0 else None)
        t = th[th.config == c]
        sub = ""
        if not t.empty:
            ac = t[t.param_name == "alpha_c"].param.astype(float).median()
            asat = t[t.param_name == "alpha_sat"].param.astype(float).median()
            sub = f"\nmedian α_c = {ac:.3f}, α_sat = {asat:.1f}"
        N = int(d.N.iloc[0])
        if not bare:
            ax.set_title(f"{c} (N = {N}, {nseed} seed{'s' if nseed > 1 else ''}){sub}", fontsize=9)
            ax.set_xlabel("edges"); ax.set_ylabel("λ_{D+2} / λ_max")
        else:                                            # unlabelled version: larger ticks for post-editing
            ax.tick_params(axis="both", labelsize=15, length=5, width=1.1)
        M = N * (N - 1) / 2
        xl = (xlims or {}).get(c) or (0, M * 1.04)
        ax.set_ylim(-0.03, 1.03); ax.set_xlim(*xl)
        if M < 100:                                      # small N: integer edge ticks
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=0.25, lw=0.6)
    if bare:
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        print("wrote", out)
        return
    h, l = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=min(5, len(l)), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    note = "markers: median over seeds per swept value; bars: interquartile range over seeds; x-axis ends at the complete graph"
    if note_validity:
        note += "; hollow: not exact (normalised max|ΩP̄ᵀ| > 1e-6 or λ_min < −1e-8) in some seed"
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=6.5, color="#666")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print("wrote", out)


def main_plot(a, cfg):
    out_dir = cfg["experiment"]["output_dir"]
    df = load_results(out_dir)
    if df is None:
        print("no CSV data in", out_dir); return
    keep = {c["name"]: set(case_seeds(c)) for c in cfg["cases"]}
    df = df[df.apply(lambda r: r.config in keep and int(r.seed) in keep[r.config], axis=1)]
    th = df[df.method == "threshold"]
    agg = aggregate(df, cfg["ours"].get("alpha_sweep", {}).get("alphas", ()))
    agg.to_csv(os.path.join(out_dir, "pareto_summary.csv"), index=False)
    xlims = {c["name"]: tuple(c["xlim"]) for c in cfg["cases"] if c.get("xlim")}
    for preset, fname, nv in (("main", "pareto_front", True), ("alpha", "pareto_alpha", False)):
        plot_preset(agg, th, PRESETS[preset], os.path.join(out_dir, f"{fname}.pdf"), nv, xlims)
        plot_preset(agg, th, PRESETS[preset], os.path.join(out_dir, f"{fname}_nolabels.pdf"), nv, xlims, bare=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "plot"])
    ap.add_argument("--config", type=str, default="configs/benchmarks/pareto.yaml")
    ap.add_argument("--cases", type=str, default="", help="bench: comma-separated case names (default: all)")
    ap.add_argument("--only", choices=["wang", "ours_gs"], default=None,
                    help="bench: append only the Wang kappas / gamma-sweep points missing from the existing CSVs")
    ap.add_argument("--seeds", type=str, default="", help="bench: override the config seeds, e.g. 3-49")
    ap.add_argument("--jobs", type=int, default=1, help="bench: run (case, seed) tasks in parallel subprocesses")
    ap.add_argument("--force", action="store_true", help="bench: rerun seeds whose CSV already exists")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.cmd == "bench":
        main_bench(a, cfg)
    else:
        main_plot(a, cfg)
