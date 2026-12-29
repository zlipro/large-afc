"""
One table over all timing-benchmark configs: runtime, edges and lambda_{D+2}/lambda_max per method.

Reads results/stress_mats/benchmark-<case>_<run>.npy (written by benchmark.py / benchmark-linked-geometry.py) and
writes results/benchmark-plots/summary_table.{csv,md}.  Usage (repo root): python exp/benchmarks/summary_table.py
"""
import os, sys, glob, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
import pandas as pd
from src.utils.utils import detect_num_edges

CASES = ["random-5", "random-8", "random-50", "random-100", "random-500", "circular-10", "cuboctahedron",
         "trunc-icosahedron", "letter-w"]
LABELS = {   # stress-matrix key -> (row label, runtime key)
    "custom_1": ("Ours, P2", "custom_1"),
    "custom_usi": ("Ours, P3 (USI, exact classes)", "custom_usi"),
    "custom_mc_global_1": ("Ours, multicluster (sequential total)", "custom_mc_1"),
    "custom_mc_global": ("Ours, multicluster (sequential total)", "custom_mc"),
    "xiao2022": ("Xiao 2022 (MISDP)", "xiao2022"),
    "yang2019": ("Yang 2019", "yang2019"),
    "li2026": ("Li 2026", "li2026"),
    "wang2025_alg2": ("Wang 2025, ADMM Alg. 2", "wang2025_alg2"),
    "wang2025_alg3": ("Wang 2025, ADMM Alg. 3", "wang2025_alg3"),
}


def spectral(M, D):
    M = 0.5 * (M + M.T)
    ev = np.linalg.eigvalsh(M)
    return detect_num_edges(M / ev[-1], 1e-5), ev[D + 1] / ev[-1]


def main(a):
    rows = []
    for case in CASES:
        files = sorted(glob.glob(os.path.join(a.input_dir, f"benchmark-{case}_*.npy")))
        files = [f for f in files if int(f.rsplit("_", 1)[1].split(".")[0]) < a.max_runs]
        recs = {}
        for f in files:
            c = np.load(f, allow_pickle=True).item()
            D, N = c["nominal_config"].shape
            for key, (lab, tkey) in LABELS.items():
                M = c["stress_matrices"].get(key)
                t = c["runtimes"].get(tkey)
                if M is None or isinstance(M, list) or t is None or not np.any(M):
                    continue
                e, lam = spectral(np.asarray(M, float), D)
                conv = c.get("wang2025_info", {}).get(key, {}).get("converged", True)
                recs.setdefault(lab, []).append((t, e, lam, conv))
        for lab, v in recs.items():
            t, e, lam, conv = map(np.array, zip(*v))
            rows.append(dict(case=case, N=N, method=lab, runs=len(v), not_converged=int((~conv.astype(bool)).sum()),
                             time_median_s=np.median(t), time_q25_s=np.quantile(t, 0.25), time_q75_s=np.quantile(t, 0.75),
                             edges_median=np.median(e), complete_graph=N * (N - 1) // 2,
                             lamD2_over_lammax_median=np.median(lam)))
    df = pd.DataFrame(rows)
    os.makedirs(a.output_dir, exist_ok=True)
    df.to_csv(os.path.join(a.output_dir, "summary_table.csv"), index=False)

    def fmt_t(r):
        return f"{r.time_median_s:.3g} [{r.time_q25_s:.3g}, {r.time_q75_s:.3g}]"
    lines = ["| Case | N | Method | Runs | Time, median [IQR] (s) | Edges (median / complete) | λ_{D+2}/λ_max (median) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in df.itertuples():
        runs = f"{r.runs}" + (f" ({r.not_converged} hit cap)" if r.not_converged else "")
        lines.append(f"| {r.case} | {r.N} | {r.method} | {runs} | {fmt_t(r)} | {r.edges_median:.0f} / {r.complete_graph} "
                     f"| {r.lamD2_over_lammax_median:.3g} |")
    md = "\n".join(lines)
    open(os.path.join(a.output_dir, "summary_table.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/stress_mats")
    ap.add_argument("--output-dir", default="results/benchmark-plots")
    ap.add_argument("--max-runs", type=int, default=50, help="use run indices < max_runs (Monte Carlo size)")
    main(ap.parse_args())
