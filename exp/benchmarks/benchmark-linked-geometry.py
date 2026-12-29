import argparse
import yaml
import os
import numpy as np
import time
import warnings
# Filter out the specific internal MOSEK warnings
warnings.filterwarnings("ignore", message=".*Argument sub[ij] in putaijlist64.*")

import src.utils.geometry as geometry
from src import stress
from src.sota import yang2019, li2026, wang2025
from src.utils.utils import find_global_stress_mat, random_multicluster_indices

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def run_case(cfg, run_id):
    """
    Runs one simulation case for Linked Geometry.
    """
    
    # --- Setup Geometry ---
    np.random.seed(run_id) 
    
    # Initialize subgraph indices (will be filled for linked/MC cases)
    subgraph_glb_idx = None 

    if cfg['geometry']['type'] == 'truncated-icosahedron-linked':
        # This returns the full 3-unit geometry and the indices for each unit
        # Note: geometry.nested_football() must be the version returning (verts, indices, adj)
        # or (verts, indices) depending on your implementation. Assuming (verts, indices) here.
        # If it returns 3 items, adjust accordingly.
        nominal_config, subgraph_glb_idx = geometry.nested_football()       
        num_nodes = nominal_config.shape[1]
        print(f"Loaded Truncated Icosahedron Linked Geometry with {num_nodes} nodes and {len(subgraph_glb_idx)} subgraphs.")

    elif cfg['geometry']['type'] == 'letter-w':
        nominal_config_dict, subgraph_glb_idx = geometry.letter_w(filling_points_per_seg = cfg['geometry'].get('filling_points_per_seg'))
        nominal_config = nominal_config_dict['nominal_config_W']
        num_nodes = nominal_config.shape[1]
        print(f"Loaded Letter W Geometry with {num_nodes} nodes and {len(subgraph_glb_idx)} subgraphs.")


    # Initialize results structure
    results = {
        "geometry_type": cfg['geometry']['type'],
        "nominal_config": nominal_config,
        "stress_matrices": {},
        "runtimes": {}
    }
    
    custom_algs = cfg.get('custom_algs', {})

    # --- Custom MC (Multi-Cluster) ---
    if custom_algs.get('custom_mc'):
        hparams = cfg.get('opt_hyperparam_set')
        if hparams is not None:

            t0 = time.perf_counter()
            if cfg['geometry']['type'] == 'truncated-icosahedron-linked':
                my_stress_unit = stress.optimized_stress_symm_acc(
                    nominal_config[:, subgraph_glb_idx[0]], hparams)
            elif cfg['geometry']['type'] == 'letter-w':
                my_stress_unit = stress.optimize_stress(
                    nominal_config[:, subgraph_glb_idx[0]], hparams)
            t1 = time.perf_counter()
            my_stress_list = [my_stress_unit for _ in subgraph_glb_idx]
            
            my_stress_global = find_global_stress_mat(my_stress_list, subgraph_glb_idx, num_nodes)

            results['stress_matrices']['custom_mc'] = my_stress_list
            results['stress_matrices']['custom_mc_global'] = my_stress_global
            results['runtimes']['custom_mc'] = t1 - t0

    # ---  Run Baselines ---
    baselines = cfg.get('baselines', {})

    # Yang 2019
    if baselines.get('yang2019'):
        try:
            t0 = time.perf_counter()
            raw_mat = yang2019.sparse_nullspace_recon(nominal_config)
            t1 = time.perf_counter()          
            results['runtimes']['yang2019'] = t1 - t0
            results['stress_matrices']['yang2019'] = raw_mat
        except Exception as e:
            print(f"    [!] Yang2019 failed: {e}")
            results['stress_matrices']['yang2019'] = None
            results['runtimes']['yang2019'] = None

    # Li 2026
    if baselines.get('li2026'):
        try:
            t0 = time.perf_counter()
            raw_mat = li2026.vertex_additions(nominal_config)
            t1 = time.perf_counter()
            results['stress_matrices']['li2026'] = raw_mat
            results['runtimes']['li2026'] = t1 - t0
        except Exception as e:
             print(f"    [!] Li2026 failed: {e}")
             results['stress_matrices']['li2026'] = None
             results['runtimes']['li2026'] = None

    # Wang 2025 (ADMM, Alg. 2 and Alg. 3)
    run_wang(cfg, nominal_config, run_id, results)

    return results


def run_wang(cfg, nominal_config, run_id, results):
    """Wang 2025 Alg. 2 / Alg. 3 (settings: baselines.wang2025_params over wang2025.BENCHMARK_DEFAULTS)."""
    baselines = cfg.get('baselines', {})
    if baselines.get('wang2025') and run_id < baselines.get('wang2025_max_runs', float('inf')):
        wang2025.run_benchmark(nominal_config, results, baselines.get('wang2025_params'))
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run linked geometry benchmarks")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--only', choices=['wang2025'], default=None,
                        help='Run only this baseline on the saved configurations and add it to the existing .npy files')
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg['experiment']['output_dir']
    os.makedirs(out_dir, exist_ok=True)
    
    total_runs = cfg['experiment']['total_runs']
    print(f"Starting Benchmark: {cfg['experiment']['name']}")
    print(f"Config: {args.config}")
    
    # Identify algorithms to run
    print(f"Benchmarking Algorithms:")
    for algo in ['custom_mc', 'yang2019', 'li2026', 'wang2025']:
        if cfg['baselines'].get(algo, False) or cfg['custom_algs'].get(algo, False):
            print(f"  - {algo}")

    if 'num_nodes' in cfg['geometry']:
         print(f"Total Runs: {total_runs} | Nodes: {cfg['geometry']['num_nodes']}")
    else:
         print(f"Total Runs: {total_runs} | Nodes: [Auto-Detected]")
         
    print("-" * 70)

    # Warm-up (generic)
    stress.optimize_stress(np.random.rand(2, 10), {'alpha':1.0, 'beta':1, 'gamma':0.1})
    print("Warm-up run completed. Starting timed runs...")

    for i in range(total_runs):
        save_path = os.path.join(out_dir, f"{cfg['experiment']['name']}_{i:03d}.npy")
        if args.only == 'wang2025':
            case_data = np.load(save_path, allow_pickle=True).item()
            for k in ('wang2025_alg2', 'wang2025_alg3'):
                case_data['stress_matrices'].pop(k, None); case_data['runtimes'].pop(k, None)
            case_data.pop('wang2025_info', None)
            run_wang(cfg, case_data['nominal_config'], i, case_data)
        else:
            case_data = run_case(cfg, run_id=i)

        # Save individually
        np.save(save_path, case_data)
        
        # Logging
        if i % 1 == 0:
            times = case_data['runtimes']
            def fmt(val): return f"{val:.4f}s" if isinstance(val, (int, float)) else "None"

            print(f"Case {i:03d} | "
                  f"Custom-MC: {fmt(times.get('custom_mc'))} | "
                  f"Yang: {fmt(times.get('yang2019'))} | "
                  f"Li: {fmt(times.get('li2026'))} | "
                  f"Wang A2: {fmt(times.get('wang2025_alg2'))} | "
                  f"Wang A3: {fmt(times.get('wang2025_alg3'))}")

    print("-" * 70)
    print(f"All {total_runs} cases saved to: {out_dir}")