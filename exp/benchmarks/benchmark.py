import argparse
import yaml
import os
import numpy as np
import time
import warnings
# Filter out the specific internal MOSEK warnings
warnings.filterwarnings("ignore", message=".*Argument sub[ij] in putaijlist64.*")
# import sys

# # Ensure project root is in path
# sys.path.append(os.getcwd()) 

import src.utils.geometry as geometry
from src import stress
from src.sota import yang2019, xiao2022, li2026, wang2025
from src.utils.utils import find_global_stress_mat, random_multicluster_indices

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def run_case(cfg, run_id, solver_obj=None):
    """
    Runs one simulation case.
    Returns a dictionary containing:
      - 'nominal_config': The geometry used
      - 'stress_matrices': result matrices from each algorithm
      - 'runtimes': execution time in seconds for each algo
    """
    
    # --- Setup Geometry ---
    np.random.seed(run_id) 

    if cfg['geometry']['type'] == 'circular':
        num_nodes = int(cfg['geometry']['num_nodes'])
        playground_size = float(cfg['geometry']['radius'])
        nominal_config = geometry.circular_config(num_nodes, radius=playground_size)
    elif cfg['geometry']['type'] == 'random':   
        num_nodes = int(cfg['geometry']['num_nodes'])
        playground_size = float(cfg['geometry']['radius'])
        nominal_config = geometry.random_config(num_nodes, playground_size = playground_size)
    elif cfg['geometry']['type'] == 'cuboctahedron':
        nominal_config = geometry.cuboctahedron()
        num_nodes = nominal_config.shape[1]
    elif cfg['geometry']['type'] == 'truncated-icosahedron':
        nominal_config = geometry.truncated_icosahedron()
        num_nodes = nominal_config.shape[1]

    # Initialize results structure
    results = {
        "geometry_type": cfg['geometry']['type'],
        "nominal_config": nominal_config,
        "stress_matrices": {},
        "runtimes": {}
    }
    
    # --- Run Proposed Algorithms ---
    custom_algs = cfg.get('custom_algs', {})
    if custom_algs.get('custom_generic'):
        for i in range(1, 4): # Loops 1, 2, 3
            param_key = f'opt_hyperparam_set_{i}'
            hparams = cfg.get(param_key)
            
            if hparams is not None:
                # print(f"    > Running Proposed-Generic with Hparam Set {i}...")
                t0 = time.perf_counter()
                # Assuming optimize_stress accepts verbose arg
                my_stress = stress.optimize_stress(nominal_config, hparams) 
                t1 = time.perf_counter()
                
                # Save as custom_1, custom_2, custom_3
                results['stress_matrices'][f'custom_{i}'] = my_stress
                results['runtimes'][f'custom_{i}'] = t1 - t0
    if custom_algs.get('custom_usi'):
        hparams = cfg.get('opt_hyperparam_set_1')
        if hparams is not None:
            
            t0 = time.perf_counter()
            my_stress = stress.optimized_stress_symm_acc(nominal_config, hparams)
            t1 = time.perf_counter()

            results['stress_matrices']['custom_usi'] = my_stress
            results['runtimes']['custom_usi'] = t1 - t0
    if custom_algs.get('custom_mc'):

        for i in range(1, 4):
            param_key = f'opt_hyperparam_set_{i}'
            hparams = cfg.get(param_key)
            # hparams = cfg.get('opt_hyperparam_set_1')
            if hparams is not None:
                # print(f"    > Running Proposed-MC...")
                num_clusters = cfg.get('custom_mc_params').get('num_clusters')
                node_per_cluster = cfg.get('custom_mc_params').get('node_per_cluster')
                if cfg['geometry']['type'] == 'random':   
                    subgraph_glb_idx = random_multicluster_indices(num_nodes, num_clusters, node_per_cluster)

                    
                # print(f"        > Subgraph Indices: {subgraph_glb_idx}")
                t0 = time.perf_counter()
                my_stress = stress.compute_stress_multicluster(nominal_config, 
                                                            subgraph_glb_idx=subgraph_glb_idx, 
                                                            hyperparam_dict=hparams, 
                                                            parallel=False) 
                t1 = time.perf_counter()
                my_stress_global = find_global_stress_mat(my_stress, subgraph_glb_idx, num_nodes)
                # Store the consolidated global matrix (useful for eigenvalue analysis)
                results['stress_matrices'][f'custom_mc_global_{i}'] = my_stress_global
                results['stress_matrices'][f'custom_mc_{i}'] = my_stress
                results['runtimes'][f'custom_mc_{i}'] = t1 - t0


    # --- Run Baselines ---
    baselines = cfg['baselines']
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

    # Xiao 2022
    if baselines.get('xiao2022') and run_id < baselines.get('xiao2022_max_runs', float('inf')):
        try:          
            t0 = time.perf_counter()
            raw_mat = xiao2022.misdp_cutting_plane(nominal_config, solver=solver_obj)
            t1 = time.perf_counter()
            results['stress_matrices']['xiao2022'] = raw_mat
            results['runtimes']['xiao2022'] = t1 - t0
        except Exception as e:
            print(f"    [!] Xiao2022 failed: {e}")
            results['stress_matrices']['xiao2022'] = np.zeros((num_nodes, num_nodes))
            results['runtimes']['xiao2022'] = 0.0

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
    baselines = cfg['baselines']
    if baselines.get('wang2025') and run_id < baselines.get('wang2025_max_runs', float('inf')):
        wang2025.run_benchmark(nominal_config, results, baselines.get('wang2025_params'))
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run random geometry benchmarks")
    parser.add_argument('--config', type=str, default='configs/benchmarks/random-5.yaml', help='Path to config file')
    parser.add_argument('--only', choices=['wang2025'], default=None,
                        help='Run only this baseline on the saved configurations and add it to the existing .npy '
                             'files (other methods keep their saved results and timings)')
    parser.add_argument('--start', type=int, default=0, help='First run index (default 0)')
    parser.add_argument('--stop', type=int, default=None, help='Stop before this run index (default: total_runs)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg['experiment']['output_dir']
    os.makedirs(out_dir, exist_ok=True)
    
    total_runs = cfg['experiment']['total_runs']
    print(f"Starting Benchmark: {cfg['experiment']['name']}")
    print(f"Config: {args.config}")
    # pring all the benchmarking algorithms
    print(f"Benchmarking Algorithms:")
    for algo in ['custom_generic', 'custom_usi', 'custom_mc', 'yang2019', 'li2026', 'xiao2022', 'wang2025']:
        if cfg['baselines'].get(algo, False) or cfg['custom_algs'].get(algo, False):
            print(f"  - {algo}")
    print(f"Total Runs: {total_runs}" + (f" | Nodes: {cfg['geometry']['num_nodes']}" if 'num_nodes' in cfg['geometry'] else ""))
    print("-" * 70)

    if cfg['baselines'].get('xiao2022'):
        print("Initializing solvers for Xiao2022...")
        detected_solver = None
        if cfg['baselines'].get('xiao2022'):
            detected_solver = xiao2022.check_solvers()
    else:
        detected_solver = None

    # a warm-up run, not recorded 
    stress.optimize_stress(np.random.rand(2, 10),{
                'alpha': 1.0,
                'beta': 1,
                'gamma': 0.1
            })
    print("Warm-up run completed. Starting timed runs...")

    for i in range(args.start, min(args.stop or total_runs, total_runs)):
        save_path = os.path.join(out_dir, f"{cfg['experiment']['name']}_{i:03d}.npy")
        if args.only == 'wang2025':
            case_data = np.load(save_path, allow_pickle=True).item()
            for k in ('wang2025_alg2', 'wang2025_alg3'):
                case_data['stress_matrices'].pop(k, None); case_data['runtimes'].pop(k, None)
            case_data.pop('wang2025_info', None)
            run_wang(cfg, case_data['nominal_config'], i, case_data)
        else:
            case_data = run_case(cfg, run_id=i, solver_obj=detected_solver)

        # Save individually
        np.save(save_path, case_data)
        
        # Logging with timing info
        if i % 1 == 0:
            times = case_data['runtimes']
            
            # Helper function to handle None values safely
            def fmt(val):
                return f"{val:.4f}s" if isinstance(val, (int, float)) else "None"

            print(f"Case {i:03d} | "
                  f"Custom-generic 1: {fmt(times.get('custom_1'))} | "
                  f"Custom-generic 2: {fmt(times.get('custom_2'))} | "
                  f"Custom-generic 3: {fmt(times.get('custom_3'))} | "
                  f"Custom-USI: {fmt(times.get('custom_usi'))} | "
                  f"Custom-MC: {fmt(times.get('custom_mc_1'))} | "
                  f"Yang: {fmt(times.get('yang2019'))} | "
                  f"Li: {fmt(times.get('li2026'))} | "
                  f"Xiao: {fmt(times.get('xiao2022'))} | "
                  f"Wang A2: {fmt(times.get('wang2025_alg2'))} | "
                  f"Wang A3: {fmt(times.get('wang2025_alg3'))}")

    print("-" * 70)
    print(f"All {total_runs} cases saved to: {out_dir}")