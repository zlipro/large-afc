import numpy as np

def incidence_matrix_fully_connected(n):
        """
        Generates the incidence matrix for a fully connected graph with n nodes.
        
        Returns:
            np.ndarray: Incidence matrix of shape (num_nodes, num_edges)
        """
        # Calculate the number of edges
        num_edges = n * (n- 1) // 2
        
        # Initialize the incidence matrix with zeros
        inc_mat = np.zeros((n, num_edges), dtype=int)
        
        # Initialize edge counter
        edge_counter = 0
        
        # Fill in the incidence matrix
        for i in range(n - 1):
            for j in range(i + 1, n):
                inc_mat[i, edge_counter] = 1
                inc_mat[j, edge_counter] = -1
                edge_counter += 1
        
        return inc_mat

def detect_num_edges(stress_mat, sparse_tol=1e-5):
    """
    Detects the number of edges based on non-zero entries.
    Handles both single matrices and lists of matrices (Multi-Cluster).

    Args:
        stress_mat (np.ndarray or list): A single (N, N) matrix OR a list of matrices.
        sparse_tol (float): Tolerance below which weights are considered zero.

    Returns:
        int: The total number of edges detected.
    """
    # 1. Handle Multi-Cluster Input (List of Matrices)
    if isinstance(stress_mat, list):
        total_edges = 0
        for mat in stress_mat:
            if mat is not None:
                total_edges += detect_num_edges(mat, sparse_tol)
        return total_edges

    # Fast Vectorized Counting (replaces slow nested loops)
    # We take the Upper Triangle (k=1) to avoid double counting and diagonal
    upper_tri = np.triu(stress_mat, k=1)
    edge_count = np.sum(np.abs(upper_tri) > sparse_tol)

    return int(edge_count)

def stress_normalizer(stress_mat):
    """
    Normalizes the stress matrix (or list of matrices) so that the largest eigenvalue is 1.

    Args:
        stress_mat (np.ndarray or list[np.ndarray]): A single stress matrix or a list of 
                                                     stress matrices.

    Returns:
        np.ndarray or list[np.ndarray]: The normalized matrix or list of normalized matrices.
    """
    # Check if input is a list
    if isinstance(stress_mat, list):
        # Apply normalization to every matrix in the list
        return [mat / np.linalg.norm(mat, 2) for mat in stress_mat]
    
    # Otherwise, assume it is a single numpy array and normalize it
    return stress_mat / np.linalg.norm(stress_mat, 2)

def generate_points_in_rect(corners, num_points=60):
    """
    Generates random points inside a rectangular box.
    corners: 3x8 numpy array
    """
    # Find min and max for each axis
    min_coords = np.min(corners, axis=1) # [min_x, min_y, min_z]
    max_coords = np.max(corners, axis=1) # [max_x, max_y, max_z]
    
    # Generate random points
    # Each row is a dimension (X, Y, Z)
    points = np.random.uniform(
        low=min_coords[:, np.newaxis], 
        high=max_coords[:, np.newaxis], 
        size=(3, num_points)
    )
    
    return points

def find_global_stress_mat(stress_mats: list, subgraph_glb_idx: list, N: int):
    # combine stress matrices from subgraphs into a global stress matrix
    global_stress_mat = np.zeros((N, N))
    for stress_mat, subgraph in zip(stress_mats, subgraph_glb_idx):
        # fill rows and columns with the same indices

        global_stress_mat[np.ix_(subgraph,subgraph)] += stress_mat
    return global_stress_mat

def stitch_clusters(clusters_list: list, num_interfacing_pts: int):
    ########################### merging ##############################
    # This will hold the final clean matrix
    merged_config = None 
    
    # This will hold the list of lists of indices: [[0,1...], [..., 100], ...]
    cluster_indices = []
    current_global_idx = 0

    # *** FIX: Iterate over the LIST, not the hstacked matrix ***
    for i, cluster in enumerate(clusters_list):
        num_points_in_cluster = cluster.shape[1]
        
        if i == 0:
            # First cluster: take everything
            merged_config = cluster
            
            # Indices are simply 0 to N-1
            ids = list(range(current_global_idx, current_global_idx + num_points_in_cluster))
            cluster_indices.append(ids)
            
            # Advance counter
            current_global_idx += num_points_in_cluster
            
        else:
            # Subsequent clusters: Drop the first 'num_interfacing_pts' 
            # because they exist at the end of the previous cluster.
            
            # 1. Identify unique points (skip the hinge)
            unique_points = cluster[:, num_interfacing_pts:]
            
            # 2. Append to global matrix
            merged_config = np.hstack([merged_config, unique_points])
            
            # 3. Calculate Indices
            # The "start" of this cluster uses the "end" indices of the previous cluster (overlap)
            # The previous cluster ended at `current_global_idx - 1`.
            # The overlap indices are the last `num_interfacing_pts` before `current_global_idx`.
            
            overlap_ids = list(range(current_global_idx - num_interfacing_pts, current_global_idx))
            
            # The new indices for the unique points
            num_unique = unique_points.shape[1]
            new_ids = list(range(current_global_idx, current_global_idx + num_unique))
            
            # Combine
            cluster_indices.append(overlap_ids + new_ids)
            
            # Advance counter by the number of UNIQUE points added
            current_global_idx += num_unique
    return merged_config, cluster_indices

def _pair_index(i, j, N):
    """Index of the unordered pair {i, j} (i != j) in the order (0,1), (0,2), ..., (N-2,N-1)."""
    a, b = np.minimum(i, j), np.maximum(i, j)
    return a * N - a * (a + 1) // 2 + (b - a - 1)


def symmetry_group(config, tol=1e-6, proper_only=False):
    """
    Full symmetry group of a point set, as vertex permutations.

    Finds every orthogonal map R (det = +1 and det = -1, i.e. rotations AND reflections) about the centroid
    that maps the point set onto itself. Exact: a symmetry is fixed by the images of r linearly independent
    centred base points (r = affine rank), so all symmetries are found by enumerating image tuples whose
    distance pattern matches the base tuple; every candidate is verified on the whole point set.

    Cost is about O(N^2 log N) for the invariants plus O(#candidates * N log N) for verification; the number
    of candidates is close to the group order, so it is negligible next to the stress SDP.

    Args:
        config: (D, N) points.
        tol: relative tolerance (times the diameter) for distance matching.
        proper_only: keep only det(R) = +1 (rotations); for testing.

    Returns:
        perms: (|G|, N) int array; row g maps vertex i to perms[g, i]. Row 0 is the identity.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import pdist, squareform

    D, N = config.shape
    X = config - config.mean(axis=1, keepdims=True)
    Dm = squareform(pdist(X.T))
    diam = Dm.max() if N > 1 else 1.0
    atol = tol * (diam if diam > 0 else 1.0)
    ident = np.arange(N)[None, :]
    if N < 3:
        return ident

    # work in the affine span (handles degenerate configurations, e.g. collinear points in 2D)
    Uf, sv, _ = np.linalg.svd(X, full_matrices=False)
    r = int(np.sum(sv > tol * max(sv[0], 1e-300)))
    Y = Uf[:, :r].T @ X                                   # (r, N) coordinates in the span
    if r == 0:
        return ident

    # invariants: distance to the centroid and the sorted distance profile
    nrm = np.linalg.norm(Y, axis=0)
    prof = np.sort(Dm, axis=1)
    s = prof.sum(axis=1)

    def candidates(b):
        c = np.flatnonzero((np.abs(nrm - nrm[b]) <= 4 * atol) & (np.abs(s - s[b]) <= 4 * N * atol))
        return c[np.max(np.abs(prof[c] - prof[b]), axis=1) <= 4 * atol]

    # base points: few candidates, far from the centroid, well conditioned
    cand_count = np.array([candidates(i).size for i in range(N)])
    order = np.lexsort((-nrm, cand_count))
    base = []
    for _ in range(r):
        best, best_score = None, -1.0
        Bm = Y[:, base] if base else np.zeros((r, 0))
        for i in order:
            if i in base or nrm[i] <= 1e-9 * diam:              # points at the centroid are fixed
                continue
            v = Y[:, i]
            if base:
                v = v - Bm @ np.linalg.lstsq(Bm, v, rcond=None)[0]
            score = np.linalg.norm(v) / nrm[i]
            if score > 0.5:                                # good enough: keep the candidate-count order
                best = i
                break
            if score > best_score:
                best, best_score = i, score
        if best is None:
            return ident
        base.append(best)
    Xb = Y[:, base]
    Xb_inv = np.linalg.inv(Xb)
    cands = [candidates(b) for b in base]

    tree = cKDTree(Y.T)
    perms = {tuple(range(N))}
    img = [0] * r

    def extend(k):
        if k == r:
            R = Y[:, img] @ Xb_inv
            if np.max(np.abs(R.T @ R - np.eye(r))) > 1e3 * tol:
                return
            if proper_only and np.linalg.det(R) < 0:
                return
            d, p = tree.query((R @ Y).T)
            if d.max() <= 10 * atol and np.unique(p).size == N:
                perms.add(tuple(p))
            return
        for c in cands[k]:
            if all(abs(Dm[c, img[j]] - Dm[base[k], base[j]]) <= 4 * atol for j in range(k)):
                img[k] = c
                extend(k + 1)

    extend(0)
    perms.discard(tuple(range(N)))
    return np.array([list(range(N))] + sorted(perms), dtype=int)


def get_symmetry_mapping_matrix(config, tol=None, method="exact"):
    """
    Edge-class matrix S (M x K) for the USI method: omega_bar = S @ omega_underbar.

    method="exact" (default): classes are the orbits of unordered vertex pairs under the full symmetry group
        of the configuration (rotations and reflections, see symmetry_group). Exact for any configuration.
        Returns (S as scipy.sparse.csr_matrix, info) with info = {'perms', 'group_order', 'num_classes'}.
    method="edm": the old shortcut, grouping pairs by equal distance. Exact only for distance-transitive
        configurations. Returns (S as a dense array, unique distances).

    Args:
        config (np.ndarray): Shape (D, N)
        tol (float): exact: relative tolerance (default 1e-6); edm: absolute distance tolerance (default 1e-4)
    """
    if method == "edm":
        return _edm_mapping_matrix(config, 1e-4 if tol is None else tol)
    if method != "exact":
        raise ValueError(f"unknown method {method!r}")
    import scipy.sparse as sp
    D, N = config.shape
    perms = symmetry_group(config, 1e-6 if tol is None else tol)
    iu, ju = np.triu_indices(N, k=1)
    M = iu.size
    # the group is complete, so the orbit of pair k is {g(k)}: label each pair by its smallest image
    label = np.arange(M)
    for p in perms[1:]:
        label = np.minimum(label, _pair_index(p[iu], p[ju], N))
    _, cls = np.unique(label, return_inverse=True)
    K = int(cls.max()) + 1
    S = sp.csr_matrix((np.ones(M), (np.arange(M), cls)), shape=(M, K))
    return S, dict(perms=perms, group_order=len(perms), num_classes=K)


def _edm_mapping_matrix(config, tol=1e-4):
    """
    Constructs the selection matrix S based on unique edge lengths (EDM shortcut).
    
    Args:
        config (np.ndarray): Shape (D, N)
        tol (float): Tolerance for grouping distances
        
    Returns:
        S (np.ndarray): Shape (M, K) mapping reduced vars to full edges
        unique_dists (list): List of unique distances found
    """
    D, N = config.shape
    num_edges = N * (N - 1) // 2
    
    # Calculate all pairwise edge lengths for the complete graph
    edge_lengths = []
    pair_indices = []
    
    k = 0
    for i in range(N):
        for j in range(i + 1, N):
            dist = np.linalg.norm(config[:, i] - config[:, j])
            edge_lengths.append(dist)
            pair_indices.append(k)
            k += 1
            
    edge_lengths = np.array(edge_lengths)
    
    # Group edges by length
    # We round to avoid float precision issues during unique grouping
    rounded_lengths = np.round(edge_lengths / tol) * tol
    unique_vals = np.unique(rounded_lengths)
    K = len(unique_vals)
    
    S = np.zeros((num_edges, K))
    
    # Fill S: S[e, k] = 1 if edge e has length unique_vals[k]
    for k_idx, val in enumerate(unique_vals):
        # Find all edges with this length
        indices = np.where(np.abs(edge_lengths - val) < tol)[0]
        S[indices, k_idx] = 1.0
        
    return S, unique_vals

def random_multicluster_indices(num_nodes, num_clusters, node_per_cluster):
    """
    Generates cluster indices that are random but GUARANTEE every node 
    is included in at least one cluster.
    """
    if node_per_cluster * num_clusters < num_nodes:
        raise ValueError("Total capacity (clusters * size) must be >= num_nodes to guarantee coverage.")

    # 1. Create a random permutation of all nodes
    # This ensures we have a random order, but we possess every ID from 0 to N-1
    shuffled_nodes = np.random.permutation(num_nodes)
    
    # 2. Distribute the 'must-have' nodes first
    # We split the shuffled list into roughly equal 'core' chunks for each cluster
    core_chunks = np.array_split(shuffled_nodes, num_clusters)
    
    subgraph_glb_idx = []
    
    for i in range(num_clusters):
        core = core_chunks[i]
        current_len = len(core)
        needed = node_per_cluster - current_len
        
        # 3. Fill the rest of the cluster with random neighbors
        # We sample from ALL nodes excluding the ones we already have in the core
        # (Or just sample from all nodes and use np.unique, which is easier)
        
        remaining_pool = np.setdiff1d(np.arange(num_nodes), core)
        
        # Randomly pick extra nodes to meet the size requirement
        if needed > 0:
            extras = np.random.choice(remaining_pool, size=needed, replace=False)
            full_cluster = np.concatenate([core, extras])
        else:
            full_cluster = core
            
        # Sort for consistency
        full_cluster.sort()
        subgraph_glb_idx.append(full_cluster.tolist())

    return subgraph_glb_idx