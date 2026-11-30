import json
import os
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import heapq

DATASETS = {
    "bitcoin_otc": "bitcoin_otc.txt",
    "college_msg": "college_msg.txt",
    "eu_email":    "eu_email.txt",
    "ego_facebook": "ego_facebook.txt",
    "hollywood":   "hollywood.txt",
    "pokec":       "pokec.txt",
    "bio-mouse-gene": "bio-mouse-gene.txt",
    "twitch_gamers":   "twitch_gamers.txt",
    "gemsec_facebook": "gemsec_facebook.txt",
    "wiki-talk":       "wiki-talk.txt",
}

# Anchored to this file, not to the working directory, so runners under
# experiments/ (which execute from src/) find the same graphs
# as the modules in src/. Override with ESPRESSO_DATA_DIR.
DATA_DIR = Path(os.environ.get("ESPRESSO_DATA_DIR",
                               Path(__file__).resolve().parent / "data"))

# Canonical dataset ordering for paper tables (small datasets first, large
# ones after) -- parse_*.py scripts should filter this against whatever
# datasets are actually present in their loaded rows, instead of hardcoding
# their own fixed-length dataset list, so a future dataset's rows show up
# automatically without editing every parser.
DATASET_ORDER = list(DATASETS)

# Datasets large/dense enough that in-process binary STC baselines
# (vertex_cover_stc's O(sum deg^2) wedge enumeration, bucketing_stc's nx
# Louvain) and unguarded exact triangle listing are not safe to run without a
# wall-clock/OOM budget. run_experiments.py skips these in its main loop;
# driver.py's "stc-scalability"/"scalability"/"grad-convergence-scalability"
# mnemonics are the wall-budgeted path for them instead.
LARGE_DATASETS = {
    "hollywood", "pokec", "bio-mouse-gene",
    "twitch_gamers", "gemsec_facebook", "wiki-talk",
}

# Single source of truth for how dataset/algorithm keys render in the paper's
# LaTeX tables. Every parse_*.py script should import these instead of
# hardcoding its own DATASET_LABEL/METHOD_LABEL dict -- they must match the
# \newcommand macros defined in the paper, and this way a rename only
# needs to happen in two places (here and the paper), not in every parser.
DATASET_LABEL = {
    "bitcoin_otc":    r"\otcData",
    "college_msg":    r"\cmData",
    "eu_email":       r"\euData",
    "ego_facebook":   r"\egofbData",
    "hollywood":      r"\hollData",
    "pokec":          r"\pokData",
    "bio-mouse-gene": r"\bmgData",
    "twitch_gamers":   r"\twitchData",
    "gemsec_facebook": r"\gemsecData",
    "wiki-talk":       r"\wikiData",
}

METHOD_LABEL = {
    "n-espresso":    r"\espressoNL",
    "n-espresso-r":  r"\espressoR",
    "espresso":      r"\espressoGD",
    "espresso-adam": r"\espressoGD",
    "greedy":        r"\blGreedy",
    "vertex_cover":  r"\blVertexCover",
    "bucketing":     r"\blBucketing",
}


def histogram_entropy(counts):
    """Shannon entropy (bits) of a histogram's empirical bin shares."""
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    shares = counts[counts > 0] / total
    return float(-np.sum(shares * np.log2(shares)))


def p_histogram_summary(p_arr, step=0.05, iterations=None, converged=None, final_objective=None):
    """Compact summary of an edge-probability array: bin counts (not the raw
    m-length vector) plus a few scalar statistics.

    Grid sweeps (driver.py's hyperparameter grid, sweep.py's gamma-free grid)
    run many cells -- saving the full p_e vector for every cell is what makes
    their JSON logs blow up even on small graphs. This is what every grid
    cell should log instead; only the specific operating point(s) actually
    reused downstream (run_experiments.py, driver_gd_vs_exact.py,
    gradient_convergence.py) need the full vector saved.

    `iterations`/`converged`/`final_objective` are optional (callers that
    already track them, e.g. sweep.py's per-cell metrics, can pass them
    through so this compact summary is also the record of how that cell
    actually ran -- otherwise that information only lived in a CSV column,
    separate from the JSON logs saved under results/).
    """
    p_arr = np.asarray(p_arr, dtype=np.float64)
    bins = np.arange(0.0, 1.0 + step, step)
    counts, _ = np.histogram(p_arr, bins=bins)
    summary = {
        "bin_edges": bins.tolist(),
        "counts": counts.tolist(),
        "mean_p": float(p_arr.mean()) if p_arr.size else float("nan"),
        "std_p": float(p_arr.std()) if p_arr.size else float("nan"),
        "frac_strong": float((p_arr > 0.5).mean()) if p_arr.size else float("nan"),
        "decisiveness": float(((p_arr <= 0.1) | (p_arr >= 0.9)).mean()) if p_arr.size else float("nan"),
    }
    if iterations is not None:
        summary["iterations"] = int(iterations)
    if converged is not None:
        summary["converged"] = bool(converged)
    if final_objective is not None:
        summary["final_objective"] = float(final_objective)
    return summary


def binary_metrics(pred, labels):
    """Return (auc_roc, auc_pr, brier) of a continuous/binary predictor
    `pred` against binary ground truth `labels`, or NaNs if `labels` is
    degenerate (all-0 or all-1, undefined AUC). Shared by run_experiments.py
    (Q2/Q3, in-process on the small datasets) and the parse_espresso_vs_stc_
    table.py/parse_informed_stc_table.py large-dataset merge (out-of-process,
    reading driver.py's "stc-scalability"/"solution-compare" JSON outputs)."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    labels = np.asarray(labels)
    if labels.sum() == 0 or labels.sum() == len(labels):
        nan = float("nan")
        return nan, nan, nan
    return (
        roc_auc_score(labels, pred),
        average_precision_score(labels, pred),
        brier_score_loss(labels, pred),
    )


def load_edge_labels(path):
    """Read a stc_baselines.py labels file ('u v label' per line) into
    {(u, v) sorted tuple: int label}. Shared by parse_espresso_vs_stc_table.py,
    parse_informed_stc_table.py, and summarize_stc_scalability.py."""
    labels = {}
    with open(path) as f:
        for line in f:
            u, v, lab = line.split()
            labels[tuple(sorted((int(u), int(v))))] = int(lab)
    return labels


def load_solcmp_p_final(solcmp_dir, dataset, setting="convex", algo="nespresso"):
    """Load a solver's p_final dict ({(u, v) sorted tuple: float}) from the
    latest `driver.py --type solution-compare` log matching
    <solcmp_dir>/<dataset>/<algo>_<dataset>_<setting>_*.json, or None if none
    exists yet. `algo` is "nespresso" (the exact mirror-descent anchor) or
    "espresso" (the Adam baseline, run under the same gamma in the same
    solution-compare pass) -- see driver.py:run_solution_comparison, which
    writes nespresso_<tag>.json and espresso_<tag>.json side by side. Shared
    by parse_espresso_vs_stc_table.py and summarize_stc_scalability.py --
    both compare a hard-STC labeling against one of these p_finals."""
    ds_dir = Path(solcmp_dir, dataset)
    if not ds_dir.exists():
        return None
    matches = sorted(ds_dir.glob(f"{algo}_{dataset}_{setting}_*.json"),
                      key=lambda p: p.stat().st_mtime)
    if not matches:
        return None
    with open(matches[-1]) as f:
        entry = json.load(f)[0]
    p = {}
    for key, val in entry.get("p_final", {}).items():
        a, b = key.split(",")
        p[tuple(sorted((int(a), int(b))))] = float(val)
    return p


def load_stc_scalability_rows(base_dir=None):
    """Merge every `driver.py --type stc-scalability` summary JSON (oldest to
    newest, by filename timestamp) from both results/smalldata/stc_scalability/
    (local runs) and results/largedata/stc_scalability/ (HPC runs), keeping a
    row only if it landed in the directory matching its own dataset's
    LARGE_DATASETS membership -- drops anything from a stray mixed --datasets
    run instead of silently trusting it. Separate runs commonly cover disjoint
    datasets (e.g. one HPC job per large dataset), so ALL files in a kind are
    read and deduped by (dataset, method, weight_src), with a later file's row
    overriding an earlier file's for the same key -- reading only the single
    latest file would silently drop every earlier run's datasets. Shared by
    parse_espresso_vs_stc_table.py and parse_informed_stc_table.py."""
    if base_dir is None:
        base_dir = Path(__file__).parent / "results"
    base_dir = Path(base_dir)
    by_key = {}
    for kind, want_large in (("smalldata", False), ("largedata", True)):
        files = sorted((base_dir / kind / "stc_scalability").glob("stc_scalability_*.json"))
        for file in files:
            with open(file) as f:
                data = json.load(f)
            for r in data.get("rows", []):
                if (r["dataset"] in LARGE_DATASETS) != want_large:
                    continue
                key = (r["dataset"], r["method"], r.get("weight_src", "w"))
                by_key[key] = r
    return list(by_key.values())


def import_hyphenated(module_name, filename):
    """Import a module whose file name is not a valid Python identifier (e.g.
    'n-espresso.py'), so it can't be `import`ed normally. Looks up the file
    relative to this file's directory (src/)."""
    import importlib.util
    path = Path(__file__).parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_nespresso_grid_cell(dataset, alpha, lambd,
                              results_dir="results/hyperparam_sensitivity"):
    """Look up an existing N-ESPRESSO run at (dataset, alpha, lambd) from the
    hyperparameter-sensitivity grid (driver.py --type hyperparam), instead of
    re-running NESpressoNL.optimize() at the same operating point. Several
    experiments -- run_experiments.py, the GD-vs-exact convergence experiment,
    the gradient-convergence oracle's "converged p" input -- all want this
    exact same run.

    Returns the matching entry dict (with 'parameters', 'metrics', 'p_final'
    keys, as logged by n-espresso.py's CLI). Raises KeyError if no grid file
    exists for `dataset`, or if no cell matches (alpha, lambd) exactly.
    """
    import json

    ds_dir = Path(results_dir) / dataset
    files = sorted(ds_dir.glob("results_type1_*.json"),
                   key=lambda p: p.stat().st_mtime) if ds_dir.exists() else []
    if not files:
        raise KeyError(
            f"No {ds_dir}/results_type1_*.json found -- run driver.py's "
            f"hyperparam-sensitivity grid for '{dataset}' first.")

    with open(files[-1]) as f:
        entries = json.load(f)

    for e in entries:
        if e["algorithm"] != "n-espresso":
            continue
        p = e["parameters"]
        if abs(p["alpha"] - alpha) < 1e-12 and abs(p["lambd"] - lambd) < 1e-12:
            if not e.get("p_final"):
                raise KeyError(
                    f"Matching cell (alpha={alpha}, lambd={lambd}) found in "
                    f"{files[-1]} but has no p_final -- rerun that grid cell "
                    f"with --save_p_json.")
            return e

    raise KeyError(
        f"No exact grid cell for (alpha={alpha}, lambd={lambd}) in {files[-1]}. "
        f"Either pick an (alpha, lambd) that's on the grid, or add it as a new "
        f"cell there so it becomes reusable.")


def ensure_dataset(dataname):
    """Return the path to a dataset's preprocessed edge list, downloading and
    preprocessing it first if it is not already present in DATA_DIR.

    This is the single guard every run should go through so a missing dataset
    self-heals instead of failing later with a bare FileNotFoundError.
    Raises KeyError for unknown dataset names, and FileNotFoundError if the
    download runs but still does not produce the expected file.
    """
    if dataname not in DATASETS:
        raise KeyError(
            f"Unknown dataset '{dataname}'. Known: {sorted(DATASETS)}")
    path = DATA_DIR / DATASETS[dataname]
    if path.exists():
        return path
    print(f"[ensure_dataset] '{dataname}' not found at {path}; downloading…")
    import download_datasets
    download_datasets.main([dataname])
    if not path.exists():
        raise FileNotFoundError(
            f"Download of '{dataname}' completed but {path} is still missing.")
    return path


def subprocess_with_wall_budget(cmd, budget_s, tag, out_dir,
                                 sample_every=2.0, heartbeat_s=30.0):
    """Run `cmd` as its own process group under a hard wall-clock budget,
    killing the whole tree (SIGKILL) if it does not finish in time. Samples
    peak RSS across the process tree via psutil (if installed).

    Shared by driver.py's wall-budgeted mnemonics (solution-compare,
    stc-scalability, grad-convergence-scalability) and driver_scalability.py,
    which originated this pattern (see docstring there for the full
    outcome-classification rationale).

    Writes stdout_<tag>.txt / stderr_<tag>.txt under out_dir. Returns a dict:
      status        -- "success" | "timeout" | "oom" | "oom_killed" | "error"
                        | "signal_<N>"
      returncode, wall_s, peak_rss_gb, stderr_tail
      stdout, stderr -- paths (str) to the captured stdout/stderr files

    Does NOT parse the child's own JSON log -- callers who want runtime/
    iteration fields out of it should do so themselves once status ==
    "success", since the schema differs by script (n-espresso.py/espresso.py/
    n-espresso-r.py's --json_log vs. stc_baselines.py's --metrics_json).
    """
    import os
    import signal
    import subprocess
    import threading
    import time as _time

    try:
        import psutil
    except ImportError:
        psutil = None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stdout_{tag}.txt"
    err_path = out_dir / f"stderr_{tag}.txt"

    def sample_rss(proc):
        if psutil is None:
            return 0
        try:
            p = psutil.Process(proc.pid)
            procs = [p] + p.children(recursive=True)
            total = 0
            for q in procs:
                try:
                    total += q.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return total
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0

    peak = {"rss": 0}
    stop = threading.Event()

    def monitor():
        last_beat = _time.time()
        while not stop.is_set():
            rss = sample_rss(proc)
            if rss > peak["rss"]:
                peak["rss"] = rss
            now = _time.time()
            if now - last_beat >= heartbeat_s:
                print(f"    [{now - t0:6.0f}s] alive, RSS={rss / 1e9:6.2f} GB "
                      f"(peak {peak['rss'] / 1e9:6.2f} GB)", flush=True)
                last_beat = now
            stop.wait(sample_every)

    t0 = _time.time()
    with open(out_path, "w") as fout, open(err_path, "w") as ferr:
        # start_new_session => child is its own process-group leader, so we
        # can kill the whole tree (child + any BLAS/helper procs) on timeout.
        proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, text=True,
                                 start_new_session=True)
        mon = threading.Thread(target=monitor, daemon=True)
        mon.start()

        killed_by_timeout = False
        try:
            proc.wait(timeout=budget_s)
        except subprocess.TimeoutExpired:
            killed_by_timeout = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        finally:
            stop.set()
            mon.join(timeout=5)

    wall = _time.time() - t0
    rc = proc.returncode
    err_tail = err_path.read_text(errors="replace").splitlines()[-25:]
    err_text = "\n".join(err_tail)

    if killed_by_timeout:
        status = "timeout"
    elif rc == 0:
        status = "success"
    elif "MemoryError" in err_text:
        status = "oom"
    elif rc in (-signal.SIGKILL, 128 + signal.SIGKILL, -9, 137):
        status = "oom_killed"          # SIGKILL we did not send => OS/cgroup OOM
    elif rc is not None and rc < 0:
        status = f"signal_{-rc}"
    else:
        status = "error"

    return {
        "status": status, "returncode": rc, "wall_s": wall,
        "peak_rss_gb": (peak["rss"] / 1e9) if peak["rss"] else None,
        "stderr_tail": err_text,
        "stdout": str(out_path), "stderr": str(err_path),
    }


def save_edge_list_with_weights(path, edge_weights, duration=None):
    with open(path, 'w') as f:
        if duration is not None:
            f.write(f"%runtime: {duration}\n")
        for (u, v), w in edge_weights.items():
            f.write(f"{u} {v} {w:.6f}\n")
    print(f"Edge list with weights saved to: {path}")


# --- Plotting function (assumed defined elsewhere or as before) ---
def plot_graph_with_probabilities(graph: nx.Graph, p_dict: dict, pos=None, title="Graph with Edge Probabilities"):
    if not p_dict and graph.number_of_edges() > 0 : # Check if p_dict is empty but graph has edges
        print("p_dict is empty, but graph has edges. Plotting graph without probability data.")
        p_dict_default = {tuple(sorted(edge)): 0.5 for edge in graph.edges()} # Assign default for plotting
        # Fallthrough to plot with default values
    elif not p_dict and graph.number_of_edges() == 0:
        print("Graph has no edges and p_dict is empty. Nothing to plot.")
        return
    elif not graph.number_of_edges() > 0 and p_dict: # p_dict might have entries for non-existent edges
        print("Graph has no edges, but p_dict provided. Nothing to plot.")
        return


    if pos is None:
        pos = nx.spring_layout(graph, seed=42, k=0.8 if graph.number_of_nodes() > 1 else 1.0)

    edge_colors_values = [] 
    edge_widths = []
    
    current_graph_edges = list(graph.edges()) 
    
    # Use p_dict_default if original p_dict was empty but we want to plot the graph
    effective_p_dict = p_dict if p_dict else p_dict_default 

    for u, v in current_graph_edges:
        sorted_edge = tuple(sorted((u,v)))
        p_val = effective_p_dict.get(sorted_edge, 0.0) # Default to 0 if edge somehow missing from p_dict
        edge_colors_values.append(p_val)
        
        min_width = 0.5
        max_width = 5.0
        edge_widths.append(min_width + p_val * (max_width - min_width))

    fig, ax = plt.subplots(figsize=(12, 10))
    
    cmap = plt.get_cmap('coolwarm') 

    nodes = nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=300, node_color='lightblue', alpha=0.8)
    if current_graph_edges: # Only draw edges if they exist
        edges_artist = nx.draw_networkx_edges(graph, pos, ax=ax,
                                    edgelist=current_graph_edges, 
                                    width=edge_widths,
                                    edge_color=edge_colors_values, 
                                    edge_cmap=cmap,
                                    edge_vmin=0, 
                                    edge_vmax=1, 
                                    alpha=0.7)
        cbar = fig.colorbar(edges_artist, ax=ax, shrink=0.8, aspect=20, label='$p_e$ (Probability of Strong Tie)')

    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=10)

    ax.set_title(title, fontsize=15) 
    ax.axis('off') 
    
    plt.show()

def plot_probability_histogram(p_array, step=0.05):
    """
    Plots a histogram of edge probabilities with a specific bin step.
    
    Parameters:
    -----------
    p_array : array-like or dict
        The probabilities to plot. Can be the p_dict or the raw p array.
    step : float
        The width of each bin in the histogram (default 0.05).
    """
    # If passed the p_dict instead of the numpy array, extract the values
    if isinstance(p_array, dict):
        probabilities = list(p_array.values())
    else:
        probabilities = p_array
        
    # Define the bins precisely from 0.0 to 1.0 using the requested step
    bins = np.arange(0.0, 1.0 + step, step)
    
    plt.figure(figsize=(8, 5))
    
    # Plot the histogram
    # edgecolor='black' adds a nice border to make the 0.05 steps clearly visible
    plt.hist(probabilities, bins=bins, edgecolor='black', color='steelblue', alpha=0.8)
    
    plt.title('Distribution of Final Edge Probabilities ($p_e$)')
    plt.xlabel('Probability ($p_e$)')
    plt.ylabel('Number of Edges')
    
    # Force the x-axis ticks to show every 0.1 for readability
    plt.xticks(np.arange(0.0, 1.1, 0.1))
    plt.xlim(-0.02, 1.02)
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()
def read_input_graph(dataname, datatype=1):
    if datatype == 1:
        graph_path = DATASETS[dataname]
        path = DATA_DIR / DATASETS[dataname]
        raw_edges = read_edge_list(path)
        G = nx.Graph()
        G.add_edges_from(raw_edges)
        G.remove_edges_from(nx.selfloop_edges(G))
        return G


def read_konect_file(path):
    edges = []
    with open(path, 'r') as f:
        for line in f:
            if line.startswith('%'):
                continue  # Skip header
            u, v = map(int, line.strip().split())
            edges.append((u, v))
    return edges


def read_edge_list(path):
    """Read a weighted edge list file (u v w, one per line, # comments ignored).

    Returns list of (u, v) int pairs; the weight column is discarded so the
    caller can build an unweighted undirected graph from pure topology.
    """
    edges = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('%'):
                continue
            parts = line.split()
            edges.append((int(parts[0]), int(parts[1])))
    return edges


def load_graph_csr(path):
    """Load an undirected simple graph from a weighted edge list (`u v [w]` per
    line; `#`/`%` comment lines ignored) directly into a compact CSR form,
    without networkx. Node ids are remapped to [0, n). Returns a dict with:

        n, m       : number of nodes / undirected edges
        u, v       : int32 arrays (length m), edge endpoints as node indices, u < v
        deg        : int64 array (length n), node degrees
        nbr_ptr    : int64 array (length n+1), CSR row pointers
        nbr_node   : int32 array (length 2m), neighbour node index of each (node, nbr)
        nbr_eid    : int32 array (length 2m), edge index of each (node, nbr)
        node_ids   : int64 array (length n), index -> original node id

    This keeps a 56M-edge graph in a few GB (vs tens of GB for a networkx Graph).
    """
    import pandas as pd
    try:
        df = pd.read_csv(path, sep=" ", header=None, comment="#",
                         usecols=[0, 1], names=["u", "v"], dtype=np.int64, engine="c")
        uu = df["u"].to_numpy(np.int64); vv = df["v"].to_numpy(np.int64)
    except Exception:
        df = pd.read_csv(path, sep=r"\s+", header=None, comment="#",
                         usecols=[0, 1], names=["u", "v"], engine="python")
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        uu = df["u"].to_numpy(np.int64); vv = df["v"].to_numpy(np.int64)

    keep = uu != vv                                   # drop self-loops
    a = np.minimum(uu[keep], vv[keep])
    b = np.maximum(uu[keep], vv[keep])

    node_ids, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    inv = np.ravel(inv)
    n = int(node_ids.shape[0])
    ai = inv[:a.shape[0]]; bi = inv[a.shape[0]:]

    key = np.unique(ai.astype(np.int64) * n + bi.astype(np.int64))   # dedup edges
    m = int(key.shape[0])
    u = (key // n).astype(np.int32); v = (key % n).astype(np.int32)

    deg = (np.bincount(u, minlength=n) + np.bincount(v, minlength=n)).astype(np.int64)

    src = np.concatenate([u, v]).astype(np.int64)
    dst = np.concatenate([v, u]).astype(np.int64)
    eid = np.concatenate([np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64)])
    order = np.argsort(src, kind="stable")
    nbr_node = dst[order].astype(np.int32)
    nbr_eid = eid[order].astype(np.int32)
    nbr_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=nbr_ptr[1:])

    return {"n": n, "m": m, "u": u, "v": v, "deg": deg,
            "nbr_ptr": nbr_ptr, "nbr_node": nbr_node, "nbr_eid": nbr_eid,
            "node_ids": node_ids}

def exact_objective_csr(g, p, alpha, lambd, gamma):
    """Exact F(p) = alpha*W_k(p) + lambd*V(p) - gamma*H(p) on a CSR graph (see
    load_graph_csr), via direct neighbourhood-intersection triangle counting
    (O(sum_e min(deg_u, deg_v))). p must be aligned to g's edge order (g["u"]/
    g["v"]). Shared by n-espresso-r.py's own exact-objective check and by
    driver.py's solution-compare, so every algorithm's final p is scored with
    the identical formula/edge-alignment instead of trusting each script's own
    (possibly sampled, possibly off-by-one) self-reported history."""
    from scipy.special import xlogy
    n, m = g["n"], g["m"]
    u, v, deg, nbr_ptr, nbr_node = g["u"], g["v"], g["deg"], g["nbr_ptr"], g["nbr_node"]
    W = np.sum(1.0 - p)
    H = -np.sum(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p))
    S = np.zeros(n); np.add.at(S, u, p); np.add.at(S, v, p)
    sq = np.zeros(n); np.add.at(sq, u, p ** 2); np.add.at(sq, v, p ** 2)
    wedge_sum = 0.5 * np.sum(S ** 2 - sq)

    eid = {}
    for i in range(m):
        a, b = int(u[i]), int(v[i])
        eid[(a, b)] = i; eid[(b, a)] = i
    tri = 0.0  # each triangle counted once per incident edge (3x) -> divide by 3
    for i in range(m):
        a, b = int(u[i]), int(v[i])
        w, o = (a, b) if deg[a] <= deg[b] else (b, a)
        o_nbrs = set(nbr_node[nbr_ptr[o]:nbr_ptr[o + 1]].tolist())
        for z in nbr_node[nbr_ptr[w]:nbr_ptr[w + 1]]:
            z = int(z)
            if z != o and z in o_nbrs:
                puv, puz, pvz = p[i], p[eid[(a, z)]], p[eid[(b, z)]]
                tri += puv * pvz + pvz * puz + puz * puv
    V_exact = wedge_sum - tri / 3.0
    return float(alpha * W + lambd * V_exact - gamma * H)


class TriangleGenerator:
    """
    Computes Chiba-Nishizeki DAG structures once and provides a memory-efficient 
    generator to yield triangles on the fly, avoiding massive dictionary allocations.
    """
    def __init__(self, graph):
        self.graph = graph
        
        # 1. Degeneracy Ordering
        degrees = dict(graph.degree())
        pq = [(deg, id(n), n) for n, deg in degrees.items()]
        heapq.heapify(pq)
        in_pq = set(graph.nodes())
        peeling_rank = {}
        rank = 0
        while pq:
            deg, _, u = heapq.heappop(pq)
            if u not in in_pq: continue
            in_pq.remove(u)
            peeling_rank[u] = rank
            rank += 1
            for v in graph.neighbors(u):
                if v in in_pq:
                    degrees[v] -= 1
                    heapq.heappush(pq, (degrees[v], id(v), v))
                    
        # 2. Build DAG based on peeling rank
        self.adj_dir = {n: [] for n in graph.nodes()}
        for u, v in graph.edges():
            if peeling_rank[u] < peeling_rank[v]:
                self.adj_dir[u].append(v)
            else:
                self.adj_dir[v].append(u)
                
        # 3. Fast existence lookups
        self.adj_orig = {n: set(graph.neighbors(n)) for n in graph.nodes()}

    def get_triangles(self):
        """Yields (u, v, w) tuples representing triangles in the graph."""
        for u in self.graph.nodes():
            out_u = self.adj_dir[u]
            for i in range(len(out_u)):
                v = out_u[i]
                for j in range(i + 1, len(out_u)):
                    w = out_u[j]
                    if w in self.adj_orig[v]:
                        yield (u, v, w)


def chiba_nishizeki_csr(g, count_triangles=True, verbose=False):
    """Exact Chiba-Nishizeki triangle listing directly on the CSR arrays returned
    by ``load_graph_csr`` -- no networkx, no per-node Python dicts.

    Returns ``(e1, e2, e3[, tri_counts])`` where ``e1/e2/e3`` are int32 arrays of
    edge indices (one entry per triangle, one edge id per column) and, if
    ``count_triangles``, ``tri_counts`` is an int32 array of per-edge triangle
    counts. Edge ids match the row order of ``g["u"]/g["v"]`` (lexicographically
    sorted, so ``u*n+v`` is monotone and membership is a single ``searchsorted``).

    This is the *exact* enumeration the N-ESPRESSO / Adam baselines depend on. It
    is deliberately not sampled: on dense graphs the triangle count explodes and
    the returned arrays (12 bytes/triangle) exhaust memory -- that memory wall is
    the scalability result the ristretto variant is designed to avoid.
    """
    from array import array as carray

    n, m = g["n"], g["m"]
    deg = g["deg"]; nbr_ptr = g["nbr_ptr"]; nbr_node = g["nbr_node"]
    u = g["u"].astype(np.int64); v = g["v"].astype(np.int64)

    # Lexicographic edge key -> monotone, so an edge (a<b) exists iff its key is
    # present in ekey; searchsorted then also yields the edge id directly.
    ekey = u * n + v                                   # sorted ascending

    # --- Degeneracy (peeling) ordering via a lazy min-heap on current degree ---
    cur = deg.astype(np.int64).copy()
    removed = np.zeros(n, dtype=bool)
    heap = [(int(cur[i]), i) for i in range(n)]
    heapq.heapify(heap)
    rank = np.empty(n, dtype=np.int64)
    r = 0
    while heap:
        d, x = heapq.heappop(heap)
        if removed[x] or d != cur[x]:
            continue                                   # stale heap entry
        removed[x] = True
        rank[x] = r; r += 1
        for p in range(nbr_ptr[x], nbr_ptr[x + 1]):
            y = nbr_node[p]
            if not removed[y]:
                cur[y] -= 1
                heapq.heappush(heap, (int(cur[y]), y))

    # --- Orient each edge low-rank -> high-rank, group out-neighbours by source ---
    a = g["u"]; b = g["v"]                              # node indices, a<b by index
    a_lower = rank[a] < rank[b]
    lo = np.where(a_lower, a, b)
    hi = np.where(a_lower, b, a)
    order = np.argsort(lo, kind="stable")              # group by source (out-list)
    out_nbr = hi[order].astype(np.int64)
    out_eid = order.astype(np.int64)                   # edge id of (source, out_nbr)
    out_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(lo, minlength=n), out=out_ptr[1:])

    e1_buf = carray('i'); e2_buf = carray('i'); e3_buf = carray('i')
    tri_counts = np.zeros(m, dtype=np.int32) if count_triangles else None

    # For each vertex x, every out-neighbour pair (y, w) that is itself an edge
    # closes a triangle. Pair generation + membership test are vectorised per x.
    for x in range(n):
        s, e = out_ptr[x], out_ptr[x + 1]
        L = e - s
        if L < 2:
            continue
        nbrs = out_nbr[s:e]
        eids = out_eid[s:e]
        ii, jj = np.triu_indices(L, k=1)               # all out-neighbour pairs
        y = nbrs[ii]; w = nbrs[jj]
        lo2 = np.minimum(y, w); hi2 = np.maximum(y, w)
        keys = lo2 * n + hi2
        pos = np.searchsorted(ekey, keys)
        pos_clip = np.minimum(pos, m - 1)
        exists = ekey[pos_clip] == keys
        if not exists.any():
            continue
        e_xy = eids[ii][exists]                         # edge (x, y)
        e_xw = eids[jj][exists]                         # edge (x, w)
        e_yw = pos[exists]                              # edge (y, w)
        e1_buf.extend(e_xy.astype(np.int32).tolist())
        e2_buf.extend(e_xw.astype(np.int32).tolist())
        e3_buf.extend(e_yw.astype(np.int32).tolist())
        if count_triangles:
            np.add.at(tri_counts, e_xy, 1)
            np.add.at(tri_counts, e_xw, 1)
            np.add.at(tri_counts, e_yw, 1)
        if verbose and x % 200000 == 0:
            print(f"  [CN-CSR] node {x}/{n}  triangles so far: {len(e1_buf)}", flush=True)

    e1 = np.frombuffer(e1_buf, dtype=np.int32).copy()
    e2 = np.frombuffer(e2_buf, dtype=np.int32).copy()
    e3 = np.frombuffer(e3_buf, dtype=np.int32).copy()
    if count_triangles:
        return e1, e2, e3, tri_counts
    return e1, e2, e3


# ---------------------------------------------------------------------------
# Environment provenance (docs/EXPERIMENT_PROTOCOL.md, R1)
# ---------------------------------------------------------------------------

def env_provenance():
    """Identify the machine and code version that produced a result row.

    Without this, rows from the cluster and from a laptop are indistinguishable
    in the JSON and can be silently combined into one table -- or worse, into
    one ratio (R2). Every driver writing result rows must attach this.
    """
    import os
    import platform
    import socket
    import subprocess

    def _git(*args):
        try:
            return subprocess.run(("git",) + args, cwd=Path(__file__).parent,
                                  capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except Exception:
            return None

    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        # Set by Apptainer inside the container; absent on a bare host.
        "in_container": bool(os.environ.get("APPTAINER_NAME")
                             or os.environ.get("SINGULARITY_NAME")),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }
