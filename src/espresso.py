import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix, eye
from scipy.special import xlogy
import argparse
import json
import heapq
import math
from array import array as carray  # C-backed int array: 4 bytes/int vs ~28 for Python list
from pathlib import Path
from common import read_konect_file, read_edge_list, plot_graph_with_probabilities, save_edge_list_with_weights, plot_probability_histogram, read_input_graph, TriangleGenerator, load_graph_csr, chiba_nishizeki_csr, DATASETS, DATA_DIR, ensure_dataset, p_histogram_summary

import time

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NpEncoder, self).default(obj)

class StochasticWeakEdgeOptimizer:
    """ESpresso optimiser with selectable variance or entropy regulariser.

    Parameters
    ----------
    graph : nx.Graph
        Input (undirected) social network.
    lambd : float
        Weight for the STC-violation term V(p).
    gamma : float
        Weight for the regulariser R(p) (variance or entropy).
    alpha_wk : float, default 1.0
        Weight for the weak-edge penalty W_k(p).
    k_power : float, default 1.0
        Exponent k in W_k(p)=∑(1-p)^k (k≥1).
    reg_type : {"variance", "entropy"}, default "variance"
        Choice of uncertainty regulariser.
    """

    def __init__(self,
                 graph: nx.Graph = None,
                 lambd: float = 0.25,
                 gamma: float = 0.5,
                 initp: float = 0.5,
                 alpha_wk: float = 1.0,
                 k_power: float = 1.0,
                 reg_type: str = "variance",
                 csr: dict = None,
                 verbose_cn: bool = False):

        if lambd < 0 or gamma < 0 or alpha_wk < 0:
            raise ValueError("lambda, gamma, and alpha_wk must be non-negative.")
        if k_power <= 0:
            raise ValueError("k_power for W_k term must be positive (typically ≥1).")
        if reg_type not in {"variance", "entropy"}:
            raise ValueError("reg_type must be 'variance' or 'entropy'.")

        self.lambd = lambd
        self.gamma = gamma
        self.p0 = initp
        self.alpha_wk = alpha_wk
        self.k_power = k_power
        self.reg_type = reg_type
        self.csr_mode = csr is not None
        if self.csr_mode:
            self._init_from_csr(csr, verbose_cn)
            return

        if not isinstance(graph, nx.Graph):
            raise TypeError("Input graph must be a networkx.Graph object.")
        self.graph = graph
        self.edges = sorted([tuple(sorted(e)) for e in self.graph.edges()])
        self.num_edges = len(self.edges)
        self.edge_to_idx = {e: i for i, e in enumerate(self.edges)}
        self.idx_to_edge = {i: e for i, e in enumerate(self.edges)}

        if self.num_edges == 0:
            self.cn_time = 0.0
            return

        # Node integer indexing for numpy gather/scatter ops
        self.nodes = list(graph.nodes())
        self.n_nodes = len(self.nodes)
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.u_arr = np.array([self.node_to_idx[u] for u, v in self.edges], dtype=np.int32)
        self.v_arr = np.array([self.node_to_idx[v] for u, v in self.edges], dtype=np.int32)

        t0_cn = time.time()
        self._precompute_triangle_arrays()
        self.cn_time = time.time() - t0_cn

    def _init_from_csr(self, g, verbose_cn=False):
        """CSR-native construction: exact triangle listing off the compact arrays
        (no networkx). Same memory-heavy exact path as N-ESPRESSO -- the triangle
        arrays are what exhaust memory on dense graphs."""
        self.graph = None
        self.edges = None                                  # not materialised
        self.idx_to_edge = None
        self.num_edges = int(g["m"])
        self.n_nodes = int(g["n"])
        if self.num_edges == 0:
            self.cn_time = 0.0
            return
        self.u_arr = g["u"].astype(np.int32)
        self.v_arr = g["v"].astype(np.int32)
        t0_cn = time.time()
        e1, e2, e3 = chiba_nishizeki_csr(g, count_triangles=False, verbose=verbose_cn)
        self.e1_arr, self.e2_arr, self.e3_arr = e1, e2, e3
        self.cn_time = time.time() - t0_cn

    def _precompute_triangle_arrays(self):
        """
        Run Chiba-Nishizeki once and store triangle edge-index triples as flat
        numpy int32 arrays.  compute_grad_V then uses np.bincount instead of a
        Python generator loop — called twice per iteration, so halving the Python
        overhead here doubles the per-iteration speedup.
        """
        degrees = dict(self.graph.degree())
        pq = [(deg, id(n), n) for n, deg in degrees.items()]
        heapq.heapify(pq)
        in_pq = set(self.graph.nodes())
        peeling_rank = {}
        rank = 0
        while pq:
            deg, _, u = heapq.heappop(pq)
            if u not in in_pq: continue
            in_pq.remove(u)
            peeling_rank[u] = rank
            rank += 1
            for v in self.graph.neighbors(u):
                if v in in_pq:
                    degrees[v] -= 1
                    heapq.heappush(pq, (degrees[v], id(v), v))

        adj_dir = {n: [] for n in self.graph.nodes()}
        for u, v in self.edges:
            if peeling_rank[u] < peeling_rank[v]: adj_dir[u].append(v)
            else: adj_dir[v].append(u)
        adj_orig = {n: set(self.graph.neighbors(n)) for n in self.graph.nodes()}

        e1_buf = carray('i')
        e2_buf = carray('i')
        e3_buf = carray('i')
        edge_to_idx = self.edge_to_idx

        for u in self.graph.nodes():
            out_u = adj_dir[u]
            for i in range(len(out_u)):
                v = out_u[i]
                for j in range(i + 1, len(out_u)):
                    w = out_u[j]
                    if w in adj_orig[v]:
                        e1 = edge_to_idx[tuple(sorted((u, v)))]
                        e2 = edge_to_idx[tuple(sorted((v, w)))]
                        e3 = edge_to_idx[tuple(sorted((u, w)))]
                        e1_buf.append(e1)
                        e2_buf.append(e2)
                        e3_buf.append(e3)

        self.e1_arr = np.frombuffer(e1_buf, dtype=np.int32).copy()
        self.e2_arr = np.frombuffer(e2_buf, dtype=np.int32).copy()
        self.e3_arr = np.frombuffer(e3_buf, dtype=np.int32).copy()
        del e1_buf, e2_buf, e3_buf

    def compute_grad_V(self, p: np.ndarray) -> np.ndarray:
        """Computes M_wedge @ p via vectorized numpy ops (no Python loops)."""
        if self.num_edges == 0: return np.zeros(0)

        m, n = self.num_edges, self.n_nodes
        e1, e2, e3 = self.e1_arr, self.e2_arr, self.e3_arr

        # S[node] = sum of p over incident edges
        S = (np.bincount(self.u_arr, weights=p, minlength=n) +
             np.bincount(self.v_arr, weights=p, minlength=n))

        # t[e] = sum over triangles containing e of (p[e'] + p[e''])
        t = (np.bincount(e1, weights=p[e2] + p[e3], minlength=m) +
             np.bincount(e2, weights=p[e1] + p[e3], minlength=m) +
             np.bincount(e3, weights=p[e1] + p[e2], minlength=m))

        return S[self.u_arr] + S[self.v_arr] - 2.0 * p - t

    def Wk_p(self, p: np.ndarray) -> float:
        if p.size == 0: return 0.0
        if self.k_power == 1.0: return np.sum(1 - p)
        return np.sum(np.power(np.maximum(1 - p, 1e-12), self.k_power))

    def V_p(self, p: np.ndarray, grad_V: np.ndarray = None) -> float:
        """Calculates 0.5 * p^T (M_wedge @ p). Passes grad_V to avoid double work."""
        if p.size == 0: return 0.0
        if grad_V is None:
            grad_V = self.compute_grad_V(p)
        return 0.5 * float(p @ grad_V)

    def R_p(self, p: np.ndarray) -> float:
        if p.size == 0: return 0.0
        if self.reg_type == "variance": return np.sum(p * (1 - p))
        eps = 1e-12
        p_clip = np.clip(p, eps, 1 - eps)
        return -np.sum(p_clip * np.log(p_clip) + (1 - p_clip) * np.log(1 - p_clip))

    def objective_function(self, p: np.ndarray, grad_V: np.ndarray = None) -> float:
        if self.num_edges == 0: return 0.0
        return (self.alpha_wk * self.Wk_p(p) + self.lambd * self.V_p(p, grad_V) - self.gamma * self.R_p(p))

    def _grad_Wk(self, p: np.ndarray) -> np.ndarray:
        if self.k_power == 1.0: return -self.alpha_wk * np.ones_like(p)
        one_minus_p = 1 - p
        base = np.maximum(one_minus_p, 1e-12)
        g = -self.k_power * self.alpha_wk * np.power(base, self.k_power - 1)
        if self.k_power > 1: g[one_minus_p == 0] = 0.0
        return g

    def gradient(self, p: np.ndarray) -> tuple:
        """Returns (full gradient, grad_V) to allow the caller to reuse grad_V."""
        if self.num_edges == 0: return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        grad = self._grad_Wk(p)

        grad_V = self.compute_grad_V(p)
        grad += self.lambd * grad_V

        if self.reg_type == "variance":
            grad -= self.gamma * (1 - 2 * p)
        else:
            eps = 1e-12
            p_clip = np.clip(p, eps, 1 - eps)
            grad -= self.gamma * np.log((1 - p_clip) / p_clip)

        return grad, grad_V

    # ------------------------------------------------------------------
    #                         Optimisation
    # ------------------------------------------------------------------
    def optimize(self, learning_rate: float=0.001, beta1: float=0.9, beta2: float=0.999, epsilon: float=1e-8, iterations: int=1000, tol: float=1e-4, verbose: bool=True, force_iters: bool=False):
        if self.num_edges == 0: return {}, np.array([], dtype=np.float64), []

        p = np.full(self.num_edges, self.p0)
        m_adam, v_adam, history = np.zeros_like(p), np.zeros_like(p), []

        for t in range(1, iterations + 1):
            g, grad_V = self.gradient(p)
            m_adam = beta1 * m_adam + (1 - beta1) * g
            v_adam = beta2 * v_adam + (1 - beta2) * (g ** 2)
            m_hat = m_adam / (1 - beta1 ** t)
            v_hat = v_adam / (1 - beta2 ** t)
            p_new = p - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
            p_new = np.clip(p_new, 0, 1)

            # Compute grad_V(p_new) once; reuse it for both objective and next verbose log
            grad_V_new = self.compute_grad_V(p_new)
            f_new = self.objective_function(p_new, grad_V=grad_V_new)
            history.append(f_new)

            if not force_iters and t > 1 and abs(history[-1] - history[-2]) < tol * (abs(history[-2]) + tol):
                if verbose:
                    print(f"Converged at iteration {t} with objective {f_new:.6f}")
                p = p_new
                break
            p = p_new

            if verbose and (t % max(1, iterations // 10) == 0 or t == iterations):
                Wk_val = self.alpha_wk * self.Wk_p(p)
                V_val = self.lambd * self.V_p(p, grad_V_new)
                R_val = -self.gamma * self.R_p(p)
                print(
                    f"Iter {t}/{iterations} | F={f_new:.4f} | "
                    f"αWk={Wk_val:.2f}, λV={V_val:.2f}, -γR={R_val:.2f}"
                )
        else:
            if verbose:
                print(f"Reached max iterations ({iterations}) with objective {history[-1]:.6f}")

        # Skip materialising the m-entry probability dict on huge (CSR) graphs.
        p_dict = {} if self.csr_mode else {self.idx_to_edge[i]: p[i] for i in range(self.num_edges)}
        return p_dict, p, history

# ----------------------------------------------------------------------
#                              CLI wrapper
# ----------------------------------------------------------------------

def main_script_logic(args):
    try:
        path = args.input if args.input else ensure_dataset(args.dataset)
        # CSR-native loading (no networkx): failures land in triangle enumeration.
        t0_load = time.time()
        g = load_graph_csr(path)
        print(f"Graph: {g['n']} nodes, {g['m']} edges. (loaded in {time.time()-t0_load:.2f}s)\n", flush=True)

        t0_pre = time.time()
        opt = StochasticWeakEdgeOptimizer(
            csr=g, lambd=args.lambd, gamma=args.gamma, initp=args.p0,
            alpha_wk=args.alpha_wk, k_power=args.k_power, reg_type=args.reg_type,
            verbose_cn=not args.quiet,
        )
        precompute_time = time.time() - t0_pre
        print(f"Exact triangle listing done: {opt.cn_time:.2f}s\n", flush=True)

        if not args.quiet:
            print("--- Running optimisation ---")

        runs_data = []
        for run_idx in range(1, args.runs + 1):
            t0_opt = time.time()
            p_dict, p_arr, history = opt.optimize(learning_rate=args.lr, iterations=args.iterations, verbose=not args.quiet, force_iters=args.force_iters)
            opt_time = time.time() - t0_opt

            if not args.quiet: print(f"Finished in {precompute_time + opt_time:.2f} s\n")

            if hasattr(args, 'json_log') and args.json_log:
                ds_name = args.dataset if args.dataset else args.input
                log_data = {
                    "algorithm": "espresso",
                    "dataset": ds_name,
                    "run_id": run_idx,
                    "parameters": {
                        "alpha": opt.alpha_wk,
                        "lambd": opt.lambd,
                        "gamma": opt.gamma,
                        "k_power": opt.k_power,
                        "reg_type": opt.reg_type,
                        "p0": opt.p0,
                        "iterations_limit": args.iterations,
                        "lr": args.lr,
                    },
                    "metrics": {
                        "iterations": len(history),
                        "history": history,
                        "runtime_total": precompute_time + opt_time,
                        "runtime_optimization": opt_time,
                        "runtime_precompute": precompute_time,
                        "runtime_chiba_nishizeki": getattr(opt, 'cn_time', 0.0)
                    },
                    "p_summary": p_histogram_summary(p_arr),
                }
                if run_idx == 1 and hasattr(args, 'save_p_json') and args.save_p_json:
                    # CSR mode never materialises p_dict -- rebuild edge-tuple keys
                    # from the CSR arrays + original node ids instead.
                    node_ids = g["node_ids"]
                    log_data["p_final"] = {
                        f"{int(node_ids[u])},{int(node_ids[v])}": float(p)
                        for u, v, p in zip(g["u"], g["v"], p_arr)
                    }
                runs_data.append(log_data)

        if hasattr(args, 'json_log') and args.json_log:
            # The default log path is under results/, which does not exist in a fresh
            # clone; create it rather than crashing after the run has finished.
            Path(args.json_log).parent.mkdir(parents=True, exist_ok=True)
            with open(args.json_log, "w") as f:
                json.dump(runs_data, f, indent=4, cls=NpEncoder)

    except Exception as e:
        import traceback, sys
        print(f"Error: {e}"); traceback.print_exc(); sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ESPRESSO with selectable variance/entropy regulariser.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", metavar="NAME")
    src.add_argument("--input", metavar="FILE")

    parser.add_argument("--alpha_wk", type=float, default=1.0)
    parser.add_argument("-k", "--k_power", type=float, default=1.0)
    parser.add_argument("-l", "--lambd", type=float, default=0.25)
    parser.add_argument("-g", "--gamma", type=float, default=0.5)
    parser.add_argument("--reg_type", choices=["variance", "entropy"], default="entropy")
    parser.add_argument("-i", "--iterations", type=int, default=500)
    parser.add_argument("--force_iters", action="store_true", help="Disable the relative-delta early-stop and always run the full -i/--iterations count (for fixed-iteration comparisons, e.g. driver.py solution-compare)")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--p0", type=float, default=0.05)
    parser.add_argument("-p", "--plot", action="store_true")
    parser.add_argument("-q", "--quiet", action="store_true")
    parser.add_argument("--save_p_json", action="store_true")
    parser.add_argument("--json_log", type=str, default="results/log.json")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--runs", type=int, default=1)

    cli_args = parser.parse_args()
    main_script_logic(cli_args)
