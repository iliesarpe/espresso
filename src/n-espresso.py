import numpy as np
import networkx as nx
import argparse
from pathlib import Path
from common import read_konect_file, read_edge_list, plot_graph_with_probabilities, save_edge_list_with_weights, plot_probability_histogram
import time
import heapq
import math
import json
from array import array as carray  # C-backed int array: 4 bytes/element vs 28 for Python list of ints
from pathlib import Path
from scipy.special import expit as sigmoid, xlogy

from common import read_konect_file, read_edge_list, plot_graph_with_probabilities, save_edge_list_with_weights, plot_probability_histogram, read_input_graph, TriangleGenerator, load_graph_csr, chiba_nishizeki_csr, DATASETS, DATA_DIR, ensure_dataset, p_histogram_summary

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NpEncoder, self).default(obj)

class NESpressoNL:
    def __init__(self, graph: nx.Graph = None, csr: dict = None, alpha: float=1.0, lambd: float=0.25, delta: float=0.01, p0val: float=0.05, err_acc: float=1e-4, max_iter: int=500, verbose_cn: bool=False, gamma_override: float=None, force_iters: bool=False, triangle_arrays=None, min_iter: int=0):
        self.alpha = alpha
        self.lambd = lambd
        self.delta = delta
        self.p0val = p0val
        self.err_acc = err_acc
        self.max_iter = max_iter
        self.gamma_override = gamma_override
        self.force_iters = force_iters
        self.min_iter = int(min_iter)
        self.triangle_arrays = triangle_arrays
        self.last_converged = False
        self.last_iterations = 0
        self.last_residual = float("nan")
        # ``last_residual`` is retained for compatibility and is the final
        # mirror-step size.  These two diagnostics explicitly test first-order
        # stationarity; the paper's relative-objective early stop does not.
        self.last_fixed_point_residual = float("nan")
        self.last_gradient_residual = float("nan")
        self.csr_mode = csr is not None
        if self.csr_mode:
            self._init_from_csr(csr, verbose_cn, triangle_arrays)
            return
        if not isinstance(graph, nx.Graph): raise TypeError("graph must be a networkx.Graph.")
        self.graph = graph
        self.edges = sorted([tuple(sorted(e)) for e in self.graph.edges()])
        self.m = len(self.edges)
        if self.m == 0: return
        self.edge_to_idx = {e: i for i, e in enumerate(self.edges)}

        # Node integer indexing for numpy gather/scatter ops
        self.nodes = list(graph.nodes())
        self.n_nodes = len(self.nodes)
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.u_arr = np.array([self.node_to_idx[u] for u, v in self.edges], dtype=np.int32)
        self.v_arr = np.array([self.node_to_idx[v] for u, v in self.edges], dtype=np.int32)

        t0_cn = time.time()
        triangle_counts = self._precompute_triangle_arrays()
        self.cn_time = time.time() - t0_cn

        degrees = dict(graph.degree())
        self.W_max = 0
        for i, (u, v) in enumerate(self.edges):
            w_val = degrees[u] + degrees[v] - 2 - 2 * triangle_counts[i]
            if w_val > self.W_max:
                self.W_max = w_val

        self.gamma = self.gamma_override if self.gamma_override is not None else (self.lambd * self.W_max) / 4.0 + self.delta
        self.L = (self.lambd * self.W_max) / 4.0 + self.gamma

    def _init_from_csr(self, g, verbose_cn=False, triangle_arrays=None):
        """CSR-native construction: exact triangle listing straight off the compact
        arrays (no networkx). This is the memory-heavy exact path whose triangle
        arrays blow up on dense graphs -- the scalability wall we want to measure."""
        self.graph = None
        self.edges = None                                  # not materialised (would be m tuples)
        self.m = int(g["m"])
        self.n_nodes = int(g["n"])
        if self.m == 0:
            self.cn_time = 0.0
            self.W_max = 0
            self.gamma = self.gamma_override if self.gamma_override is not None else self.delta
            self.L = 2 * self.gamma
            return
        self.u_arr = g["u"].astype(np.int32)
        self.v_arr = g["v"].astype(np.int32)

        t0_cn = time.time()
        if triangle_arrays is None:
            e1, e2, e3, triangle_counts = chiba_nishizeki_csr(
                g, count_triangles=True, verbose=verbose_cn)
        else:
            if len(triangle_arrays) not in {3, 4}:
                raise ValueError("triangle_arrays must contain (e1,e2,e3[,counts])")
            e1, e2, e3 = triangle_arrays[:3]
            if len(triangle_arrays) == 4:
                triangle_counts = np.asarray(triangle_arrays[3], dtype=np.int64)
            else:
                triangle_counts = np.zeros(self.m, dtype=np.int64)
                np.add.at(triangle_counts, np.asarray(e1, dtype=np.int64), 1)
                np.add.at(triangle_counts, np.asarray(e2, dtype=np.int64), 1)
                np.add.at(triangle_counts, np.asarray(e3, dtype=np.int64), 1)
        self.e1_arr, self.e2_arr, self.e3_arr = e1, e2, e3
        self.cn_time = time.time() - t0_cn

        deg = g["deg"]
        w_vals = deg[g["u"]] + deg[g["v"]] - 2 - 2 * triangle_counts.astype(np.int64)
        self.W_max = int(w_vals.max()) if self.m else 0

        self.gamma = self.gamma_override if self.gamma_override is not None else (self.lambd * self.W_max) / 4.0 + self.delta
        self.L = (self.lambd * self.W_max) / 4.0 + self.gamma

    def _precompute_triangle_arrays(self):
        """
        Run Chiba-Nishizeki once and store all triangle edge-index triples as flat
        numpy int32 arrays (e1_arr, e2_arr, e3_arr).  Per-iteration gradient
        computation then uses np.bincount instead of a Python generator loop.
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

        # C-backed arrays: 4 bytes/int vs ~28 bytes for Python list of ints.
        # For 32M triangles (Pokec scale) this keeps peak allocation at ~384 MB
        # instead of ~2.7 GB.  For graphs with billions of triangles (Hollywood),
        # use n-espresso-r.py instead — the exact gradient is infeasible there regardless.
        e1_buf = carray('i')
        e2_buf = carray('i')
        e3_buf = carray('i')
        triangle_counts = np.zeros(self.m, dtype=np.int32)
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
                        triangle_counts[e1] += 1
                        triangle_counts[e2] += 1
                        triangle_counts[e3] += 1

        self.e1_arr = np.frombuffer(e1_buf, dtype=np.int32).copy()
        self.e2_arr = np.frombuffer(e2_buf, dtype=np.int32).copy()
        self.e3_arr = np.frombuffer(e3_buf, dtype=np.int32).copy()
        del e1_buf, e2_buf, e3_buf
        return triangle_counts

    def optimize(self, verbose: bool = True, initial_p=None):
        if self.m == 0: return {}, np.array([]), []
        if verbose:
            print("Gammma: ", self.gamma)
        init = self.p0val if initial_p is None else initial_p
        if np.isscalar(init):
            p = np.full(self.m, float(init), dtype=np.float64)
        else:
            p = np.asarray(init, dtype=np.float64).copy()
            if p.shape != (self.m,):
                raise ValueError(f"initial_p must have shape ({self.m},), got {p.shape}")
        if not np.all(np.isfinite(p)):
            raise ValueError("initial probabilities must be finite")
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        y = np.log(p / (1.0 - p))

        # S_arr[node_idx] = sum of p[e] for all edges incident to that node
        degree_arr = (np.bincount(self.u_arr, minlength=self.n_nodes) +
                      np.bincount(self.v_arr, minlength=self.n_nodes)).astype(np.float64)
        S_arr = (np.bincount(self.u_arr, weights=p, minlength=self.n_nodes) +
                 np.bincount(self.v_arr, weights=p, minlength=self.n_nodes))

        history = []
        t0 = time.time()

        alpha, lambd, gamma, L = self.alpha, self.lambd, self.gamma, self.L
        u_arr, v_arr = self.u_arr, self.v_arr
        e1_arr, e2_arr, e3_arr = self.e1_arr, self.e2_arr, self.e3_arr
        m, n_nodes = self.m, self.n_nodes

        converged = False
        final_step_residual = float("nan")
        for k in range(1, self.max_iter + 1):
            # Triangle sums: t[e] = sum over triangles containing e of (p[e'] + p[e''])
            t = (np.bincount(e1_arr, weights=p[e2_arr] + p[e3_arr], minlength=m) +
                 np.bincount(e2_arr, weights=p[e1_arr] + p[e3_arr], minlength=m) +
                 np.bincount(e3_arr, weights=p[e1_arr] + p[e2_arr], minlength=m))

            # Gradient of V w.r.t. p_e
            grad_V = S_arr[u_arr] + S_arr[v_arr] - 2.0 * p - t

            # Objective terms
            W_sum = np.sum(1.0 - p)
            R_sum = -np.sum(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p))
            V_sum = np.sum(p * grad_V)

            # Mirror-descent update in dual space
            grad = -alpha + lambd * grad_V + gamma * y
            y_new = y - grad / L
            p_new = sigmoid(y_new)

            f_new = alpha * W_sum + lambd * (0.5 * V_sum) - gamma * R_sum
            history.append(f_new)

            # S update via scatter-add
            delta_p = p_new - p
            final_step_residual = float(np.max(np.abs(delta_p)))
            S_arr += np.bincount(u_arr, weights=delta_p, minlength=n_nodes)
            S_arr += np.bincount(v_arr, weights=delta_p, minlength=n_nodes)

            # Relative convergence check
            if k > max(1, self.min_iter) and not self.force_iters:
                # Paper heuristic:
                # |F(p^{k+1})-F(p^k)| / (|F(p^k)|+1) <= epsilon.
                # The +1 is important for the intended absolute/relative
                # interpolation and must not be replaced by epsilon itself.
                rel = abs(history[-1] - history[-2]) / (abs(history[-2]) + 1.0)
                if rel <= self.err_acc:
                    converged = True
                    if verbose:
                        print(f"Converged at iteration {k} | F={f_new:.6f} | time={time.time()-t0:.2f}s")
                    p = p_new
                    y = y_new
                    break

            p = p_new
            y = y_new

            if verbose and (k % max(1, self.max_iter // 10) == 0 or k == self.max_iter):
                print(f"Iter {k}/{self.max_iter} | F={f_new:.6f} | time={time.time()-t0:.2f}s")

        # history[-1] as appended above is F(p) evaluated with the PRE-update p
        # (f_new is computed from p/grad_V before p_new is applied) -- but the
        # returned `p` is p_new, one mirror-descent step ahead. Recompute the
        # exact objective at the actual returned p (same cheap vectorized
        # bincount formula, just re-run once) so history[-1] genuinely matches
        # the p this function returns, instead of being one iteration behind it.
        if history:
            t_final = (np.bincount(e1_arr, weights=p[e2_arr] + p[e3_arr], minlength=m) +
                       np.bincount(e2_arr, weights=p[e1_arr] + p[e3_arr], minlength=m) +
                       np.bincount(e3_arr, weights=p[e1_arr] + p[e2_arr], minlength=m))
            grad_V_final = S_arr[u_arr] + S_arr[v_arr] - 2.0 * p - t_final
            W_final = np.sum(1.0 - p)
            R_final = -np.sum(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p))
            V_final = np.sum(p * grad_V_final)
            history[-1] = float(alpha * W_final + lambd * (0.5 * V_final) - gamma * R_final)

        self.last_converged = converged
        self.last_iterations = len(history)
        self.last_residual = final_step_residual
        if history:
            gradient_final = -alpha + lambd * grad_V_final + gamma * y
            fixed_final = sigmoid((alpha - lambd * grad_V_final) / gamma)
            self.last_gradient_residual = float(np.max(np.abs(gradient_final)))
            self.last_fixed_point_residual = float(np.max(np.abs(p - fixed_final)))

        # On huge (CSR) graphs we skip materialising the m-entry probability dict.
        p_dict = {} if self.csr_mode else {self.edges[i]: p[i] for i in range(self.m)}
        return p_dict, p, history


def main_script_logic(args):
    try:
        ds_name = args.dataset if args.dataset else args.input
        path = args.input if args.input else ensure_dataset(args.dataset)
        # CSR-native loading (no networkx): keeps the graph compact so any failure
        # is in the exact triangle enumeration, not the loader.
        t0_load = time.time()
        g = load_graph_csr(path)
        print(f"Graph: {g['n']} nodes, {g['m']} edges. (loaded in {time.time()-t0_load:.2f}s)\n", flush=True)
        m_edges = g["m"]

        # Instantiate optimizer ONCE (exact Chiba-Nishizeki triangle listing here).
        opt = NESpressoNL(csr=g, alpha=args.alpha, lambd=args.lambd, delta=args.delta, p0val=args.p0, err_acc=args.err_acc, max_iter=args.iterations, verbose_cn=not args.quiet, gamma_override=args.gamma_override, force_iters=args.force_iters)
        print(f"Exact triangle listing done: W_max={opt.W_max}, {opt.cn_time:.2f}s\n", flush=True)

        runs_data = []
        for run_idx in range(1, args.runs + 1):
            if not args.quiet: print(f"--- Running optimization {run_idx}/{args.runs} ---")

            t0_opt = time.time()
            p_dict, p_arr, history = opt.optimize(verbose=not args.quiet)
            opt_time = time.time() - t0_opt

            log_data = {
                "algorithm": "n-espresso",
                "dataset": ds_name,
                "run_id": run_idx,
                "parameters": {
                    "alpha": opt.alpha,
                    "lambd": opt.lambd,
                    "gamma": opt.gamma,
                    "L": opt.L,
                    "p0": opt.p0val,
                    "delta": opt.delta,
                    "err_acc": opt.err_acc,
                    "max_iter": opt.max_iter,
                    "W_max": opt.W_max,
                    "K_theoretical": math.ceil(opt.L*math.log(opt.L*opt.delta*m_edges*math.log(2)/opt.err_acc))  # Theoretical bound heuristic
                },
                "metrics": {
                    "iterations": len(history),
                    "history": history,
                    "runtime_total": opt.cn_time + opt_time,
                    "runtime_optimization": opt_time,
                    "runtime_chiba_nishizeki": opt.cn_time
                },
                "p_summary": p_histogram_summary(p_arr),
            }
            if run_idx == 1 and hasattr(args, 'save_p_json') and args.save_p_json:
                # CSR mode never materialises p_dict (see NESpressoNL.optimize) -- rebuild
                # edge-tuple keys from the CSR arrays + original node ids instead.
                node_ids = g["node_ids"]
                log_data["p_final"] = {
                    f"{int(node_ids[u])},{int(node_ids[v])}": float(p)
                    for u, v, p in zip(g["u"], g["v"], p_arr)
                }
            runs_data.append(log_data)
            if run_idx == 1 and args.output:
                node_ids = g["node_ids"]
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                with open(args.output, "w") as f:
                    for u, v, pe in zip(g["u"], g["v"], p_arr):
                        f.write(f"{int(node_ids[u])} {int(node_ids[v])} {float(pe):.6f}\n")
                print(f"Wrote the edge probabilities to {args.output}")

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
    parser = argparse.ArgumentParser(description="Run N-ESPRESSO")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", metavar="NAME")
    src.add_argument("--input", metavar="FILE")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("-l", "--lambd", type=float, default=0.25)
    parser.add_argument("-d", "--delta", type=float, default=0.01)
    parser.add_argument("-i", "--iterations", type=int, default=500)
    parser.add_argument("--p0", type=float, default=0.05)
    parser.add_argument("--err_acc", type=float, default=1e-4)
    parser.add_argument("--force_iters", action="store_true", help="Disable the relative-delta early-stop and always run the full -i/--iterations count (for fixed-iteration comparisons, e.g. driver.py solution-compare)")
    parser.add_argument("--gamma_override", type=float, default=None, help="Force gamma to this value instead of deriving it from W_max (breaks the convergence guarantee outside its valid range)")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("-q", "--quiet", action="store_true")
    parser.add_argument("-p", "--plot", action="store_true")
    parser.add_argument("--save_p_json", action="store_true")
    parser.add_argument("--json_log", type=str, default="")
    parser.add_argument("--output", type=str, default="", help="write 'u v p_e' per edge (first run) to this file")
    args = parser.parse_args()
    main_script_logic(args)
