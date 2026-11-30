"""
N-ESPRESSO-R (ristretto) -- CSR-native implementation (the evaluated variant).

Loads graphs straight into a compact CSR form via common.load_graph_csr (no
networkx, no per-edge Python dict/list), so a 56M-edge graph fits in a few GB.

Removes the exact listing of all triangles entirely:
  (i) the learning-rate constants gamma, L are set from a degree-only upper bound
      B >= |W_max| (default B = 2*(d_max - 1)); pass --B to override with the
      exact |W_max| (or any valid bound);
 (ii) exact triangles are cached (direct neighbourhood intersection, no global
      Chiba-Nishizeki pass) only for edges with min(d_u, d_v) <= phi; every denser
      edge is handled by neighbourhood sampling, re-sampled every iteration so the
      estimator stays unbiased.

phi can be chosen automatically (--phi auto, the default): we estimate the average
edge clustering coefficient c from 500 sampled edges and set phi = ceil(s / c).
The rationale: caching an edge is cheaper than sampling it exactly when its
triangle count t_e = c_e * min(d_u,d_v) <= s, i.e. when min(d_u,d_v) <= s / c_e;
using the average c gives the single degree cutoff phi ~ s / c. The estimate is
unbiased for c (each sample is a Bernoulli(c_e) indicator, see _estimate_phi); the
ratio s/c is then mildly biased but has bounded error, and a floor max(c, eps0)
avoids division blow-up on (near-)triangle-free graphs.
"""
import time
import math
import random
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit as sigmoid, xlogy
from common import load_graph_csr, DATA_DIR, DATASETS, ensure_dataset, p_histogram_summary, exact_objective_csr


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


RSEED = 130
random.seed(RSEED)
np.random.seed(RSEED)

CHUNK = 2_000_000        # bound the (chunk x s) / neighbourhood temporaries
PHI_SAMPLES = 1000       # edges sampled to estimate the average clustering c
PHI_EPS = 1e-2           # floor on the clustering estimate (avoids s/0 blow-up)


class NESpressoNLRistretto:
    """
    N-ESPRESSO-R (ristretto): the scalable variant we evaluate.

    Caches exact triangles for edges with min(d_u, d_v) <= phi (built by direct
    neighbourhood intersection -- no global triangle listing) and samples the rest.
    Learning-rate constants come from the degree-only bound B, so no exact |W_max|
    / triangle counts are ever needed. phi may be given, or set to "auto" to be
    estimated from the graph's average edge clustering (see _estimate_phi).
    """
    def __init__(self, n, u, v, deg, nbr_ptr, nbr_node, nbr_eid, node_ids=None,
                 sample_size=10, phi="auto", alpha=1.0, lambd=0.25, delta=0.01,
                 p0val=0.05, err_acc=1e-1, max_iter=500, B=None,
                 phi_samples=PHI_SAMPLES, phi_eps=PHI_EPS, gamma_override=None):
        self.n = int(n)
        self.u = u.astype(np.int64)
        self.v = v.astype(np.int64)
        self.m = int(self.u.shape[0])
        self.deg = deg.astype(np.int64)
        self.nbr_ptr = nbr_ptr
        self.nbr_node = nbr_node
        self.nbr_eid = nbr_eid
        self.node_ids = node_ids
        self.sample_size = sample_size
        self.alpha = alpha
        self.lambd = lambd
        self.delta = delta
        self.p0val = p0val
        self.err_acc = err_acc
        self.max_iter = max_iter
        self.phi_samples = phi_samples
        self.phi_eps = phi_eps
        self.gamma_override = gamma_override

        # sorted canonical edge keys for vectorized membership tests
        key = np.minimum(self.u, self.v) * self.n + np.maximum(self.u, self.v)
        order = np.argsort(key)
        self._keys = key[order]
        self._key_eid = order.astype(np.int64)

        # Resolve phi (may estimate it from the average edge clustering)
        self.chat = None            # the clustering estimate, if phi was auto
        self.phi_auto = isinstance(phi, str) and str(phi).lower() == "auto"
        if self.phi_auto:
            self.phi = self._estimate_phi()
        else:
            self.phi = int(phi)

        # Cache exactly every edge with min(d_u, d_v) <= phi; sample the rest.
        min_deg = np.minimum(self.deg[self.u], self.deg[self.v])
        self.light = np.where(min_deg <= self.phi)[0]
        self.dense = np.where(min_deg > self.phi)[0]

        t0_cache = time.time()
        self._build_light_cache()
        self.cache_time = time.time() - t0_cache

        # Dense-edge sampling arrays: w = lower-degree endpoint, o = the other
        du, dv = self.u[self.dense], self.v[self.dense]
        w_is_u = self.deg[du] <= self.deg[dv]
        self.w = np.where(w_is_u, du, dv)
        self.o = np.where(w_is_u, dv, du)
        self.w_deg = self.deg[self.w].astype(np.float64)
        self.w_start = self.nbr_ptr[self.w]

        d_max = int(self.deg.max())
        self.B = float(B) if B is not None else 2.0 * (d_max - 1)
        self.gamma = self.gamma_override if self.gamma_override is not None else (self.lambd * self.B / 4.0 + self.delta)
        self.L = self.lambd * self.B / 4.0 + self.gamma

    def _is_edge(self, a, b):
        """Vectorized: returns (edge_index, hit) for node-index pairs (a, b)."""
        key = np.minimum(a, b) * self.n + np.maximum(a, b)
        pos = np.minimum(np.searchsorted(self._keys, key), self.m - 1)
        hit = self._keys[pos] == key
        return self._key_eid[pos], hit

    def _estimate_phi(self):
        """Estimate phi = ceil(s / c) from the average edge clustering coefficient c.

        For an edge e=(u,v) with lower-degree endpoint w (deg[w] = min(d_u,d_v)) and
        other endpoint o, a uniformly random neighbour z of w lies in N(o) with
        probability t_e / deg[w] = c_e, where t_e = |N(u) cap N(v)|. So drawing one
        random neighbour per sampled edge and testing membership in N(o) gives an
        unbiased Bernoulli(c_e) indicator; averaging over K uniformly sampled edges
        estimates c = E_e[c_e], the average edge clustering. By Hoeffding this
        concentrates within O(1/sqrt(K)) -- tight exactly when c is large, which is
        when phi matters. phi = ceil(s / max(c_hat, eps0)), floored to avoid s/0 and
        capped at d_max (caching every edge)."""
        if self.m == 0:
            self.chat = 0.0
            return 1
        K = min(self.phi_samples, self.m)
        idx = np.random.randint(0, self.m, K)
        a, b = self.u[idx], self.v[idx]
        w_is_a = self.deg[a] <= self.deg[b]
        w = np.where(w_is_a, a, b)
        o = np.where(w_is_a, b, a)
        dw = self.deg[w]
        offs = (np.random.random(K) * dw).astype(np.int64)
        z = self.nbr_node[self.nbr_ptr[w] + offs].astype(np.int64)   # random nbr of w
        _, hit = self._is_edge(o, z)
        ind = hit & (z != o)                                         # z closes the triangle
        self.chat = float(ind.mean())

        c = max(self.chat, self.phi_eps)
        phi = int(math.ceil(self.sample_size / c))
        return min(phi, int(self.deg.max()))

    def _build_light_cache(self):
        """Exact triangle cache for cached edges (min(d_u,d_v) <= phi): for each such
        edge (u,v) store (idx(u,z), idx(v,z)) for every common neighbour z. Built by
        expanding the smaller neighbourhood and testing membership -- vectorized and
        chunked, so no per-edge Python loop and no edge dict."""
        li = self.light
        if li.size == 0:
            self.tri1 = np.zeros(0, np.int64)
            self.tri2 = np.zeros(0, np.int64)
            self.owner = np.zeros(0, np.int64)
            return
        lu, lv = self.u[li], self.v[li]
        w_is_u = self.deg[lu] <= self.deg[lv]
        w = np.where(w_is_u, lu, lv)
        o = np.where(w_is_u, lv, lu)

        tri1, tri2, owner = [], [], []
        for c0 in range(0, li.size, CHUNK):
            c1 = min(c0 + CHUNK, li.size)
            wc, oc = w[c0:c1], o[c0:c1]
            starts = self.nbr_ptr[wc]
            lens = self.nbr_ptr[wc + 1] - starts
            owner_local = np.repeat(np.arange(c1 - c0), lens)
            offs = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
            flat = starts[owner_local] + offs
            z = self.nbr_node[flat].astype(np.int64)               # candidate apex
            e_wz = self.nbr_eid[flat].astype(np.int64)             # edge (w, z)
            e_oz, hit = self._is_edge(oc[owner_local], z)          # is (o, z) an edge?
            tri1.append(e_wz[hit])
            tri2.append(e_oz[hit])
            owner.append(li[c0:c1][owner_local[hit]])
        self.tri1 = np.concatenate(tri1)
        self.tri2 = np.concatenate(tri2)
        self.owner = np.concatenate(owner).astype(np.int64)

    def _triangle_term(self, p):
        """t[e] = sum over triangles on e of (p_uz + p_vz): exact (cached) for
        edges with min_deg <= phi, fresh sampled estimate for the rest (re-sampled
        each call)."""
        t = np.zeros(self.m)
        if self.owner.size:
            t += np.bincount(self.owner, p[self.tri1] + p[self.tri2], minlength=self.m)

        if self.dense.size:
            s = self.sample_size
            for c0 in range(0, self.dense.size, CHUNK):
                c1 = min(c0 + CHUNK, self.dense.size)
                wdeg = self.w_deg[c0:c1]
                nb = c1 - c0
                offs = (np.random.random((nb, s)) * wdeg[:, None]).astype(np.int64)
                pos = self.w_start[c0:c1][:, None] + offs
                e_wz = self.nbr_eid[pos].ravel()
                z = self.nbr_node[pos].ravel().astype(np.int64)
                e_oz, hit = self._is_edge(np.repeat(self.o[c0:c1], s), z)
                contrib = np.where(hit, p[e_wz] + p[e_oz], 0.0).reshape(nb, s)
                t[self.dense[c0:c1]] = contrib.sum(axis=1) * (wdeg / s)
        return t

    def optimize(self, iterations=None, patience=5, ema_alpha=0.1, verbose=True, force_iters=False):
        max_iter = iterations if iterations is not None else self.max_iter
        if self.m == 0:
            return np.array([]), []

        if verbose:
            print(f"B={self.B:.1f}  alpha={self.alpha}  lambda={self.lambd}  "
                  f"gamma={self.gamma:.6f}  L={self.L:.6f}  s={self.sample_size}  "
                  f"phi={self.phi}" + (f" (auto, c_hat={self.chat:.4f})" if self.phi_auto else ""))

        p = np.full(self.m, self.p0val)
        y = np.full(self.m, np.log(self.p0val / (1.0 - self.p0val)))
        S = self.deg.astype(np.float64) * self.p0val

        alpha, lambd, gamma, L = self.alpha, self.lambd, self.gamma, self.L
        u, v = self.u, self.v
        history = []
        f_ema, best_f, best_p, stall = None, float("inf"), None, 0
        t0 = time.time()

        for k in range(1, max_iter + 1):
            t = self._triangle_term(p)
            grad_V = S[u] + S[v] - 2.0 * p - t

            f_new = (alpha * np.sum(1.0 - p)
                     + lambd * 0.5 * np.sum(p * grad_V)
                     + gamma * np.sum(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)))

            grad = -alpha + lambd * grad_V + gamma * y
            y = y - grad / L
            p_new = sigmoid(y)

            f_ema = f_new if f_ema is None else ema_alpha * f_new + (1.0 - ema_alpha) * f_ema
            history.append(f_ema)
            if best_f == float("inf") or (best_f - f_ema) / (abs(best_f) + 1e-4) > self.err_acc:
                best_f, best_p, stall = f_ema, p_new.copy(), 0
            else:
                stall += 1

            dp = p_new - p
            S += np.bincount(u, dp, self.n) + np.bincount(v, dp, self.n)
            p = p_new

            if stall >= patience and not force_iters:
                if verbose:
                    print(f"Converged at iter {k} | Best F={best_f:.6f} | {time.time()-t0:.2f}s")
                break
            if verbose and (k % max(1, max_iter // 10) == 0 or k == max_iter):
                print(f"Iter {k}/{max_iter} | F={f_new:.1f} | ema={f_ema:.1f} | stall={stall}/{patience}")

        return (best_p if best_p is not None else p), history

    def edge_prob_dict(self, p):
        """Map the probability vector back to (original-id) edge keys (small graphs)."""
        ids = self.node_ids
        if ids is None:
            return {(int(self.u[i]), int(self.v[i])): float(p[i]) for i in range(self.m)}
        return {(int(ids[self.u[i]]), int(ids[self.v[i]])): float(p[i]) for i in range(self.m)}

    def evaluate_exact_objective(self, p):
        """Exact F(p) for validation (enumerates triangles by neighbourhood
        intersection; use only on small graphs). Thin wrapper around
        common.exact_objective_csr, shared with driver.py's solution-compare
        so all three algorithms are scored with the identical formula."""
        g = {"n": self.n, "m": self.m, "u": self.u, "v": self.v,
             "deg": self.deg, "nbr_ptr": self.nbr_ptr, "nbr_node": self.nbr_node}
        return exact_objective_csr(g, p, self.alpha, self.lambd, self.gamma)


def parse_phi(x):
    """CLI type for --phi: the string 'auto' or a non-negative integer."""
    if isinstance(x, str) and x.lower() == "auto":
        return "auto"
    return int(x)


def main(args):
    path = args.input if args.input else ensure_dataset(args.dataset)
    t_load0 = time.time()
    g = load_graph_csr(path)
    print(f"Graph: {g['n']} nodes, {g['m']} edges. (loaded in {time.time()-t_load0:.1f}s)\n")

    t_setup0 = time.time()
    opt = NESpressoNLRistretto(
        n=g["n"], u=g["u"], v=g["v"], deg=g["deg"], nbr_ptr=g["nbr_ptr"],
        nbr_node=g["nbr_node"], nbr_eid=g["nbr_eid"], node_ids=g["node_ids"],
        sample_size=args.sample_size, phi=args.phi, alpha=args.alpha,
        lambd=args.lambd, delta=args.delta, p0val=args.p0, err_acc=args.err_acc,
        max_iter=args.iterations, B=args.B, phi_samples=args.phi_samples,
        gamma_override=args.gamma_override,
    )
    setup_time = time.time() - t_setup0
    if opt.phi_auto:
        print(f"Auto-phi: c_hat={opt.chat:.4f} over {min(opt.phi_samples, opt.m)} edges "
              f"-> phi={opt.phi}")

    ds_name = args.dataset if args.dataset else args.input
    runs = []
    for run_idx in range(1, args.runs + 1):
        if not args.quiet:
            print(f"Cache build RT: {opt.cache_time:.2f}s")
            print("--- Running optimisation ---")
        seed = RSEED * (run_idx + 1)
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.time()
        p_arr, history = opt.optimize(verbose=not args.quiet, force_iters=args.force_iters)
        opt_time = time.time() - t0
        exact_F = None if args.skip_exact else opt.evaluate_exact_objective(p_arr)
        if not args.quiet:
            print(f"Finished optimize in {opt_time:.2f}s | exactF={exact_F}\n")

        if args.json_log:
            log = {
                "algorithm": args.label,
                "dataset": ds_name,
                "run_id": run_idx,
                "seed": seed,
                "parameters": {
                    "alpha": opt.alpha, "lambd": opt.lambd, "gamma": opt.gamma, "L": opt.L,
                    "p0": opt.p0val, "phi": opt.phi, "phi_auto": opt.phi_auto,
                    "c_hat": opt.chat, "phi_samples": opt.phi_samples,
                    "sample_size": opt.sample_size,
                    "err_acc": opt.err_acc, "max_iter": opt.max_iter, "B": opt.B,
                    "K_theoretical": math.ceil(opt.L * math.log(
                        opt.L * opt.delta * g["m"] * math.log(2) / opt.err_acc)),
                },
                "metrics": {
                    "iterations": len(history), "history": history,
                    "runtime_optimization": opt_time, "runtime_setup": setup_time,
                    "runtime_total": setup_time + opt_time, "runtime_cache": opt.cache_time,
                    "exact_final_objective": exact_F,
                },
                "p_summary": p_histogram_summary(p_arr),
            }
            if run_idx == 1 and args.save_p_json:
                log["p_final"] = {f"{a},{b}": pv for (a, b), pv in opt.edge_prob_dict(p_arr).items()}
            if run_idx == 1 and args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                with open(args.output, "w") as f:
                    for (a, b), pv in opt.edge_prob_dict(p_arr).items():
                        f.write(f"{a} {b} {float(pv):.6f}\n")
                print(f"Wrote the edge probabilities to {args.output}")
            runs.append(log)

    if args.json_log:
        # The default log path is under results/, which does not exist in a fresh
        # clone; create it rather than crashing after the run has finished.
        Path(args.json_log).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_log, "w") as f:
            json.dump(runs, f, indent=4, cls=NpEncoder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run N-ESPRESSO-R (ristretto, CSR-native)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", metavar="NAME", help="Built-in dataset name")
    src.add_argument("--input", metavar="FILE", help="Path to an edge-list file")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("-l", "--lambd", type=float, default=0.25)
    parser.add_argument("-d", "--delta", type=float, default=0.01)
    parser.add_argument("-i", "--iterations", type=int, default=500)
    parser.add_argument("--p0", type=float, default=0.05)
    parser.add_argument("--err_acc", type=float, default=0.5)
    parser.add_argument("--force_iters", action="store_true", help="Disable the EMA/patience early-stop and always run the full -i/--iterations count (for fixed-iteration comparisons, e.g. driver.py solution-compare)")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("-s", "--sample_size", type=int, default=10, help="Sample size 's' for dense edges")
    parser.add_argument("--phi", type=parse_phi, default="auto",
                        help="Degree threshold for exact caching (cache edges with min(d_u,d_v) <= phi). "
                             "Pass 'auto' (default) to set phi = ceil(s / c_hat) from the estimated average edge clustering.")
    parser.add_argument("--phi_samples", type=int, default=PHI_SAMPLES,
                        help="edges sampled to estimate average clustering c for auto-phi (default %(default)s)")
    parser.add_argument("--gamma_override", type=float, default=None, help="Force gamma to this value instead of deriving it from B (breaks the convergence guarantee outside its valid range)")
    parser.add_argument("-B", "--B", type=float, default=None,
                        help="Upper bound on |W_max| used to set gamma, L. Default: 2*(d_max-1). Pass the exact |W_max| to match N-ESPRESSO constants.")
    parser.add_argument("--label", type=str, default="n-espresso-r",
                        help="Value stored in the JSON 'algorithm' field, to distinguish runs (e.g. matched-B vs as-is).")
    parser.add_argument("--skip_exact", action="store_true", help="skip the exact-objective evaluation (for large graphs)")
    parser.add_argument("-q", "--quiet", action="store_true")
    parser.add_argument("--json_log", type=str, default="results/log.json", help="Path to dump experiment metrics")
    parser.add_argument("--save_p_json", action="store_true", help="If set, includes the full p_final dict in the JSON log")
    parser.add_argument("--output", type=str, default="", help="write 'u v p_e' per edge (first run) to this file")
    args = parser.parse_args()
    main(args)
