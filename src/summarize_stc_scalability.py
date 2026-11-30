"""
Precompute the per-edge metrics `parse_espresso_vs_stc_table.py` and
`parse_informed_stc_table.py` need from a `driver.py --type stc-scalability`
summary JSON, and stash them directly on its rows:

    row["cmp"] = {"nespresso:convex": {...}, "nespresso:non-convex": {...},
                  "espresso:convex": {...}, "espresso:non-convex": {...}}
        -- on weight_src="w" rows, AUC-ROC/AUC-PR/Brier of each REGIMES
        combo's `driver.py --type solution-compare` p_final vs. this row's
        hard-STC labels (whichever combos have a p_final available; combos
        with none are simply absent, not an error -- solution-compare may
        not have been run for every regime). What
        parse_espresso_vs_stc_table.py's load_large_rows() computed today by
        opening row["labels"] directly, now for all 4 (solver, gamma-regime)
        combos instead of just n-espresso/convex.
    row["jaccard"]
        -- on weight_src="p_e" or "p_e:<algo>:<setting>" rows, vs. the
        matching weight_src="w" row's strong-edge set. What
        parse_informed_stc_table.py's load_large_stats() computes today the
        same way.

The point: run this once, right next to the raw labels_*.txt files (on the
HPC, where they're generated), so only this small augmented JSON needs to be
synced -- the raw per-edge label files never have to leave the machine that
produced them. `driver.py --type stc-scalability` calls this in-process at
the end of every run, so this script only needs to be run by hand to backfill
JSON logs produced before this existed.

Usage (from src/):
    python summarize_stc_scalability.py --json results/largedata/stc_scalability/stc_scalability_<stamp>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import binary_metrics, load_edge_labels, load_solcmp_p_final

INFORMED_METHODS = {"greedy", "vertex_cover"}

# (algo, setting) combos to compare each "w" row's hard-STC labels against --
# nespresso is the exact anchor, espresso is the Adam baseline (paper's
# "baseline without convergence guarantees"); each under both the
# auto-derived convex gamma and the explicit non-convex override. See
# driver.py's SOLCMP_SETTINGS/run_solution_comparison for where these come
# from -- a combo simply doesn't appear in row["cmp"] if that solution-compare
# cell hasn't been run yet.
REGIMES = [("nespresso", "convex"), ("nespresso", "non-convex"),
           ("espresso", "convex"), ("espresso", "non-convex")]


def parse_p_e_weight_src(weight_src):
    """"p_e" -> ("nespresso", "convex") (the original/default informed
    source); "p_e:<algo>:<setting>" -> (algo, setting). Returns None if
    weight_src isn't a p_e variant at all."""
    if weight_src == "p_e":
        return ("nespresso", "convex")
    if weight_src.startswith("p_e:"):
        _, algo, setting = weight_src.split(":", 2)
        return (algo, setting)
    return None


def summarize(stc_json_path, solcmp_dir):
    """Load `stc_json_path` and return its full JSON dict with row["cmp"]
    (added to "w" rows, one entry per REGIMES combo with an available
    p_final) and row["jaccard"] (added to "p_e"/"p_e:<algo>:<setting>" rows).
    Rows for a non-"success" status, or missing a p_final/label counterpart,
    are left untouched (parsers already handle their absence)."""
    with open(stc_json_path) as f:
        data = json.load(f)
    rows = data.get("rows", [])

    by_key = {(r["dataset"], r["method"], r.get("weight_src", "w")): r for r in rows}
    p_final_cache = {}

    def get_p_final(dataset, algo, setting):
        key = (dataset, algo, setting)
        if key not in p_final_cache:
            p_final_cache[key] = load_solcmp_p_final(solcmp_dir, dataset, setting, algo)
        return p_final_cache[key]

    for r in rows:
        if r["status"] != "success":
            continue
        dataset, method, weight_src = r["dataset"], r["method"], r.get("weight_src", "w")

        if weight_src == "w":
            labels = load_edge_labels(r["labels"])
            cmp = {}
            for algo, setting in REGIMES:
                p_e = get_p_final(dataset, algo, setting)
                if p_e is None:
                    continue
                edges = sorted(set(p_e) & set(labels))
                if len(edges) < 2:
                    continue
                pred = np.array([p_e[e] for e in edges])
                gt = np.array([labels[e] for e in edges])
                roc, pr, brier = binary_metrics(pred, gt)
                cmp[f"{algo}:{setting}"] = {
                    "auc_roc": float(roc), "auc_pr": float(pr), "brier": float(brier),
                }
            if cmp:
                r["cmp"] = cmp

        else:
            combo = parse_p_e_weight_src(weight_src)
            if combo is None or method not in INFORMED_METHODS:
                continue
            row_w = by_key.get((dataset, method, "w"))
            if row_w is None or row_w["status"] != "success":
                continue
            sw = {e for e, l in load_edge_labels(row_w["labels"]).items() if l == 1}
            sp = {e for e, l in load_edge_labels(r["labels"]).items() if l == 1}
            u = sw | sp
            r["jaccard"] = len(sw & sp) / len(u) if u else 1.0

    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True,
                     help="path to a stc_scalability_*.json to augment in place "
                          "(or write to --out instead)")
    ap.add_argument("--solcmp-dir", default=str(Path(__file__).parent / "results" / "solution_comparison"))
    ap.add_argument("--out", default=None, help="default: overwrite --json in place")
    args = ap.parse_args()

    stc_json_path = Path(args.json)
    data = summarize(stc_json_path, args.solcmp_dir)
    rows = data.get("rows", [])

    out_path = Path(args.out) if args.out else stc_json_path
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    n_cmp = sum(1 for r in rows if "cmp" in r)
    n_jac = sum(1 for r in rows if "jaccard" in r)
    print(f"Augmented {n_cmp} row(s) with cmp (per-regime AUC-ROC/AUC-PR/Brier), "
          f"{n_jac} row(s) with jaccard. Wrote {out_path}")


if __name__ == "__main__":
    main()
