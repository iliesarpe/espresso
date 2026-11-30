"""
Select the ESPRESSO operating point used by the downstream applications
(STC-DEN in stc_den.py, backbone extraction in backbone.py).

Why this exists
---------------
Both applications are silently void if the solution `p` degenerates, and the
paper's own Fig. `collapse-vs-spread` shows both failure modes are easy to hit:

  * `p_e -> 1` for nearly all edges (low lambda, convex regime).  Then
    `w_hat_e = lambda + (1-lambda) p_e` is constant and STC-DEN collapses to a
    plain densest-subgraph run -- it stops being an STC method at all.
  * `p_e ~ 0.5` everywhere (gamma too warm).  Then the edge ranking carries no
    information and backbone extraction reduces to random edge removal.

Neither failure announces itself downstream: STC-DEN would still print
plausible `q` values.  So the operating point has to be checked *before*
anything is built on top of it.

Criterion
---------
Score each grid cell by the entropy of the 21-bin histogram of `p` that every
CLI already logs as `p_summary` (see common.p_histogram_summary).  Histogram
entropy is maximised by a *spread* distribution.  Note this is deliberately
NOT the entropy regulariser R(p) from the objective, which is maximised by the
degenerate all-0.5 solution we are trying to avoid.

A cell is *admissible* when it also satisfies both support requirements:
  * at least `--min-bins` of the 21 bins each hold >= `--bin-floor` of edges;
  * no single bin holds more than `--max-bin-share` of edges.
Among admissible cells the highest-entropy one wins.  Cells are reported even
when nothing is admissible, so a dataset with no usable point is visible rather
than silently absent.

Regimes
-------
convex      -- gamma derived from Lemma `Fprops`; read from the alpha x lambda
               grid in results/hyperparam_sensitivity/ (algorithm `n-espresso`).
non-convex  -- gamma forced below the critical temperature; read from the
               lambda x gamma grid in results/gamma_free/ (sweep_nespresso_hist_*).

Usage (from src/):
    python parse_operating_point.py
    python parse_operating_point.py --latex
    python parse_operating_point.py --top 10          # inspect the ranking
"""
import argparse
import glob
import json
from pathlib import Path

from common import DATASET_LABEL, histogram_entropy

OUT_DIR = Path(__file__).parent / "parsed_results"
HERE = Path(__file__).parent


def cell_stats(summary, bin_floor):
    """Derive the selection statistics from a logged `p_summary` record."""
    counts = summary["counts"]
    total = sum(counts)
    shares = [c / total for c in counts] if total else [0.0] * len(counts)
    return {
        "entropy": histogram_entropy(counts),
        "occupied_bins": sum(1 for s in shares if s >= bin_floor),
        "max_bin_share": max(shares) if shares else 1.0,
        "mean_p": summary.get("mean_p", float("nan")),
        "std_p": summary.get("std_p", float("nan")),
        "decisiveness": summary.get("decisiveness", float("nan")),
        "n_bins": len(counts),
    }


def load_convex(bin_floor):
    """{dataset: [cell, ...]} from the alpha x lambda grid (gamma derived).

    The grid runs each cell several times; runs of the same cell differ only
    by seed, so the first `p_summary` seen for a cell is kept.
    """
    out = {}
    pattern = str(HERE / "results/hyperparam_sensitivity/*/*.json")
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            records = json.load(f)
        for r in records:
            if r.get("algorithm") != "n-espresso":
                continue
            summary = r.get("p_summary")
            if not summary or not summary.get("counts"):
                continue
            ds = r["dataset"]
            params = r["parameters"]
            key = (params.get("alpha"), params.get("lambd"))
            cells = out.setdefault(ds, {})
            if key in cells:
                continue
            stats = cell_stats(summary, bin_floor)
            stats.update(alpha=key[0], lambd=key[1], gamma=params.get("gamma"),
                         source=path)
            cells[key] = stats
    return {ds: list(cells.values()) for ds, cells in out.items()}


def load_nonconvex(bin_floor):
    """{dataset: [cell, ...]} from the lambda x gamma sweep (alpha fixed = 1)."""
    out = {}
    pattern = str(HERE / "results/gamma_free/*/sweep_nespresso_hist_*.json")
    for path in sorted(glob.glob(pattern)):
        ds = Path(path).parent.name
        with open(path) as f:
            grid = json.load(f)
        cells = out.setdefault(ds, {})
        for key, summary in grid.items():
            if not summary or not summary.get("counts"):
                continue
            lambd_s, gamma_s = key.split(",")
            k = (float(lambd_s), float(gamma_s))
            stats = cell_stats(summary, bin_floor)
            stats.update(alpha=1.0, lambd=k[0], gamma=k[1], source=path)
            cells[k] = stats  # later files win: newer sweep supersedes older
    return {ds: list(cells.values()) for ds, cells in out.items()}


def admissible(cell, min_bins, max_bin_share):
    return cell["occupied_bins"] >= min_bins and cell["max_bin_share"] <= max_bin_share


def rank(cells, min_bins, max_bin_share):
    """Admissible cells first, each group sorted by descending entropy."""
    ok = [c for c in cells if admissible(c, min_bins, max_bin_share)]
    bad = [c for c in cells if not admissible(c, min_bins, max_bin_share)]
    ok.sort(key=lambda c: -c["entropy"])
    bad.sort(key=lambda c: -c["entropy"])
    return ok, bad


def print_regime(name, by_dataset, min_bins, max_bin_share, top):
    print(f"\n===== {name} regime =====")
    for ds in sorted(by_dataset):
        ok, bad = rank(by_dataset[ds], min_bins, max_bin_share)
        print(f"\n{ds}  ({len(ok)} admissible / {len(ok) + len(bad)} cells)")
        hdr = (f"  {'':1s} {'alpha':>8s} {'lambda':>9s} {'gamma':>9s} "
               f"{'entropy':>8s} {'bins':>5s} {'maxbin':>7s} "
               f"{'mean_p':>7s} {'std_p':>7s} {'decis':>6s}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        shown = (ok + bad)[:top] if top else ok
        if not shown:
            print("  (no cells)")
            continue
        for c in shown:
            mark = "*" if admissible(c, min_bins, max_bin_share) else " "
            gamma = c["gamma"]
            gamma_s = f"{gamma:9.4g}" if gamma is not None else f"{'-':>9s}"
            print(f"  {mark} {c['alpha']:8.4g} {c['lambd']:9.4g} {gamma_s} "
                  f"{c['entropy']:8.3f} {c['occupied_bins']:5d} "
                  f"{c['max_bin_share']:7.3f} {c['mean_p']:7.3f} "
                  f"{c['std_p']:7.3f} {c['decisiveness']:6.3f}")
        if not ok:
            print("  !! no admissible cell -- the existing grid has no usable "
                  "operating point for this dataset/regime")


def chosen(by_dataset, min_bins, max_bin_share):
    """{dataset: best admissible cell or None}."""
    out = {}
    for ds, cells in by_dataset.items():
        ok, _ = rank(cells, min_bins, max_bin_share)
        out[ds] = ok[0] if ok else None
    return out


def to_latex(convex, nonconvex, min_bins, max_bin_share, bin_floor):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Selected operating points. For each dataset and regime we report the "
        r"cell of the existing parameter grid maximising the entropy $H$ (in bits) of the "
        r"$21$-bin histogram of $\pv$, among the cells whose histogram occupies at least "
        rf"{min_bins} bins with $\ge$ {100 * bin_floor:.1f}\% of the edges each and "
        rf"whose largest bin holds at most {100 * max_bin_share:.0f}\% of the edges. "
        r"A spread $\pv$ is required by both applications: a collapsed $\pv$ makes "
        r"$\hat w_e$ constant, and a $\pv\approx\tfrac12$ makes the induced edge ranking "
        r"uninformative. $D(\pv)$ is the decisiveness of~\Cref{subsec:params}.}",
        r"	\label{tab:operating_point}",
        r"	\begin{tabular}{llrrrrrr}",
        r"		\toprule",
        r"		Dataset & Regime & $\alpha$ & $\lambda$ & $\gamma$ & $H$ & "
        r"$\mathrm{std}(\pv)$ & $D(\pv)$ \\",
        r"		\midrule",
    ]
    datasets = sorted(set(convex) | set(nonconvex))
    for ds in datasets:
        label = DATASET_LABEL.get(ds, ds)
        for regime, table in (("convex", convex), ("non-convex", nonconvex)):
            c = table.get(ds)
            if c is None:
                lines.append(f"		{label} & {regime} & "
                             r"\multicolumn{6}{c}{no admissible cell} \\")
                continue
            gamma = "--" if c["gamma"] is None else f"{c['gamma']:.4g}"
            lines.append(
                f"		{label} & {regime} & {c['alpha']:.4g} & {c['lambd']:.4g} & "
                f"{gamma} & {c['entropy']:.2f} & {c['std_p']:.3f} & "
                f"{c['decisiveness']:.3f} \\\\"
            )
        lines.append(r"		\midrule")
    lines[-1] = r"		\bottomrule"
    lines += [r"	\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


BIN_FLOOR_DEFAULT = 0.005


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-bins", type=int, default=12,
                    help="minimum number of the 21 bins that must each hold at "
                         "least --bin-floor of the edges (default: 12)")
    ap.add_argument("--bin-floor", type=float, default=BIN_FLOOR_DEFAULT,
                    help="edge share a bin needs to count as occupied (default: 0.005)")
    ap.add_argument("--max-bin-share", type=float, default=0.5,
                    help="reject a cell whose largest bin exceeds this share "
                         "(default: 0.5)")
    ap.add_argument("--top", type=int, default=5,
                    help="rows to print per dataset/regime, admissible first "
                         "(default: 5; 0 = admissible only)")
    ap.add_argument("--latex", action="store_true", help="emit a booktabs LaTeX table")
    ap.add_argument("--out-dir", default=str(OUT_DIR),
                    help="directory for the .tex snippet when --latex is set")
    args = ap.parse_args()

    convex = load_convex(args.bin_floor)
    nonconvex = load_nonconvex(args.bin_floor)

    if not convex and not nonconvex:
        raise SystemExit(
            "No grid logs found under results/hyperparam_sensitivity/ or "
            "results/gamma_free/. Run driver.py --type hyperparam and "
            "--type gamma-free first."
        )

    if args.latex:
        tex = to_latex(chosen(convex, args.min_bins, args.max_bin_share),
                       chosen(nonconvex, args.min_bins, args.max_bin_share),
                       args.min_bins, args.max_bin_share, args.bin_floor)
        print(tex)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "tab_operating_point.tex"
        with open(out_path, "w") as f:
            f.write(tex + "\n")
        print(f"\n# Saved to {out_path}")
        return

    print(f"# criterion: >= {args.min_bins} bins with >= {args.bin_floor:.1%} of edges, "
          f"largest bin <= {args.max_bin_share:.0%}; '*' marks admissible")
    print_regime("convex", convex, args.min_bins, args.max_bin_share, args.top)
    print_regime("non-convex", nonconvex, args.min_bins, args.max_bin_share, args.top)

    print("\n===== selected =====")
    for regime, table in (("convex", convex), ("non-convex", nonconvex)):
        for ds, c in sorted(chosen(table, args.min_bins, args.max_bin_share).items()):
            if c is None:
                print(f"  {ds:14s} {regime:11s} NONE ADMISSIBLE")
            else:
                gamma = "-" if c["gamma"] is None else f"{c['gamma']:.4g}"
                print(f"  {ds:14s} {regime:11s} alpha={c['alpha']:<8.4g} "
                      f"lambda={c['lambd']:<8.4g} gamma={gamma:<9s} "
                      f"H={c['entropy']:.3f}")


if __name__ == "__main__":
    main()
