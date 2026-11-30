"""
Parse driver.py --type solution-compare's per-cell JSON logs into the paper's
appendix table: iteration-matched convex/non-convex solution comparison of
N-ESPRESSO and Adam (espresso.py) on the large datasets (twitch_gamers,
gemsec_facebook, wiki-Talk, pokec). n-espresso-r (ristretto) was dropped from
solution-compare (too slow on these datasets, see driver.py) and is not
rendered here.

One row per (dataset, setting), grouped by dataset (convex row above
non-convex row). Since espresso is capped to n-espresso's iteration count,
iterations is a single shared column; objective and runtime are shown
side-by-side per algorithm. Non-success runs render "--" instead of failing
the whole table.

Usage (from src/):
    python parse_solution_comparison_table.py
    python parse_solution_comparison_table.py --latex
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

from common import DATASET_LABEL

RESULTS_GLOB = str(Path(__file__).parent / "results" / "solution_comparison" / "*" / "solcmp_*.json")
OUT_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR",
    Path(__file__).resolve().parent / "results" / "paper" / "tables"))

ALGOS = ["n-espresso", "espresso"]
SETTING_ORDER = ["convex", "non-convex"]
# The paper reports the four larger graphs; on BIT/CM/EU both methods take < 0.5 s.
PAPER_DATASETS = ["gemsec_facebook", "pokec", "twitch_gamers", "wiki-talk"]


def load_rows(paths):
    """Return {(dataset, setting): (mtime, record, source)}, newest wins."""
    best = {}
    for p in paths:
        p = Path(p)
        mtime = p.stat().st_mtime
        with open(p) as f:
            record = json.load(f)
        key = (record["dataset"], record["setting"])
        if key not in best or mtime > best[key][0]:
            best[key] = (mtime, record, p)
    return best


def _cell(record, algo, field):
    run = record["runs"].get(algo, {})
    if run.get("status") != "success":
        return None
    return run.get(field)


def _objective(record, algo):
    """Exact F(p_final) -- n-espresso/espresso: history[-1] (exact every
    iteration, no sampling); n-espresso-r: exact_final_objective (its own
    per-iteration history is on the sampled objective, not comparable)."""
    return record.get("objective", {}).get(algo)


def _grouped_keys(best):
    """Datasets in sorted order, each with its available settings ordered
    convex-then-non-convex."""
    datasets = sorted({ds for ds, _ in best})
    for ds in datasets:
        settings = [s for s in SETTING_ORDER if (ds, s) in best]
        yield ds, settings


def _row_values(r):
    iters = _cell(r, "n-espresso", "iterations")
    obj_n = _objective(r, "n-espresso")
    obj_e = _objective(r, "espresso")
    rt_n = _cell(r, "n-espresso", "runtime_optimization")
    rt_e = _cell(r, "espresso", "runtime_optimization")
    return iters, obj_n, obj_e, rt_n, rt_e


def print_plain(best):
    hdr = (f"{'dataset':16s} {'setting':11s} {'iters':>8s} "
           f"{'obj(NL)':>13s} {'obj(GD)':>13s} "
           f"{'rt(NL,s)':>10s} {'rt(GD,s)':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for ds, settings in _grouped_keys(best):
        for i, setting in enumerate(settings):
            _, r, _ = best[(ds, setting)]
            iters, obj_n, obj_e, rt_n, rt_e = _row_values(r)
            print(f"{ds if i == 0 else '':16s} {setting:11s} "
                  f"{iters if iters is not None else '--':>8} "
                  f"{f'{obj_n:.4g}' if obj_n is not None else '--':>13} "
                  f"{f'{obj_e:.4g}' if obj_e is not None else '--':>13} "
                  f"{f'{rt_n:.1f}' if rt_n is not None else '--':>10} "
                  f"{f'{rt_e:.1f}' if rt_e is not None else '--':>10}")


def _fmt_sci_body(x, sig=2):
    """Bare LaTeX math body '1.2 \\cdot 10^{9}' (no $ delimiters, no \\mathbf --
    callers wrap both, since \\textbf{$...$} silently fails to bold math)."""
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    mant = x / (10 ** exp)
    mant = round(mant, sig)
    if abs(mant) >= 10:  # rounding carried into the next power of ten
        mant /= 10
        exp += 1
    return fr"{mant:.{sig}f} \cdot 10^{{{exp}}}"


def _bold_pair(val_n, val_e, fmt_fn, pick=min, math_mode=False):
    """Format (val_n, val_e) with fmt_fn, bolding whichever wins under `pick`
    (only when both are present -- a lone value isn't a meaningful winner).
    math_mode=True wraps fmt_fn's bare body in $...$/\\mathbf{} (\\textbf{$...$}
    doesn't actually bold math-mode digits)."""
    winner = None
    if val_n is not None and val_e is not None and val_n != val_e:
        winner = "n" if pick(val_n, val_e) == val_n else "e"

    def render(v, is_winner):
        if v is None:
            return "--"
        s = fmt_fn(v)
        if math_mode:
            return f"$\\mathbf{{{s}}}$" if is_winner else f"${s}$"
        return f"\\textbf{{{s}}}" if is_winner else s

    return render(val_n, winner == "n"), render(val_e, winner == "e")


def to_latex(best):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Comparison between \espressoNL and "
        r"\espressoGD under the same number of iterations (bounded by 50). $\alpha=1$, $\lambda=0.05$, "
        r"convex ($\gamma$ by~\Cref{lemma:Fprops}) and non-convex ($\gamma=0.1$) regimes. "
        r"\espressoGD is run with the same number of iterations of \espressoNL. "
        r"Lower objectives are marked in bold, together with the faster runtimes.}",
        r"	\resizebox{0.8\columnwidth}{!}{%",
        r"	\begin{tabular}{llrrrrr}",
        r"		\toprule",
        r"		\multirow{2}{*}{Dataset} & \multirow{2}{*}{Regime} & \multirow{2}{*}{$K$} & "
        r"\multicolumn{2}{c}{Objective~(\obj)}  & \multicolumn{2}{c}{Runtime (s)} \\",
        r"		\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"		 & & & \espressoNL & \espressoGD & \espressoNL & \espressoGD \\",
        r"		\midrule",
    ]
    for ds, settings in _grouped_keys(best):
        for i, setting in enumerate(settings):
            _, r, _ = best[(ds, setting)]
            iters, obj_n, obj_e, rt_n, rt_e = _row_values(r)
            ds_cell = (f"\\multirow{{{len(settings)}}}{{*}}{{{DATASET_LABEL.get(ds, ds)}}}"
                       if i == 0 else "")
            obj_n_s, obj_e_s = _bold_pair(obj_n, obj_e, _fmt_sci_body, pick=min, math_mode=True)
            rt_n_s, rt_e_s = _bold_pair(rt_n, rt_e, lambda v: f"{v:.1f}", pick=min)
            lines.append(
                f"		{ds_cell} & {setting} & "
                f"{iters if iters is not None else '--'} & "
                f"{obj_n_s} & {obj_e_s} & "
                f"{rt_n_s} & {rt_e_s} \\\\")
        lines.append(r"		\midrule")
    lines[-1] = r"		\bottomrule"
    lines += [
        r"	\end{tabular}}",
        r"	\label{tab:solution_comparison}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", default=sorted(glob.glob(RESULTS_GLOB)))
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS,
                    help="datasets to keep (default: the four in the paper)")
    args = ap.parse_args()

    if not args.logs:
        raise SystemExit("No solcmp_*.json logs found. Run "
                         "`driver.py --type solution-compare` first.")

    best = {k: v for k, v in load_rows(args.logs).items() if k[0] in args.datasets}

    if args.latex:
        tex = to_latex(best)
        print(tex)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tab_solution_comparison.tex").write_text(tex + "\n")
        print(f"\n# Saved to {out_dir / 'tab_solution_comparison.tex'}")
    else:
        print_plain(best)
        for key, (_, _, src) in best.items():
            print(f"# {key}: {src}")


if __name__ == "__main__":
    main()
