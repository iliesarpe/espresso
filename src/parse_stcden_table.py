"""
Application A (STC-DEN): parse `driver_stcden.py` logs into the paper's
ESPRESSO-DEN vs. KDD'24-baselines numbers, plus the rounding diagnostic
(`tab:stcden_rounding`).

Two tables come out of the same logs:

  main       Dataset | lambda | q ours | q greedy-ver | q STC-Peel |
             t ours | t greedy-ver | t STC-Peel | speedup over the *fastest*
             baseline that finished
  rounding   Dataset | lambda | q prop | q maxstc | frac weak prop -> maxstc

`ours/best` (our q over the best baseline's) is computed and shown by the
plain-text view, but is not a column of the paper table -- the q columns are
next to each other and the reader can see who won.

The rounding-lemma gap is printed by the plain-text view as a sanity check only
(`certified_bound`); it is not a column of the paper table -- see that
function's docstring.

`ours` is always the `maxstc` rounding (the driver's default and the one the
paper reports); `prop` only ever appears in the rounding table, where it is the
point of comparison. Cells where a method timed out / OOMed / errored print as
\\xmark and are excluded from `ours/best` and from the speedup -- a timeout is
a result (that is the E3 story on the dense graphs), not a missing value, so it
is shown rather than dropped.

The baselines reported are `greedy-ver` and `stc-peel`, the two heuristics
Wickrama Arachchi et al.'s own experiments report. `greedy` (= `greedy_fast` =
their naive Algorithm 2) is readable from older logs but is not a published
flagship and is not in `BASELINES`; see docs/EXPERIMENT_PROTOCOL.md R4.

What `t ours` means
-------------------
`runtime_s` covers the reduction, the peel and the labeling, but NOT computing
`p`, which the driver logs separately as `p_runtime_s`. Reporting `runtime_s`
alone would omit a component from every speedup we quote (docs/EXPERIMENT_PROTOCOL.md
R3). So the table charges each cell the **full** cost of `p`:

    t_total = runtime_s + p_runtime_s     printed as "total (round)"

with the labeling-only time in parentheses, so the cost of `p` reads off as the
difference. `p` is in fact computed once per dataset and reused across the four
lambdas, so this over-charges by a factor of four -- deliberately, since it is
the conservative direction. The speedup is `t_total` against the *fastest*
baseline that finished, not the one with the best `q`: with `greedy-ver`
finishing in 110-856s and `stc-peel` in 14-101s, tying the speedup to the `q`
winner makes it swing between 34x and 900x for reasons that have nothing to do
with either algorithm's speed.

Which rows may be composed into one table
-----------------------------------------
Rows without an `env` block predate provenance logging and cannot be shown to
come from the same machine as a new row, so R2 forbids composing their timings
with anything; they are dropped by default (`--allow-mixed-env` keeps them).
The kept rows must then span a single host, and every non-success row must carry
the same `budget_s` -- an `outcome: timeout` asserts only "slower than *this*
budget" (R5), so two budgets in one table make the \\xmark cells
uninterpretable. A success is budget-independent, so successes at different
budgets only warn.

Newest run wins per (dataset, lambda, method, rounding): the driver writes one
timestamped file per dataset per invocation and appends incrementally, so a
re-run of a subset of cells must override the older sweep without discarding
the cells it did not touch. "Newest" is the stamp in the filename (the driver's
invocation time), not the file mtime, which rsync off the cluster rewrites.

Which p a row used is a filter, not a tiebreak
----------------------------------------------
Application A is defined against the *converged* p (N-ESPRESSO at err_acc 1e-4,
max_iter 500). Some older logs used the p_final saved by `driver.py --type
solution-compare`, which stops at 50 iterations by design and is a materially
different vector -- on bitcoin_otc it moves q by up to 20%, enough to flip one
cell from beating the best baseline to losing to it. Those rows are dropped
here rather than left to compete on file mtime, so the table cannot depend on
which machine happened to write last. `--p-any` keeps them, for comparing the
two.

Baseline rows are never filtered: `greedy` and `stc-peel` take only (lambda, G)
and never see p, which is why their q is identical across runs that used
different p vectors.

Usage (from src/):
    python parse_stcden_table.py
    python parse_stcden_table.py --latex
    python parse_stcden_table.py --rounding-only --latex
    python parse_stcden_table.py results/stcden/*/stcden_*.json --datasets eu_email
"""
import os
import argparse
import glob
import json
import re
from pathlib import Path

from common import DATASET_LABEL

OUT_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))
RESULTS_GLOB = str(Path(__file__).parent / "results/stcden/*/stcden_*.json")

XMARK = r"\xmark"
OURS_ROUNDING = "maxstc"
# The two heuristics their experiments report; see the module docstring and
# baselines/stc_den_kdd24/PROVENANCE.md. Order is the column order.
BASELINES = ["greedy-ver", "stc-peel"]
# Macros, not literal \textsc: common.DATASET_LABEL's convention -- a rename
# happens in macros.tex and here, never in the emitted table.
# NB: these are Wickrama Arachchi et al.'s baselines, NOT our hard-STC \blGreedy
# (common.METHOD_LABEL["greedy"]). Distinct algorithms that used to share the
# \blGreedy macro -- keep them apart.
#
# "greedy-ver" is their Algorithm 4 ("Greedy"), the one their experiments report
# and the one we report. "greedy" is greedy_fast = their Algorithm 2 (Grd-Naive),
# kept runnable for comparison but not a published flagship -- see
# baselines/stc_den_kdd24/PROVENANCE.md.
BASELINE_LABEL = {"greedy-ver": r"\blGreedyKDD",
                  "greedy": r"\blGrdNaive",
                  "stc-peel": r"\blPeel"}
# Our step-(iii) labeling is \blGreedy prioritised by p_e; the rounding table
# names it by the macro rather than by the "maxstc" objective it targets.
OURS_ROUNDING_LABEL = r"\blGreedy"
# The polynomial-time alternative of lemma:stcdenCertificate. "prop" is the log
# and CLI key (driver_stcden.py --rounding) and must not be renamed -- it keys
# every row already on disk. This is only how it is *printed*: the paper calls
# it \roundExp, defined in macros.tex, so a rename is one edit there.
PROP_ROUNDING_LABEL = r"\roundExp"

# The converged operating point Application A is defined against; see the
# module docstring and operating_point.py's.
P_MAX_ITER = 500

# Canonical order: the four small datasets Application A runs on, sparsest
# first, so the density trend in `frac_weak_in_U` reads top-to-bottom.
DATASET_ORDER = ["bitcoin_otc", "college_msg", "eu_email", "ego_facebook",
                 "gemsec_facebook"]


def _key(row):
    """Identity of a cell. `rounding` is absent on baseline rows and on
    espresso-den rows written before the flag existed; those older rows are all
    the `prop` rounding, so default accordingly rather
    than letting them collide with new maxstc rows."""
    if row["method"] == "espresso-den":
        return (row["dataset"], float(row["lam"]), "espresso-den",
                row.get("rounding", "prop"))
    return (row["dataset"], float(row["lam"]), row["method"], None)


def p_kind(row):
    """Which p vector produced this row: 'converged', 'solcmp-50', 'n/a' for a
    baseline that never sees p, or 'unknown'.

    Rows written after driver_stcden.py started logging `p_max_iter` say so
    outright. For older rows `p_source` still pins it down: resolve_p's compute
    branch has always used max_iter=500, and its reuse branch always returned
    the solution-compare p_final, which is capped at 50."""
    if row["method"] != "espresso-den":
        return "n/a"
    cap = row.get("p_max_iter")
    if cap is not None:
        return "converged" if int(cap) == P_MAX_ITER else f"max_iter={cap}"
    src = row.get("p_source")
    if src == "computed":
        return "converged"
    if src == "reused":
        return "solcmp-50"
    return "unknown"


_STAMP_RE = re.compile(r"_(\d{8}-\d{6})\.json$")


def _recency(path):
    """How new a log is, for the newest-wins merge: the run stamp the driver put
    in the filename first, mtime only as a fallback.

    mtime is not usable on its own here -- these logs are produced on the
    cluster and rsynced, which rewrites it, and two invocations on the same day
    can finish out of order (the 2026-08-10 pair does exactly that)."""
    m = _STAMP_RE.search(Path(path).name)
    return (m.group(1) if m else "", Path(path).stat().st_mtime)


def load_rows(paths, datasets=None, lambdas=None, p_any=False,
              allow_mixed_env=False):
    """Return {cell_key: row}, newest run wins per cell.

    Rows produced under a p other than the converged operating point, and rows
    with no `env` provenance, are dropped *before* the newest-wins tiebreak
    (unless `p_any` / `allow_mixed_env`), so a stale log cannot first win a cell
    and then be removed, leaving a hole. Returns the dropped rows too, so the
    caller can report what was excluded rather than silently shrinking the
    table."""
    best, dropped = {}, []
    for p in sorted(paths):
        p = Path(p)
        rank = _recency(p)
        with open(p) as f:
            rows = json.load(f)
        for row in rows:
            if datasets and row["dataset"] not in datasets:
                continue
            if lambdas and not any(abs(float(row["lam"]) - x) < 1e-9
                                   for x in lambdas):
                continue
            kind = p_kind(row)
            if not p_any and kind not in ("converged", "n/a"):
                dropped.append((row, kind, p))
                continue
            # R2: a row that cannot be attributed to a host cannot be composed
            # with one that can -- not into a table, and least of all into a
            # speedup. Such rows also predate `p_runtime_s`, so `t ours` would
            # be missing its largest component on ego_facebook.
            if not allow_mixed_env and not row.get("env"):
                dropped.append((row, "no env", p))
                continue
            k = _key(row)
            if k not in best or rank > best[k][0]:
                best[k] = (rank, row, p)
    return ({k: v[1] for k, v in best.items()},
            {k: v[2] for k, v in best.items()}, dropped)


def check_run_group(rows, allow_mixed=False):
    """Verify the merged rows may be reported as one table, and return what to
    print about their provenance.

    Two hard rules (docs/EXPERIMENT_PROTOCOL.md):
      R2  one host -- otherwise `t ours` and a baseline time are not comparable
          and neither is their ratio;
      R5  one budget among the rows that did NOT succeed -- `timeout` means
          "slower than this budget", so two budgets make the \\xmark cells
          uninterpretable. Successes are budget-independent, so a budget
          difference confined to them is a warning, not an error.
    """
    hosts = sorted({(r.get("env") or {}).get("host", "unknown") for r in rows})
    budgets = sorted({r.get("budget_s") for r in rows if r.get("budget_s")})
    # A row with no budget_s at all counts as its own bucket: an unfinished row
    # that does not say what it was cut off at is exactly the case R5 calls
    # uninterpretable, so it must not merge silently with one that does.
    unfinished = sorted({r.get("budget_s") or 0.0 for r in rows
                         if r.get("outcome") != "success"})
    commits = sorted({str((r.get("env") or {}).get("git_commit")) for r in rows})
    problems = []
    if len(hosts) > 1:
        problems.append(f"rows span {len(hosts)} hosts {hosts}; a speedup "
                        "across machines is not a speedup (R2)")
    if len(unfinished) > 1:
        problems.append(f"rows that did not finish span budgets {unfinished}; "
                        "a timeout is only interpretable against one budget "
                        "(R5)")
    if problems and not allow_mixed:
        raise SystemExit("Refusing to build one table from these logs:\n  - "
                         + "\n  - ".join(problems)
                         + "\nRe-run the affected cells, or pass "
                           "--allow-mixed-env to inspect them anyway.")
    warnings = list(problems)
    if len(budgets) > 1 and not unfinished[1:]:
        warnings.append(f"successes ran under different budgets {budgets} "
                        "(harmless: every one of them finished)")
    return {"hosts": hosts, "budgets": budgets, "commits": commits,
            "warnings": warnings}


def cells(rows):
    """(dataset, lambda) pairs present, in canonical dataset order."""
    seen = {(k[0], k[1]) for k in rows}
    order = {d: i for i, d in enumerate(DATASET_ORDER)}
    return sorted(seen, key=lambda c: (order.get(c[0], len(order)), c[0], c[1]))


def q_of(row):
    """The q to report for a row, or None if the method did not produce one.
    Ours reports `q_feasible` -- the q of the *rounded, STC-feasible* labeling,
    never the relaxed value -- so it is compared with the baselines on equal
    terms."""
    if row is None or row.get("outcome") != "success":
        return None
    return row.get("q_feasible", row.get("q_reported"))


def t_ours(row):
    """(total, round) seconds for one of our rows: the whole cost of producing
    the labeling, and the part of it that is not computing p.

    `p_runtime_s` is charged in full rather than amortised over the lambdas it
    is reused across -- see the module docstring. A row that does not carry it
    predates provenance logging and gets (None, None): reporting `runtime_s` as
    if p were free is the omission R3 forbids."""
    if row is None or row.get("outcome") != "success":
        return None, None
    t_p = row.get("p_runtime_s")
    if t_p is None:
        return None, None
    return row["runtime_s"] + t_p, row["runtime_s"]


def collect(rows):
    """One dict per (dataset, lambda) with everything both tables need."""
    out = []
    for ds, lam in cells(rows):
        ours = rows.get((ds, lam, "espresso-den", OURS_ROUNDING))
        prop = rows.get((ds, lam, "espresso-den", "prop"))
        base = {b: rows.get((ds, lam, b, None)) for b in BASELINES}

        q_ours = q_of(ours)
        q_base = {b: q_of(r) for b, r in base.items()}
        finished = {b: q for b, q in q_base.items() if q is not None}
        best_b = max(finished, key=finished.get) if finished else None
        total, round_only = t_ours(ours)

        rec = {
            "dataset": ds, "lam": lam,
            "ours": ours, "prop": prop, "base": base,
            "q_ours": q_ours, "q_base": q_base,
            "best_baseline": best_b,
            "q_best": finished[best_b] if best_b else None,
            "ratio": (q_ours / finished[best_b]
                      if best_b and q_ours and finished[best_b] else None),
            "t_total": total, "t_round": round_only,
        }
        # Speedup against the *fastest* baseline that finished: the most
        # conservative reading of our advantage, and one that does not move
        # when the q ordering does. A baseline that timed out has no meaningful
        # runtime, so it cannot set the speedup.
        ran = {b: base[b]["runtime_s"] for b in finished}
        fastest = min(ran, key=ran.get) if ran else None
        rec["speedup_vs"] = fastest
        rec["speedup"] = (ran[fastest] / total
                          if fastest and total else None)
        out.append(rec)
    return out


def _fmt(x, spec="{:.3f}", missing=XMARK):
    return missing if x is None else spec.format(x)


def certified_bound(row):
    """The lower bound of the rounding lemma: q >= E[q] - (1-lam) V(p|U)/|U|.

    Diagnostics only -- it is deliberately NOT in the paper table. The bound
    measures the rounding loss against our own relaxation, not against the
    STC-DEN optimum, and (1-lam) V(p|U)/|U| is large enough at small lambda to
    make it negative, i.e. vacuous. Returns None when vacuous."""
    if row is None or row.get("outcome") != "success":
        return None
    lo = row["q_relaxed"] - row["certificate_gap"]
    return lo if lo > 0 else None


# --- plain text --------------------------------------------------------------

def print_main(recs):
    hdr = (f"{'dataset':16s} {'lam':>4s} {'q ours':>9s} "
           + " ".join(f"{'q ' + b:>9s}" for b in BASELINES)
           + f" {'ours/best':>9s} {'t ours':>15s} "
           + " ".join(f"{'t ' + b:>10s}" for b in BASELINES)
           + f" {'speedup':>10s} {'|U|':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for r in recs:
        o = r["ours"]
        u = o["U_size"] if o and o.get("outcome") == "success" else None
        # "total (round)": the paper's cell, so the text view is checkable
        # against the table without arithmetic.
        t = (f"{r['t_total']:.2f} ({r['t_round']:.2f})"
             if r["t_total"] is not None else "--")
        sp = (f"{r['speedup']:.1f}x/{r['speedup_vs']}"
              if r["speedup"] is not None else "--")
        print(f"{r['dataset']:16s} {r['lam']:4.1f} "
              f"{_fmt(r['q_ours'], missing='--'):>9s} "
              + " ".join(
                  f"{_fmt(r['q_base'][b], missing=(r['base'][b] or {}).get('outcome', '--')):>9s}"
                  for b in BASELINES)
              + f" {_fmt(r['ratio'], missing='--'):>9s} {t:>15s} "
              + " ".join(f"{_fmt(_rt(r['base'][b]), '{:.2f}s', '--'):>10s}"
                         for b in BASELINES)
              + f" {sp:>10s} {(str(u) if u is not None else '--'):>6s}")


def _rt(row):
    return None if row is None else row.get("runtime_s")


def print_rounding(recs):
    hdr = (f"{'dataset':16s} {'lam':>4s} {'q prop':>9s} {'q maxstc':>9s} "
           f"{'weak prop':>10s} {'weak maxstc':>11s} {'E[q]':>8s} "
           f"{'cert gap':>9s} {'certified':>10s} {'holds':>6s} {'viol':>5s}")
    print(hdr)
    print("-" * len(hdr))
    for r in recs:
        o, pr = r["ours"], r["prop"]
        if o is None and pr is None:
            continue
        ok = o if o and o.get("outcome") == "success" else None
        pk = pr if pr and pr.get("outcome") == "success" else None
        print(f"{r['dataset']:16s} {r['lam']:4.1f} "
              f"{_fmt(q_of(pk), missing='--'):>9s} "
              f"{_fmt(q_of(ok), missing='--'):>9s} "
              f"{_fmt((pk or {}).get('frac_weak_in_U'), '{:.3f}', '--'):>10s} "
              f"{_fmt((ok or {}).get('frac_weak_in_U'), '{:.3f}', '--'):>11s} "
              f"{_fmt((ok or {}).get('q_relaxed'), '{:.3f}', '--'):>8s} "
              f"{_fmt((ok or {}).get('certificate_gap'), '{:.3f}', '--'):>9s} "
              f"{_fmt(certified_bound(ok), '{:.3f}', 'vacuous'):>10s} "
              f"{str((ok or {}).get('certificate_holds', '--')):>6s} "
              f"{str((ok or {}).get('violations', '--')):>5s}")


def print_flags(recs):
    """Anything a reader of the table must not silently miss."""
    msgs = []
    for r in recs:
        tag = f"{r['dataset']} lam={r['lam']}"
        for m, row in [("ours/" + OURS_ROUNDING, r["ours"]), ("ours/prop", r["prop"]),
                       *[(b, r["base"][b]) for b in BASELINES]]:
            if row is None:
                msgs.append(f"  MISSING  {tag:28s} {m}")
            elif row["outcome"] != "success":
                extra = row.get("error", "")
                msgs.append(f"  {row['outcome'].upper():8s} {tag:28s} {m} "
                            f"({row['runtime_s']:.0f}s) {extra}")
        for m, row in [("ours/" + OURS_ROUNDING, r["ours"]), ("ours/prop", r["prop"])]:
            if row is None or row.get("outcome") != "success":
                continue
            # Feasibility is non-negotiable:
            # an infeasible labeling makes q meaningless and the comparison
            # dishonest, so it is an error, not a footnote.
            if row.get("violations", 0) != 0:
                msgs.append(f"  INFEASIBLE {tag:26s} {m} "
                            f"violations={row['violations']}")
            if row.get("certificate_holds") is False:
                msgs.append(f"  CERT-FAIL  {tag:26s} {m}")
        # The caption says the speedup is against the fastest baseline and
        # names it; if a cell is set by a different one, the caption has to say
        # so instead of being quietly wrong.
        if r["speedup_vs"] not in (None, "stc-peel"):
            msgs.append(f"  SPEEDUP-VS {tag:26s} fastest finished baseline is "
                        f"{r['speedup_vs']}, not stc-peel")
        if (r["ours"] is not None and r["ours"].get("outcome") == "success"
                and r["t_total"] is None):
            msgs.append(f"  NO-P-TIME  {tag:26s} row has no p_runtime_s; "
                        "t ours cannot be reported")
    if msgs:
        print("\n# flags")
        print("\n".join(msgs))
    else:
        print("\n# flags: none -- every cell succeeded, feasible, certificate holds")


# --- LaTeX -------------------------------------------------------------------

def setup_of(recs):
    """The operating point and the budget the rows were produced under.

    The caption no longer quotes any of these (see CAPTION_MAIN), so this is
    diagnostic: it is printed with the provenance block, because those numbers
    *are* quoted in the setup paragraph of `subsec:stcden` and a re-run at a
    different budget or operating point has to be carried over there by hand."""
    ours = [r["ours"] for r in recs if r["ours"] is not None]
    first = ours[0] if ours else {}
    budgets = sorted({r.get("budget_s") for rec in recs
                      for r in [rec["ours"], *rec["base"].values()]
                      if r and r.get("budget_s")})
    return {"alpha": first.get("alpha"), "lambd": first.get("lambd_espresso"),
            "gamma": first.get("gamma"), "err_acc": first.get("p_err_acc"),
            "budget": budgets[-1] if budgets else None}


# The author's caption, emitted verbatim. It deliberately quotes no number that
# the data could contradict -- the budget and the operating point live in the
# setup paragraph of `subsec:stcden` instead, and `setup_of` prints them next to
# the provenance block so a re-run that changes them is noticed there.
CAPTION_MAIN = (
    r"\stcden application. We report the objective $\dens(U,L;\lamD)$ for each "
    r"solution. The runtime of \espressoDEN is the sum of its three steps; in "
    r"parentheses, we report the runtime of steps $(ii)$ and $(iii)$ "
    r"(see~\Cref{subsec:stcdensest}). The \emph{speedup} is evaluated against "
    r"the fastest baseline. ``\xmark'' denotes that the time limit was reached.")

# Likewise the author's, emitted verbatim. The ablation's own reading of these
# numbers is in `appsubsec:stcdenRounding`, so the caption only has to say what
# the columns are.
CAPTION_ROUNDING = (
    r"Objective of the rounded solution $q(U,L;\lamD)$ by the two methods "
    r"reported in~\Cref{subsec:stcdensest}. The experiments are as "
    r"in~\Cref{subsec:stcden}. We also report the fraction of weak edges in "
    r"each hard labeling.")


def to_latex_main(recs):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{" + CAPTION_MAIN + r"}",
        r"	\label{tab:stcden}",
        # \resizebox matches tab_espresso_vs_stc / tab_informed_stc; nine
        # columns overflow the sigconf column by ~100pt without it.
        r"	\resizebox{\columnwidth}{!}{%",
        r"	\begin{tabular}{llrrrrrrr}",
        r"		\toprule",
        r"		& & \multicolumn{3}{c}{Objective $q(U, L; \lamD)$} & "
        r"\multicolumn{3}{c}{Time (sec)} & \\",
        r"		\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"		Dataset & $\lamD$ & \espressoDEN & " +
        " & ".join(BASELINE_LABEL[b] for b in BASELINES) +
        r" & \espressoDEN & " +
        " & ".join(BASELINE_LABEL[b] for b in BASELINES) +
        r" & speedup \\",
        r"		\midrule",
    ]
    last_ds = None
    for r in recs:
        label = DATASET_LABEL.get(r["dataset"], r["dataset"])
        shown = label if r["dataset"] != last_ds else ""
        if last_ds is not None and r["dataset"] != last_ds:
            lines.append(r"		\midrule")
        last_ds = r["dataset"]

        qs = {"ours": r["q_ours"], **r["q_base"]}
        top = max((v for v in qs.values() if v is not None), default=None)
        def cell(v):
            if v is None:
                return XMARK
            s = f"{v:.3f}"
            return r"\textbf{" + s + "}" if top is not None and abs(v - top) < 1e-9 else s

        # A method that did not finish has neither a q nor a runtime worth
        # printing: the budget it burned is the same in every such cell and is
        # stated once, in the caption.
        t_cells = [(f"{_rt(r['base'][b]):.2f}" if r["q_base"][b] is not None
                    else XMARK) for b in BASELINES]
        t_o = (f"{r['t_total']:.2f} ({r['t_round']:.2f})"
               if r["t_total"] is not None else XMARK)
        # Hoisted: an f-string expression cannot contain a backslash (py<3.12).
        speedup = _fmt(r["speedup"], r"{:.1f}$\times$")
        # `ratio` (ours over the best baseline) is computed and printed by the
        # text view, but is not a column of the paper table.
        lines.append(
            f"		{shown} & {r['lam']:.1f} & {cell(r['q_ours'])} & "
            + " & ".join(cell(r["q_base"][b]) for b in BASELINES)
            + f" & {t_o} & " + " & ".join(t_cells)
            + f" & {speedup} \\\\")
    lines += [r"		\bottomrule", r"	\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def to_latex_rounding(recs):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{" + CAPTION_ROUNDING + r"}",
        r"	\label{tab:stcden_rounding}",
        r"	\begin{tabular}{llrrrr}",
        r"		\toprule",
        r"		& & \multicolumn{2}{c}{$q(U,L;\lamD)$} & "
        r"\multicolumn{2}{c}{frac.\ weak of $E[U]$} \\",
        r"		\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"		Dataset & $\lamD$ & " + PROP_ROUNDING_LABEL + r" & " +
        OURS_ROUNDING_LABEL + r" & " + PROP_ROUNDING_LABEL + r" & " +
        OURS_ROUNDING_LABEL + r" \\",
        r"		\midrule",
    ]
    last_ds = None
    for r in recs:
        o = r["ours"] if r["ours"] and r["ours"].get("outcome") == "success" else None
        p_ = r["prop"] if r["prop"] and r["prop"].get("outcome") == "success" else None
        if o is None and p_ is None:
            continue
        label = DATASET_LABEL.get(r["dataset"], r["dataset"])
        shown = label if r["dataset"] != last_ds else ""
        if last_ds is not None and r["dataset"] != last_ds:
            lines.append(r"		\midrule")
        last_ds = r["dataset"]

        q_p, q_m = q_of(p_), q_of(o)
        best = max((v for v in (q_p, q_m) if v is not None), default=None)
        def cell(v):
            if v is None:
                return XMARK
            s = f"{v:.3f}"
            return r"\textbf{" + s + "}" if best is not None and abs(v - best) < 1e-9 else s

        lines.append(
            f"		{shown} & {r['lam']:.1f} & {cell(q_p)} & {cell(q_m)} & "
            f"{_fmt((p_ or {}).get('frac_weak_in_U'))} & "
            f"{_fmt((o or {}).get('frac_weak_in_U'))} \\\\")
    lines += [r"		\bottomrule", r"	\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", default=sorted(glob.glob(RESULTS_GLOB)),
                    help="stcden_*.json logs (default: all under results/stcden/)")
    ap.add_argument("--datasets", default=None,
                    help="comma-separated subset of datasets to report")
    ap.add_argument("--lambdas", default=None,
                    help="comma-separated subset of STC-DEN lambdas to report")
    ap.add_argument("--latex", action="store_true",
                    help="emit booktabs LaTeX tables into --out-dir")
    ap.add_argument("--rounding-only", action="store_true",
                    help="only the prop-vs-maxstc diagnostic table")
    ap.add_argument("--main-only", action="store_true",
                    help="only the ours-vs-baselines table")
    ap.add_argument("--p-any", action="store_true",
                    help="keep rows produced under any p, not just the "
                         "converged operating point (default: drop them)")
    ap.add_argument("--allow-mixed-env", action="store_true",
                    help="keep rows with no env provenance and do not abort on "
                         "rows spanning several hosts or budgets. For "
                         "inspecting old logs only -- the resulting timings "
                         "must not be reported (docs/EXPERIMENT_PROTOCOL.md R2/R5)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    if not args.logs:
        raise SystemExit("No stcden_*.json logs found or given. Run "
                         "driver_stcden.py (or container/stcden.slurm) first.")

    datasets = ([d.strip() for d in args.datasets.split(",") if d.strip()]
                if args.datasets else None)
    lambdas = ([float(x) for x in args.lambdas.split(",") if x.strip()]
               if args.lambdas else None)

    rows, sources, dropped = load_rows(args.logs, datasets, lambdas,
                                       p_any=args.p_any,
                                       allow_mixed_env=args.allow_mixed_env)
    if not rows:
        raise SystemExit("No rows matched the given --datasets/--lambdas "
                         "(rows with no env provenance are dropped; "
                         "--allow-mixed-env keeps them).")
    group = check_run_group(rows.values(), allow_mixed=args.allow_mixed_env)
    recs = collect(rows)

    want_main = not args.rounding_only
    want_round = not args.main_only

    if args.latex:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for want, fn, name in ((want_main, to_latex_main, "tab_stcden.tex"),
                               (want_round, to_latex_rounding,
                                "tab_stcden_rounding.tex")):
            if not want:
                continue
            tex = fn(recs)
            print(tex + "\n")
            with open(out_dir / name, "w") as f:
                f.write(tex + "\n")
            print(f"# Saved to {out_dir / name}\n")
    else:
        if want_main:
            print_main(recs)
        if want_round:
            print()
            print_rounding(recs)

    print_flags(recs)
    if dropped:
        by_kind = {}
        for row, kind, path in dropped:
            by_kind.setdefault((kind, str(path)), []).append(
                f"{row['dataset']}/{row['lam']}")
        print(f"\n# dropped {len(dropped)} row(s) (--p-any / --allow-mixed-env "
              f"to keep them):")
        for (kind, path), cells_ in sorted(by_kind.items()):
            print(f"#   [{kind}] {len(cells_)} row(s) from {path}")
    print(f"\n# {len(args.logs)} log file(s), {len(rows)} cells, "
          f"newest-run-wins; provenance:")
    print(f"#   host(s):   {', '.join(group['hosts'])}")
    print(f"#   budget(s): "
          f"{', '.join(f'{b:g}s' for b in group['budgets']) or 'none logged'}")
    print(f"#   commit(s): {', '.join(group['commits'])}")
    # The caption quotes none of these; the setup paragraph of subsec:stcden
    # does, and nothing keeps the two in step automatically.
    s = setup_of(recs)
    print(f"#   p at alpha={s['alpha']}, lambda={s['lambd']}, "
          f"gamma={s['gamma']}, err_acc={s['err_acc']}")
    print("#   ^ these and the budget are quoted in the manuscript "
          "(setup of subsec:stcden); update it by hand if they changed")
    for w in group["warnings"]:
        print(f"#   WARNING: {w}")
    print("#   sources:")
    for src in sorted({str(s) for s in sources.values()}):
        print(f"#     {src}")


if __name__ == "__main__":
    main()
