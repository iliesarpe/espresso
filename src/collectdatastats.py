"""
Compile and run `dataset_stats.cpp` over datasets, logging one exact-stats
JSON record per dataset (n, m, degeneracy, d_max, triangles, open_wedges,
W_max, clustering, runtime_s).

The C++ tool only keeps running per-edge triangle counts (never the triangle
list itself), so it avoids the memory wall that trips up the Python
Chiba-Nishizeki path (common.chiba_nishizeki_csr) on dense graphs like
bio-mouse-gene -- see driver_scalability.py's docstring for that wall.

Usage (from src/):
    python collectdatastats.py
    python collectdatastats.py --datasets bitcoin_otc college_msg
    python collectdatastats.py --out results/dataset_stats/dataset_stats.json
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

from common import DATASET_ORDER, ensure_dataset

SRC = Path(__file__).parent / "dataset_stats.cpp"
BIN = Path(__file__).parent / "dataset_stats"
DEFAULT_OUT = Path("results/dataset_stats/dataset_stats.json")


def compile_if_stale():
    if BIN.exists() and BIN.stat().st_mtime > SRC.stat().st_mtime:
        return
    print(f"[collectdatastats] compiling {SRC.name} -> {BIN.name}")
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-o", str(BIN), str(SRC)],
        check=True,
    )


def load_existing(out_path):
    if out_path.exists():
        with open(out_path) as f:
            return json.load(f)
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASET_ORDER),
                    help="dataset names to process (default: all in common.DATASET_ORDER)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="output JSON path (default: results/dataset_stats/dataset_stats.json)")
    args = ap.parse_args()

    compile_if_stale()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = load_existing(args.out)
    done = {r["dataset"] for r in records}

    for name in args.datasets:
        if name in done:
            print(f"[collectdatastats] {name}: already logged, skipping")
            continue
        path = ensure_dataset(name)
        print(f"[collectdatastats] {name}: running dataset_stats on {path}")
        t0 = time.time()
        proc = subprocess.run([str(BIN), str(path), name],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[collectdatastats] {name}: FAILED ({proc.returncode})\n{proc.stderr}")
            continue
        record = json.loads(proc.stdout.strip())
        records.append(record)
        with open(args.out, "w") as f:
            json.dump(records, f, indent=2)
        print(f"[collectdatastats] {name}: done in {time.time() - t0:.2f}s -> {args.out}")

    print(f"\nDONE. {len(records)} datasets logged to {args.out}")


if __name__ == "__main__":
    main()
