#!/usr/bin/env python3
"""
Download SNAP datasets and store them as weighted edge lists.

Output format (data/<name>.txt):
  u v w
  one edge per line, space-separated
  u, v  – integer node ids
  w     – tie strength in [0, 1]
"""

import gzip
import io
import os
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

# Anchored to this file, not to the working directory, so a download works
# from anywhere in the package. Override with ESPRESSO_DATA_DIR.
DATA_DIR = Path(os.environ.get("ESPRESSO_DATA_DIR",
                               Path(__file__).resolve().parent / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _download_gz(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  cached  {dest.name}")
        return
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as resp:
        dest.write_bytes(resp.read())
    print(f"  saved    {dest.name}")


def _read_gz_text(path: Path) -> io.StringIO:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        return io.StringIO(f.read())


def _normalise(values: np.ndarray) -> np.ndarray:
    lo, hi = values.min(), values.max()
    if hi == lo:
        return np.ones_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def _save_edges(edges: dict, normalised: np.ndarray, name: str) -> None:
    out = DATA_DIR / f"{name}.txt"
    with open(out, "w") as f:
        for (u, v), w in zip(edges.keys(), normalised):
            f.write(f"{u} {v} {w:.6f}\n")
    nodes = len({n for pair in edges for n in pair})
    print(f"  saved  {name}  —  {nodes} nodes, {len(edges)} edges  → {out.name}")


# ---------------------------------------------------------------------------
# Bitcoin OTC
# ---------------------------------------------------------------------------

def _load_bitcoin_otc() -> None:
    """
    CSV columns: SOURCE, TARGET, RATING (-10 … +10), TIME
    Multiple ratings between the same pair → mean rating.
    Strength = (mean_rating + 10) / 20  ∈ [0, 1].
    """
    gz = DATA_DIR / "soc-sign-bitcoinotc.csv.gz"
    _download_gz("https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz", gz)

    buf = _read_gz_text(gz)
    lines = [l for l in buf.getvalue().splitlines() if not l.startswith("#") and l.strip()]

    ratings: dict[tuple, list] = defaultdict(list)
    for line in lines:
        src, tgt, rating, _time = line.split(",")
        ratings[(int(src), int(tgt))].append(float(rating))

    edges = {pair: float(np.mean(rs)) for pair, rs in ratings.items()}
    raw = np.array(list(edges.values()))
    normalised = np.clip((raw + 10.0) / 20.0, 0.0, 1.0)

    _save_edges(edges, normalised, "bitcoin_otc")


# ---------------------------------------------------------------------------
# CollegeMsg
# ---------------------------------------------------------------------------

def _load_college_msg() -> None:
    """
    TXT columns: SRC DST UNIXTS  (space-separated, one event per line)
    Multiple messages between the same pair → message count.
    Strength = min-max normalised count ∈ (0, 1].
    """
    gz = DATA_DIR / "CollegeMsg.txt.gz"
    _download_gz("https://snap.stanford.edu/data/CollegeMsg.txt.gz", gz)

    buf = _read_gz_text(gz)
    counts: dict[tuple, int] = defaultdict(int)
    for line in buf.getvalue().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        src, dst, _ts = line.split()
        counts[(int(src), int(dst))] += 1

    raw = np.array(list(counts.values()), dtype=float)
    normalised = raw / raw.max()

    _save_edges(counts, normalised, "college_msg")


# ---------------------------------------------------------------------------
# EU Email (temporal)
# ---------------------------------------------------------------------------

def _load_eu_email() -> None:
    """
    SNAP email-Eu-core-temporal: one row per sent email (SRC DST UNIXTS).
    Multiple rows for the same (src, dst) pair → email count (multiplicity).

    Weight = count(u,v) / max_count
      - Every edge has count ≥ 1, so w ∈ (0, 1] with no zero weights.
      - Normalising by the maximum (not min-max) preserves that the rarest
        pair (1 email) is weak but non-zero: it is a real tie, just faint.
    """
    gz = DATA_DIR / "email-Eu-core-temporal.txt.gz"
    _download_gz("https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz", gz)

    buf = _read_gz_text(gz)
    counts: dict[tuple, int] = defaultdict(int)
    for line in buf.getvalue().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        src, dst, _ts = line.split()
        if src == dst:          # skip self-loops
            continue
        counts[(int(src), int(dst))] += 1

    max_count = max(counts.values())
    weights = np.array(list(counts.values()), dtype=float) / max_count

    _save_edges(counts, weights, "eu_email")


# ---------------------------------------------------------------------------
# Hollywood (Network Repository)
# ---------------------------------------------------------------------------

def _load_hollywood() -> None:
    """
    Hollywood dataset from Network Repository.
    URL: https://nrvis.com/download/data/ca/ca-hollywood-2009.zip
    Contains ca-hollywood-2009.edges (u v format)
    """
    zip_path = DATA_DIR / "ca-hollywood-2009.zip"
    url = "https://nrvis.com/download/data/ca/ca-hollywood-2009.zip"
    
    if not zip_path.exists():
        print(f"  downloading {url}")
        with urllib.request.urlopen(url) as resp:
            zip_path.write_bytes(resp.read())
        print(f"  saved    {zip_path.name}")
    else:
        print(f"  cached  {zip_path.name}")

    with zipfile.ZipFile(zip_path, 'r') as z:
        # Find the .edges file or .mtx file
        target_file = None
        for name in z.namelist():
            if name.endswith(".edges") or name.endswith(".mtx"):
                target_file = name
                break
        
        if not target_file:
            print("  Error: No .edges or .mtx file found in zip.")
            return

        print(f"  extracting {target_file}")
        with z.open(target_file) as f:
            content = f.read().decode('utf-8')
            
        edges = []
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("%") or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                if u != v: # skip self-loops
                    edges.append((u, v))
        
        # Hollywood doesn't have weights, assign 1.0
        counts = {e: 1.0 for e in edges}
        weights = np.ones(len(edges), dtype=float)
        _save_edges(counts, weights, "hollywood")


# ---------------------------------------------------------------------------
# Pokec
# ---------------------------------------------------------------------------

def _load_pokec() -> None:
    """
    Pokec social network (SNAP soc-pokec-relationships).
    Directed graph → made undirected by taking the union of both edge directions.
    Weight = 1.0 for reciprocal ties (both (u,v) and (v,u) present), 0.0 for
    one-directional ties.  Normalised to [0, 1] via min-max.
    """
    gz = DATA_DIR / "soc-pokec-relationships.txt.gz"
    _download_gz("https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz", gz)

    print("  parsing directed edges…")
    directed: set = set()
    with gzip.open(gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                directed.add((u, v))

    print("  building undirected edges with reciprocity weights…")
    undirected: dict = {}
    for u, v in directed:
        e = (min(u, v), max(u, v))
        if e not in undirected:
            undirected[e] = 1.0 if (v, u) in directed else 0.0

    weights = np.array(list(undirected.values()), dtype=float)
    normalised = _normalise(weights)
    _save_edges(undirected, normalised, "pokec")


# ---------------------------------------------------------------------------
# bio-mouse-gene  (Network Repository, dense gene co-expression graph)
# ---------------------------------------------------------------------------

def _load_bio_mouse_gene() -> None:
    """
    bio-mouse-gene from Network Repository — a very dense weighted graph
    (45,101 nodes / 14,506,196 edges, avg degree ~643) used as a scalability
    stress test. The `.edges` file is MatrixMarket-style `u v w` with a `%`
    commented header and diagonal self-loops; weights are correlations that we
    drop the diagonal from and min-max normalise to [0, 1].

    URL: https://nrvis.com/download/data/bio/bio-mouse-gene.zip
    """
    import pandas as pd

    zip_path = DATA_DIR / "bio-mouse-gene.zip"
    url = "https://nrvis.com/download/data/bio/bio-mouse-gene.zip"
    if not zip_path.exists():
        print(f"  downloading {url}")
        with urllib.request.urlopen(url) as resp:
            zip_path.write_bytes(resp.read())
        print(f"  saved    {zip_path.name}")
    else:
        print(f"  cached  {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as z:
        edges_name = next((nm for nm in z.namelist() if nm.endswith(".edges")), None)
        if edges_name is None:
            print("  Error: no .edges file in zip."); return
        print(f"  extracting {edges_name}")
        z.extract(edges_name, DATA_DIR)
    edges_path = DATA_DIR / edges_name

    print("  parsing edges (large, dense file)…")
    df = pd.read_csv(edges_path, sep=" ", header=None, comment="%",
                     names=["u", "v", "w"], engine="c")
    u = df["u"].to_numpy(np.int64)
    v = df["v"].to_numpy(np.int64)
    w = df["w"].to_numpy(float)

    keep = u != v                                       # drop diagonal self-loops
    u, v, w = u[keep], v[keep], w[keep]
    wn = _normalise(w)

    out = DATA_DIR / "bio-mouse-gene.txt"
    print(f"  writing {out.name} …")
    pd.DataFrame({"u": u, "v": v, "w": wn}).to_csv(
        out, sep=" ", header=False, index=False, float_format="%.6f")
    nodes = int(np.unique(np.concatenate([u, v])).size)
    print(f"  saved  bio-mouse-gene  —  {nodes} nodes, {len(u)} edges  → {out.name}")


# ---------------------------------------------------------------------------
# Twitch Gamers (SNAP)
# ---------------------------------------------------------------------------

def _load_twitch_gamers() -> None:
    """
    Twitch Gamers social network (SNAP).
    URL: https://snap.stanford.edu/data/twitch_gamers.zip
    Contains large_twitch_edges.csv (numeric_id_1,numeric_id_2 — comma-separated,
    header row). Mutual-follower graph, already undirected, no weights in the
    source → assign constant weight 1.0 (same convention as hollywood).
    168,114 nodes / 6,797,557 edges.
    """
    zip_path = DATA_DIR / "twitch_gamers.zip"
    url = "https://snap.stanford.edu/data/twitch_gamers.zip"

    if not zip_path.exists():
        print(f"  downloading {url}")
        with urllib.request.urlopen(url) as resp:
            zip_path.write_bytes(resp.read())
        print(f"  saved    {zip_path.name}")
    else:
        print(f"  cached  {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as z:
        print("  extracting large_twitch_edges.csv")
        with z.open("large_twitch_edges.csv") as f:
            content = f.read().decode("utf-8")

    edges = []
    for line in content.splitlines()[1:]:  # skip header row
        line = line.strip()
        if not line:
            continue
        u, v = (int(x) for x in line.split(","))
        if u != v:  # skip self-loops
            edges.append((u, v))

    counts = {e: 1.0 for e in edges}
    weights = np.ones(len(edges), dtype=float)
    _save_edges(counts, weights, "twitch_gamers")


# ---------------------------------------------------------------------------
# Gemsec Facebook — artist category (SNAP)
# ---------------------------------------------------------------------------

def _load_gemsec_facebook() -> None:
    """
    Gemsec Facebook page-page networks (SNAP). The archive bundles 8 SEPARATE
    category graphs (government/new_sites/athletes/public_figure/tvshow/
    politician/artist/company), each with its OWN independent 0-indexed
    node-ID space. We only use the "artist" category (50,515 nodes / 819,306
    edges, the largest/densest) — the other 7 files are ignored entirely.
    URL: https://snap.stanford.edu/data/gemsec_facebook_dataset.tar.gz
    facebook_clean_data/artist_edges.csv (node_1,node_2 — comma-separated,
    header row). Mutual-likes graph, no weights → constant 1.0.
    """
    tar_path = DATA_DIR / "gemsec_facebook_dataset.tar.gz"
    url = "https://snap.stanford.edu/data/gemsec_facebook_dataset.tar.gz"

    if not tar_path.exists():
        print(f"  downloading {url}")
        with urllib.request.urlopen(url) as resp:
            tar_path.write_bytes(resp.read())
        print(f"  saved    {tar_path.name}")
    else:
        print(f"  cached  {tar_path.name}")

    member_name = "facebook_clean_data/artist_edges.csv"
    print(f"  extracting {member_name}")
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            print(f"  Error: {member_name} not found in archive."); return
        content = f.read().decode("utf-8")
        f.close()

    edges = []
    for line in content.splitlines()[1:]:  # skip header row
        line = line.strip()
        if not line:
            continue
        u, v = (int(x) for x in line.split(","))
        if u != v:  # skip self-loops
            edges.append((u, v))

    counts = {e: 1.0 for e in edges}
    weights = np.ones(len(edges), dtype=float)
    _save_edges(counts, weights, "gemsec_facebook")


# ---------------------------------------------------------------------------
# Wiki-Talk (SNAP)
# ---------------------------------------------------------------------------

def _load_wiki_talk() -> None:
    """
    Wikipedia talk-page communication network (SNAP wiki-Talk). Directed
    (A->B means A edited B's talk page), but SNAP's own header states each
    unordered pair is saved only once — treat directly as undirected, but
    dedupe defensively via a sorted-tuple key anyway. No weights → constant
    1.0 (same convention as hollywood/twitch_gamers).
    URL: https://snap.stanford.edu/data/wiki-Talk.txt.gz
    2,394,385 nodes / 5,021,410 edges (raw; may be slightly fewer after dedup).
    """
    gz = DATA_DIR / "wiki-Talk.txt.gz"
    _download_gz("https://snap.stanford.edu/data/wiki-Talk.txt.gz", gz)

    print("  parsing directed edges…")
    undirected: dict = {}
    with gzip.open(gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if u == v:  # skip self-loops
                continue
            e = (min(u, v), max(u, v))
            if e not in undirected:
                undirected[e] = 1.0

    weights = np.ones(len(undirected), dtype=float)
    _save_edges(undirected, weights, "wiki-talk")


# ---------------------------------------------------------------------------
# ego-Facebook
# ---------------------------------------------------------------------------

def _load_ego_facebook() -> None:
    """
    SNAP facebook_combined: the 10 Facebook ego-networks merged into a single
    undirected graph, one "u v" pair per line. Already undirected upstream, but
    deduped defensively via a sorted-tuple key like wiki-talk.

    4,039 nodes / 88,234 edges — small enough for the KDD'24 baselines to
    finish, but far denser than the other three small datasets (avg degree ~44
    vs ~4–25). Density is what makes the rounding step inside U discriminating,
    so this is the hardest of the small cases.

    No interaction data ships with the combined file → constant 1.0 (same
    convention as hollywood/twitch_gamers/wiki-talk). That costs nothing for the
    applications: common.read_edge_list discards the weight column and builds
    the graph from pure topology.
    URL: https://snap.stanford.edu/data/facebook_combined.txt.gz
    """
    gz = DATA_DIR / "facebook_combined.txt.gz"
    _download_gz("https://snap.stanford.edu/data/facebook_combined.txt.gz", gz)

    undirected: dict = {}
    with gzip.open(gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if u == v:  # skip self-loops
                continue
            e = (min(u, v), max(u, v))
            if e not in undirected:
                undirected[e] = 1.0

    weights = np.ones(len(undirected), dtype=float)
    _save_edges(undirected, weights, "ego_facebook")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

LOADERS = {
    "bitcoin_otc": _load_bitcoin_otc,
    "college_msg": _load_college_msg,
    "eu_email": _load_eu_email,
    "ego_facebook": _load_ego_facebook,
    "hollywood": _load_hollywood,
    "pokec": _load_pokec,
    "bio-mouse-gene": _load_bio_mouse_gene,
    "twitch_gamers": _load_twitch_gamers,
    "gemsec_facebook": _load_gemsec_facebook,
    "wiki-talk": _load_wiki_talk,
}


def main(targets=None) -> None:
    for name in (targets or LOADERS):
        print(f"\n── {name} ──")
        LOADERS[name]()
    print("\nDone.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and preprocess SNAP datasets.")
    parser.add_argument(
        "datasets", nargs="*", choices=list(LOADERS),
        help="Datasets to download (default: all). E.g.: python download_datasets.py pokec",
    )
    args = parser.parse_args()
    main(args.datasets if args.datasets else None)
