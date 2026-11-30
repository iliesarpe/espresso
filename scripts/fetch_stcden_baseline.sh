#!/usr/bin/env bash
#
# Fetch the third-party KDD'24 STC-DEN baseline used by tab:stcden.
#
# The upstream archive ships no LICENSE, so this package does not redistribute
# it. This script downloads it, verifies the two upstream SHA-256 digests,
# applies the single documented modification (deleting one unused `gurobipy`
# star-import), verifies the post-patch digest, and installs the two files into
#     src/baselines/stc_den_kdd24/
#
# See src/baselines/stc_den_kdd24/PROVENANCE.md for what the files are, which
# routines the paper's comparison calls, and why the one line is removed.
#
# Usage, from the repository root:
#     scripts/fetch_stcden_baseline.sh
#     scripts/fetch_stcden_baseline.sh --archive ~/Downloads/dense-stc-subgraph-main.zip
#     scripts/fetch_stcden_baseline.sh --url <direct archive URL>

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/src/baselines/stc_den_kdd24"

PROJECT_URL="https://version.helsinki.fi/dacs/dense-stc-subgraph"
ARCHIVE_URL="${PROJECT_URL}/-/archive/main/dense-stc-subgraph-main.zip"
ARCHIVE=""

# Digests recorded in PROVENANCE.md.
SHA_UPSTREAM_CONSTRUCT="c0100953200c7ee04983862f24fe887ec71031a68cbce109790ec73006e84077"
SHA_UPSTREAM_UTILS="a6235b59290548bc7520993c475180fa60e6aeaca28cc138f6e8b2fd2db185dc"
SHA_PATCHED_CONSTRUCT="d0132dcaa2f7adbacb6ff616e245ed9c4c9921a81cbd80f0379f51ff51b2f41e"

while [ $# -gt 0 ]; do
    case "$1" in
        --archive) ARCHIVE="$2"; shift 2 ;;
        --url)     ARCHIVE_URL="$2"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

manual_instructions() {
    cat >&2 <<MSG

Automatic download failed. To install the baseline by hand:

  1. Download the "dense-stc-subgraph" repository from
         ${PROJECT_URL}
     (linked from footnote 1 of Wickrama Arachchi, Kumpulainen and Tatti,
     "Dense Subgraph Discovery Meets Strong Triadic Closure", KDD '24).
  2. Copy construct_stc_den.py and utils.py into
         ${DEST}/
  3. In construct_stc_den.py, delete the single line
         from gurobipy import *
     It is a star import used only by the LP/ILP routines, which this
     comparison never calls; see PROVENANCE.md, "The one modification".
  4. Re-run this script with --archive <path> to have the digests verified,
     or verify them yourself:
         construct_stc_den.py (after the deletion)
             ${SHA_PATCHED_CONSTRUCT}
         utils.py
             ${SHA_UPSTREAM_UTILS}
MSG
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ -z "$ARCHIVE" ]; then
    ARCHIVE="${TMP}/dense-stc-subgraph.zip"
    echo "== downloading ${ARCHIVE_URL}"
    if ! curl -fsSL "$ARCHIVE_URL" -o "$ARCHIVE"; then
        manual_instructions
        exit 1
    fi
fi

[ -f "$ARCHIVE" ] || { echo "ERROR: no archive at $ARCHIVE" >&2; manual_instructions; exit 1; }

echo "== extracting construct_stc_den.py and utils.py"
unzip -o -j -q "$ARCHIVE" '*/construct_stc_den.py' '*/utils.py' -d "$TMP" 2>/dev/null \
  || unzip -o -j -q "$ARCHIVE" 'construct_stc_den.py' 'utils.py' -d "$TMP"

for f in construct_stc_den.py utils.py; do
    [ -f "${TMP}/${f}" ] || { echo "ERROR: ${f} not found in the archive" >&2; manual_instructions; exit 1; }
done

echo "== verifying upstream digests"
got_construct="$(sha256 "${TMP}/construct_stc_den.py")"
got_utils="$(sha256 "${TMP}/utils.py")"
[ "$got_construct" = "$SHA_UPSTREAM_CONSTRUCT" ] || {
    echo "ERROR: construct_stc_den.py digest mismatch." >&2
    echo "  expected ${SHA_UPSTREAM_CONSTRUCT}" >&2
    echo "  got      ${got_construct}" >&2
    echo "  Upstream has changed since PROVENANCE.md was written; do not proceed" >&2
    echo "  silently -- the recorded comparison is against the pinned version." >&2
    exit 1; }
[ "$got_utils" = "$SHA_UPSTREAM_UTILS" ] || {
    echo "ERROR: utils.py digest mismatch." >&2
    echo "  expected ${SHA_UPSTREAM_UTILS}" >&2
    echo "  got      ${got_utils}" >&2
    exit 1; }

echo "== applying the one documented modification (drop the gurobipy star-import)"
grep -q '^from gurobipy import \*$' "${TMP}/construct_stc_den.py" || {
    echo "ERROR: the 'from gurobipy import *' line is not present as expected." >&2
    exit 1; }
grep -v '^from gurobipy import \*$' "${TMP}/construct_stc_den.py" > "${TMP}/patched.py"
mv "${TMP}/patched.py" "${TMP}/construct_stc_den.py"

got_patched="$(sha256 "${TMP}/construct_stc_den.py")"
[ "$got_patched" = "$SHA_PATCHED_CONSTRUCT" ] || {
    echo "ERROR: post-patch digest mismatch." >&2
    echo "  expected ${SHA_PATCHED_CONSTRUCT}" >&2
    echo "  got      ${got_patched}" >&2
    exit 1; }

install -m 0644 "${TMP}/construct_stc_den.py" "${DEST}/construct_stc_den.py"
install -m 0644 "${TMP}/utils.py"             "${DEST}/utils.py"

cat <<MSG

Installed into src/baselines/stc_den_kdd24/:
  construct_stc_den.py  ${SHA_PATCHED_CONSTRUCT}
  utils.py              ${SHA_UPSTREAM_UTILS}

These two files are third-party code under the upstream authors' terms and are
deliberately not tracked by this repository (see .gitignore). Verify the wiring:

  python -c "import sys; sys.path.insert(0,'baselines/stc_den_kdd24'); \\
    import matplotlib; matplotlib.use('Agg'); import construct_stc_den; print('ok')"
MSG
