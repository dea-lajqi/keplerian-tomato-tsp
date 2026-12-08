#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1

# Run from the repository root. Each command has a fresh output directory.
name=$1
shift
python_bin=${KTTSP_PYTHON:-"$HOME/miniforge3/envs/kttsp/bin/python"}
archive_root=${KTTSP_ARCHIVES:-"$HOME/kttsp-runs"}
banks=(--bank "$archive_root/easy-breakthrough/easy-global-compact.npz"
       --bank "$archive_root/easy-hybrid-90m-20261206-e82c7f/archived-events.npz"
       --bank-dir easy_independent/run-lift-pykep
       --bank-dir easy_independent/run-crossings
       --bank-dir easy_independent/run-phase-lattice-100
       --bank-dir easy_independent/run-phase-lattice-600)
"$python_bin" -B easy_independent/disjoint_search.py "${banks[@]}" \
    --raw "$archive_root/easy-breakthrough/kttsp-lambert-easy-global.npz" \
    --record easy_independent/incumbent-108.84770103148668.json \
    --out "easy_independent/run-$name" "$@" | tee "easy_independent/$name.log"
