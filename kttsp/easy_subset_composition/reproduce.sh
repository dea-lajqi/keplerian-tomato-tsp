#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${KTTSP_PYTHON:-python}
dst=${1:?Usage: bash easy_subset_composition/reproduce.sh NEW_RUN_DIRECTORY}
work=easy_subset_composition
inc=easy_suffix_research/108.84770089476409.json
mkdir -- "$dst"

run() {
    local log=$1
    shift
    "$py" -B "$@" 2>&1 | tee "$dst/$log.log"
}

"$py" -B main.py --instance easy --mode validate --require-strict --solution "$inc" \
    | tee "$dst/incumbent.validation.json"
run geometry "$work/fragment_join.py" geometry --out "$dst/geometry.json"
run topology "$work/shell_topologies.py" --out "$dst/topologies.json" --workers 6
run baseline "$work/window_calendar.py" baseline --out "$dst/baseline.bin"
run normal "$work/window_calendar.py" scan --mode normal --workers 7 --stride 9 --phase 5 \
    --baseline "$dst/baseline.bin" --out "$dst/normal"
run crossing "$work/window_calendar.py" scan --mode crossing --workers 5 --stride 11 --phase 7 \
    --baseline "$dst/baseline.bin" --out "$dst/crossing"
run special "$work/window_calendar.py" scan --mode special --workers 4 --stride 17 --phase 3 \
    --baseline "$dst/baseline.bin" --out "$dst/special"

banks=(--bank "$dst/normal/events-window.npz" --bank "$dst/crossing/events-window.npz" \
       --bank "$dst/special/events-window.npz")
partial=(--partial easy_suffix_research/suffix_107_787689.json --partial easy_suffix_research/suffix_108_7719.json)
run enriched "$work/fragment_join.py" search --out "$dst/enriched" \
    --deadline 101.652999999 --deadline 108.771999999 --deadline 108.8477008947641 \
    "${banks[@]}" "${partial[@]}"
run pressure "$work/phase_pressure.py" --run "$dst/enriched/02" --out "$dst/phase-pressure.json" --max-legs 15
run drafts "$work/fragment_join.py" search --out "$dst/drafts" --width 16 --draft-gap 3.5 --seconds 95 \
    --deadline 101.652999999 --deadline 106.7526 --deadline 108.771999999 "${banks[@]}" "${partial[@]}"

run restore-106 "$work/restore_clocks.py" --drafts "$dst/drafts/01/drafts.json" --diagnostic \
    --deadline 106.7526 --radius .32 --radius 1.05 --workers 8 --limit 22 --iterations 120 --out "$dst/restore-106"
run restore-108 "$work/restore_clocks.py" --drafts "$dst/drafts/02/drafts.json" --deadline 108.771999999 \
    --radius .15 --radius .45 --radius .95 --workers 8 --limit 22 --iterations 160 --out "$dst/restore-108"
run feasible "$work/restore_clocks.py" --drafts "$dst/drafts/02/drafts.json" --method feasible --deadline 108.771999999 \
    --radius .48 --workers 8 --limit 24 --iterations 135 --out "$dst/feasible-108"
if ! run windows "$work/window_calendar.py" scan --mode windows --ticks 2048 --workers 8 \
    --windows "$dst/drafts/01/windows.json" --windows "$dst/drafts/02/windows.json" \
    --baseline "$dst/baseline.bin" --out "$dst/windows"; then
    test -s "$dst/windows/events.bin"
    grep -q 'Native sample disagrees with official PyKEP' "$dst/windows.log"
fi
run feedback "$work/replay_columns.py" --workers 8 --input "$dst/windows/events.bin" \
    --input "$dst/restore-106/events-restored.npz" --input "$dst/restore-108/events-restored.npz" \
    --input "$dst/feasible-108/events-restored.npz" --out "$dst/feedback"

run reset "$work/window_calendar.py" scan --mode reset --ticks 1024 --stride 7 --phase 11 --workers 9 \
    --baseline "$dst/baseline.bin" --out "$dst/reset"
run alternate "$work/window_calendar.py" scan --mode alternate --ticks 768 --stride 11 --phase 3 --workers 9 \
    --baseline "$dst/baseline.bin" --out "$dst/alternate"
run final "$work/fragment_join.py" search --out "$dst/final-search" --width 7 \
    --deadline 101.652999999 --deadline 108.771999999 --deadline 108.8477008947641 \
    "${banks[@]}" "${partial[@]}" --bank "$dst/feedback/events-replayed.npz" \
    --bank "$dst/reset/events-window.npz" --bank "$dst/alternate/events-window.npz"

pick() {
    "$py" -B - "$1" <<'PY'
import json
from pathlib import Path
import sys

results=[]
for path in sorted(Path(sys.argv[1]).rglob('*.validation.json')):
    proof=json.loads(path.read_text())
    if proof['strict_valid'] and proof['esa_valid']:
        results.append((proof['fitness'][0],str(path).removesuffix('.validation.json')+'.json'))
print(min(results)[1])
PY
}

prefix=$(pick "$dst/final-search/01")
run tighter "$work/fragment_join.py" search --out "$dst/tighter" --width 7 \
    --deadline 106.7526665497 --deadline 107.78768923058 --deadline 108.45 --deadline 108.77189999 \
    "${banks[@]}" "${partial[@]}" --bank "$dst/feedback/events-replayed.npz" \
    --bank "$dst/reset/events-window.npz" --bank "$dst/alternate/events-window.npz" --anchor "$prefix"
winner=$(pick "$dst/tighter")
"$py" -B main.py --instance easy --mode validate --require-strict --solution "$winner" \
    | tee "$dst/official-validation.json"
