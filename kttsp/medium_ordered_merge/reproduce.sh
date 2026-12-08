#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

py=${KTTSP_PYTHON:-python}
out=${1:?Usage: bash medium_ordered_merge/reproduce.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$out"
work=medium_ordered_merge
incumbent=records/medium/medium_strict_153.293932865065.json

run() {
    local logfile=$1
    shift
    "$py" -B "$@" 2>&1 | tee "$out/$logfile.log"
}

pick() {
    "$py" -B - "$1" "$2" <<'PY'
import json
from pathlib import Path
import sys

paths = sorted(Path(sys.argv[1]).glob('*.validation.json'))
results = []
seen = set()
for path in paths:
    report = json.loads(path.read_text())
    score = report['fitness'][0]
    if report['esa_valid'] and report['strict_valid'] and score not in seen:
        results.append((score, str(path).removesuffix('.validation.json') + '.json'))
        seen.add(score)
print(sorted(results)[int(sys.argv[2])][1])
PY
}

"$py" -B main.py --instance medium --mode validate --require-strict --solution "$incumbent" \
    | tee "$out/incumbent.validation.json"

run early "$work/native_calendar.py" --region early --workers 11 --out "$out/native-early"
run polar "$work/native_calendar.py" --region polar --workers 5 --phase 3 --out "$out/native-polar"
run terminal "$work/native_calendar.py" --region terminal --workers 5 --phase 5 --out "$out/native-terminal"

run atlas-early "$work/campaign.py" atlas --out "$out/atlas-early" \
    --partial "$work/partial-146-source.json" --bank "$out/native-early/events-native.npz"
run high "$work/native_calendar.py" --region high --workers 7 --out "$out/native-high" \
    --baseline "$out/atlas-early/profiles.bin"
run atlas-regions "$work/campaign.py" atlas --out "$out/atlas-regions" --prior-atlas "$out/atlas-early" \
    --bank "$out/native-polar/events-native.npz" --bank "$out/native-terminal/events-native.npz"
run special "$work/native_calendar.py" --region high-special --workers 6 --phase 11 --out "$out/native-special" \
    --baseline "$out/atlas-regions/profiles.bin"
run atlas-high "$work/campaign.py" atlas --out "$out/atlas-high" --prior-atlas "$out/atlas-regions" \
    --bank "$out/native-high/events-native.npz"
run atlas-local "$work/campaign.py" atlas --out "$out/atlas-local" --prior-atlas "$out/atlas-high" \
    --bank "$out/native-special/events-native.npz"

run six "$work/campaign.py" search --atlas "$out/atlas-regions" --out "$out/six" \
    --family blocks --budget 6 --tasks 12000 --deadline 153.294 --workers 5 --seconds 300 \
    --audit-limit 15 --seed 261257
run frontier "$work/campaign.py" search --atlas "$out/atlas-high" --out "$out/frontier" \
    --family frontier --width 15 --beam 3200 --lag-weight .22 --tasks 180 --deadline 153.296 \
    --seconds 400 --workers 5 --retain 12 --seed 261267 --donor "$out/six/diagnostic.json"
frontier=$(pick "$out/frontier" 0)

run subsets "$work/campaign.py" search --atlas "$out/atlas-local" --out "$out/subsets" \
    --family subsets --tasks 18 --deadline 153.294 --seconds 680 --workers 5 --retain 8 --seed 261287 \
    --seed-record "$frontier" --donor "$out/six/diagnostic.json"
subsets=$(pick "$out/subsets" 0)
alternate=$(pick "$out/subsets" 1)
run top-three "$work/campaign.py" search --atlas "$out/atlas-local" --out "$out/top-three" \
    --family subsets --tasks 48 --deadline 147.9449999 --seconds 900 --workers 7 --retain 10 --seed 261317 \
    --seed-record "$subsets" --donor "$alternate" --donor "$frontier" --donor "$out/six/diagnostic.json"
top_three=$(pick "$out/top-three" 0)
run grid "$work/campaign.py" search --atlas "$out/atlas-local" --out "$out/grid" --family grid \
    --grid-step 16 --jitter 0 --tasks 1 --deadline 148.7 --seconds 500 --workers 1 --seed-record "$top_three"
grid=$(pick "$out/grid" 0)
"$py" -B main.py --instance medium --mode validate --require-strict --solution "$grid" \
    | tee "$out/strict-validation.json"
