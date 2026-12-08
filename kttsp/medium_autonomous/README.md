# ESA Medium autonomous optimizer

Run from the existing repository checkout in WSL with the `kttsp-medium`
environment. The runner independently replays the 174.87920158697696-day
prior incumbent, the 174.02635509577013-day record found during the short
smoke runs, and the locally archived complete orders. It starts from the
best independently verified local input. The preflight
checks the original evaluator and official Medium input against their recorded
SHA-256 hashes, verifies each input schedule, and requires at least the
847 distinct orders in the previous campaign summary.

## Start a fresh run

Copy the setup once into the terminal.

```bash
cd '/mnt/c/Users/Dea Lajqi/OneDrive/Desktop/Viti i 3 - FIEK/Projects/keplerian-tomato-tsp'
MEDIUM_PY="$HOME/miniforge3/envs/kttsp-medium/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For eight hours:

```bash
nice -n 11 "$MEDIUM_PY" -B -m medium_autonomous.runner \
  --run-dir "$HOME/kttsp-runs/medium-8h" --hours 8 --workers 2
```

For twelve hours:

```bash
nice -n 11 "$MEDIUM_PY" -B -m medium_autonomous.runner \
  --run-dir "$HOME/kttsp-runs/medium-12h" --hours 12 --workers 2
```

These run in the foreground. Use one fresh run directory per campaign.
Run in a persistent WSL terminal session for unattended operation. The
output directories above are on the Linux filesystem, which avoids
OneDrive write contention. Keep the checkout and local archives accessible
for the full session.

## Monitor and resume

```bash
tail -f "$HOME/kttsp-runs/medium-8h/progress.log"
```

`state.json` contains elapsed budget, worker status, best schedule and per-strategy
results. `archive.json` indexes the independent replays and points to full schedules.
`records/` contains global records and the original worker output is retained under
`jobs/`, with per-worker logs, event banks, near-joins and feasible schedules.

Ctrl-C stops workers and saves the supervisor state. Resume the same directory
with the same command and `--resume`. The hour limit is cumulative active
supervisor time. To extend a finished eight-hour run to twelve total hours:

```bash
nice -n 11 "$MEDIUM_PY" -B -m medium_autonomous.runner \
  --run-dir "$HOME/kttsp-runs/medium-8h" --hours 12 --workers 2 --resume
```

Resume independently replays the saved records and reuses the on-disk
artifacts. Any interrupted worker is replanned in a new job directory.
If the requested time is exhausted, increase `--hours`. The run-directory lock
prevents two supervisors from controlling the same output directory.
`--job-seconds` controls worker batches (default 420 seconds), `--progress`
controls the heartbeat, and `--targets` can replace the default sequence
174, 172, 170, 165, 160, 155, 150 and 146.

## Search portfolio

- Backward exact terminal DP measures latest entry epochs for each deadline.
  A complete suffix is required before using a deadline as a timed target.
- Exact overlapping high-shell blocks use measured polar prefixes and backward
  deadlines. The historical 174.82-day target remains in the rotation while
  it offers an improvement. New measured near-joins save the connecting edge,
  complete order and schedule, timing deficit, and downstream ready time.
- A separate feasibility-first solver attempts to close positive gaps through
  joint timing changes across both sides of the join. It then minimizes the
  complete flight-plus-wait finish under the original constraints.
- Adaptive destroy-and-repair, complementary subset reconstruction, and
  archive crossover vary high-shell passage membership. Crossover borrows
  multi-tomato clusters from distinct validated parents and ranks insertion
  points with measured transfer windows. The portfolio also tries alternate
  terminal endpoints, earlier long-transfer phase branches, and high-shell
  core normalization to make the discretionary exception available elsewhere.
- The supervisor ranks worker families by independently verified progress and
  archive contribution, with rotation after stagnation. A new global record
  becomes the seed for subsequent jobs, and the portfolio schedules a
  continuous refinement. Earlier event atlases and diverse feasible parents
  remain available. A sampled gap or missing terminal suffix gives evidence
  about the explored windows only.

The original ESA evaluator determines feasibility and fitness. Record
publication additionally requires each leg's measured total ΔV to stay
at or below 600 m/s without the evaluator's tolerance. The supervisor retains
improvements above a 1e-8-day numerical floor and marks gains of 0.0001 days
or more as meaningful. Several inherited workers use the 0.0001-day threshold
for creating worker record files. Their independently validated archive
schedules also enter the supervisor comparison.

## Keep the ignored inputs

`results/esa/` is ignored by Git. Back up the local
`results/esa/medium_repartition/` and `results/esa/medium_deadline180/`
trees and `results/esa/medium_autonomous/smoke_validation/` separately
when moving the checkout. These directories should remain local and readable. The first includes the 847-order archive, current record,
historical deficit checkpoint, polar prefixes and event atlases. The second
includes earlier backward terminal profiles. For a local backup:

```bash
tar -czf "$HOME/medium-optimization-inputs.tgz" \
  results/esa/medium_repartition results/esa/medium_deadline180 \
  results/esa/medium_autonomous/smoke_validation
```

`inputs.json` inventories the files and hashes the required starting assets.
The runner retries transient input locks and atomically replaces JSON
checkpoints using a same-directory temporary file. A failed replacement
leaves the previous published file intact. Long-lived filesystem access
failures are surfaced in the logs. Keep the run directory on the Linux
filesystem when possible.

## Short smoke test

```bash
SMOKE_DIR=$(mktemp -d /tmp/medium-autonomous-smoke.XXXXXX)
nice -n 11 "$MEDIUM_PY" -B -m medium_autonomous.runner \
  --run-dir "$SMOKE_DIR" --smoke --workers 2
nice -n 11 "$MEDIUM_PY" -B -m medium_autonomous.runner \
  --run-dir "$SMOKE_DIR" --smoke --workers 2 --resume
```

The completed portfolio smoke ran for roughly 52 seconds of supervisor time.
It exercised the 174-, 172-, and 170-day atlas jobs (short cutoffs), mapped
partitioning, a backward join, feasibility restoration, and automatic record
adoption. The logged record improved to **174.29625 days**. Its full checkout
snapshot is in `results/esa/medium_autonomous/smoke_validation/`. This profile
is too short to draw conclusions about the deeper deadline targets. A
14-second follow-up started from the promoted 174.29625-day record and
polished it to **174.02635509577013 days**, also independently validated.
