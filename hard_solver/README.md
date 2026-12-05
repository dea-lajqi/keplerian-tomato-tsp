# ESA Hard / Large

This worker loads the exact ESA Large evaluator downloaded from the
[official Large challenge](https://optimise.esa.int/challenge/spoc-4-keplerian-tomato-traveling-salesperson/p/large).
The evaluator is stored here byte-for-byte with SHA-256
`b89fb126c3987659a7bf4b3c3e9c55266e752018b920ffe333a4c5cba128e535`.
It loads the official Hard data with SHA-256
`aa0954f33a1adf6cf0c3a3e5e27d96ef92ff0e6d8b027efd2dadcde0c4437d54`.

The 1,051 targets comprise three low-shell clusters of 150 and 601 high-shell
targets. Dense high-shell groups occur near the three low-group inclinations.
Two inclination corridors connect the dense high-shell groups. The headers
specify a one-minute minimum flight, 3,000-day horizon, 100 m/s normal transfers,
and up to five transfers requiring at most 600 m/s.

The two-impulse Lambert model gives the lower bound
`||h2 - h1|| / max(r_apo1, r_apo2)` on total impulse. The transfer arc
conserves angular momentum between the two endpoint burns. Each burn changes
specific angular momentum by `r × Δv`. The pairwise minimum for low to high
is 282.7943 m/s. The three pairwise minima between distinct low groups are
1551.7381, 2259.4305, and 1551.8641 m/s. Every complete tour therefore needs
at least four exceptional low/high crossings. One remaining exception can
be spent on a normal-corridor replacement in a four-crossing route.

The constructor uses measured Lambert events with the reusable Easy grid,
a rolling time horizon, actual orbital phase to shortlist dense-cluster
neighbors, and inclination bands through the sparse corridors. In the
overlapping corridor beam, each label carries coverage, endpoint, and
earliest ready time. Complete refinements retain the exact route chronology.
Every saved record goes through a fresh copy of the original evaluator,
with explicit coverage, timing bounds and hard ΔV checks.

Use one low-priority Hard process in the separate existing PyKEP environment.

```bash
export MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
HARD_PY="$HOME/miniforge3/envs/esa-pykep2/bin/python"
nice -n 19 "$HARD_PY" -B -m hard_solver.solver --seconds 280 \
  --mode corridor --directory results/esa/hard/new_run --seed /path/to/verified.json
"$HARD_PY" -B -m hard_solver.solver --directory results/esa/hard/new_run \
  --verify /path/to/verified.json
```

The callable `hard_solver.solver.solve(seconds=..., directory=..., seed=..., mode=...)`
returns the best saved route path for integration into a future common launcher.
The worker's outputs are isolated under its requested directory. Use a fresh
directory for each experiment so every trial report remains available.

## Incumbent improvement arms

Use a new checkpoint label in an existing Hard results directory. Each arm
preserves the seed and historical schedules. Set `R` to an independently
verified Hard record file.

```bash
nice -n 19 "$HARD_PY" -B -m hard_solver.solver --mode adaptive \
  --seed "$R" --directory results/esa/hard/corridor --label my_phase --seconds 365
nice -n 19 "$HARD_PY" -B -m hard_solver.repair --regional \
  --seed "$R" --directory results/esa/hard/repair --label my_regions --seconds 245
nice -n 19 "$HARD_PY" -B -m hard_solver.terminal --deadlines 300 309 305 298 \
  --seed "$R" --directory results/esa/hard/terminal --label my_deadline --seconds 355
nice -n 19 "$HARD_PY" -B -m hard_solver.terminal --late-forward \
  --seed "$R" --directory results/esa/hard/terminal --label my_suffix --seconds 300
```

Run the arms sequentially when CPU contention matters. The adaptive corridor
search uses measured windows for its coverage, endpoint and exception
labels. The regional repair ranks contiguous sparse sections and reconstructs
both their order and joint continuous departure/flight clocks. After a
repair, the last low shell is built afresh. The deadline arm reverses the
velocities and approaches the cut from the terminal shell, then replays
every sampled transfer in the physical forward direction. It publishes
the measured timing deficit when the required prefix cannot join. Gaps are
findings about the sampled schedules.

`python -B -m hard_solver.audit --directory results/esa/hard` replays all
saved record files and refreshes the consolidated report. Worker
checkpoint labels identify their settings and completed trials.

## Final correctness audit of the 313.8827826751339-day record

The independent replay used fresh downloads from the
[ESA evaluator endpoint](https://api.optimize.esa.int/media/problems/spoc-4-keplerian-tomato-traveling-salesperson-large-1782204009564.py)
and [ESA's pinned Hard instance](https://github.com/esa/SpOC4/blob/e4276399b51852e6f1c08c2d0c133bd13f8f967a/Challenge%202%20Keplerian%20Tomato%20Traveling%20Salesperson%20Problem/problems/hard.kttsp).
Both matched the local copies byte for byte. The saved schedule's SHA-256 is
`03607ff8766dd15b9e41e2d0b34079878f6941ccf7f37c682c0d5c9c770feaa0`.

The original evaluator accepts the record with fitness
`[313.8827826751339, 0, 0, 0, 0]`. Exact decimal chronology fails at
362 boundaries by up to 3.15045e-12 days (0.2722 microseconds). The original
evaluator's binary64 arithmetic gives 152 negative waits, with a maximum
overlap of about 0.2726 microseconds, inside its 0.0864-second tolerance.
The record was preserved as submitted. Both ΔV caps pass without using
the evaluator's tolerance.

### Presentation replay

From the repository root, set `HARD_PY="$HOME/miniforge3/envs/esa-pykep2/bin/python"`
and run:

```bash
MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 "$HARD_PY" -B \
  -m hard_solver.solver --directory results/esa/hard \
  --verify results/esa/hard/repair/record_313.8827826751_511580c7.json
```

### Recreate the isolated fresh-source audit

Use the existing environment with Python 3.11.18, PyKEP 2.6.4,
NumPy 2.3.5 and SciPy 1.17.1. These commands write only under a new
temporary directory and use isolated Python with a single math-library thread.

```bash
A=$(mktemp -d /tmp/esa-hard-audit.XXXXXX)
I=data/spoc4/kttsp/problems/hard.kttsp
R=results/esa/hard/repair/record_313.8827826751_511580c7.json
mkdir -p "$A/$(dirname "$I")"
curl -fsSL 'https://api.optimize.esa.int/media/problems/spoc-4-keplerian-tomato-traveling-salesperson-large-1782204009564.py' -o "$A/evaluator.py"
curl -fsSL 'https://raw.githubusercontent.com/esa/SpOC4/e4276399b51852e6f1c08c2d0c133bd13f8f967a/Challenge%202%20Keplerian%20Tomato%20Traveling%20Salesperson%20Problem/problems/hard.kttsp' -o "$A/$I"
cmp "$A/evaluator.py" hard_solver/esa_large_original.py
cmp "$A/$I" "$I"
cmp "$A/$I" data/hard.kttsp
MPLCONFIGDIR="$A" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 \
  "$HARD_PY" -IB hard_solver/audit.py --fresh "$A" --solution "$R"
```

The audit script checks integer ordering, redundant leg endpoints, finite
values, timing bounds and exact decimal chronology. It reconstructs Cartesian
states from the input elements using Kepler's equation with the mean-anomaly
convention implemented by PyKEP. It enumerates both Lambert directions
and branches up to the official 20-revolution setting, then propagates
each selected branch to its destination with PyKEP's independent
Lagrangian propagator. The audit uses the same Lambert library as ESA.
It checks the official two-body model.

### Recorded optimizer provenance (reference only)

The following settings document the historical optimization. They are
optimization invocations, so use the replay commands above for validation.
The runs used max revolution count 20, the existing PyKEP 2 environment,
one math-library thread and `nice -n 19`. The defaults for phase, beam width
and ordering policy are in the implementation and archived checkpoints.

| Stage | Validated input | Invocation settings | Archived checkpoint |
|---|---|---|---|
| Phase-ranked reconstruction | `terminal/record_350.2165000000_62cfaa0c.json` | `-m hard_solver.solver --mode adaptive --seconds 365 --directory results/esa/hard/corridor --label phase_frontier` | `corridor/checkpoint_phase_frontier.json` |
| Regional repair | `corridor/record_314.4598444093_a4d34eee.json` | `-m hard_solver.repair --regional --seconds 245 --directory results/esa/hard/repair --label joint_regions_replay` | `repair/checkpoint_joint_regions_replay.json` |
| Final timing sweep | `repair/record_313.8880000000_cb151ed5.json` | `-m hard_solver.repair --joint-clock --seconds 180 --directory results/esa/hard/repair --label joint_clock` | `repair/checkpoint_joint_clock.json` |

Pass each recorded input using `--seed results/esa/hard/<file>`. For a new
experiment, use a fresh label and destination to preserve existing reports.
The successful phase arm used ascending inclination order, polar split
0.48, candidate shortlist 4, style 1.0, low/high meshes 0.006/0.015 days,
corridor width 12, beam 2 and optional exception in the second corridor.
The final record occurred in the first clock sweep (18-leg windows,
three-leg overlap, zero starting offset and 1.15 seconds per window).
There was no random number generator on that successful lineage. The
separate proxy arm uses `98171 + variant` and did not supply the final record.
Wall-clock cutoffs and later changes to the frontier implementation mean
bit-for-bit regeneration of the full search has not been verified.

The three historical seed hashes in the table's order are:

- `4b8c8110f93a4e905a001961b3a7a1c41300ad52156cb4c047daaea62947f2ea`
- `63ba1f1d56d4f2fff7ce6f575f35a65371002eba2093bbab2b3d6b9b1eb5f700`
- `6dd16b5fa1c1c5c69e999829c68f820a5320eb42284e18b592102f07adb79f34`

Two fresh isolated audit processes produced identical output. The evidence
and negative-wait indices are saved in `results/esa/hard/final_audit.json`.
