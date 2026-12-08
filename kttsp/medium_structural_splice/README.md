# Medium structural splice experiment

Candidate: 153.3423496935201 days, independently checked by the local numerical Lambert kernel, NOT yet validated with official ESA/PyKEP. Prior user-confirmed strict incumbent: 153.58607182227038. Twelve directed transfers differ.

The search enumerates geometrically screened swaps, relocations and reversals, then schedules each modified interval with sampled earliest-arrival labels and a bounded exception budget. It also uses a free-terminal-target subset/beam search and combines disjoint witnessed route changes before propagating earlier arrivals with grid + SLSQP timing. All final candidate checks are in audit.json.

## Reproduce from retained witnesses
Run from this directory in the existing WSL environment with NumPy, Numba, SciPy. Set INSTANCE to the Medium instance path.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
INSTANCE=../data/spoc4/kttsp/problems/medium.kttsp
python -B combine.py --out new_combined.json
python -B phase_advance.py "$INSTANCE" new_combined.json 0.00390625 new_candidate.json
```

To regenerate the main structural searches, use fresh output names:

```bash
python -B global_edits.py "$INSTANCE" seed_153_586071822.json regenerated_g2.json --kind move --seconds 60
python -B global_edits_all.py "$INSTANCE" seed_153_586071822.json regenerated_alt --kind move --lo 150 --hi 180 --step 0.0078125 --seconds 60
```
The original experiments produced witnesses g2.json (89–110), alt.160-165-448.json and alt.169-174-213.json. The latter was retimed with phase_advance.py at 1/256 day, then free_end.py with --seconds 12 --width 400 (default step 1/128), yielding end1.json. See retained logs. Execution time limits and numerical environment can alter regenerated candidates; exact reproducibility of a fresh run on WSL is not established. The witness-based command above avoids time-budget-dependent regeneration.

The window and edit searches are incomplete heuristics: sampling, time limits, local horizon, pruning, and beam width restrict exploration. Some sampled grids include subminimum duration events; candidate replay must check the official 0.01-day minimum. Local feasible transfer checks are not official validation. Do not overwrite the official incumbent without successful main.py strict validation. Some experimental scripts can overwrite named outputs, so choose new paths.

From repository root: `python -B main.py --instance medium --mode validate --require-strict --solution /absolute/path/to/new_candidate.json`
