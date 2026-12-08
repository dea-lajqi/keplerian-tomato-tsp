# Medium fixed-order clock optimizer

This package contains the actual independent Lambert/clock-search source used in the ChatGPT Medium experiments, with command-line input/output paths instead of hardcoded cloud paths. It is a candidate generator, not an official evaluator. The orbital kernel was adapted from the existing project's numerical Lambert code. The path remains fixed during clock optimization; the separate `medium_deadline_dp.py` includes earlier narrow-corridor and backward-search prototypes. NumPy, SciPy and Numba are required. Run in the existing WSL environment; no evaluator changes are necessary.

## Reproduce the clock-search stages

From the extracted `medium_clock_solver` directory, set INSTANCE to the actual Medium instance file path. For example, if extracted under the repository root:

```bash
INSTANCE=../data/spoc4/kttsp/problems/medium.kttsp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B continuous_lp.py "$INSTANCE" seed_155_765625.json new_lp.json
python -B phase_advance.py "$INSTANCE" new_lp.json 0.0078125 new128.json
python -B phase_advance.py "$INSTANCE" new128.json 0.00390625 new256.json
python -B phase_advance.py "$INSTANCE" new256.json 0.001953125 new512.json
```

The LP stage uses a trust-region sequential linearization of the two-clock per-leg delta-v constraints, with a nonlinear feasibility check before accepting updates. The grid/SLSQP stage uses sampled earliest-arrival search, keeps an existing feasible event as a fallback, then locally minimizes arrival time with a margin below the corresponding delta-v cap. An earlier arrival can wait for any later feasible departure, so propagating it along a fixed order does not make the remaining original schedule unavailable. The grid and local nonlinear search are incomplete; they do not prove continuous optimality. A branch cap of 20 is used by this independent kernel. The final candidate must be replayed by the official evaluator.

The supplied `lp_checkpoint.json` is an intermediate checkpoint from the original experiments. It may be used in place of `new_lp.json` to reproduce the grid stages. Floating-point details, library versions, and optimization paths may yield slightly different records; reproduced objective values do not imply identical schedules or official validation. The reference score 153.58984375 days was independently confirmed by the user's official `main.py` strict validation. The new supplied 153.58607182227038-day candidate has only passed the independent kernel and chronology checks so far.

From the original repository root, validate any output separately using:

```bash
python -B main.py --instance medium --mode validate --require-strict --solution /absolute/path/to/new512.json
```

Do not replace the best strict record until replay confirms `esa_valid`, `strict_valid`, 181 visits, at most five exceptions, zero residuals and no chronology overlaps. The scripts refuse to overwrite existing output paths.
