# Medium optimization with timed subset composition

The campaign uses the original Medium instance, PyKEP 2.6.4 and the unchanged strict-validation command. Each run has its own directory, command line, jobs, numerical witnesses, and summary. Complete strict improvements have a solution JSON and the independent official replay beside it. The supplied record is replayed in `incumbent.validation.json`.

## Orbital geometry

Specific angular momentum \(h=r\times v\) is conserved on each two-body transfer. Applying the triangle inequality to the velocity changes at the endpoints gives

\[
\Delta v_{ij}\geq
\frac{\|h_i-h_j\|}{\max(a_i(1+e_i),a_j(1+e_j))}.
\]

`analyze.py` calculates this from the raw elements. The minimum inner-to-outer bound is 282.86015992209303 m/s. The minimum bound between different inner groups is 1552.9896823933793 m/s. The 181 targets comprise three inner groups of 20 and one outer group of 121. The outer graph of pairs with a bound at most 100 m/s has minimum, median, and maximum degree 6, 22, and 26.

Four inner-shell blocks would need at least six shell crossings, even if both endpoints were inner targets. No direct transfer between different inner groups can meet the 600 m/s cap. Therefore each inner group is one contiguous visit in a five-exception solution. Two inner endpoints require four shell crossings and leave one discretionary exception. One outer endpoint requires five crossings. The ordered-list and fixed-partition searches tested both cases.

## Transfer profiles

An event stores a directed pair, departure, flight time, and minimum endpoint impulse across the available Lambert branches. For a fixed pair and exception class, an event with a later departure and earlier arrival dominates an event with an earlier departure and later arrival. The compact profile has increasing departures and increasing releases. A binary search returns the earliest release from a given ready time. A second binary search returns the latest departure for a given release deadline. The serialized release is rounded up when needed to preserve both floating-point and decimal chronology.

The local native scanner links against the same installed Keplerian Toolbox as PyKEP. It screens pairs by angular momentum, and endpoint cells by the out-of-plane impulse required to reach the transfer plane. Surviving cells try both Lambert directions and up to 20 revolutions. The normal and exceptional scan caps have a 0.004 m/s margin. A measured profile can prune cells it already dominates. Each native bank is sampled against official PyKEP before it is used. The unchanged evaluator independently recomputes all transfers of every published improvement.

## Algorithms

**Ordered interleavings.** The initial exact search states contain the number of consumed targets in each list, the last list, and the number of exceptions used. It retains the earliest arrival for each state. Atoms can be individual targets, a complete ordered inner-shell visit, or a conditional terminal tour. Lists derived from different parents let separated route segments move together. For \(k\) lists with lengths \(n_j\), exception count \(B\), and maximum profile size \(M\), the generic interleaving recurrence takes \(O(k^2(B+1)\prod_j(n_j+1)\log M)\) time before the inner work of atomic blocks. The rank frontier permits choosing any unvisited rank in a moving window. A backward relaxation allows repeated visits and bounds the latest possible continuation. The optional beam retains closed frontiers and limits the remaining labels per class.

**Exact unordered subsets.** For a group of size \(m\), a label has the visited set, endpoint, number of discretionary exceptions used, and earliest ready time. Every feasible sampled transfer of the desired resource class can be represented by its earliest release lookup. Earlier arrival dominates at identical coverage, endpoint, and resource. The exact group solver exports all endpoint and resource labels to the following group. Consequently a slower group order can win globally if it reaches a better endpoint or saves the exception. The solver applies every mandatory shell crossing against a separate fixed part of the budget. A backward walk relaxation gives safe pruning within the sampled problem. A group takes \(O((B+1)m^2 2^m\log M)\) time and \(O((B+1)m2^m)\) working memory. Larger groups are processed sequentially along a route and rerun only for witness reconstruction.

**Joint partition grid.** A directed acyclic graph chooses high-shell cut sets and the location of the middle inner-shell visit. A state identifies a completed high target set \(S\), whether the middle visit occurred, the actual endpoint, and discretionary exceptions already spent. A transition to \(T\supset S\) visits exactly \(T\setminus S\) in an arbitrary order, using the exact subset solver. Distinct prefix sets from multiple rank orders can join whenever one contains the other. Each destination retains only the earliest arrival per endpoint and resource. This couples all group boundaries, the shell gates, and the exception choice. The backward relaxation allows repeat visits within a transition, then propagates deadlines across the graph. Its feasible region contains every exact path represented by that graph. Summing the subset recurrence cost over the graph's arcs bounds total work. The group table is released after each arc.

**Deadline-driven columns.** `deadline_gaps.py` calculates exact forward and backward time envelopes for a specified complete order and the sampled bank. Missing windows between compatible prefix and suffix envelopes nominate additional columns. An optimistic variant admits one other hypothetical minimum-duration transfer solely to nominate windows. PyKEP and constrained continuous minimization test actual windows before any proposed column is saved. The tested fixed-order windows generated no qualifying events. The practical gains came from changing visit order and shell gates together.

All exactness claims above apply to the stated finite banks and represented sets or ranks. Absolute time windows, the finite flight grids, selected ranks, and the beam can miss feasible continuous solutions. A failed deadline search only describes the executed model and input.

## Run and replay

Use WSL with Python 3.11, PyKEP 2.6.4, NumPy, SciPy, and a C++17 compiler with OpenMP. The native scanner reads the PyKEP environment's installed Keplerian Toolbox header and shared library. Numba is used by the CUDA experiments. From the repository root in the `kttsp-medium` environment, the following rebuilds the CPU transfer banks and the first successful exact-search chain in a fresh directory.

```bash
bash medium_ordered_merge/reproduce.sh medium_ordered_merge/reproduction
```

Every run stores its exact arguments in `command.json`. Each search retains `jobs.txt`, `families.json`, `engine.log`, and `candidate_indices.txt`. `campaign.py snapshot` can replay completed witness rows while a bounded search is still running. The selected witness indexes must be decoded against the same atlas whose command appears in the run directory. Floating-point results and work reached under a wall-clock cap can vary with platform and concurrent load.

```bash
python -B medium_ordered_merge/campaign.py snapshot \
  --atlas medium_ordered_merge/atlas-local \
  --run medium_ordered_merge/run-subsets-147945 \
  --out medium_ordered_merge/replay-checkpoint \
  --limit 147.945
```

The private Kaggle benchmark and production package generators are `prepare_gpu.py` and `prepare_atlas_gpu.py`. Their uploads contain only the numerical Lambert kernel and necessary samples or the public instance elements. The benchmark output is `kaggle-benchmark-results/benchmark.json`. The CLI was authenticated locally. The command below uses the T4 accelerator selection supported by the installed CLI.

```bash
kaggle kernels push -p medium_ordered_merge/kaggle-benchmark \
  --accelerator NvidiaTeslaT4 --timeout 600
kaggle kernels status dealajqi/medium-lambert-benchmark-20261207
```

## Reproducible evidence

- `incumbent.validation.json` records the original SHA-256 and all strict flags.
- `run-frontier-high/summary.json`, `run-subsets-pilot/summary.json`, `run-subsets-147945/summary.json` and `run-grid-control/summary.json` record first results of successive formulations.
- `verified-checkpoints/` preserves strict records published during active searches. Their full solutions are independently replayed from all 181 targets and 180 transfers.
- `frontier-high.analysis.json`, `subsets-checkpoint.analysis.json`, `top-three.analysis.json` and `grid-control.analysis.json` show actual change counts, shell-crossing epochs and exceptions.
- `run-six-exception-diagnostic/diagnostic.json` is a resource relaxation. It is infeasible under the official exception budget.
- `atlas-*/summary.json`, `native-*.log`, and the event banks record counts and sampled agreement with PyKEP.

This is course-project research developed with Codex assistance. Preserve that disclosure where the course requires it.
