# Keplerian Tomato Traveling Salesperson Problem (KTTSP)

**Design and Analysis of Algorithms — University of Prishtina**

## 1. Project Overview

This project addresses the Keplerian Tomato Traveling Salesperson Problem
(KTTSP), introduced as part of the European Space Agency (ESA) Space
Optimisation Competition 4 (SpOC-4).

Unlike the classical Traveling Salesperson Problem, where distances between
cities are fixed, KTTSP involves targets moving along Keplerian orbits.
The feasibility and duration of each transfer depend on the orbital
positions, departure time, time of flight and required velocity change.

The objective is to visit every target exactly once while minimizing
the total mission duration and satisfying all physical and operational
constraints.

The project combines combinatorial optimization, orbital mechanics,
dynamic programming, heuristic search and continuous numerical
optimization.

## 2. Problem Instances and Results

Three problem instances are considered:

| Instance | Targets | Transfers | Mission duration (days) | ESA Validation | Strict Validation |
|----------|--------:|----------:|------------------------:|----------------|-------------------|
| Easy     | 49      | 48        | 111.756015              | Passed         | Passed            |
| Medium   | 181     | 180       | 172.824590              | Passed         | Passed            |
| Hard     | 1051    | 1050      | 313.882783              | Passed         | Passed            |

All three solutions:

- Visit every target exactly once.
- Satisfy the chronological constraints.
- Respect the maximum velocity-change limits.
- Use no more than five exceptional transfers.
- Pass the original ESA evaluation.
- Pass additional strict numerical feasibility checks.

These results represent the best packaged feasible solutions obtained
during the project, rather than mathematically proven global optima.

## 3. Mathematical Formulation

A solution consists of three components:

- A permutation of all target indices.
- A vector of departure times.
- A vector of transfer durations.

For an instance containing n targets, the objective function is:

$$
\min T = d_{n-2} + \tau_{n-2}
$$

where:

- `d_i` is the departure time of transfer i.
- `tau_i` is the time of flight of transfer i.
- `T` is the final arrival time.

### Constraints

Every target must be visited exactly once.

Transfers must satisfy chronological feasibility:

$$
d_{i+1} \geq d_i + \tau_i
$$

The normal velocity-change limit is:

$$
\Delta v_i \leq 100 \text{ m/s}
$$

A maximum of five exceptional transfers is permitted, each satisfying:

$$
\Delta v_i \leq 600 \text{ m/s}
$$

Let $E$ denote the exception budget. The joint velocity-change constraint is

$$
\sum_{i=0}^{n-2}\mathbf{1}[\Delta v_i>100]\leq E=5,
\qquad \Delta v_i\leq 600.
$$

The initial departure is nonnegative, each flight duration is at least
$\tau_{\min}$, and the final arrival must not exceed the instance horizon.
The instance headers specify:

| Instance | Initial epoch (days) | Minimum flight (days) | Horizon (days) |
|---|---:|---:|---:|
| Easy | 0 | 0.001 | 200 |
| Medium | 0 | 0.01 | 500 |
| Hard | 0 | 0.0006944444444444445 | 3000 |

Waiting is permitted between consecutive transfers. The initial target is
free; the path is open and does not require a return to the initial target.

## 4. Orbital Mechanics and Lambert's Problem

The position and velocity of each target vary with time according to
its Keplerian orbit.

For every candidate transfer, the orbital states are evaluated at the
departure and arrival epochs.

Lambert's problem is solved using PyKEP to determine the transfer
trajectory connecting these positions.

The required total velocity change is calculated from the departure
and arrival maneuvers:

$$
\Delta v =
\|\mathbf{v}_{transfer,departure}-\mathbf{v}_{target,departure}\|
+
\|\mathbf{v}_{target,arrival}-\mathbf{v}_{transfer,arrival}\|
$$

A transfer is accepted only if it satisfies the corresponding
velocity-change and timing constraints.

## 5. Implemented Algorithms

The project uses a hybrid optimization approach combining several
algorithmic techniques.

### Beam Search

Beam Search maintains multiple promising partial solutions instead of
selecting only one greedy continuation.

Candidate routes are evaluated according to transfer feasibility,
mission duration, remaining targets and exception usage.

### Dynamic Programming

Dynamic Programming is applied to restricted route segments and
subproblems using states that represent visited targets, current
positions, arrival times and remaining resources.

### Time-Dependent Event Dynamic Programming

For a finite bank of feasible transfers, let $A_{uv}^{k}(t)$ be the
minimum arrival epoch among events from $u$ to $v$ departing no earlier
than $t$. Here $k=0$ denotes a normal transfer and $k=1$ an exceptional
transfer. An unavailable transition has arrival $+\infty$.

Define $F(S,v,e)$ as the earliest reachable epoch after visiting exactly
the subset $S$, ending at target $v$, and using $e$ exceptions. The
initial states are $F(\{v\},v,0)=0$. For each unvisited $w$ and feasible
exception count, the recurrence is

$$
F(S\cup\{w\},w,e+k)\gets
\min\bigl(F(S\cup\{w\},w,e+k),A_{vw}^{k}(F(S,v,e))\bigr).
$$

Since waiting is allowed, an earlier arrival dominates a later arrival
with the same visited set, terminal target and exception count, within
this fixed event model. Predecessor links reconstruct an actual path.
The event lookup is computed using suffix minima over departure epochs.
The global implementation (`easy_exact_global.py`) also applies
connectivity and resource bounds, with explicit time and state limits.
Its completion status applies to the sampled model, not to the full
continuous-time problem. Exactness is conditional on event coverage,
correct pruning and numerical feasibility handling.

### Bidirectional Search

Forward and backward searches construct partial schedules from
different sides of the mission.

Compatible partial solutions are joined while respecting chronological
and velocity-change constraints.

### Orbital Grouping

Targets are grouped according to their orbital characteristics,
including orbital shells and inclination.

This reduces the search space and helps identify physically promising
transitions.

### Local Search

Local Search improves existing feasible solutions through route
modifications, segment reconstruction and alternative target orders.

Useful parts of existing schedules are preserved while selected
sections are optimized.

### Continuous Optimization

Departure times and flight durations are refined using numerical
optimization techniques.

The optimization aims to reduce mission duration while maintaining
transfer feasibility.

### Hybrid Optimization

The overall approach combines discrete route optimization with
continuous timing optimization.

This allows the solver to improve both the visiting order and the
physical transfer schedule.

### GPU-Accelerated Transfer Generation

The experimental GPU pipeline separates candidate transfer generation
from combinatorial route reconstruction:

1. Compute orbital position and velocity on a grid of epochs.
2. Screen candidates using a geometric lower bound on velocity change.
3. Evaluate batched Lambert transfers in double precision, including
   supported multi-revolution branches and transfer directions.
4. Nominate promising events and refine selected neighborhoods.
5. Replay retained frontier candidates with PyKEP on the CPU.
6. Build earliest-arrival lookup tables and reconstruct routes with DP.
7. Validate any complete improved solution independently.

The Kaggle experiment used two NVIDIA Tesla T4 GPUs. The global Easy
campaign used a coarse grid of 45 minutes, selected refinement at
22.5 minutes, and a maximum sampled flight duration of 12 days. These
are sampling parameters, not restrictions of the original ESA problem.
A small GPU nomination margin does not relax the final evaluator limits.
Events with unresolved numerical results or untested branches may be
missing from the bank. Consequently GPU screening and sampled DP do not
establish a continuous global optimum.

## 6. Instance-Specific Strategies

### Easy Instance

The Easy instance uses:

- Beam Search.
- Time-dependent Dynamic Programming.
- Chain and window reconstruction.
- Local Search.
- Joint timing optimization.

### Medium Instance

The Medium instance uses:

- Orbital shell decomposition.
- High-shell repartitioning.
- Forward and backward search.
- Restricted exact subproblem optimization.
- Adaptive route reconstruction.
- Continuous timing refinement.

Additional experimental strategies investigate wider transfer sampling,
connectivity-aware Beam Search and SLSQP-based transfer refinement.

### Hard Instance

The Hard instance uses:

- Large-scale orbital decomposition.
- Inclination-based grouping.
- Overlapping subset Beam Search.
- Phase-aware candidate selection.
- Regional route reconstruction.
- Terminal schedule optimization.

These techniques make it possible to construct a complete feasible
schedule containing 1051 targets without exhaustive enumeration.

### Experimental Results: Global Easy Campaign

The following measurements are from the recorded optimization runs.
They describe different stages of the pipeline and are not directly
comparable as end-to-end runtimes.

| Stage | Recorded result | Outcome |
|---|---:|---|
| GPU coarse candidate slots | 1,546,581,120 | Broad transfer screening |
| GPU coarse Lambert trials | 909,659,155 | Includes unresolved trials |
| GPU fine trials | 21,144,132 | Selected refinement |
| GPU nominations | 15,719,671 | Input to CPU compaction |
| CPU exact replays during compaction | 3,721,621 | 117.4 s |
| Retained verified events | 3,713,696 | 973 directed pairs represented in input |
| Relaxed route proposals | 9 | None validated after SLSQP repair |
| Continuous DP | 84.06 s | Strict score 111.75601515994265 days |
| Restricted block DP | 267,383 lookup calls | Same strict score |
| Global sampled DP | 650,050 total stored states | 2.872 s search; completed |

The global sampled DP reproduced the same strict score after adding
exact incumbent events to the sampled bank. The previous strict score
was 111.7560152330018 days; the improvement was approximately 0.0063 s,
which is not a substantial practical improvement. The new score was
saved in an experimental record, not yet confirmed as the packaged
`solutions/easy.json` at the time of these experiments.

The result suggests that expanding or refining the transfer bank may be
more useful than repeatedly changing the reconstruction algorithm.
However, the finite event model cannot exclude better continuous-time
routes. The experiment did not verify a leaderboard position.

## 7. Computational Complexity

An exhaustive search over all possible target permutations requires:

$$
O(n!)
$$

The continuous departure-time and flight-duration variables further
increase the complexity of the problem.

For a simplified Beam Search construction, the number of transfer
evaluations can be expressed as:

$$
O(n \cdot B \cdot K \cdot Q)
$$

where:

- `n` is the number of targets.
- `B` is the beam width.
- `K` is the number of candidate next targets.
- `Q` is the number of timing combinations evaluated per candidate.

The actual computational cost also depends on Lambert evaluations,
candidate generation, caching, route reconstruction and continuous
optimization.

For event DP, there are at most $O((E+1)n2^n)$ states and at most
$n$ possible next targets per state. With precomputed constant-time
arrival lookups, an upper bound on the transition work is
$O((E+1)n^2 2^n)$ and the state memory is $O((E+1)n2^n)$, excluding
lookup construction and storage. Dense lookup tables over $H$ distinct
epochs require $O(n^2H)$ additional entries for the two transfer classes.
The implementation's pruning reduces observed state counts but does not
change the exponential worst-case bound.

A restricted subset DP over $b$ movable targets has analogous bounds
$O((E+1)b^2 2^b)$ time and $O((E+1)b2^b)$ state memory, excluding
boundary propagation and transfer evaluation. For GPU generation, a
naive grid with $H$ departure and arrival epochs over all directed pairs
has $O(n^2H^2)$ candidate combinations; geometric filtering and bounded
flight windows reduce this count in practice. GPU parallelism reduces
elapsed computation time but does not by itself remove the underlying
combinatorial growth.

The implemented methods reduce the practical search space but do not
guarantee global optimality.

## 8. Installation

The project was developed and tested on Ubuntu using Windows
Subsystem for Linux (WSL).

### Requirements

| Dependency | Version |
|------------|---------|
| Python     | 3.11.18 |
| PyKEP      | 2.6.4   |
| NumPy      | 2.3.5   |
| SciPy      | 1.17.1  |
| PyGMO      | 2.20.0  |
| NetworkX   | 3.6.1   |
| Matplotlib | 3.11.2  |
| Plotly     | 7.2.0   |

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate kttsp
```

The specified environment has been successfully tested by reproducing
the strict validation results for all three problem instances.

PyKEP 2.6.4 is required by the current evaluator integration.

The optional experimental C++ DP scripts also require a C++17 compiler
(`g++`). The GPU experiments require a compatible CUDA environment and
CuPy/Numba. CP-SAT experiments use OR-Tools 9.15.6755. These optional requirements
are separate from the core saved-solution validation environment.

## 9. Running the Project

### Validate All Solutions

```bash
python main.py --instance all --mode validate --require-strict
```

### Validate Easy

```bash
python main.py --instance easy --mode validate --require-strict
```

### Validate Medium

```bash
python main.py --instance medium --mode validate --require-strict
```

### Validate Hard

```bash
python main.py --instance hard --mode validate --require-strict
```

### Run Easy Optimization Demo

```bash
python main.py --instance easy --mode demo --seconds 20
```

### Run Medium Optimization

```bash
python main.py --instance medium --mode optimize --seconds 60
```

These optimization modes perform actual bounded timing searches
starting from existing feasible solutions.

They do not guarantee a new record or reproduce the complete historical
optimization campaigns from scratch.

The Hard instance currently supports validation through the main
launcher. Its optimization routines are provided separately in the
`hard_solver/` package.

### Advanced Optimization

Easy: sampled-event dynamic programming.

    python main.py --instance easy --mode optimize --method advanced --seconds 120 --bank path/to/compact_bank.npz --out path/to/new_run

This method requires a compatible precomputed transfer
bank and a C++17 compiler.

Medium: global beam search.

    python main.py --instance medium --mode optimize --method advanced --seconds 120 --out path/to/new_run

Advanced searches preserve the packaged solutions.
Time budgets are search limits, not guaranteed total
execution times. Neither method guarantees a new
record or continuous global optimality.

### Validate a Custom Solution

```bash
python main.py --instance medium --mode validate \
    --solution path/to/solution.json --require-strict
```
## Visual Results

The following figures summarize the optimization results, transfer costs, and overall mission structure for the Easy, Medium, and Hard instances.

### 1. Mission Progress
![Mission Progress](docs/figures/mission_progress.png)

### 2. Mission Time Breakdown
![Mission Time Breakdown](docs/figures/mission_time_breakdown.png)

### 3. Delta-v Distribution for Easy Instance
![Easy Delta-v Distribution](docs/figures/easy_delta_v.png)

### 4. Delta-v Distribution for Medium Instance
![Medium Delta-v Distribution](docs/figures/medium_delta_v.png)

### 5. Delta-v Distribution for Hard Instance
![Hard Delta-v Distribution](docs/figures/hard_delta_v.png)

### 3D Orbital Visualization

The following figures illustrate the Keplerian orbital geometry,
rendezvous positions and visiting order of the optimized solutions.
Colors represent the corresponding mission epochs.

Dashed connections represent the visiting sequence rather than
the actual Lambert transfer trajectories.

#### Easy — 49 Targets
![Easy Orbital Visualization](docs/figures/easy_orbits_3d.png)

#### Medium — 181 Targets
![Medium Orbital Visualization](docs/figures/medium_orbits_3d.png)

#### Hard — 1051 Targets
![Hard Orbital Visualization](docs/figures/hard_orbits_3d.png)

### Interactive 3D Mission Visualization

Rotate, zoom, inspect targets and animate mission progress.

| Instance | Targets | Interactive visualization |
|---|---:|---|
| Easy | 49 | [Open HTML](docs/figures/easy_orbits_3d.html) |
| Medium | 181 | [Open HTML](docs/figures/medium_orbits_3d.html) |
| Hard | 1051 | [Open HTML](docs/figures/hard_orbits_3d.html) |

Download the HTML files and open them in a browser.
The visualizations support offline viewing.

The animation shows scheduled rendezvous events,
not physical Lambert transfer trajectories.

### Optimization Convergence

The following figures illustrate the improvement in mission
duration across documented optimization milestones.

#### Easy
![Easy Convergence](docs/figures/easy_convergence.png)

#### Medium
![Medium Convergence](docs/figures/medium_convergence.png)

#### Hard
![Hard Convergence](docs/figures/hard_convergence.png)

### CPU and GPU Performance Analysis

The GPU implementation accelerates geometric transfer screening
and enables large-scale parallel Lambert transfer evaluation.

![CPU vs GPU Screening](docs/figures/cpu_gpu_screening.png)

The matched geometric screening benchmark achieved speedups
of approximately 1.31x for Easy and 1.26x for Medium.

![GPU Lambert Throughput](docs/figures/gpu_lambert_throughput.png)

The dual NVIDIA Tesla T4 implementation processed over
909 million coarse Lambert trials during the global Easy campaign.

The geometric screening speedup should not be interpreted
as the speedup of the complete Lambert solver.


## 10. Project Structure

```text
keplerian-tomato-tsp/
│
├── main_submission.py
├── main.py
├── environment.yml
├── README.md
│
├── solutions/
│   ├── easy.json
│   ├── medium.json
│   └── hard.json
│
├── data/
├── esa_evaluation/
│
├── global_dp_easy.py
├── focus_easy.py
├── chain_lns_easy.py
├── pareto_easy.py
│
├── medium_coupled/
├── medium_repartition/
├── medium_autonomous/
│
├── hard_solver/
├── docs/
└── runs/
```

The repository also contains experimental implementations and historical
optimization components developed throughout the project, including
`gpu_optimization.ipynb`, `kttsp_lambert_easy_global.py`,
`easy_compact_global_bank.py`, `easy_block_dp.py`, and
`easy_exact_global.py`. Large generated banks and experiment logs are
not prerequisites for validating the packaged solutions. The final
repository tree and optional experiment commands must be checked against
the submission checkout.

## 11. Validation and Correctness

The final solutions are evaluated using the original ESA evaluation
functions.

Additional strict checks verify:

- Complete target coverage.
- Valid target permutations.
- Valid departure and flight durations.
- Chronological consistency.
- Velocity-change limits.
- Exceptional transfer limits.
- Floating-point and decimal numerical consistency.

The resulting fitness vectors have the following form:

```text
[mission_duration, 0, 0, 0, 0]
```

All three packaged solutions have zero constraint violations.

## 12. Reproducibility

The final solution files are stored in the `solutions/` directory.

Their validation results were reproduced in a newly created Conda
environment using the specified dependency versions.

SHA-256 hashes are generated during validation to verify solution
file integrity.

Replaying a saved solution is distinct from independently discovering
the same solution through a complete optimization campaign.

The historical search campaigns required significantly larger
computational budgets than the bounded demonstration commands.

## 13. Limitations and Future Work

The KTTSP search space remains extremely large, particularly for the
Medium and Hard instances.

The main limitations include:

- Time-dependent transfer feasibility.
- Expensive Lambert problem evaluations.
- Narrow feasible transfer windows.
- Limited exception budgets.
- Exponential growth of the discrete search space.
- Dependence on heuristic pruning and candidate selection.
- Incomplete event coverage caused by time discretization, flight-window
  truncation and numerical nomination filters.
- Continuous local optimization may converge to infeasible or locally
  optimal schedules; relaxed proposals must not be counted as records.

Future improvements may include adaptive transfer sampling, persistent
transfer-event databases, more diverse Beam Search strategies,
improved orbital decomposition and parallel optimization.

## 14. Additional Documentation

- [Easy algorithms and results](docs/EASY_SUMMARY.md)
- [Medium algorithms and results](docs/MEDIUM_README.md)
- [Hard solver documentation](hard_solver/README.md)

## 15. References and Acknowledgements

- European Space Agency — Space Optimisation Competition 4 (SpOC-4).
- PyKEP — Astrodynamics and trajectory optimization library.
- PyGMO — Global optimization library.
- SciPy — Scientific computing and numerical optimization.

The original ESA problem definitions, orbital datasets and evaluation
functions provide the foundation for this project.

The project focuses on developing algorithmic search and optimization
strategies for solving the Keplerian Tomato Traveling Salesperson
Problem.
