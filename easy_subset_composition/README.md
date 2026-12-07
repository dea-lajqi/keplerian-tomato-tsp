# Easy timed subset composition

The final strict result is **107.78768923052952 days**, fourth on the supplied leaderboard. [Research summary](SUMMARY.md) · [Solution](final/easy_strict_107.78768923052952.json) · [Official validation](final/official-validation.json).

This research uses the original Easy orbital elements, PyKEP 2.6.4, and the unchanged ESA strict validator. The reference is `easy_suffix_research/108.84770089476409.json` with SHA-256 `3fb8f87408bf92b76225af7b8b5b25704b9a4bd5609706cc290ed8d723dec371`. The historical 106.7526665497722-day diagnostic has six exceptions. Its 24→6 transfer costs about 100.395353 m/s and its chronology is valid. The diagnostic provides individual measured transfer witnesses for research.

## Orbital geometry

`fragment_join.py geometry` recomputes the necessary directed-plane and shell-energy bounds from the raw elements. `shell_topologies.py` adds the specific angular momentum bound

\[
\Delta v_{ij}\;\geq\;\frac{\|h_i-h_j\|}{\max(a_i(1+e_i),a_j(1+e_j))}.
\]

The 49 targets comprise 40 outer targets and three inner triples `[16,27,32]`, `[4,11,17]` and `[18,23,34]`. The independent bounds give 235.248 m/s for the cheapest possible shell crossing and 1132.619 m/s between different inner triples. The combined necessary graph has 69 ordinary and 595 exceptional-cap undirected pairs. The outer ordinary graph has minimum, median, and maximum degree 2, 2, and 5. It has 28 articulation vertices.

An itinerary with four or more maximal inner blocks would require at least six crossings, even with both endpoints inner. A direct transfer between inner triples exceeds 600 m/s by the geometric bound. Each triple therefore occurs as one contiguous block in every five-exception solution. Two inner endpoints imply four crossings and leave one discretionary exception. An outer endpoint implies five crossings. The geometric screen tests six shell permutations for each of these three endpoint placements. None of its paths is a time-dependent solution.

## Exact timed fragment composition

The two search directions label a visited set, its actual endpoint and the number of spent exceptions. Forward labels keep the earliest arrival. Backward labels keep the latest release compatible with the requested deadline. The backward pass reflects integer ranks in the stored clock array. Each inner triple is an atomic transition that compares all six permutations and every legal resource assignment. This contraction removes internal partial-triple states while preserving the boundaries important to timing.

The meet compares complementary sets at a range of cut depths. For states \((S,u,e,t)\) and \((\bar S,v,f,T)\), it accepts a measured connecting event of resource \(c\) if its departure is at least \(t\), its arrival is at most \(T\), and \(e+f+c\leq5\). Waiting makes a later forward label, or an earlier backward label, dominated for identical coverage, endpoint and resources. Under the verified contraction a route advances by at most three visits per step, so a band containing three consecutive internal depths includes a cut of each route. Geometry prunes impossible remaining degrees and component counts. After a completed forward and reverse search, rejection of a deadline is exact for the event bank and cut model. Up to 120 matched witness schedules are emitted per deadline for strict replay.

With 40 singletons and three fixed-size inner blocks, the potential set count is \(2^{43}\). Ignoring mask pruning, a directional pass takes \(O(2^{43}N^2(B+1)\log M)\) time for maximum profile size \(M\) and exception budget \(B\). Memory is \(O(2^{43}N(B+1))\) for labels and parent witnesses. Joining hashes by complementary mask and checks endpoint and resource pairs only for masks that meet. Measured label counts are reported in each run's `engine.log`.

## Physical atlas and coordinated feedback

`window_calendar.cpp` and `window_calendar.py` adapt the campaign's native Lambert interface to Easy. The native scan rejects cells with excessive endpoint-plane impulse and tries both Lambert directions and up to 20 revolutions. It uses measured dominance to skip unnecessary screened cells. On a sampled cap crossing it refines flight time by bisection. On a nearby scout minimum it searches the subcell first. A feasible newly measured cell can participate in the next exact search anywhere in the route. The three pilot banks generated 662,710 measured event rows, separate from the reused historical and phase-lattice banks.

The all-cut run also nominates real transfer drafts with a time conflict. The draft objective is the sum of the two handoff overlaps. It searches complementary masks across many separated cuts and keeps only five physically classified exceptional transfers. `restore_clocks.py` attempts simultaneous absolute-clock changes over the whole itinerary. The minimax solver searches for chronological clocks with the smallest scaled cap excess and requires a true strict replay before any publication. The cap-preserving continuation linearizes the geometry under a trust region and projects proposed steps back into the physical cost sublevels. Feasible measured individual columns from both methods go back to the exact search. These are local nonlinear procedures.

`phase_pressure.py` finds the shortest chronological span of each contiguous block on the incumbent order over all sampled epochs. It takes the maximum sum over disjoint partitions, allowing each block to use its own absolute epoch. The independent-leg sum is 74.524983 days. The best partition with up to 15 legs per block raises the lower bound to 106.552531 days for the fixed order on this finite bank. The incumbent's actual accounting is 101.215282 days in flight and 7.632419 days of waits and initial delay. This separates the effect of synchronization from transfer duration.

At the finer nominated windows, a native sample reported a cost discrepancy. The run quarantined the raw columns. `replay_columns.py` independently remeasured every raw window and restoration event against the official evaluator before use. Across 15,167 rows it recorded eight cost disagreements larger than 0.0002 m/s, a maximum difference of 11.403680 m/s and zero nominal/exception classification changes. Every feedback cost was replaced by its direct PyKEP result.

## Reproduction and preservation

Use the WSL `kttsp-medium` environment with Python 3.11, PyKEP 2.6.4, NumPy, SciPy, a C++17 compiler, and OpenMP for the native scanner. The scanner links the environment's installed Keplerian Toolbox library. `prepare_gpu.py` uses the existing Numba CUDA numerical template. The local historical input paths and their fingerprints are documented in `easy_independent/README.md`. The exact historical phase and plane bank selectors come from `easy_independent/run-plane-final-strict/command.json`.

```bash
bash easy_subset_composition/reproduce.sh easy_subset_composition/reproduction
python -B main.py --instance easy --mode validate --require-strict \
  --solution easy_suffix_research/108.84770089476409.json
```

Each run stores arguments, event files, logs, profile and clock arrays as appropriate, and accepted candidate proofs. The replay sampler uses deterministic seed `62293`. Individual GPU nominations are saved in `kaggle-window-atlas/atlas.py` alongside private kernel metadata. The separately completed dual-T4 benchmark is at `medium_ordered_merge/kaggle-benchmark-results/benchmark.json` and was reused.

The finite branches, epoch grids and nominated windows limit the physical coverage. The profile dominance and bidirectional recurrence preserve the finite-bank problem. A failed deadline is evidence about that bank. Continuous feasibility and other time windows remain open. The course-project research was conducted with Codex assistance.
