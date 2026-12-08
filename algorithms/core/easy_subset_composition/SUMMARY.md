# Easy campaign results

December 7, 2026, Europe/Belgrade time. The best complete Easy result is **107.78768923052952 days**, independently strict-validated. It saves **1.06001166423457 days** over the supplied 108.84770089476409-day incumbent and moves from fifth to **fourth on the supplied leaderboard**. It is 0.98431076947048 day faster than the listed fourth-place time and 6.13468923052952 days above the third-place threshold.

## What improved

| Days | Status |
| ---: | --- |
| 108.84770089476409 | Original strict incumbent, independently replayed |
| 108.7719 | First complete strict join after the fine phase-reset bank was added |
| **107.78768923052952** | Independently reconstructed and strict-validated by the tighter finite-bank search |

The winning tour changes six directed pairs. It uses `31→37→30` instead of directly moving from `31→30`, rearranges the high targets around `45`, `28`, `15`, and `1`, and enters the central inner shell via `9→4`. It reaches target `19` at **65.4526447384136 days** versus **66.37371625356127** in the incumbent. The new phase-reset bank supplies `9→4` and `17→11`. The separately replayed feedback bank supplies `45→28` and `11→19`. A faster conditional suffix could therefore be completed after the new prefix. The full exact search found its own chronological witness. A separate direct join also passed after applying the existing tiny-roundoff normalization to the new candidate clocks and independently recomputing every transfer.

The final richer bank completed the 101.653-day check without a feasible join. Follow-up searches with the new strict record retained as an anchor also completed at 105 and 107.5 days without a feasible join. At 107.5 days the two directional frontiers contained 633,403 labels and found ten timing drafts. The closest remaining draft had a 0.084683-day handoff deficit. These are finite-bank results. The primary, preferred, and stretch targets were missed.

- [Best solution](final/easy_strict_107.78768923052952.json) and [full official replay](final/official-validation.json).
- [Leg-level comparison and measured input matches](record-comparison.json).
- First rank-four run (`run-fragment-reset/summary.json`; historical artifact not included in this checkout) and tight-deadline run (`run-tighter-deadlines/summary.json`; historical artifact not included in this checkout).
- [Completion, input fingerprints and source checksums](final/closeout.json).

## Observations

- The 40-target outer ordinary graph has 28 articulation vertices. The three inner triples each require a contiguous visit. A phase-free screen accepted 11 of the 18 shell-order and endpoint combinations as structurally connected. The remaining seven reached the configured 180,000-state limit.
- The new exact search meets complementary forward and backward visited sets. It tries all six orders inside each inner triple and preserves exact endpoint and exception-count labels afterward. This provides a strong finite-bank control without imposing the incumbent's target order.
- On the historical bank the control found 18 strict-feasible joins at the incumbent deadline, with 233,567 forward and 241,462 backward labels. The three initial scans added 662,710 measured event rows. The enriched search matched the incumbent and completed both leaderboard deadline tests without a feasible join.
- The 101.653-day all-cut run processed 586,686 directional labels and found neither a legal join nor a complete draft within the 3.5-day handoff-deficit limit. The 106.7526- and 108.772-day runs found 57 and 137 timing drafts, respectively. The closest 108.772-day draft had a 0.084164-day conflict between 0→39 and 39→8.
- Across 134 restoration jobs, neither the whole-trajectory minimax solve nor the physical-cap-preserving continuation directly yielded a strict improvement. The remeasured columns helped the later exact search assemble the winning route.
- The incumbent spends 101.215282 days in flight and 7.632419 waiting or before first departure. Independently minimizing each leg over the available epochs gives a 74.524983-day sum. Requiring compatibility inside disjoint timed blocks raises the fixed-order finite-bank lower bound to 106.552531 days. An improvement below 101.653 therefore requires a different order or new physical windows within these blocks.

## Hardware and measured work

| CPU scan | Screened departure/duration cells | Native within-cell evaluations | Output rows | Native seconds |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 514,785,027 | 6,646,005 | 394,928 | 43.58 |
| Shell crossing | 49,095,339 | 713,083 | 41,243 | 5.26 |
| Discretionary exception | 76,759,937 | 3,542,295 | 226,539 | 7.25 |
| Nominated clock windows | 517,367,644 | 61,440 | 2,049 | 40.08 |
| Inner-shell phase resets | 2,421,043,913 | 2,658,867 | 151,691 | 54.92 |
| Alternative shell orders | 734,834,090 | 2,684,460 | 152,606 | 24.99 |

Screened cells include cheap geometric rejections. The table counts rows ahead of global dominance filtering. The nominated-clock scan exposed eight numerical disagreements when its output and the restored columns were fully remeasured. The final bank uses the direct official PyKEP values for all 15,167 feedback rows. The maximum change was 11.403680 m/s and no row changed nominal/exception class.

The previously completed private benchmark measured 2.713 million numerical Lambert evaluations per second on two NVIDIA Tesla T4s. This campaign reused that benchmark. The quota check reported 21.04 GPU hours available. The private Easy production job stayed queued with zero logs and output files. It was removed after verifying its local source and metadata. The winning result came from WSL CPU computations. Kaggle closeout (`final/kaggle-closeout.json`; historical artifact not included in this checkout).

## Artifacts

- `README.md` gives the formulation, complexity, dependencies, archived input paths, and limitations.
- `reproduce.sh` contains the full local run sequence. Individual work directories also store their exact arguments.
- `geometry.json`, `topologies.json`, and `phase-pressure.json` contain the first-principles checks.
- `incumbent.validation.json` and `diagnostic.validation.json` contain the untouched official replay output. The diagnostic is invalid under the five-exception constraint.
- `run-all-cut-drafts`, the three restoration run directories and `run-measured-feedback` contain the complete adaptive checkpoints.
- `run-fragment-final`, `run-tighter-deadlines` and `run-record-followup` contain the completed exact deadline searches, clock and profile arrays, and candidate schedules.

The failure of a deadline search applies to the sampled physical windows and the complete finite-bank recurrence used in that run. The continuous global optimum remains unknown. All campaign writes are inside `easy_subset_composition/`, with original Easy, Medium, and Hard records and the evaluator kept in place. The research used Codex assistance.
