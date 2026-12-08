# Medium campaign results

December 7, 2026, Europe/Belgrade time. The best complete result is **146.73048902827972 days**, independently strict-validated with the original ESA evaluator. It improves the supplied 153.2939328650647-day incumbent by **6.563443836784984 days** and beats the supplied 147.945-day third-place mark by **1.21451097172028 days**. It sits third on that supplied leaderboard, 0.32848902827972 days behind the first-place mark. The preferred 146-day target and the 140-day stretch target were missed.

- [Best solution](medium_strict_146.73048902827972.json) and [full official validation](official-validation.json).
- Original solution validation (`../incumbent.validation.json`; historical artifact not included in this checkout) and comparison from the raw elements (`../grid-control.analysis.json`; historical artifact not included in this checkout).
- [Mathematical formulation and run inventory](../README.md) and [executable reproduction script](../reproduce.sh).

## What changed

The final route replaces 86 of the 180 directed transfers. The four shell crossings are `90 → 118`, `111 → 0`, `92 → 58`, and `71 → 163`. It uses its discretionary exception on `11 → 88`. The middle inner-shell group is entered at day 61.275625 and the outer shell is reentered at day 64.5334375. The original schedule reached those two crossings at days 68.185534 and 71.563942. The final inner-shell visit begins at day 144.056875, compared with day 150.428666 in the original schedule.

The decisive model was a directed acyclic graph of completed high-target sets and the status of the middle inner-shell visit. A transition visits an unordered set difference. Exact subset dynamic programming keeps the earliest arrival for each endpoint and exception count. The shared clock lets a partition, endpoint or Lambert window in one part of the route enable a different partition elsewhere. The angular-momentum bound shows that all four shell crossings in the winning topology must consume exceptions. A backward relaxation prunes deadline-incompatible labels while preserving exactness within the represented sets and finite event bank.

## Convergence

| Result in days | Role in the campaign |
| ---: | --- |
| 153.2939328650647 | Supplied incumbent, independently replayed |
| 152.98656250010001 | Rank frontier, 70 directed transfers changed |
| 150.03874320351156 | First faster witness emitted by the exact unordered-subset pilot |
| 148.67730211763603 | Exact unordered-subset pilot best |
| 147.89366753997362 | First witness below the supplied third-place mark |
| 147.41962393995306 | Best fixed-partition deadline witness |
| **146.73048902827972** | Joint partition grid best |

The early ordered-merge and block experiments examined 11,999, 14,675 and then 22,676 neighborhoods while matching the incumbent. The early expansion raised distinct complete tours in the block pilot from 21 to 176. The six-exception diagnostic produced 151.0646875001 days with an official exception-budget residual of one. Its route was used for search ordering only. Exact subset composition subsequently found faster routes within the legal five-exception budget.

The 47-job third-place deadline run processed 909,014,450 subset states in 244.39 seconds and produced four distinct complete witnesses. The winning grid examined 54,744,464 states and 587,835,216 transfer-profile lookups in 143.92 seconds. The stricter first-place experiments tested fixed partitions, sliding cuts, compatible cuts from multiple parents, and a larger terminal subset. They yielded no complete witness below 146.402 days. Two fixed-order deadline-gap runs made 435,793 official Lambert calls in 84 nominated windows and found no new admissible event. Several deadline grids reached the last high-shell frontier and failed to finish the terminal inner-shell group within the deadline.

## Compute and numerical checks

The winning CPU atlas retained 10,604,777 events in 9,367 directed pair and resource profiles. Five native banks feeding it screened 4,034,120,953 departure and duration cells. Many cells were excluded before a Lambert solve. The finer shell-gateway scan later screened 3,323,903,854 cells and saved 1,796,868 additional measured events. The two reverse-direction scans screened another 1,776,321,113 cells and saved 3,849,367 events. Each native run compared 1,400 sampled event costs with PyKEP. The logs record the numerical agreement and run times.

The private Kaggle benchmark ran on two NVIDIA Tesla T4 GPUs. It measured about 2.713 million evaluations per second combined on the benchmark workload, with zero branch-count mismatches in 960 reference cases per GPU and a largest Δv error of 1.54 × 10⁻⁹ m/s. It evaluated 5,242,880 test cells and took 10.23 seconds including compilation. The validated winning route used the local CPU atlas. The private benchmark and its downloaded result were preserved. The private production job stayed queued with zero log bytes and zero output files. Its single-version notebook was removed to clear the queue after its source and metadata were verified locally. Kaggle closeout (`kaggle-closeout.json`; historical artifact not included in this checkout).

The unchanged validator replayed the archived winner over all 181 targets. Its fitness is `[146.73048902827972, 0.0, 0.0, 0.0, 0.0]`, both validity flags are true, and it uses 5 of 5 exceptions. The largest impulse is 599.7763430814707 m/s. The solver also enforced decimal-safe chronology. The official replay reports zero negative waits, overlap, and exception-cap excess. The original record retains SHA-256 `466a1d950f857b9607898d89a40457896e28c6b1c48448b07a9563f011ce62d6`.

## Limits and preservation

The finite event banks, region windows, chosen rank orders and subset partitions restrict the modeled search space. A failed deadline test provides evidence about those choices. There is no global continuous optimality certificate. The additional gateway and reverse-direction banks were preserved as computed data for reproducibility and were outside the winning search input.

Campaign files are under `medium_ordered_merge/`. The original incumbent, historical records, official evaluator, packaged solutions, and preexisting Easy and Hard work retain their original paths. No Git commits, Git pushes, or leaderboard submissions were made. All local campaign jobs finished before closeout. The research was conducted with Codex assistance. [Closeout and source checksums](closeout.json).

```bash
python -B main.py --instance medium --mode validate --require-strict \
  --solution medium_ordered_merge/final/medium_strict_146.73048902827972.json
```
