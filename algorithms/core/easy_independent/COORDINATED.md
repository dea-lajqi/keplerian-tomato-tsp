# Coordinated Easy reconstruction

The best strict route measured in this pass scored **108.84770089476409 days**. It saved **0.011813 seconds** relative to 108.84770103148668 days. The improvement came from joint timing refinement of the previously reconstructed strict route. The 108.772-day milestone remains 0.075700895 day away. The 101-day target remains 7.847700895 days away. The strict CLI visited 49 targets and reported five exceptions, a peak of 599.9844232651061 m/s, zero negative waits, zero overlap, and four zero ESA residuals. Record (`run-joint-control/108.84770089476409.json`; historical artifact not included in this checkout) · Strict replay (`run-joint-control/108.84770089476409.validation.json`; historical artifact not included in this checkout) · Reproduction replay (`run-joint-reproduction/108.84770089476409.validation.json`; historical artifact not included in this checkout)

## Time-expanded exact cover

An arc is a measured Lambert transfer with source and destination, departure and arrival clocks, and the cost classification for the 100 or 600 m/s cap. A sparse temporal profile gives the earliest attainable arrival from each available release. The global dynamic program labels each prefix by visited mask, last target, exceptions spent, speculative corrections spent, and the number of intervening measured legs still required before a further correction. All 49 targets must be covered exactly once. The recurrence chooses both the route order and the exception allocation, so a different release from an early segment changes the downstream segment choices.

A correction either nominates a measured transfer slightly above the 100 m/s cap or expands the departure and arrival cell of a measured event. One-sided expansion permits either endpoint to move favorably for a single correction. The default separation requires three measured legs between speculative corrections. These are diagnostic modes. Their records require actual Lambert reconstruction and unmodified strict replay to qualify. For equal visited masks and final nodes, a label with earlier arrival, no greater expenditure in either budget, and no longer separation restriction dominates the other label. This removed much of the search duplication that caused the first run to hit the state limit. The lower bound uses minimum incoming and outgoing flight durations with nonnegative prices for both resource budgets.

The refinement loop uses the best complete diagnostic routes to nominate several separated groups of targets. Within each group it adds directed alternatives for the same target set, then resolves both clock boundaries and objectives that trade departure against arrival. The searches call PyKEP in both directions with all available Lambert branches through 20 revolutions. The inputs include the strict compact bank and the four prior independently replayed banks, including the integer phase lattice. Each measured event can participate in the next whole-route search regardless of which diagnostic itinerary found it.

The joint continuous program adjusts all 96 clocks together. Local Lambert derivatives provide linear constraints on each transfer cost. The linear subproblem adds the flight-time minimum, interleg chronological constraints, per-constraint elastic slacks, and a trust region. A proximal movement cost discourages unnecessary phase changes when several clocks can move. Backtracking tests actual PyKEP costs. Replayable transfers from intermediate and final iterates return to the global event bank, including a transfer that can serve as an exception in a different route.

## Experiments

| Experiment | Observed result |
| --- | --- |
| Rank-four deadline with raw near-cap nominations and no clock expansion | No route with up to four corrections of +2 m/s or seven corrections of +5 m/s. The Pareto-pruned runs completed at 966,959 and 1,054,061 labels |
| Rank-four deadline with 0.08-day expansion | A 107.299836-day diagnostic combined 0→39, 21→7 and 42→14, on days 70, 99 and 105 |
| Block the dominant speculative 0→39 cell and use one-sided expansion | A 106.468750-day diagnostic used 24→6 around day 83, 21→7 around day 98 and 16→27 around day 106. A wider run yielded a 104.993750-day diagnostic with corrections around days 23, 57, 66, 99 and 105 |
| Retiming after blocking speculative 0→39 | The independently audited 106.7526665497722-day schedule had six exceptions, zero overlap, and a 24→6 cost of about 100.395353 m/s. It needs that edge reduced by about 0.395353 m/s or one of the five other exceptions replaced. Diagnostic replay (`run-joint-proximal/diagnostic-106.75266655.validation.json`; historical artifact not included in this checkout) |
| Adaptive contours with zero clock enlargement | At +0.35 m/s no route met 108.772. At +0.7 m/s an actual chronological 106.786454-day itinerary used a single nominal correction on 24→6. At +1.25 m/s the fastest diagnostic also corrected 21→7 |
| Reassign the discretionary exception | Reserving it for 24→6 or for the 0–39–8 region produced structurally different diagnostic routes. Joint retiming kept violations in several separated regions |
| 101-day diagnostic deadline | No full route with seven corrections of up to 0.30 day and +5 m/s, or eight corrections of up to 0.50 day and +8 m/s. Both searches completed over their supplied expanded graphs |

The two adaptive atlas batches measured 13,351 and 23,625 rows. Joint retiming of the alternatives and exception placements measured another 9,557 and 10,374 rows. These counts can include repeated witnesses. The final strict recombination ran with the actual 100 and 600 m/s caps and zero time expansion. It completed at 650,905 labels and matched 108.84770089476409 days. The diagnostics are finite-bank results and local nonlinear searches. They leave open different continuous windows and different ways to allocate the exceptional polar and shell-crossing transfers. Final strict search log (`disjoint-strict-all-feedback.log`; historical artifact not included in this checkout)

## Reproduction

Use the WSL environment and transfer-bank fingerprints in [the initial notes](README.md). The shell driver reads those banks and creates a fresh run directory. The commands and all candidate clocks are retained in the individual run folders. The small strict improvement was reproduced exactly with this command from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1
KTTSP_PY="$HOME/miniforge3/envs/kttsp/bin/python"
"$KTTSP_PY" -B easy_independent/joint_retime.py \
  --candidates easy_independent/run-phase-global/0/candidates.json \
  --candidates easy_independent/run-clock-sensitivity/0/candidates.json \
  --out easy_independent/run-joint-reproduction --workers 4 --limit 2 --iterations 140 \
  --radius .27 --proximal 0
"$KTTSP_PY" -B main.py --instance easy --mode validate --require-strict \
  --solution easy_independent/run-joint-reproduction/108.84770089476409.json
```

Principal global experiments, using fresh output names on a repeat

```bash
bash easy_independent/run_coordinated.sh disjoint-alternative \
  --bank-dir easy_independent/run-disjoint-atlas --deadline 108.772 --one-sided \
  --block-correction 0,39,68,72 --scenario 2,.15,5 --scenario 4,.22,6 --scenario 6,.35,7 --seconds 90
bash easy_independent/run_coordinated.sh disjoint-continuous-nominations \
  --bank-dir easy_independent/run-disjoint-atlas --bank-dir easy_independent/run-disjoint-atlas-second \
  --deadline 108.772 --one-sided --scenario .35,0,7 --scenario .7,0,7 --scenario 1.25,0,7 \
  --scenario 3,.13,6 --seconds 90
bash easy_independent/run_coordinated.sh disjoint-target-101 \
  --bank-dir easy_independent/run-disjoint-atlas --deadline 101 \
  --scenario 5,.30,7 --scenario 8,.50,8 --seconds 90
bash easy_independent/run_coordinated.sh disjoint-strict-all-feedback \
  --bank-dir easy_independent/run-disjoint-atlas --bank-dir easy_independent/run-disjoint-atlas-second \
  --bank-dir easy_independent/run-joint-feedback --bank-dir easy_independent/run-joint-reservations \
  --record easy_independent/run-joint-control/108.84770089476409.json \
  --deadline 108.84770089476409 --incumbent 108.84770089476409 --scenario 0,0,0 --seconds 90
```
