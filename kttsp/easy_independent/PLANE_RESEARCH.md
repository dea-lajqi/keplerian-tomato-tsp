# Independent transfer-plane search for Easy

**Best strict score after this pass is 108.84770089476409 days. The improvement is 0 days.** The final enlarged finite-bank search matched the incumbent with flight-duration pruning turned off. It completed after 661,533 labels over 1,114 directed cap profiles and 2,793,100 clock values. The exact CLI replay confirmed 49 targets, five exceptions, four zero ESA residuals, zero negative waits and overlap, and maximum Δv of 599.9844232651061 m/s. Strict search (`plane-final-strict.log`; historical artifact not included in this checkout) · Incumbent replay (`run-plane-final-strict/incumbent-validation.json`; historical artifact not included in this checkout)

## What the earlier bank actually covered

The archived GPU bank contains 973 directed pairs. It was generated from 1,190 pairs passing the angular-momentum and energy screens. The independently recomputed geometric set had the same 1,190 pairs. Every pair in the necessary 100 m/s graph was represented somewhere in the raw bank. The CUDA code used both directions and the official 20-revolution limit. The actual archived flight times run from 0.015625 to 12.015625 days. The 1/32-day coarse scan nominated selected cells for 1/64-day refinement. Phase coverage and the flight-time interval were heuristic. The pair screen and 20-revolution limit have separate justification.

For a two-impulse transfer with total impulse \(C\), conservation gives \(\|\mathbf h_i-\mathbf h_j\|\le r_{\max}C\). The energy difference obeys \(|E_i-E_j|\le v_{\max}C+C^2/2\), where the speed bound is taken on the two target orbits. These inequalities follow by expanding angular momentum and specific energy across the impulses and using the triangle inequality. The new search combines them with the directed-plane and shell energy bounds in [the initial research notes](README.md).

## Transfer plane as the independent variable

For an oriented transfer-plane normal \(\hat h\), the two intersections with target \(i\)'s plane have directions \(\pm(\hat n_i\times\hat h)/\|\hat n_i\times\hat h\|\). Kepler’s equation maps each intersection to an epoch modulo the target period. The two endpoint epochs can then be shifted independently by integer target revolutions. Near mutual opposition, ordinary departure-arrival sampling is poorly conditioned because a tiny epoch change can rotate the inferred transfer plane sharply. Parameterizing the plane explicitly lets the search sample those orientations. A second chart with logarithmically spaced radii around each target normal covers the separate degeneracy where a transfer plane almost coincides with a target plane.

For fixed endpoints, let \(u=H/r_1\) be departure transverse speed, where \(H\) is the common specific angular momentum magnitude. Let \(c\) and \(s\) be the cosine and oriented sine of the endpoint angle. The conic equations give

\[
v_{r1}(u)=\frac{(c-r_1/r_2)u+\mu(1-c)/(r_1u)}{s},\qquad
v_{r2}(u)=\frac{(1-c r_1/r_2)u-\mu(1-c)/(r_1u)}{s}.
\]

The transverse speeds are \(u\) and \(u r_1/r_2\). Projecting the endpoint target velocities onto the transfer's radial, transverse and normal directions gives a scalar total impulse function in \(u\). Individual radial and transverse impulse bounds give quadratic interval boundaries. Inside those intervals the search samples the feasible conics, computes Kepler flight times, and adds integer revolutions through the official limit. It nominates matching target epochs for PyKEP replay. The plane charts and conic time envelope provide witnesses on a finite set of sampled orientations.

For a fixed exception cost, a measured transfer that departs later and arrives earlier dominates an earlier-departing, later-arriving transfer between the same targets. An earlier arrival with the same visited set, final target and exception count can wait to duplicate any continuation of the later state. These are exact dominance statements for the stated model. The adaptive scan uses measured earlier arrivals to skip dominated candidates without making the old flight cutoff. The complete run with duration pruning disabled is a separate check on the global search bound.

## Sub-grid transfers

The short-flight search uses a different representation. Compare a transfer kicked from target \(i\) to the unperturbed trajectory of \(i\). Inside a displacement tube of radius \(R\), the derivative norm of central gravity is bounded by \(L=2\mu/(r_{p,i}-R)^3\), where \(r_{p,i}\) is the target periapsis radius. The displacement after a kick of norm at most \(C\) obeys

\[
\|x(t)\|\le C\frac{\sinh(\sqrt L t)}{\sqrt L}.
\]

This follows by integrating the acceleration-difference inequality twice. When the right-hand side stays below \(R\) over the flight horizon, the orbit cannot leave the tube before the bound applies. At an arrival outside the tube, no short transfer can satisfy the cost cap. The implementation solves for the shortest admissible flight at a grid of candidate arrival epochs using this necessary bound and both PyKEP Lambert directions. The tube test covers the sampled arrivals. Further subdivision would be needed for a continuous exclusion certificate.

## Independent scheduling formulation

`calendar_cut.py` uses a CP-SAT circuit with a dummy endpoint, parallel arc types for ordinary and exceptional transfers, and at most five exceptional arcs. Arrival clocks in the master problem are lower bounds. Under a selected arc, a clock threshold triggers an earliest-arrival inequality derived from the measured event profile. Candidate circuits are checked against the exact finite profile. If a fragment cannot be scheduled even from day zero, the master adds a clause excluding that fragment. The arc and fragment cuts are confined to the bank in the run. The circuit uses measured clocks and cardinality constraints independently of the native dynamic program. The first 108.772-day run rejected nine relaxed circuits before its 95-second limit. The strengthened 101- and 108.772-day models each rejected three circuits before their 75-second limits. They returned `UNKNOWN` for the remaining search.

## Diagnostic transfer

The 106.75266655-day diagnostic needs 24→6 to depart at or after day 83.121665 and arrive before the next departure at day 88.132973. A dedicated plane scan over 73,416 endpoint-phase configurations found 56 strictly ordinary transfers in the 81.5–89.8 day search window. The earliest sampled strict arrival using the diagnostic prefix was day 89.771361. The subsequent passes shifted effort to all eligible pairs and both omitted flight intervals.

## Measured results

| Search | Replayed event rows |
| --- | ---: |
| Plane geodesic, independent ordinary pass | 434,001 |
| Denser ordinary geodesic with measured clock filtering | 411,113 |
| Polar charts around both target normals | 845,530 |
| Independent shell crossings | 212,072 |
| Same-shell exceptions and alternative transfer times | 137,176 |
| Flights beyond the old upper cutoff | 654,845 |
| Flights below the old grid minimum, 100 m/s pass | 5,374 |
| Flights below the old grid minimum, 600 m/s pass | 48,214 |

Counts are rows before combining and can include repeated witnesses. The long-flight bank retained durations through 19.396870 days. At their measured release epochs, zero long ordinary rows and 75 long exceptional rows improved the historical compact and archived arrival profiles. The new short windows included a strict ordinary flight of 0.002321 day and an exceptional flight at the official 0.001-day minimum. Combining all 2,748,325 rows with the prior banks still selected the same target order and final epoch as the incumbent, while changing the departure or flight time by more than \(10^{-7}\) day on 45 of 48 legs. These are finite-bank outcomes. The remaining continuous question is whether complete phase regions can be bounded or opened together across the binding corridors so that a different arrival at the final phase windows becomes reachable. Coverage audit (`plane-frontier-audit.txt`; historical artifact not included in this checkout) · Final candidate clocks (`run-plane-final-strict/00/candidates.json`; historical artifact not included in this checkout)

## Reproduction

Use the original Easy workspace and WSL PyKEP 2.6.4 environment. `plane_shoot.py` generates its small compile interface from the installed header and calls the installed native Lambert library. It compares a deterministic sample against the official evaluator before replaying candidates. The scan uses seeded replay sampling with seed 66825. `calendar_cut.py` uses OR-Tools 9.15.6755 with seed 8221. Both tools write their argument list into the output directory. Use fresh directory names on reruns. The historical bank hashes are in [README.md](README.md).

```bash
export OPENBLAS_NUM_THREADS=1
KTTSP_PY="$HOME/miniforge3/envs/kttsp/bin/python"
KTTSP_CP="$HOME/miniforge3/envs/kttsp-medium/bin/python"
KTTSP_COMPACT="$HOME/kttsp-runs/easy-breakthrough/easy-global-compact.npz"
KTTSP_ARCHIVE="$HOME/kttsp-runs/easy-hybrid-90m-20261206-e82c7f/archived-events.npz"

"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-crossing \
  --mode cross-shell --steps 24 --workers 6
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-adaptive \
  --steps 40 --workers 6
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-dominance \
  --steps 92 --workers 6 --cap-margin .02 --dominance-bank "$KTTSP_COMPACT" \
  --dominance-bank "$KTTSP_ARCHIVE" --dominance-dir easy_independent/run-phase-lattice-100 \
  --dominance-dir easy_independent/run-disjoint-atlas-second --dominance-dir easy_independent/run-joint-feedback
"$KTTSP_PY" -B easy_independent/short_reach.py --out easy_independent/run-short-reach \
  --cap 100 --ticks 1024 --workers 6
"$KTTSP_PY" -B easy_independent/short_reach.py --out easy_independent/run-short-exceptions \
  --cap 600 --ticks 512 --workers 6
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-polar-chart \
  --chart polar --steps 56 --workers 6 --cap-margin .4 --dominance-bank "$KTTSP_COMPACT" \
  --dominance-bank "$KTTSP_ARCHIVE" --dominance-dir easy_independent/run-plane-adaptive \
  --dominance-dir easy_independent/run-plane-dominance --dominance-dir easy_independent/run-short-reach
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-polar-replay \
  --replay-raw easy_independent/run-plane-polar-chart/nominees.bin --replay-workers 8
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-same-shell \
  --mode same-shell --steps 22 --workers 6 --cap-margin .001 --max-flight 12.015625 \
  --dominance-bank "$KTTSP_COMPACT" --dominance-bank "$KTTSP_ARCHIVE" \
  --dominance-dir easy_independent/run-plane-adaptive --dominance-dir easy_independent/run-plane-dominance
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-extra-long \
  --mode exception --steps 14 --workers 5 --cap-margin .0001 --min-flight 12.015626
"$KTTSP_PY" -B easy_independent/plane_shoot.py --out easy_independent/run-plane-extra-long-replay \
  --mode exception --min-flight 12.015626 --replay-raw easy_independent/run-plane-extra-long/nominees.bin \
  --replay-workers 8
"$KTTSP_CP" -B easy_independent/calendar_cut.py --bank "$KTTSP_COMPACT" --bank "$KTTSP_ARCHIVE" \
  --bank-dir easy_independent/run-phase-lattice-100 --bank-dir easy_independent/run-phase-lattice-600 \
  --bank-dir easy_independent/run-plane-crossing --hint easy_independent/run-joint-control/108.84770089476409.json \
  --out easy_independent/run-calendar-108772 --deadline 108.772 --seconds 95 --workers 5
"$KTTSP_CP" -B easy_independent/calendar_cut.py --bank "$KTTSP_COMPACT" --bank "$KTTSP_ARCHIVE" \
  --bank-dir easy_independent/run-plane-adaptive --bank-dir easy_independent/run-plane-dominance \
  --bank-dir easy_independent/run-plane-crossing --bank-dir easy_independent/run-short-reach \
  --warm-conflicts easy_independent/run-calendar-108772/iterations.jsonl \
  --out easy_independent/run-calendar-strong-108.772 --deadline 108.772 --nominal-knots 52 --seconds 75 --workers 4

bash easy_independent/run_coordinated.sh plane-final-strict \
  --bank-dir easy_independent/run-plane-adaptive --bank-dir easy_independent/run-plane-dominance \
  --bank-dir easy_independent/run-plane-crossing --bank-dir easy_independent/run-plane-same-shell \
  --bank-dir easy_independent/run-plane-polar-replay --bank-dir easy_independent/run-plane-extra-long-replay \
  --bank-dir easy_independent/run-short-reach --bank-dir easy_independent/run-short-exceptions \
  --bank-dir easy_independent/run-disjoint-atlas --bank-dir easy_independent/run-disjoint-atlas-second \
  --bank-dir easy_independent/run-joint-feedback --bank-dir easy_independent/run-joint-reservations \
  --record easy_independent/run-joint-control/108.84770089476409.json \
  --deadline 108.84770089476409 --incumbent 108.84770089476409 --scenario 0,0,0 --pruning topology --seconds 100
"$KTTSP_PY" -B main.py --instance easy --mode validate --require-strict \
  --solution easy_independent/run-joint-control/108.84770089476409.json
```
