# Easy independent optimization, December 7, 2026

The follow-up pass and its strict record are documented in [Coordinated Easy reconstruction](COORDINATED.md).
The subsequent bank-independent branch investigation is documented in [Independent transfer-plane search](PLANE_RESEARCH.md).

The independently replayed reference is **108.84770103148668 days**. Its fitness vector is `[108.84770103148668, 0, 0, 0, 0]`. The replay visited all 49 targets, used five exceptions, and measured a maximum transfer of 599.9999000020823 m/s. Both chronology checks reported zero negative waits and the maximum overlap was 0 s. The record in this directory is a byte-identical copy of the specified incumbent. See strict replay (`incumbent-validation.json`; historical artifact not included in this checkout) and the [official ESA challenge overview](https://github.com/esa/SpOC4/blob/main/README.md#spoc-4-space-logistics).

## Orbital structure

The outer shell contains 40 targets with orbital periods of 1.89808–1.91270 days. The three inner triples have periods of 0.23732–0.23884 days. The near 8:1 ratio and slower differential phase drift constrain where fast orbital-plane changes can occur. The outer plane inclinations form a chain of roughly 6° increments with larger sets of nearby planes at the ends and near 90°.

For each target, let \(\hat n_i\) be its directed orbital-plane normal. Every single Lambert arc has a common directed normal \(\hat n_L\) at both endpoints. If its angle to \(\hat n_i\) is \(\alpha_i\), the tangential impulse is at least \(v_{t,i}g(\alpha_i)\), where \(g(x)=\sin(x)\) for \(x\le\pi/2\) and \(g(x)=1\) above \(\pi/2\). The bound follows by projecting the target's tangential velocity onto the ray of possible transfer tangential velocities at the shared position. The radial velocity components can only increase the impulse. The triangle inequality for directed normals yields the aggregate lower bound \(\min_i v_{t,i}\,g(\angle(\hat n_1,\hat n_2))\), using \(\sqrt{\mu/a_i}\sqrt{(1-e_i)/(1+e_i)}\) as the phase-independent lower bound on \(v_{t,i}\).

For shell crossings, specific mechanical energy implies an inner-end transfer speed of at least \(\sqrt{2\mu(1/r_{\rm in}-1/r_{\rm out})}\). Compare this with the maximum inner target speed and use the most favorable radii from the two osculating orbits. Time reversal gives the same lower bound on the inner-end impulse for an inward transfer. The resulting bound exceeds 100 m/s for every shell crossing. The plane bound also rules out direct transfers between any two inner triples even at 600 m/s. Consequently a feasible itinerary either has endpoints in two different inner triples and exactly four shell crossings, or one inner endpoint and exactly five shell crossings. A route with four crossings can spend at most one exception within a shell. The potential 100 m/s graph and the actual sampled graph are both computable with the included code.

## Algorithms and results

The finite-bank search labels a prefix by visited mask, final node, exception count, and earliest attainable release. Later arrivals with the same mask, final node, and exception count are dominated because waiting is allowed. Each pair is stored as a sparse monotone departure-to-earliest-arrival profile. Reverse labels use a reflected clock and latest feasible departure. The existing C++ dynamic programming kernel is reused through `clock_search.py`. That driver starts the search at every possible node and never needs an incumbent order.

`lift_windows.py` compares the forward and reverse profiles of each pair to find jumps and nearby grid cells. Local continuous searches recover feasible corners at the earliest arrival and latest departure of selected transfer windows. PyKEP evaluates both directions and every available branch up to 20 revolutions. The ordinary pass replayed 142,092 event rows, and the shell-crossing pass replayed 103,052. Event counts can include duplicate witnesses.

`phase_lattice.py` holds the endpoint states of a feasible Lambert witness fixed and computes the period \(P_L\) of its conic from the departure velocity and specific energy. Adding or removing complete revolutions of this conic shifts its duration by an integer multiple of \(P_L\). Shifting a target epoch by its own orbital period preserves the target state. For departure \(d\), arrival \(a\), and target periods \(P_i,P_j\), the integer search matches \((a+\ell P_j)-(d+kP_i)\) against the valid duration families \(a-d+mP_L\). All candidates are replayed with the actual transfer time. The ordinary pass checked 7,213,031 nominations and replayed 64,788 feasible rows. The shell-crossing pass checked 405,519 and replayed 113,506 feasible rows. The combined five-exception search processed 652,075 states and found a strict alternative that changed 10 of 48 directed legs. Its independent CLI replay scored 108.84770103693496 days. See reconstructed record (`reconstructed-108.84770103693498.json`; historical artifact not included in this checkout) and strict replay (`reconstructed-validation.json`; historical artifact not included in this checkout).

`join_cut.py` first constructs forward and reverse labels on the sampled bank. Complementary masks give a time box for a fresh continuous Lambert transfer. Masks that leave one target unvisited give a two-leg bridge through that target. For a two-leg box, the earliest arrival at the middle target from the prefix must precede the latest feasible departure into the suffix. This lets the two nonlinear searches run independently for each exception allocation. The geometry bounds filter impossible pairs. Contained time boxes with identical endpoints and caps can be discarded because a witness for a contained box also fits the larger box.

| Experiment | Outcome |
| --- | --- |
| 101-day, one fresh leg | 12,539 complementary masks and no eligible time box on the ordinary-enriched bank |
| 101-day, two adjacent fresh legs | Nine time boxes on the ordinary and shell-crossing enriched bank. The continuous searches recovered no feasible first leg in those boxes |
| 105-day, two adjacent fresh legs | 80 noncontained time boxes with all four new banks, including the integer-period rows. The continuous searches found no strict route |
| 108.772-day, one fresh leg | 114 time boxes. The nearest sampled continuous result was 100.356168 m/s for 24→6. Other screened transfers included 39→8, 20→40 and 40→44 |
| 108.772-day, two adjacent fresh legs | 500 noncontained time boxes and no strict route. The closest recovered clock gap was 0.052990 day around 14→16→27 |
| Cross-shell exceptions only, 121-day horizon | No complete path in the searched bank |
| Ordinary 24→6 forbidden, 121-day horizon | No complete path in the searched bank |
| Five exceptions, 0.10-day clock expansion | 104.460171 days in the diagnostic model. It moved the polar excursion before the 90°-region outer sweep and spent the spare exception on 9→19. The actual timings failed strict replay and continuous retiming |

These are finite-bank and local continuous results. They quantify how much of the current event bank would need to change for the existing departure and arrival sequences to reach the thresholds. The set of continuous schedules remains open. In particular, the two-leg experiment searches adjacent transfers. Changes at several separated points can propagate through the outer chain and change the available revolution count at later handoffs. For the reversed pass, clocks are reflected in double precision and published routes must independently satisfy both float and exact-decimal chronology.

## Reproducibility

Run these commands from the repository root in WSL. The recorded environment used Python 3.11.18, PyKEP 2.6.4, NumPy 2.3.5, SciPy 1.17.1, and g++ 15.2.0. The searches here are deterministic. Work directories are created exclusively. Use a fresh directory name for each repeat. Each principal run retains its argument list, logs, candidate clocks, and any resulting records. The original archives and record are read-only inputs to these commands.

```bash
export OPENBLAS_NUM_THREADS=1
KTTSP_PY="$HOME/miniforge3/envs/kttsp/bin/python"
KTTSP_RAW="$HOME/kttsp-runs/easy-breakthrough/kttsp-lambert-easy-global.npz"
KTTSP_COMPACT="$HOME/kttsp-runs/easy-breakthrough/easy-global-compact.npz"
KTTSP_ARCHIVE="$HOME/kttsp-runs/easy-hybrid-90m-20261206-e82c7f/archived-events.npz"
KTTSP_REFERENCE=easy_independent/incumbent-108.84770103148668.json

"$KTTSP_PY" -B main.py --instance easy --mode validate --require-strict --solution "$KTTSP_REFERENCE"
"$KTTSP_PY" -B main.py --instance easy --mode validate --require-strict \
  --solution easy_independent/reconstructed-108.84770103693498.json
"$KTTSP_PY" -B easy_independent/geometry.py --record "$KTTSP_REFERENCE"

"$KTTSP_PY" -B easy_independent/lift_windows.py --bank "$KTTSP_RAW" \
  --out easy_independent/run-lift-pykep --workers 10 | tee easy_independent/lift-pykep.log
"$KTTSP_PY" -B easy_independent/lift_windows.py --bank "$KTTSP_RAW" \
  --out easy_independent/run-crossings --cap 600 --gap .25 --stride 48 --workers 8 | tee easy_independent/crossings.log

banks=(--bank "$KTTSP_COMPACT" --bank "$KTTSP_ARCHIVE")
continuous=(--bank-dir easy_independent/run-lift-pykep --bank-dir easy_independent/run-crossings)
for cap in 100 600; do
  "$KTTSP_PY" -B easy_independent/phase_lattice.py "${banks[@]}" "${continuous[@]}" \
    --out "easy_independent/run-phase-lattice-$cap" --cap "$cap" --workers 5 | tee "easy_independent/phase-lattice-$cap.log"
done
"$KTTSP_PY" -B easy_independent/clock_search.py "${banks[@]}" "${continuous[@]}" \
  --bank-dir easy_independent/run-phase-lattice-100 --bank-dir easy_independent/run-phase-lattice-600 \
  --out easy_independent/run-phase-global --horizon 109 | tee easy_independent/phase-global.log

for deadline in 101 108.772; do
  "$KTTSP_PY" -B easy_independent/join_cut.py "${banks[@]}" --bank-dir easy_independent/run-lift-pykep \
    --out "easy_independent/run-cut-$deadline" --deadline "$deadline" --workers 5 | tee "easy_independent/cut-$deadline.log"
  "$KTTSP_PY" -B easy_independent/join_cut.py "${banks[@]}" "${continuous[@]}" \
    --out "easy_independent/run-pair-cut-$deadline" --deadline "$deadline" --bridge-legs 2 \
    --window-limit 1200 --workers 6 | tee "easy_independent/pair-cut-$deadline.log"
done

"$KTTSP_PY" -B easy_independent/join_cut.py "${banks[@]}" "${continuous[@]}" \
  --bank-dir easy_independent/run-phase-lattice-100 --bank-dir easy_independent/run-phase-lattice-600 \
  --out easy_independent/run-pair-cut-105 --deadline 105 --bridge-legs 2 --window-limit 1200 --workers 8 \
  | tee easy_independent/pair-cut-105.log

"$KTTSP_PY" -B easy_independent/clock_search.py --bank "$KTTSP_RAW" --bank "$KTTSP_ARCHIVE" \
  --out easy_independent/run-clock-sensitivity --scenario 100,.05,5 --scenario 100,.10,5 \
  --scenario 100,.15,5 --scenario 102,.02,5 --scenario 105,.02,5 --scenario 100,0,6 --scenario 100,0,7 \
  | tee easy_independent/clock-sensitivity.log

"$KTTSP_PY" -B easy_independent/clock_search.py "${banks[@]}" --bank-dir easy_independent/run-lift-pykep \
  --out easy_independent/run-enriched --scenario 100,0,5 | tee easy_independent/enriched.log
"$KTTSP_PY" -B easy_independent/clock_search.py "${banks[@]}" --bank-dir easy_independent/run-lift-pykep \
  --out easy_independent/run-no-same-shell --horizon 121 --cross-shell-exceptions-only | tee easy_independent/no-same-shell.log
"$KTTSP_PY" -B easy_independent/clock_search.py "${banks[@]}" --bank-dir easy_independent/run-lift-pykep \
  --out easy_independent/run-no-normal-24-6 --horizon 121 --ban 24,6,0 | tee easy_independent/no-normal-24-6.log
"$KTTSP_PY" -B easy_independent/fit_routes.py \
  --candidates easy_independent/run-clock-sensitivity/0/candidates.json \
  --candidates easy_independent/run-clock-sensitivity/1/candidates.json \
  --candidates easy_independent/run-clock-sensitivity/2/candidates.json \
  --candidates easy_independent/run-enriched/0/candidates.json \
  --out easy_independent/run-fit --workers 8 | tee easy_independent/fit.log
"$KTTSP_PY" -B easy_independent/tail_reconstruct.py --record "$KTTSP_REFERENCE" \
  --out easy_independent/run-tail --workers 4 | tee easy_independent/tail.log
```

Input SHA-256 fingerprints

| Input | SHA-256 |
| --- | --- |
| Official `easy.kttsp` | `175256ac98ba2f557bcf889c0462a1ddf2316cb7452a6673e2313444dab55d53` |
| Raw grid bank | `94c97e99af122c6a571e0139aa82e01906eedfda18745cc9f48f2418f5ce17dc` |
| Verified compact bank | `8684f9526aec28cd48b5ec37287ade624243dabbdafc7fb1a40ccaa728d685f0` |
| Archived exact events | `fe3bb0be472ec7d06da72c95e6e0e75fbfe7b2e7247461bd878370cb43ebf381` |
| Reference record | `e7ee8085cda0fa879130ec826dd465ca3b8bff0498f0125a18f698ae70e02c1e` |
