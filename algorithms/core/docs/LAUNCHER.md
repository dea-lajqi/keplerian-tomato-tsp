# Launcher and reproducibility

The compact submission keeps the tested demonstrations and final solution validation. Historical workflows and optional experiments may require archived source and local data; see [the archive](ARCHIVE.md).

The complete application is in [the root main.py](../../../main.py). The historical entry point `algorithms/core/main.py` forwards to it. Run the commands below from the `algorithms/core/` directory of the repository in Linux or WSL. The checked-in environment pins PyKEP 2.6.4. Native searches need `g++` with C++17. Medium also uses OpenMP. The historical bank generators additionally need the Keplerian Toolbox headers and shared library installed in the selected Conda environment. The visualization command uses Matplotlib and recomputes transfer costs with the official evaluator.

```bash
conda env create -f ../../environment.yml
conda activate kttsp
python -B main.py --help
python -B main.py
```

The last command opens the menu in an interactive terminal. Options 3–5 run short Easy, Medium and Hard algorithm searches from the packaged records without manual bank paths. Option 6 opens the existing figures under `../../plots/` and extracts HTML files on demand from `orbits_3d.zip`; it does not regenerate them. Advanced search, fresh plot generation and archived benchmarks remain available through the CLI. Without a terminal, it performs the original non-interactive validation of all packaged solutions. Each invocation reads the current files in `../../solutions/`. Timing statistics come from the actual departure and flight vectors. The results view does not reuse a cached validation verdict.

## Commands

```bash
# Read current mission, flight and waiting times from the packaged records.
python -B main.py --mode results

# Replay all three with the official evaluator, or replay a custom record.
python -B main.py --mode validate --instance all --require-strict
python -B main.py --mode validate --instance easy --require-strict --solution my-easy.json

# Execute the winning native engines on small banks measured from the selected seed.
python -B main.py --mode demo --instance easy --seconds 5 --out runs/easy-demo
python -B main.py --mode demo --instance medium --seconds 5 --tasks 1 --out runs/medium-demo

# Execute a bounded search on a larger measured input.
python -B main.py --mode optimize --method winning --instance easy \
  --bank runs/easy-normal/events-window.npz --bank runs/easy-reset/events-window.npz \
  --seconds 20 --states 1000000 --out runs/easy-search
python -B main.py --mode optimize --method winning --instance medium \
  --atlas runs/medium-atlas --seconds 20 --tasks 4 --workers 2 --out runs/medium-search

# Regenerate plots from the current schedules, including Hard.
python -B main.py --mode visualize --instance all --out runs/final-figures
python -B main.py --mode visualize --instance hard --out runs/hard-figures

# Read the archived benchmark without starting another one.
python -B main.py --mode benchmark

# Full historical workflows, only after restoring their archived inputs below.
python -B main.py --mode reproduce --instance easy --out runs/easy-reproduction
python -B main.py --mode reproduce --instance medium --out runs/medium-reproduction
```

**Easy/Medium demo** replays the seed for strict validity, measures nearby launch and flight clocks, and runs the actual native solver. The input is limited to pairs in the selected schedule. It is a small executable example, so it may match the seed. **Easy/Medium optimize** accepts larger measured banks with alternative pairs and clocks. Easy uses timed complementary subsets. Medium uses a joint partition grid and exact subset transitions. Medium accepts repeatable `--bank` inputs in place of `--atlas` and packs them into a new atlas. **Reproduce** runs the full historical script and retains its original per-stage parameters. It can take substantially longer. `--seconds` on this mode optionally imposes a total wall-clock limit with GNU `timeout`. No cloud jobs are part of launcher execution.

The default `--solution` is the current packaged record. A single-instance override accepts plain `path`, `dep`, `tof`, a `solution` or `sol` wrapper, or `path` with `transfers` rows. Transfer rows can also include Δv. `--deadline` supplies a mission-day cutoff for the winning methods. With no cutoff, the engine uses the strict seed finish with a small rounding allowance. `--seconds` is a soft search limit for demo and optimize. Loading, compiling, validating, and completing an in-flight Medium partition job may take additional time. Easy's `--states` is per direction. Medium exposes `--tasks`, `--workers` and `--rng-seed`. Search records and verification reports go into a fresh run directory. The winning searches and plot generators save the exact input solution bytes in that directory. A subsequent packaged update therefore takes effect on the next invocation. The packaged and historical inputs are read-only.

The historical calls still work with the original argument meanings. The original optimize invocation without a method or bank still chooses local timing search. Supplying a bank or atlas chooses the winning method unless a method is named explicitly.

```bash
python -B main.py --instance easy --mode demo --method local --seconds 2 --out runs/easy-local
python -B main.py --instance medium --mode optimize --method local --seconds 2 --out runs/medium-local
python -B main.py --instance easy --mode optimize --method advanced \
  --bank "$HOME/kttsp-runs/easy-breakthrough/easy-global-compact.npz" --seconds 20 --out runs/easy-legacy
python -B main.py --instance medium --mode optimize --method advanced --seconds 20 --out runs/medium-legacy
```

Hard supports results, official strict replay, visualization and a bounded joint-clock refinement using `hard_solver.repair`. Run `python -B main.py --mode demo --instance hard --seconds 20` (or use `--mode optimize` with a longer budget). Hard candidates remain experimental until strict replay; packaged solutions are not overwritten. Historical Hard reproduction remains documented in `hard_solver/README.md`. For optional interactive HTML orbit figures and standalone historical plots, use these existing entry points with a fresh directory.

```bash
python -B plot_orbits.py --instances easy medium hard --interactive --out runs/orbit-html
python -B plot_convergence.py --out runs/convergence
python -B plot_gpu_performance.py --out runs/benchmark-figures
```

## Generate new inputs from a checkout

The two winning engines, the shared helpers they import, the official instances, and the packaged seeds are tracked. With the changes in this integration included in the checkout, validation, demonstrations, and visualization require no historical banks. The following commands generate fresh compatible banks on CPU. These scans are preparation for a longer research run. Their measurements can differ from the archived inputs. NPZ files contain `events`, an `N×5` array of source, destination, departure day, flight days, and Δv in m/s.

```bash
python -B easy_subset_composition/window_calendar.py scan --mode normal \
  --workers 4 --stride 9 --phase 5 --out runs/easy-normal
python -B easy_subset_composition/window_calendar.py scan --mode reset \
  --ticks 1024 --workers 4 --stride 7 --phase 11 --out runs/easy-reset

for region in early polar terminal high high-special; do
  python -B medium_ordered_merge/native_calendar.py --region "$region" \
    --workers 4 --out "runs/medium-native-$region"
done
python -B medium_ordered_merge/campaign.py atlas --explicit-inputs --anchor ../../solutions/medium.json \
  --bank runs/medium-native-early/events-native.npz --bank runs/medium-native-polar/events-native.npz \
  --bank runs/medium-native-terminal/events-native.npz --bank runs/medium-native-high/events-native.npz \
  --bank runs/medium-native-high-special/events-native.npz --out runs/medium-atlas
```

Fresh inputs let the same algorithms run from a clean checkout. They do not recreate the entire historical search or certify continuous-time optimality.

## Historical reproduction audit

A clean checkout of the project does **not** include all the exact historical data used by the winning campaigns. The full-mode preflight checks the local input paths and exits before starting a campaign if they are missing. Large banks can be distributed as a separate research archive with hashes. The repository already has the relevant source, including `easy_independent/clock_search.py`, `easy_independent/disjoint_search.py`, the two winning engine sources, and `kttsp_lambert_easy_global.py`.

### Easy historical inputs

- Untracked records in `easy_suffix_research/` include the historical incumbent and the two conditional `suffix_*.json` witnesses. The diagnostic under `easy_independent/run-joint-proximal/` is also untracked.
- `easy_independent/run-plane-final-strict/command.json` is the untracked manifest of historical event directories. The selected `events-*.npz` shards are generated artifacts, including the clock-lift, shell-crossing, phase-lattice, transfer-plane, and feedback banks.
- The off-repository inputs are `$HOME/kttsp-runs/easy-breakthrough/easy-global-compact.npz` and `$HOME/kttsp-runs/easy-hybrid-90m-20261206-e82c7f/archived-events.npz`. The compact bank can be regenerated from the verified raw archive. The archived feedback bank also depends on prior experiment states and their collected verified events. The checkout alone cannot reconstruct that exact file.

The local Downloads archives contain the small historical Easy records. Point `downloads` to the Windows Downloads directory mounted in WSL. Then restore the archived configuration and shards from the retained research workspace. `unzip -n` and `cp -n` preserve files already present.

```bash
downloads=/mnt/c/Users/YOUR_USER/Downloads
unzip -n "$downloads/easy_suffix_research.zip" 'easy_suffix_research/*.json'
mkdir -p easy_independent/run-joint-proximal
cp -n "$downloads/Easy_Analysis/diagnostic-106.75266655.json" easy_independent/run-joint-proximal/

# Only if the verified compact bank is missing and its raw bank is available.
python -B easy_compact_global_bank.py --bank "$downloads/kttsp-lambert-easy-global.npz" \
  --out "$HOME/kttsp-runs/easy-breakthrough/easy-global-compact.npz"
```

Restore the manifest and its selected event shards from the retained campaign checkout. Set `retained` to that checkout. If you have a separate WSL research archive, restore its `archived-events.npz` to the home-directory path below. Existing files are preserved.

```bash
retained=/path/to/retained-checkout
archived_events=/path/to/retained-archived-events.npz
mkdir -p "$HOME/kttsp-runs/easy-hybrid-90m-20261206-e82c7f"
cp -n "$archived_events" "$HOME/kttsp-runs/easy-hybrid-90m-20261206-e82c7f/archived-events.npz"
python -B - "$retained" <<'PY'
import json
from pathlib import Path
from shutil import copyfileobj
import sys

root = Path(sys.argv[1])
manifest = Path('easy_independent/run-plane-final-strict/command.json')
args = json.loads((root / manifest).read_text())
files = [manifest]
for i, arg in enumerate(args):
    if arg == '--bank-dir':
        shards = sorted((root / args[i+1]).glob('events-*.npz'))
        if not shards:
            raise SystemExit(f'Missing archived shards in {args[i+1]}')
        files.extend(path.relative_to(root) for path in shards)
for path in files:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (root / path).open('rb') as source, path.open('xb') as target:
            copyfileobj(source, target)
    except FileExistsError:
        pass
PY
```

Compare the result with the recorded fingerprints. The generation steps for individual phase and plane shards are documented in the original Easy research. The new campaign's `reproduce.sh` regenerates its additional banks. [Original inputs and phase steps](../easy_independent/README.md) · [Plane bank commands](../easy_independent/PLANE_RESEARCH.md) · [New campaign](../easy_subset_composition/reproduce.sh)

### Medium historical inputs

- `records/medium/medium_strict_153.293932865065.json` and `medium_ordered_merge/partial-146-source.json` are untracked seed and partial-suffix inputs.
- `medium_global_research/` needs the untracked `anchor.json`, the forward, reverse and suffix candidate JSONs, the `energy_*.jsonl` and `suffix_*.jsonl` banks, and the historical `prior_inputs/` records and bank files. The existing `atlas-*` binaries and native scan outputs are generated by the full reproduction script.
- The checked local `medium_energy_coordinate_research.zip` contains the historical Medium source data, including the original prior inputs. The two loose downloads are byte-preserving sources for the seed and partial suffix.

```bash
downloads=/mnt/c/Users/YOUR_USER/Downloads
unzip -n "$downloads/medium_energy_coordinate_research.zip" 'medium_global_research/*.json*' \
  'medium_global_research/prior_inputs/*' 'medium_global_research/forward_energy/candidate.json' \
  'medium_global_research/reverse_energy/candidate.json'
mkdir -p records/medium
cp -n "$downloads/medium_candidate_153.293932865065.json" records/medium/medium_strict_153.293932865065.json
cp -n "$downloads/medium_146_partial.json" medium_ordered_merge/partial-146-source.json
```

The historical shell scripts assume LF line endings and a Linux-compatible compiler. Run them from a WSL checkout or use the tracked LF script versions. For final submission, include the launcher changes and tests, keep the packaged JSONs in their existing paths, and retain an off-Git copy of the original banks and small missing inputs if full historical replay is required. The integration tests use `python -B -m unittest discover -s tests -v`.

## Presentation output

Menu choices 3–5 start bounded demonstrations (Easy and Medium: 5-second soft search budget; Hard: 20 seconds). The heading distinguishes techniques used during development from the engine actually executed. The launcher keeps the strict-validated input as the fallback and independently replays faster complete JSON schedules saved in the fresh run directory. The summary reports actual wall times, inspected saved schedules, strict improvements and the best audited result. Engine-specific state counts remain in the engine output when available. `presentation-summary.json` records the comparison; it never replaces `solutions/`. An engine error is reported separately from the validity of the retained seed. A demo is not a full historical reproduction.
