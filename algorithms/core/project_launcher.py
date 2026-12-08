"""Launcher adapters for the current KTTSP algorithms and project artifacts."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import hashlib
import zipfile
from copy import copy
from uuid import uuid4

from main import ROOT, SPECS, audit, decode, load_evaluator, read_record, read_record_payload


ALGORITHMS = {'easy': ('easy_subset_composition', 'Timed subset composition'),
              'medium': ('medium_ordered_merge', 'Joint partition grid')}
DOCS = 'docs/LAUNCHER.md'
BENCHMARK = ROOT / 'medium_ordered_merge/kaggle-benchmark-results/benchmark.json'


def require_files(paths, instruction):
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing input files:\n  ' + '\n  '.join(missing) + '\n' + instruction)


def require_program(name, instruction):
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f'Missing {name}. {instruction}')
    return path


def output_directory(args, create=True):
    out = (args.out or ROOT / 'runs' / f'{args.instance}-{args.mode}-{uuid4().hex[:12]}').resolve()
    if out.exists():
        raise ValueError(f'Choose a new --out directory to preserve existing files: {out}')
    if any(out.is_relative_to(path.resolve()) for path in (ROOT.parent.parent / 'solutions', ROOT.parent.parent / 'problems', ROOT.parent.parent / 'plots', ROOT.parent.parent / '.git', ROOT / 'data', ROOT / 'records', ROOT / 'esa_evaluation', ROOT / '.git')):
        raise ValueError('Choose an output directory outside protected project inputs')
    if create:
        out.mkdir(parents=True, exist_ok=False)
    return out


def script(path, *args):
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    return subprocess.run([sys.executable, '-B', '-u', str(ROOT / path), *map(str,args)], cwd=ROOT, env=env).returncode


def measure_demo(udp, seed, impulses, bank):
    """Measure a few neighboring clocks for each seed edge, then let the engine search."""
    import numpy as np

    route = seed['path']
    rows = []
    for a,b,d,t,v in zip(route, route[1:], seed['dep'], seed['tof'], impulses):
        rows.append((a,b,d,t,v))
        for step_d,step_t in ((-1/1024,0), (1/1024,0), (0,-1/1024), (0,1/1024)):
            start,flight = d+step_d,t+step_t
            if start < 0 or flight < udp.min_tof or start+flight > udp.max_time:
                continue
            v_new = float(udp.compute_transfer(a,b,start,flight))
            if 0 <= v_new <= udp.dv_threshold_exception:
                rows.append((a,b,start,flight,v_new))
    np.savez_compressed(bank, events=np.array(rows, dtype=float))
    print(f'Demo input: {len(rows)} measured events, including {len(rows)-len(impulses)} neighboring clocks.', flush=True)


def winning_search(args):
    name = args.instance
    directory, method = ALGORITHMS[name]
    if name == 'easy' and (args.tasks or args.workers):
        raise ValueError('Easy uses --states and --seconds. --tasks and --workers are for Medium.')
    if name == 'medium' and args.states:
        raise ValueError('Medium uses --tasks and --seconds. --states is for Easy.')
    banks = [p.resolve() for p in args.bank]
    atlas = args.atlas.resolve() if args.atlas else None
    if args.mode == 'demo' and (banks or atlas):
        raise ValueError('Demo measures its own small bank. Use optimize to supply a transfer bank or atlas.')
    if name == 'easy' and atlas:
        raise ValueError('Easy uses --bank NPZ files. --atlas is for Medium.')
    if atlas and banks:
        raise ValueError('Choose either --atlas or --bank inputs')
    if args.mode == 'optimize' and not (banks or atlas):
        flag = '--bank /path/to/events.npz' if name == 'easy' else '--atlas /path/to/atlas or --bank /path/to/events.npz'
        raise ValueError(f'{method} needs {flag}. See {DOCS} for generation commands, or run --mode demo.')
    if any(p.suffix.lower() != '.npz' for p in banks):
        raise ValueError('--bank expects an NPZ with an events array of [from, to, departure, flight time, delta-v]')
    require_files(banks + ([atlas/'profiles.bin', atlas/'witnesses.npy'] if atlas else []),
                  f'See {DOCS} for bank and atlas generation. A short demo needs neither.')
    require_program('g++', 'Install a C++17 compiler in WSL. Medium also needs OpenMP. '
                    'The historical Python search is available with --method local.')
    source, seed, payload = read_record_payload(name,args.solution)
    udp = load_evaluator(name)
    baseline, impulses = audit(udp,seed)
    if not baseline['strict_valid']:
        raise ValueError('The selected seed must pass strict validation')
    target = args.deadline if args.deadline is not None else baseline['fitness'][0] + 1e-10
    if target > udp.max_time:
        raise ValueError(f'--deadline exceeds the {name} instance horizon of {udp.max_time:g} days')
    out = output_directory(args)
    seed_path = out / 'seed.json'
    seed_path.write_bytes(payload)
    print(f'{args.mode.title()} | {name.title()} | {method}\nSeed: {source.resolve()}\nOutput: {out}', flush=True)
    if args.mode == 'demo':
        local_bank = out / 'demo-events.npz'
        measure_demo(udp,seed,impulses,local_bank)
        banks = [local_bank]
    bank_args = [item for p in banks for item in ('--bank',p)]
    search_out = out / 'search'
    if name == 'easy':
        limit = args.states or (60_000 if args.mode == 'demo' else 8_000_000)
        return script(f'{directory}/fragment_join.py', 'search', '--explicit-banks', '--reference',seed_path,
                      '--out',search_out,'--deadline',target,'--seconds',args.seconds,'--limit',limit,*bank_args)

    if atlas is None:
        atlas = out / 'atlas'
        status = script(f'{directory}/campaign.py','atlas','--explicit-inputs','--anchor',seed_path,'--out',atlas,
                        '--horizon',target,*bank_args)
        if status:
            return status
    tasks = args.tasks or (1 if args.mode == 'demo' else 4)
    return script(f'{directory}/campaign.py','search','--explicit-inputs','--reference',seed_path,
                  '--seed-record',seed_path,'--atlas',atlas,'--out',search_out,'--family','grid',
                  '--grid-step',16,'--jitter',0,'--deadline',target,'--tasks',tasks,
                  '--workers',args.workers or 1,'--seconds',args.seconds,'--seed',args.rng_seed)


def reproduction_inputs(name):
    if name == 'easy':
        home = Path.home() / 'kttsp-runs'
        manifest = ROOT / 'easy_independent/run-plane-final-strict/command.json'
        inputs = [home/'easy-breakthrough/easy-global-compact.npz', home/'easy-hybrid-90m-20261206-e82c7f/archived-events.npz',
                  manifest, ROOT/'easy_independent/run-joint-proximal/diagnostic-106.75266655.json']
        inputs.extend(ROOT/'easy_suffix_research'/file for file in
                      ('108.84770089476409.json', 'suffix_107_787689.json', 'suffix_108_7719.json'))
        if manifest.is_file():
            command = json.loads(manifest.read_text(encoding='utf-8'))
            for i,arg in enumerate(command):
                if arg == '--bank-dir':
                    folder = ROOT / command[i+1]
                    if not any(folder.glob('events-*.npz')):
                        inputs.append(folder/'events-*.npz')
        return inputs

    research = ROOT / 'medium_global_research'
    inputs = [ROOT/'records/medium/medium_strict_153.293932865065.json',
              ROOT/'medium_ordered_merge/partial-146-source.json']
    inputs.extend(research / file for file in ('anchor.json', 'forward_energy/candidate.json',
                  'reverse_energy/candidate.json', 'suffix_energy_candidate.json',
                  'energy_c1_64.jsonl', 'energy_c1_192.jsonl', 'energy_c2_192.jsonl',
                  'suffix_cross.jsonl', 'suffix_high.jsonl', 'suffix_low.jsonl'))
    inputs.extend(research/'prior_inputs'/file for file in ('anchor155.json', 'anchor153586.json', 'anchor153342.json',
                  'dense_c1.json', 'dense_c2.json', 'extra_c1.jsonl', 'extra_c2.jsonl', 'middle_partition.jsonl',
                  'normal_c1.jsonl', 'normal_c2.jsonl', 'phase_events.jsonl', 'plane25.jsonl'))
    return inputs


def reproduce(args):
    directory,_ = ALGORITHMS[args.instance]
    require_files(reproduction_inputs(args.instance),f'Restore the historical inputs listed in {DOCS}.')
    prefix = Path(sys.prefix)
    require_files([prefix/'include/keplerian_toolbox/lambert_problem.hpp',prefix/'lib/libkeplerian_toolbox.so'],
                  'Use the Linux PyKEP 2.6.4 Conda environment with the Keplerian Toolbox headers and library.')
    require_program('g++','Install a C++17 compiler with OpenMP.')
    bash = require_program('bash','Run the historical reproduction from WSL or Linux.')
    out = output_directory(args, create=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [bash,str(ROOT / directory / 'reproduce.sh'),str(out)]
    if args.seconds is not None:
        timeout = require_program('timeout','Install GNU coreutils to use a wall-clock reproduction limit.')
        command = [timeout,'--kill-after=5s',str(args.seconds)+'s',*command]
    print(f'Full historical reproduction | {args.instance.title()} | Output: {out}',flush=True)
    return subprocess.run(command,cwd=ROOT,env={**os.environ,'KTTSP_PYTHON':sys.executable}).returncode


def results(args, table=False):
    names = SPECS if args.instance == 'all' else (args.instance,)
    if table:
        print(f'{"Instance":<10} {"Targets":>7} {"Mission (days)":>16} {"Flight (days)":>16} {"Wait (days)":>16}')
    for name in names:
        path,sol,digest = read_record(name,args.solution)
        finish = sol['dep'][-1]+sol['tof'][-1]
        flight = math.fsum(sol['tof'])
        if table:
            print(f'{name.title():<10} {len(sol["path"]):>7} {finish:>16.9f} {flight:>16.9f} {finish-flight:>16.9f}')
        else:
            print(json.dumps({'instance':name,'record':str(path),'sha256':digest,'targets':len(sol['path']),
                              'transfers':len(sol['tof']),'finish_days':finish,'flight_days':flight,
                              'wait_days_including_initial_delay':finish-flight}))
    return 0


def visualize(args):
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('Install matplotlib using environment.yml to generate the figures.') from exc
    names = list(SPECS) if args.instance == 'all' else [args.instance]
    records = {name: read_record_payload(name,args.solution)[2] for name in names}
    load_evaluator(names[0])
    out = output_directory(args)
    inputs = out / 'input-solutions'
    inputs.mkdir()
    for name,payload in records.items():
        (inputs/f'{name}.json').write_bytes(payload)
    shared = ['--out',out,'--solutions',inputs,'--instances',*names]
    print(f'Generating figures from solution files in {out}',flush=True)
    status = script('plot_results.py',*shared)
    return status or script('plot_orbits.py',*shared)


def benchmark(_args):
    require_files([BENCHMARK],f'The archived benchmark is part of the project checkout. See {DOCS}.')
    print('Archived Easy/Medium research infrastructure benchmark. No benchmark was started.')
    print(json.dumps(json.loads(BENCHMARK.read_text(encoding='utf-8')),indent=2))
    return 0


def hard_search(args):
    """Run the documented final Hard joint-clock refinement from a strict seed."""
    if (args.bank or args.atlas or args.deadline or args.states or args.tasks
            or args.workers or args.method in ('local','advanced')):
        raise ValueError('Hard joint-clock search accepts --solution, --seconds and --out; no event bank is needed.')
    source, seed, payload = read_record_payload('hard', args.solution)
    report, _ = audit(load_evaluator('hard'), seed)
    if not report['strict_valid']:
        raise ValueError('The selected Hard seed must pass strict validation')
    out = output_directory(args)
    seed_path = out / 'seed.json'
    seed_path.write_bytes(payload)
    print(f'Hard | Joint-clock refinement | Seed: {source} | Output: {out}', flush=True)
    print('Experimental candidates are not adopted automatically. Strictly validate any improvement before replacing the packaged record.', flush=True)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
    return subprocess.run([sys.executable, '-B', '-u', '-m', 'hard_solver.repair',
                           '--joint-clock', '--seed', str(seed_path), '--directory', str(out/'search'),
                           '--seconds', str(args.seconds), '--label', 'launcher_joint_clock'],
                          cwd=ROOT, env=env).returncode


def open_saved_path(path):
    """Open a saved figure, unpacking an archived HTML visualization if needed."""
    path = path.resolve()
    if not path.exists() and path.name in {
            'easy_orbits_3d.html', 'medium_orbits_3d.html', 'hard_orbits_3d.html'}:
        archive = path.parent / 'orbits_3d.zip'
        if archive.is_file():
            with zipfile.ZipFile(archive) as bundle:
                path.write_bytes(bundle.read(path.name))
    if not path.exists():
        raise FileNotFoundError(f'Missing saved visualization: {path}')
    if os.name == 'nt':
        os.startfile(str(path))
    elif shutil.which('explorer.exe') and shutil.which('wslpath'):
        windows_path = subprocess.check_output(['wslpath','-w',str(path)], text=True).strip()
        subprocess.Popen(['explorer.exe', windows_path])
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', str(path)])
    elif shutil.which('xdg-open') and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        subprocess.Popen(['xdg-open', str(path)])
    else:
        print(f'Open this path manually: {path}')
    print(f'Saved visualization: {path}')


def visualization_menu():
    folder = ROOT.parent.parent / 'plots'
    options = {'1':folder/'easy_orbits_3d.html',
               '2':folder/'medium_orbits_3d.html',
               '3':folder/'hard_orbits_3d.html', '4':folder}
    while True:
        print("""
VISUALIZATIONS (saved files)
1. Easy - Interactive 3D
2. Medium - Interactive 3D
3. Hard - Interactive 3D
4. Open all result figures
0. Back to main menu
""")
        choice = input('Select an option: ').strip()
        if choice == '0':
            return
        if choice not in options:
            print('Choose a number from 0 to 4.')
            continue
        try:
            open_saved_path(options[choice])
        except OSError as exc:
            print(f'ERROR: {exc}', file=sys.stderr)


# The historical techniques are descriptive; only the named engine is run here.
PRESENTATION = {
    'easy': ('Timed Subset Composition', (
        'Orbital shell decomposition and geometric screening',
        'Beam search and time-dependent dynamic programming',
        'Bidirectional complementary subset search',
        'Continuous timing refinement',
    )),
    'medium': ('Joint Partition Grid', (
        'Orbital shell decomposition and beam search',
        'Forward and backward time envelopes',
        'Exact subset dynamic programming on sampled events',
        'Joint partition grid and continuous timing refinement',
    )),
    'hard': ('Joint Clock Refinement', (
        'Orbital shell and inclination grouping',
        'Phase-aware candidate selection',
        'Overlapping corridor beam search',
        'Regional route repair and joint clock refinement',
    )),
}


def present_demo(args):
    """Run the real bounded engine, then independently audit saved improvements.

    A short run does not reproduce the full historical optimization. The seed
    remains the fallback best; candidate scores and validation flags stored by
    a worker are never trusted as a substitute for an ESA replay.
    """
    name = args.instance
    engine, techniques = PRESENTATION[name]
    source, seed, payload = read_record_payload(name, args.solution)
    udp = load_evaluator(name)
    baseline, _ = audit(udp, seed)
    if not baseline['strict_valid']:
        raise ValueError('The selected seed must pass strict validation')
    out = output_directory(args, create=False)
    run_args = copy(args)
    run_args.out = out
    initial = baseline['fitness'][0]
    print('\n' + '=' * 68, flush=True)
    print(f'{name.upper()} INSTANCE | {len(seed["path"])} TARGETS', flush=True)
    print('Techniques used during project development:', flush=True)
    for technique in techniques:
        print(f'  - {technique}', flush=True)
    print(f'\nExecuting now: {engine}', flush=True)
    print(f'Initial strictly validated solution: {initial:.9f} days', flush=True)
    print(f'Initial exceptions: {baseline["exceptions"]}/{baseline["exception_budget"]}', flush=True)
    print(f'Soft search budget: {args.seconds:g} seconds', flush=True)
    if name in ('easy', 'medium'):
        print('Scope: small measured transfer bank around the current route.', flush=True)
    else:
        print('Scope: bounded timing refinement of the current Hard route.', flush=True)
    print('A better record is not guaranteed. Packaged solutions are read-only.', flush=True)
    print('-' * 68, flush=True)
    start = time.monotonic()
    status = (hard_search if name == 'hard' else winning_search)(run_args)
    engine_wall = time.monotonic() - start
    # Verify that the worker used the same seed that the introduction described.
    # Abort the summary if the source changed concurrently; do not misreport it.
    snapshot = out / 'seed.json'
    if not snapshot.is_file() or snapshot.read_bytes() != payload:
        print('ERROR: Run input snapshot is missing or changed; no comparison reported.', flush=True)
        return status or 1
    best = baseline
    best_path = snapshot
    schedules = checked = valid_better = rejected = audit_errors = 0
    seen = set()
    # Inspect only JSON files generated in this fresh run, never archived records.
    for candidate_path in sorted(out.rglob('*.json')):
        if candidate_path == snapshot or candidate_path.is_symlink():
            continue
        try:
            raw = json.loads(candidate_path.read_text(encoding='utf-8'))
            candidate = decode(raw, SPECS[name][0])
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, OverflowError):
            continue  # e.g. metadata, checkpoints, or incomplete routes
        key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).digest()
        if key in seen:
            continue
        seen.add(key)
        schedules += 1
        finish = candidate['dep'][-1] + candidate['tof'][-1]
        if finish >= initial - 1e-9:
            continue
        checked += 1
        try:
            report, _ = audit(udp, candidate)
        except (ValueError, RuntimeError, ArithmeticError, TypeError, IndexError):
            audit_errors += 1
            continue
        if not report['strict_valid']:
            rejected += 1
            continue
        if report['fitness'][0] < initial - 1e-9:
            valid_better += 1
            if report['fitness'][0] < best['fitness'][0]:
                best, best_path = report, candidate_path
    final = best['fitness'][0]
    reduction = (initial - final) / initial * 100 if initial else 0.0
    total_wall = time.monotonic() - start
    print('\n' + '=' * 68, flush=True)
    print(f'{name.upper()} | OPTIMIZATION SUMMARY', flush=True)
    for label, value in (
        ('Algorithm', engine),
        ('Initial mission duration', f'{initial:.9f} days'),
        ('Best strictly validated duration', f'{final:.9f} days'),
        ('Improvement', f'{reduction:.6f}%'),
        ('Unique saved schedules inspected', schedules),
        ('Faster saved schedules replayed', checked),
        ('Strictly valid improvements', valid_better),
        ('Rejected faster schedules', rejected),
        ('Candidate audit errors', audit_errors),
        ('Engine wall time (incl. setup)', f'{engine_wall:.3f} s'),
        ('Run + summary validation time', f'{total_wall:.3f} s'),
        ('Exceptions in best solution', f'{best["exceptions"]}/{best["exception_budget"]}'),
        ('Maximum delta-v', f'{best["max_dv_m_s"]:.9f} m/s'),
        ('Best solution strict validation', 'PASSED'),
        ('Engine exit status', status),
        ('Best solution file', best_path),
    ):
        print(f'{label:<35} : {value}', flush=True)
    if status:
        print('Engine exited with an error; summary covers available saved schedules only.', flush=True)
    elif valid_better:
        print('A strictly validated improvement was saved separately.', flush=True)
    else:
        print('No better strictly validated saved solution found; initial record retained.', flush=True)
    print('Search-state counts, when emitted by the engine, appear in its output above.', flush=True)
    summary = {
        'instance': name, 'algorithm': engine,
        'seed_sha256': hashlib.sha256(payload).hexdigest(),
        'initial_days': initial, 'best_days': final, 'improvement_percent': reduction,
        'unique_saved_schedules': schedules, 'faster_schedules_replayed': checked,
        'strict_improvements': valid_better, 'rejected_faster_schedules': rejected,
        'candidate_audit_errors': audit_errors, 'engine_exit_status': status,
        'engine_wall_seconds': engine_wall, 'run_and_summary_seconds': total_wall,
        'best_validation': best, 'best_file': str(best_path.relative_to(out)),
    }
    summary_path = out / 'presentation-summary.json'
    with summary_path.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Summary saved: {summary_path}', flush=True)
    print('=' * 68, flush=True)
    return status
