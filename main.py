#!/usr/bin/env python3
"""Run, validate and reproduce Keplerian Tomato TSP project algorithms."""
from __future__ import annotations
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import random
import runpy
import sys
import time
from uuid import uuid4

# Keep the solver modules and evaluator data under algorithms/core.
PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT / "algorithms" / "core"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPECS = {
    'easy': (49, 'esa_evaluation/spoc-4-keplerian-tomato-traveling-salesperson-small-1782203910047.py', '../../solutions/easy.json'),
    'medium': (181, 'esa_evaluation/spoc-4-keplerian-tomato-traveling-salesperson-medium-1782203984713.py', '../../solutions/medium.json'),
    'hard': (1051, 'hard_solver/esa_large_original.py', '../../solutions/hard.json'),
}


def load_evaluator(name):
    try:
        import pykep
    except ModuleNotFoundError as e:
        raise RuntimeError('PyKEP 2.6.4 is required. Run conda env create -f environment.yml and conda activate kttsp.') from e
    if getattr(pykep, 'version', None) != '2.6.4':
        raise RuntimeError('Use the PyKEP 2.6.4 environment specified in environment.yml.')
    n, evaluator, _ = SPECS[name]
    # The unchanged evaluator loads the instance from a repository-relative path.
    cwd = Path.cwd()
    if cwd == ROOT:
        udp = runpy.run_path(str(ROOT / evaluator))['udp']
    else:
        os.chdir(ROOT)
        try:
            udp = runpy.run_path(str(ROOT / evaluator))['udp']
        finally:
            os.chdir(cwd)
    expected = ROOT / 'data/spoc4/kttsp/problems' / (name + '.kttsp')
    if udp.n_tomatoes != n or (ROOT / udp.file_path).resolve() != expected.resolve():
        raise ValueError('Wrong ESA instance loaded')
    return udp


def decode(raw, n):
    """Normalize both supported formats, checking any redundant fields."""
    if not isinstance(raw, dict):
        raise ValueError('Expected a solution JSON object')
    sol = raw.get('solution', raw.get('sol', raw))
    if not isinstance(sol, dict):
        raise ValueError('Expected a nested solution JSON object')
    path = sol.get('path', raw.get('path'))
    if not isinstance(path, list) or len(path) != n or any(type(x) is not int for x in path) or sorted(path) != list(range(n)):
        raise ValueError('Invalid zero-based permutation')
    if 'path' in raw and raw['path'] != path:
        raise ValueError('Inconsistent path fields')
    rows = raw.get('transfers', sol.get('transfers'))
    if rows is not None:
        if not isinstance(rows,list) or len(rows) != n-1 or any(not isinstance(r,list) or len(r) < 4 or r[:2] != path[i:i+2] for i,r in enumerate(rows)):
            raise ValueError('Transfer endpoints do not match path')
        dep, tof = [r[2] for r in rows], [r[3] for r in rows]
        if ('dep' in sol and sol['dep'] != dep) or ('tof' in sol and sol['tof'] != tof):
            raise ValueError('Inconsistent timing fields')
    else:
        dep, tof = sol.get('dep'), sol.get('tof')
    if not isinstance(dep,list) or not isinstance(tof,list) or len(dep) != n-1 or len(tof) != n-1:
        raise ValueError('Invalid timing vector lengths')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in dep+tof):
        raise ValueError('Nonfinite or nonnumeric time')
    return {'path': path, 'dep': list(map(float,dep)), 'tof': list(map(float,tof))}


def audit(udp, sol):
    p,d,t = sol['path'],sol['dep'],sol['tof']
    n = udp.n_tomatoes
    if len(p)!=n or len(d)!=n-1 or len(t)!=n-1 or any(type(v) is not int for v in p) or sorted(p)!=list(range(n)):
        raise ValueError('Invalid solution dimensions or permutation')
    if any(not math.isfinite(v) for v in d+t):
        raise ValueError('Nonfinite timing')
    if any(a<0 or b<udp.min_tof or a+b>udp.max_time for a,b in zip(d,t)):
        raise ValueError('Mission timing outside instance bounds')
    fit = list(map(float,udp.fitness(d+t+p)))
    dvs = [float(udp.compute_transfer(a,b,x,y)) for a,b,x,y in zip(p,p[1:],d,t)]
    if not all(math.isfinite(v) and v>=0 for v in dvs) or len(fit)!=5 or not all(math.isfinite(v) for v in fit):
        raise ValueError('Invalid evaluator output')
    waits = [d[i+1]-(d[i]+t[i]) for i in range(n-2)]
    exact = [Decimal(str(d[i+1]))-Decimal(str(d[i]))-Decimal(str(t[i])) for i in range(n-2)]
    extras = sum(v>udp.dv_threshold for v in dvs)
    cap = udp.dv_threshold_exception
    esa = (fit[1:4]==[0.,0.,0.] and fit[4]<=0 and abs(fit[0]-(d[-1]+t[-1]))<=1e-8)
    strict = esa and min(waits,default=0)>=0 and min(exact,default=0)>=0 and max(dvs)<=cap and extras<=udp.n_dv_exception
    return {'fitness':fit,'esa_valid':esa,'strict_valid':strict,'visited':n,
            'exceptions':extras,'exception_budget':udp.n_dv_exception,'max_dv_m_s':max(dvs),
            'negative_waits_float':sum(v<0 for v in waits),
            'negative_waits_decimal':sum(v<0 for v in exact),
            'max_overlap_seconds':max(0.,-min(waits,default=0.),-float(min(exact,default=0)))*86400,
            'exception_cap_excess_m_s':max(0.,max(dvs)-cap)}, dvs


def read_record_payload(name, file=None):
    file = Path(file) if file else ROOT / SPECS[name][2]
    raw = file.read_bytes()
    sol = decode(json.loads(raw), SPECS[name][0])
    return file, sol, raw


def read_record(name, file=None):
    file, sol, raw = read_record_payload(name,file)
    return file, sol, hashlib.sha256(raw).hexdigest()


def replay(name,file=None):
    file,sol,digest = read_record(name,file)
    udp = load_evaluator(name)
    result,_ = audit(udp,sol)
    print(json.dumps({'instance':name,'record':str(file),'sha256':digest,**result},indent=2),flush=True)
    return result


def candidate_schedule(sol):
    """Remove only tiny chronology roundoff from NEW candidate schedules."""
    p,d,t = sol['path'],list(sol['dep']),list(sol['tof'])
    for i in range(1,len(d)):
        end = d[i-1]+t[i-1]
        exact = Decimal(str(d[i-1]))+Decimal(str(t[i-1]))
        if d[i]<end or Decimal(str(d[i]))<exact:
            if max(end-d[i],float(exact-Decimal(str(d[i]))))>1e-9:
                return None
            d[i]=max(d[i],end)
            while Decimal(str(d[i]))<exact:
                d[i]=math.nextafter(d[i],math.inf)
    return {'path':list(p),'dep':d,'tof':t}


def search(args):
    name=args.instance
    file,sol,_=read_record(name,args.solution)
    udp=load_evaluator(name)
    seed,dvs=audit(udp,sol)
    if not seed['esa_valid']:
        raise ValueError('Seed rejected by ESA')
    print('SEED',name,seed['fitness'], 'strict',seed['strict_valid'],flush=True)
    out=Path(args.out) if args.out else ROOT/'runs'/(name+'-'+uuid4().hex[:12])
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); deadline=start+args.seconds
    best=seed['fitness'][0]; counts=Counter(); records=[]
    rng=random.Random(args.rng_seed)

    def publish(candidate):
        nonlocal best
        counts['candidate_callbacks']+=1
        if time.monotonic()>=deadline:
            return False
        candidate=candidate_schedule(candidate)
        if candidate is None or candidate['dep'][-1]+candidate['tof'][-1]>=best-1e-9:
            return False
        counts['replays']+=1
        try:
            result,measured=audit(load_evaluator(name),candidate)
        except ValueError:
            return False
        if not result['strict_valid'] or result['fitness'][0]>=best-1e-9:
            return False
        best=result['fitness'][0]
        p=candidate['path']
        rows=[[a,b,d,t,dv] for a,b,d,t,dv in zip(p,p[1:],candidate['dep'],candidate['tof'],measured)]
        target=out/f'{name}_{best:.12f}_{uuid4().hex[:12]}.json'
        payload={'solution':candidate,'path':p,'transfers':rows,'arrival_day':best,
                 'exceptions':result['exceptions'],'validation':result,
                 'provenance':{'method':'bounded_existing_joint_timing','seed':str(file)}}
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
        tmp.replace(target);records.append(str(target))
        print('RECORD',best,target,flush=True)
        return True

    if name=='easy':
        from focus_easy import refine_joint
        from pareto_easy import BudgetExpired
        rows=tuple((a,b,d,t,dv) for a,b,d,t,dv in zip(sol['path'],sol['path'][1:],sol['dep'],sol['tof'],dvs))
        def callback(legs):
            return publish({'path':sol['path'],'dep':[r[2] for r in legs],'tof':[r[3] for r in legs]})
        try:
            counts['attempts']+=1
            refine_joint(udp,rows,deadline,callback,0.05,rng,False)
        except BudgetExpired:
            pass
    else:
        from medium_coupled.run import solve, Paused
        try:
            counts['attempts']+=1
            solve(udp,sol,0,.20,0.,deadline,publish,counts)
        except Paused:
            pass
    print('DONE',json.dumps({'instance':name,'mode':args.mode,'best':best,'seed_score':seed['fitness'][0],
                             'elapsed_search_seconds':round(time.monotonic()-start,3),'counts':dict(counts),'records':records}),flush=True)
    return 0



def advanced_search(args):
    import subprocess

    if args.mode != "optimize":
        raise ValueError("Advanced search requires optimize mode")

    if args.out is None:
        raise ValueError("Advanced search requires --out")

    out = args.out.resolve()
    if out.exists():
        raise ValueError("Choose a new output path to preserve previous runs")

    seed = (args.solution or
            ROOT.parent.parent / "solutions" / f"{args.instance}.json").resolve()

    if not seed.is_file():
        raise ValueError(f"Missing seed: {seed}")

    if args.instance == "easy":
        if len(args.bank) != 1 or not args.bank[0].is_file():
            raise ValueError("Easy advanced search requires one valid --bank. See docs/LAUNCHER.md.")

        command = [
            sys.executable, "-B", "-u",
            str(ROOT / "easy_exact_global.py"),
            "--bank", str(args.bank[0].resolve()),
            "--seed", str(seed),
            "--out", str(out),
            "--seconds", str(args.seconds),
            "--sparse"
        ]

    elif args.instance == "medium":
        command = [
            sys.executable, "-B", "-u",
            str(ROOT / "medium_global_beam.py"),
            "--seed", str(seed),
            "--out", str(out),
            "--seconds", str(args.seconds),
            "--trial-seconds", str(args.seconds),
            "--random-seed", str(args.rng_seed)
        ]

    else:
        raise ValueError("Hard remains read-only")

    return subprocess.run(command, cwd=ROOT).returncode


def terminal_menu():
    menu = """
KEPLERIAN TOMATO TSP
ESA SpOC-4 Challenge
Dea Lajqi — Design and Analysis of Algorithms

1. Display final results
2. Validate solutions
3. Run Easy algorithm
4. Run Medium algorithm
5. Run Hard algorithm
6. View visualizations
0. Exit
"""

    def instance(options):
        choice = input(f'Instance ({", ".join(options)}) [{options[0]}]: ').strip().lower() or options[0]
        if choice not in options:
            raise ValueError(f'Choose one of: {", ".join(options)}')
        return choice

    while True:
        try:
            print(menu)
            choice = input('Select an option: ').strip()
            if choice in ('0', '8'):  # 8 is the former exit shortcut.
                return 0
            if choice == '1':
                from project_launcher import results
                results(argparse.Namespace(instance='all',solution=None),table=True)
                continue
            elif choice == '2':
                command = ['--mode','validate','--instance',instance(['all',*SPECS]),'--require-strict']
            elif choice in ('3','4','5'):
                name = {'3':'easy','4':'medium','5':'hard'}[choice]
                budget = '20' if name == 'hard' else '5'
                command = ['--mode','demo','--instance',name,'--seconds',budget]
            elif choice == '6':
                from project_launcher import visualization_menu
                visualization_menu()
                continue
            else:
                print('Choose a number from 0 to 6.')
                continue
            main(command)
        except (EOFError,KeyboardInterrupt):
            print()
            return 0
        except (OSError,ValueError,RuntimeError) as e:
            print(f'ERROR: {e}', file=sys.stderr)
        except SystemExit:
            continue


def main(argv=None):
    if argv is None and len(sys.argv)==1 and sys.stdin.isatty() and sys.stdout.isatty():
        return terminal_menu()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',choices=['all',*SPECS],default='all')
    parser.add_argument('--mode',choices=['validate','demo','optimize','reproduce','results','visualize','benchmark'],default='validate')
    parser.add_argument('--solution',type=Path,help='Override the packaged record for one instance')
    parser.add_argument('--seconds',type=float,help='Soft search budget (default 20), or wall-clock limit for reproduce')
    parser.add_argument('--out',type=Path,help='New directory for run artifacts or generated figures')
    parser.add_argument('--rng-seed',type=int,default=42)
    parser.add_argument('--require-strict',action='store_true',help='Return failure for any strict deviation during validation')
    parser.add_argument('--method',choices=['local','advanced','winning'],
                        help='Winning algorithms, or historical local and advanced searches')
    parser.add_argument('--bank',type=Path,action='append',default=[],help='Measured transfer events (.npz). Repeat for multiple winning-method banks.')
    parser.add_argument('--atlas',type=Path,help='Medium atlas directory containing profiles.bin and witnesses.npy')
    parser.add_argument('--deadline',type=float,help='Optional mission deadline in days for the winning search')
    parser.add_argument('--states','--state-limit',type=int,help='Easy timed subset label-update budget per direction')
    parser.add_argument('--tasks',type=int,help='Medium partition grid task budget')
    parser.add_argument('--workers',type=int,help='Medium partition grid worker count (default 1)')
    args=parser.parse_args(argv)
    if args.instance=='all' and args.solution:
        parser.error('--solution requires one instance')
    if args.mode in ('demo','optimize','reproduce') and args.instance == 'all':
        parser.error('Choose one instance for search or reproduction.')
    if args.mode == 'reproduce' and args.instance == 'hard':
        parser.error('Hard historical reproduction is documented in hard_solver/README.md.')
    for flag, value in (('--seconds',args.seconds),('--deadline',args.deadline)):
        if value is not None and (not math.isfinite(value) or value<=0):
            parser.error(f'{flag} must be positive and finite')
    for flag, value in (('--states',args.states),('--tasks',args.tasks),('--workers',args.workers)):
        if value is not None and value<=0:
            parser.error(f'{flag} must be positive')
    if args.mode=='reproduce' and (args.solution or args.bank or args.atlas or args.method or args.deadline or args.states or args.tasks or args.workers):
        parser.error('Historical reproduction uses its saved inputs and parameters. Choose --out and optionally --seconds.')
    if args.mode!='validate':
        try:
            import project_launcher
            if args.mode in ('demo','optimize'):
                args.seconds=args.seconds or 20
                if args.instance == 'hard':
                    if args.mode == 'demo':
                        return project_launcher.present_demo(args)
                    return project_launcher.hard_search(args)
                method = args.method or ('winning' if args.mode=='demo' or args.bank or args.atlas else 'local')
                if method=='winning':
                    if args.mode == 'demo':
                        return project_launcher.present_demo(args)
                    return project_launcher.winning_search(args)
                if args.atlas or args.deadline or args.states or args.tasks or args.workers:
                    raise ValueError('Atlas, mission deadline, state, task and worker options require --method winning')
                if method=='advanced':
                    return advanced_search(args)
                return search(args)
            return {'results':project_launcher.results,'visualize':project_launcher.visualize,
                    'benchmark':project_launcher.benchmark,'reproduce':project_launcher.reproduce}[args.mode](args)
        except (ImportError,OSError,ValueError,RuntimeError,KeyError,TypeError) as e:
            print(f'ERROR: {type(e).__name__}: {e}',file=sys.stderr);return 1
    failed=False
    for name in SPECS if args.instance=='all' else [args.instance]:
        try:
            r=replay(name,args.solution)
            failed |= not r['esa_valid'] or (args.require_strict and not r['strict_valid'])
        except (ImportError,OSError,ValueError,RuntimeError,KeyError,TypeError) as e:
            print(f'ERROR {name}: {type(e).__name__}: {e}',file=sys.stderr);failed=True
    return int(failed)


if __name__=='__main__':
    raise SystemExit(main())
