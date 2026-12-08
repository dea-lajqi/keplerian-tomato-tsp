"""Generate branch-refined Easy transfer profiles using non-dominated clock windows."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'easy_independent')]
from main import load_evaluator, read_record
from clock_search import bank_groups, frontiers
from geometry import geometry
from kttsp_lambert_easy_global import _orbital_states

N=49
INCUMBENT=ROOT/'easy_suffix_research/108.84770089476409.json'
DIAGNOSTIC=ROOT/'easy_independent/run-joint-proximal/diagnostic-106.75266655.json'
BANKS=[Path.home()/'kttsp-runs/easy-breakthrough/easy-global-compact.npz',
       Path.home()/'kttsp-runs/easy-hybrid-90m-20261206-e82c7f/archived-events.npz']
ARC=np.dtype([('departure','<f8'),('arrival','<f8'),('witness','<u4'),('reserved','<u4')])


def write_baseline(args):
    groups=bank_groups(args.bank or BANKS,args.horizon,N)
    _,_,profiles=frontiers(groups,100,0,args.horizon,set())
    with args.out.open('xb') as f:
        for cap in (0,1):
            for a in range(N):
                for b in range(N):
                    found=profiles.get((cap,a,b))
                    if found is None:
                        f.write(bytes(4))
                        continue
                    starts,ends,_=found
                    data=np.zeros(len(starts),dtype=ARC)
                    data['departure'],data['arrival']=starts,ends
                    f.write(len(starts).to_bytes(4,'little'))
                    data.tofile(f)
    print('BASELINE',len(profiles),'profiles',sum(len(x[0]) for x in profiles.values()),flush=True)


def compile_native(out):
    env=Path(sys.prefix)
    header=(env/'include/keplerian_toolbox/lambert_problem.hpp').read_text()
    header=header.replace('#include <keplerian_toolbox/astro_constants.hpp>',
                           '#include <array>\n#include <ostream>\nnamespace kep_toolbox { using array3D=std::array<double,3>; }')
    header=header.replace('#include <keplerian_toolbox/serialization.hpp>','namespace boost::serialization { class access; }')
    header=header.replace('boost::math::constants::pi<double>() / 2','1.57079632679489661923')
    (out/'lambert_interface.hpp').write_text(header)
    exe=out/'window-calendar'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-I',out,'-I',env/'include',HERE/'window_calendar.cpp','-L',env/'lib',
                    f'-Wl,-rpath,{env / "lib"}','-lkeplerian_toolbox','-o',exe],check=True)
    return exe


def clocks(filenames):
    out=[]
    for path in filenames:
        _,route,_=read_record('easy',path)
        t=np.zeros(N)
        t[route['path']]=np.r_[0.,np.asarray(route['dep'])+route['tof']]
        out.append(t)
    return np.asarray(out)


def jobs(udp,args):
    element=udp.tomato_orbital_parameters
    axis,ecc,inc=element[:,:3].T
    floor,_=geometry(udp)
    if args.mode=='alternate':
        from shell_topologies import classify
        floor,_,_=classify(udp)
    low=axis<8e6
    t=args.ticks
    if args.mode=='windows':
        groups={}
        for path in args.windows:
            for a,b,cap,lo,hi in json.loads(path.read_text()):
                if floor[a,b]<=cap and hi-lo>.001:
                    groups.setdefault((a,b,cap),[]).append((lo,hi))
        for (a,b,cap),intervals in sorted(groups.items()):
            upper=-1.
            for lo,hi in sorted(intervals,key=lambda row:(row[0],-row[1])):
                if hi<=upper:
                    continue
                upper=hi
                first=max(0,math.ceil(lo*t))
                end=min(math.floor((hi-.001)*t),int(args.horizon*t)-1)
                if first<=end:
                    yield a,b,first,end,1,max(0,int((hi-lo-.001)*t)+1),cap
        return
    if args.mode=='special':
        references=[path for path in (INCUMBENT,DIAGNOSTIC) if path.is_file()]+args.anchor
        anchors=clocks(references or [ROOT.parent.parent/'solutions/easy.json'])
    step=args.stride
    for a,b in np.argwhere(floor<=(100 if args.mode=='normal' else 600)):
        a,b=int(a),int(b)
        if args.mode in ('reset','alternate'):
            if not (low[a] or low[b]):
                continue
            central=abs(inc[a if low[a] else b]-np.pi/2)<.32
            if low[a] and low[b]:
                if floor[a,b]>100:
                    continue
                cap,lag,stride=100,1.1,max(1,step//3)
                windows=[(42,73)] if central else [(0,4),(95,args.horizon)]
            else:
                cap,lag,stride=600,3.15,step
                windows=[(43,74)] if central else [(0,6),(94,args.horizon)]
            if args.mode=='alternate':
                windows=[(0,10),(89,args.horizon)] if central else [(32,87)]
        elif args.mode=='normal':
            cap=100
            windows=[(0,args.horizon)]
            lag=.9 if low[a] else 10.
            stride=max(2,step//2) if low[a] else step
        elif args.mode=='crossing':
            if low[a]==low[b] or abs(inc[a]-inc[b])>.41:
                continue
            cap,lag,stride=600,1.65,step
            g=inc[a] if low[a] else inc[b]
            windows=[(0,8),(47,81),(89,args.horizon)] if abs(g-np.pi/2)<.3 else [(0,8),(88,args.horizon)]
        else:
            if low[a] or low[b] or abs(inc[a]-inc[b])>1.05:
                continue
            if abs(inc[a]-inc[b])<.06:
                continue
            cap,lag,stride=600,6.3,step
            earliest,latest=min(anchors[:,a]),max(anchors[:,a])
            # One set follows measured full schedules and the second admits the
            # independently reversed sweep at a different absolute phase.
            mirror=args.horizon-latest
            windows=[(max(0,earliest-10),min(args.horizon,latest+6))]
            if args.reverse:
                extra=(max(0,mirror-12),min(args.horizon,args.horizon-earliest+7))
                left,right=windows[0]
                windows=[(min(left,extra[0]),max(right,extra[1]))] if extra[0]<=right and left<=extra[1] else [windows[0],extra]
        for lo,hi in windows:
            begin=max(0,math.ceil(lo*t))
            end=min(math.ceil(args.horizon*t),math.floor(hi*t))-1
            first=begin+(31*a+17*b+args.phase-begin)%stride
            last=end-(end-first)%stride
            if first<=last:
                yield a,b,first,last,stride,int((lag-.001)*t),cap


def scan(args):
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp=load_evaluator('easy')
    element=udp.tomato_orbital_parameters
    grid=math.ceil(args.horizon*args.ticks)+1
    times=np.arange(grid,dtype=float)/args.ticks
    state_path=args.out/'states.bin'
    with state_path.open('xb') as f:
        element.astype('<f8').tofile(f)
        for offset in (0.,.0010000001):
            states=_orbital_states(np,element[:,None,:],times+offset)
            for a,k in [(6,91),(24,grid//2),(13,grid-2)]:
                r,_=udp.tomatoes[a].eph(times[k]+offset)
                if np.linalg.norm(states[a,k,:3]-r)>1e-4:
                    raise ValueError('Ephemeris mismatch')
            states.astype('<f8',copy=False).tofile(f)
            del states
    work=list(jobs(udp,args))
    if not work:
        raise ValueError('No eligible clock windows')
    listing=args.out/'jobs.txt'
    listing.write_text(''.join(' '.join(map(str,job))+'\n' for job in work))
    print('JOBS',len(work),'mode',args.mode,'ticks',args.ticks,flush=True)
    native=compile_native(args.out)
    raw=args.out/'events.bin'
    command=[native,state_path,listing,raw,str(grid),str(args.workers),str(args.ticks)]
    if args.baseline:
        command.append(args.baseline)
    subprocess.run(command,check=True)
    state_path.unlink()
    rows=np.fromfile(raw,dtype='<f8').reshape(-1,5)
    rng=np.random.default_rng(62293)
    sampled=rows[rng.choice(len(rows),min(2200,len(rows)),replace=False)]
    error=max((abs(udp.compute_transfer(int(a),int(b),d,f)-v) for a,b,d,f,v in sampled),default=0.)
    if not np.isfinite(error) or error>2e-4:
        raise RuntimeError(f'Native sample disagrees with official PyKEP by {error}')
    np.savez_compressed(args.out/'events-window.npz',events=rows)
    print('REPLAY SAMPLE',len(sampled),'maximum absolute difference',error,'rows',len(rows),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='command',required=True)
    baseline=cmd.add_parser('baseline')
    baseline.add_argument('--bank',type=Path,action='append',default=[])
    native=cmd.add_parser('scan')
    native.add_argument('--mode',choices=('normal','crossing','special','windows','reset','alternate'),required=True)
    native.add_argument('--ticks',type=int,default=512)
    native.add_argument('--stride',type=int,default=9)
    native.add_argument('--phase',type=int,default=0)
    native.add_argument('--workers',type=int,default=8)
    native.add_argument('--baseline',type=Path)
    native.add_argument('--anchor',type=Path,action='append',default=[])
    native.add_argument('--windows',type=Path,action='append',default=[])
    native.add_argument('--reverse',action='store_true')
    for p in (baseline,native):
        p.add_argument('--out',type=Path,required=True)
        p.add_argument('--horizon',type=float,default=109.)
    args=parser.parse_args()
    (scan if args.command=='scan' else write_baseline)(args)


if __name__=='__main__':
    main()
