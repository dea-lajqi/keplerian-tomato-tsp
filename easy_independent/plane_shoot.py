"""Nominate Easy transfers by transfer-plane orientation and conic momentum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from clock_search import bank_groups, release
from geometry import geometry
from easy_compact_global_bank import verified_frontier
from lift_windows import fast_cost
from main import load_evaluator


def build(out):
    env = Path(sys.prefix)
    source = env/'include/keplerian_toolbox/lambert_problem.hpp'
    header = source.read_text()
    # The installed library exposes std::array<double,3> in its ABI. The
    # surrounding headers also include Boost facilities unused by this kernel.
    header = header.replace('#include <keplerian_toolbox/astro_constants.hpp>',
                            '#include <array>\n#include <ostream>\nnamespace kep_toolbox { using array3D = std::array<double,3>; }')
    header = header.replace('#include <keplerian_toolbox/serialization.hpp>',
                            'namespace boost::serialization { class access; }')
    header = header.replace('boost::math::constants::pi<double>() / 2', '1.57079632679489661923')
    (out/'lambert_interface.hpp').write_text(header)
    exe = out/'plane-shoot'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-I',out,'-I',env/'include',
                    Path(__file__).with_suffix('.cpp'),'-L',env/'lib',f'-Wl,-rpath,{env / "lib"}',
                    '-lkeplerian_toolbox','-o',exe],check=True)
    return exe


def lower_bounds(udp):
    floor,period = geometry(udp)
    axis,ecc,inc,node = udp.tomato_orbital_parameters[:,:4].T
    mu = udp.tomatoes[0].mu_central_body
    normal = np.column_stack((np.sin(inc)*np.sin(node),-np.sin(inc)*np.cos(node),np.cos(inc)))
    h = np.sqrt(mu*axis*(1-ecc*ecc))[:,None]*normal
    momentum = np.linalg.norm(h[:,None]-h[None,:],axis=2)/np.maximum.outer(axis*(1+ecc),axis*(1+ecc))
    speeds = np.sqrt(mu*(1+ecc)/(axis*(1-ecc)))
    speed = np.maximum.outer(speeds,speeds)
    energy = np.abs(np.subtract.outer(-mu/(2*axis),-mu/(2*axis)))
    energy = 2*energy/(np.sqrt(speed*speed+2*energy)+speed)
    return np.maximum(floor,np.maximum(momentum,energy)),period


def write_profiles(file,groups):
    count = 0
    with file.open('xb') as stream:
        for cap in (100,600):
            for a in range(49):
                for b in range(49):
                    rows = groups.get((a,b))
                    if rows is None:
                        np.array([0],dtype='<u4').tofile(stream)
                        continue
                    d,t,_ = rows[rows[:,2]<=cap].T
                    end = d+t
                    non_binary = (d*65536!=np.rint(d*65536)) | (t*65536!=np.rint(t*65536))
                    for i in np.flatnonzero(non_binary):
                        end[i] = release(float(d[i]),float(t[i]))
                    order = np.lexsort((end,-d))
                    if len(order):
                        sorted_end = end[order]
                        order = order[np.r_[True,sorted_end[1:]<np.minimum.accumulate(sorted_end[:-1])]][::-1]
                    np.array([len(order)],dtype='<u4').tofile(stream)
                    np.column_stack((d[order],end[order])).astype('<f8').tofile(stream)
                    count += len(order)
    return count


def init_replay():
    global PYKEP_COST
    PYKEP_COST = fast_cost(load_evaluator('easy'))


def replay(job):
    part,levels = job

    def evaluate(a,b,d,t):
        return PYKEP_COST(int(a),int(b),float(d),float(t))

    return verified_frontier(part,evaluate,guard=.002,caps=levels)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mode',choices=('normal','exception','cross-shell','same-shell'),default='normal')
    parser.add_argument('--pair',action='append',default=[])
    parser.add_argument('--steps',type=int,default=44)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--replay-workers',type=int,default=5)
    parser.add_argument('--replay-raw',type=Path)
    parser.add_argument('--begin',type=float,default=0.)
    parser.add_argument('--deadline',type=float,default=108.84770089476409)
    parser.add_argument('--min-flight',type=float,default=.001)
    parser.add_argument('--max-flight',type=float)
    parser.add_argument('--cap-margin',type=float)
    parser.add_argument('--chart',choices=('geodesic','polar','both'),default='geodesic')
    parser.add_argument('--dominance-bank',type=Path,action='append',default=[])
    parser.add_argument('--dominance-dir',type=Path,action='append',default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    lower,period = lower_bounds(udp)
    cap = 100 if args.mode=='normal' else 600
    pairs = {tuple(map(int,item.split(','))) for item in args.pair}
    if not pairs:
        for a,b in np.argwhere(lower<=cap+1e-7):
            crossing = (period[a]<1)!=(period[b]<1)
            if (args.mode=='cross-shell' and not crossing) or (args.mode=='same-shell' and crossing):
                continue
            pairs.add((int(a),int(b)))
    longest = args.max_flight or args.deadline
    margin = args.cap_margin if args.cap_margin is not None else (4. if cap==100 else 5.)
    if not pairs or args.steps<2 or not 0<=args.begin<args.deadline or not .001<=args.min_flight<longest or margin<0:
        parser.error('Invalid scan domain')
    jobs = args.out/'jobs.txt'
    chart = ('geodesic','polar','both').index(args.chart)
    jobs.write_text(''.join(f'{a} {b} {cap} {args.steps} {args.begin} {args.deadline} {args.min_flight} {longest} {margin} {int(lower[a,b]<=100)} {chart}\n'
                            for a,b in sorted(pairs)))
    raw = args.replay_raw
    if raw is None:
        exe = build(args.out)
        raw = args.out/'nominees.bin'
        profile = args.out/'measured-profiles.bin'
        shards = [file for folder in args.dominance_dir for file in sorted(folder.glob('events-*.npz'))]
        known = bank_groups(args.dominance_bank+shards,args.deadline,49)
        print('MEASURED CLOCKS',write_profiles(profile,known),flush=True)
        del known
        print('SCAN','pairs',len(pairs),'cap',cap,'steps',args.steps,'flight range',[args.min_flight,longest],flush=True)
        subprocess.run([exe,udp.file_path,jobs,raw,profile],check=True,env=dict(os.environ,OMP_NUM_THREADS=str(args.workers)))
    else:
        print('RAW REPLAY',raw,flush=True)
    rows = np.fromfile(raw,dtype='<f8').reshape(-1,5)
    if not np.isfinite(rows).all():
        raise RuntimeError('Invalid native event')
    rng = np.random.default_rng(66825)
    check = rows[rng.choice(len(rows),size=min(500,len(rows)),replace=False)]
    error = max((abs(udp.compute_transfer(int(a),int(b),float(d),float(t))-v) for a,b,d,t,v in check),default=0.)
    print('NATIVE CHECK',len(check),'max difference m/s',error,flush=True)
    if error>.003 or not math.isfinite(error):
        raise RuntimeError('Native branch evaluator failed replay sample')
    levels = (100.,100.6,101.5,104.) if cap==100 else (100.,600.)
    order = np.lexsort((rows[:,1],rows[:,0]))
    rows = rows[order]
    pair_codes = rows[:,0]*49+rows[:,1]
    parts = np.split(rows,np.flatnonzero(pair_codes[1:]!=pair_codes[:-1])+1)
    with ProcessPoolExecutor(args.replay_workers,initializer=init_replay) as pool:
        verified = list(pool.map(replay,((part,levels) for part in parts if len(part))))
    events = np.concatenate(verified) if verified else np.empty((0,5))
    np.savez_compressed(args.out/'events-shoot.npz',events=events)
    print('REPLAY',len(events),'normal',int(np.count_nonzero(events[:,4]<=100)),
          'long',int(np.count_nonzero(events[:,3]>12.015625)),'pairs',len(verified),flush=True)


if __name__=='__main__':
    main()
