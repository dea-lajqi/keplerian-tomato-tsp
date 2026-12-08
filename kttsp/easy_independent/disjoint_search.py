"""Search an adaptive time-expanded Hamiltonian graph with separated correction windows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from clock_search import bank_groups, release
from geometry import geometry
from main import ROOT, audit, candidate_schedule, load_evaluator, read_record


REFERENCE = 108.84770103148668


def load_near_cap(path, margin, horizon, n):
    if path is None or margin == 0:
        return {}
    with np.load(path, allow_pickle=False) as source:
        rows = source['events']
    rows = rows[(rows[:,4]>100)&(rows[:,4]<=100+margin)&(rows[:,2]+rows[:,3]<=horizon+.5)]
    ids = rows[:,0].astype(np.int32)*n+rows[:,1].astype(np.int32)
    order = np.argsort(ids, kind='stable')
    codes, splits = np.unique(ids[order], return_index=True)
    print('NEAR CAP',len(rows),'pairs',len(codes),flush=True)
    return {divmod(int(key),n): rows[index,2:5] for key,index in zip(codes,np.split(order,splits[1:]))}


def append_reference(groups, file, udp):
    _, solution, _ = read_record('easy',file)
    report, dvs = audit(udp,solution)
    if not report['strict_valid']:
        raise ValueError('Invalid reference record')
    for a,b,d,t,v in zip(solution['path'],solution['path'][1:],solution['dep'],solution['tof'],dvs):
        extra = np.array([[d,t,v]])
        groups[a,b] = np.concatenate((groups[a,b],extra)) if (a,b) in groups else extra


def measured_clocks(groups, horizon):
    base = {}
    for pair, rows in groups.items():
        d,t,_ = rows.T
        clocks = d+t
        off_grid = (d*65536!=np.rint(d*65536)) | (t*65536!=np.rint(t*65536))
        for i in np.flatnonzero(off_grid):
            clocks[i] = release(float(d[i]),float(t[i]))
        keep = clocks<=horizon
        base[pair] = rows[keep], clocks[keep]
    return base


def profile(rows, starts, ends, horizon, reverse):
    keep = (starts>=0)&(ends<=horizon)&(ends>starts)
    starts,ends,rows = starts[keep],ends[keep],rows[keep]
    if reverse:
        starts,ends = horizon-ends,horizon-starts
    order = np.lexsort((ends,-starts))
    sorted_ends = ends[order]
    if not len(sorted_ends):
        return None
    keep = order[np.r_[True,sorted_ends[1:] < np.minimum.accumulate(sorted_ends[:-1])]][::-1]
    return starts[keep],ends[keep],rows[keep]


def padded(r, padding, one_sided):
    arrival = r[:,0]+r[:,1]
    earliest = np.maximum(.001,arrival-padding)
    if one_sided and padding:
        return (np.concatenate((r,r)),np.r_[np.minimum(r[:,0]+padding,arrival-.001),np.minimum(r[:,0],earliest-.001)],
                np.r_[arrival,earliest])
    return r,np.minimum(r[:,0]+padding,earliest-.001),earliest


def tables(base, near, minimum, horizon, margin, padding, reverse, blocked, banned, nominal_banned, one_sided):
    profiles = {}
    epoch_lists = [np.array([0.,horizon])]
    for (a,b), (rows, arrival) in base.items():
        normal = rows[:,2]<=100
        cost_near = np.concatenate((near.get((a,b),np.empty((0,3))),rows[(rows[:,2]>100)&(rows[:,2]<=100+margin)]))
        cost_near = cost_near[cost_near[:,2]<=100+margin]
        for mode in range(4):
            if mode&1 and (a,b) in banned:
                continue
            if not mode&1 and (a,b) in nominal_banned:
                continue
            if mode==0:
                r,finishes = rows[normal],arrival[normal]
                starts = r[:,0]
            elif mode==1:
                r,finishes = rows[~normal],arrival[~normal]
                starts = r[:,0]
            elif mode==2 and minimum[a,b]<=100:
                r = np.concatenate((rows[normal],cost_near)) if padding else cost_near
                r,starts,finishes = padded(r,padding,one_sided)
            elif mode==3 and padding:
                r = rows[~normal]
                r,starts,finishes = padded(r,padding,one_sided)
            else:
                continue
            if mode>=2 and (a,b) in blocked:
                eligible = np.ones(len(r),dtype=bool)
                for lo,hi in blocked[a,b]:
                    eligible &= (r[:,0]<lo)|(r[:,0]>hi)
                r,starts,finishes = r[eligible],starts[eligible],finishes[eligible]
            item = profile(r,starts,finishes,horizon,reverse)
            if item is not None:
                key = (mode,b,a) if reverse else (mode,a,b)
                profiles[key] = item
                epoch_lists.extend(item[:2])
    if not profiles:
        raise ValueError('Empty graph')
    return np.unique(np.concatenate(epoch_lists)),profiles


def pack(out, epochs, profiles, n, reverse):
    bank = out/'profiles.bin'
    clocks = out/'epochs.bin'
    witnesses = []
    offset = 0
    with bank.open('xb') as handle:
        for mode in range(4):
            for a in range(n):
                for b in range(n):
                    item = profiles.get((mode,a,b))
                    np.array([0 if item is None else len(item[0])],dtype='<u4').tofile(handle)
                    if item is None:
                        continue
                    starts,ends,data = item
                    ids = np.arange(offset,offset+len(data),dtype='<u4')
                    indices = np.column_stack((np.searchsorted(epochs,starts),np.searchsorted(epochs,ends),ids))
                    indices.astype('<u4').tofile(handle)
                    src,dst = (b,a) if reverse else (a,b)
                    witnesses.append(np.column_stack((np.full(len(data),src),np.full(len(data),dst),data,np.full(len(data),mode))))
                    offset += len(data)
    epochs.astype('<f8').tofile(clocks)
    return bank,clocks,np.concatenate(witnesses)


def report_line(text, data, reverse, epochs, horizon):
    _,clock,*chain = text.split()
    node_ids,witness_ids = zip(*(map(int,item.split(',')) for item in chain))
    rows = data[list(witness_ids[1:])]
    path = list(node_ids)
    if reverse:
        path.reverse()
        rows = rows[::-1]
    d,t = rows[:,2], rows[:,3]
    return {'relaxed_clock': float(horizon-epochs[int(clock)] if reverse else epochs[int(clock)]),
            'solution': {'path':path,'dep':d.tolist(),'tof':t.tolist()},
            'legs': rows[:,:5].tolist(),'modes': rows[:,-1].astype(int).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,action='append',required=True)
    parser.add_argument('--bank-dir',type=Path,action='append',default=[])
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--record',type=Path,action='append',default=[])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--deadline',type=float,default=REFERENCE)
    parser.add_argument('--incumbent',type=float,default=REFERENCE)
    parser.add_argument('--scenario',action='append',required=True,metavar='DV_MARGIN,CLOCK_PADDING,CORRECTIONS')
    parser.add_argument('--separation',type=int,default=3)
    parser.add_argument('--terminals',type=int,default=24)
    parser.add_argument('--states',type=int,default=7000000)
    parser.add_argument('--seconds',type=float,default=100.)
    parser.add_argument('--pruning',choices=('none','topology','duration','both'),default='both')
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--one-sided',action='store_true')
    parser.add_argument('--block-correction',action='append',default=[],metavar='FROM,TO,START,END')
    parser.add_argument('--polar-exception-ban',action='store_true',help='Forbid exceptional within-shell hops between two planes in the central outer corridor')
    parser.add_argument('--same-shell-exception',action='append',default=[],metavar='FROM,TO',
                        help='Restrict within-shell exceptional arcs to the listed directed pairs')
    parser.add_argument('--nominal-ban',action='append',default=[],metavar='FROM,TO')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    n = udp.n_tomatoes
    minimum,_ = geometry(udp)
    chunks = [file for directory in args.bank_dir for file in sorted(directory.glob('events-*.npz'))]
    groups = bank_groups(args.bank+chunks,args.deadline,n)
    for record in args.record:
        append_reference(groups,record,udp)
    base = measured_clocks(groups,args.deadline)
    del groups
    scenarios = [tuple(map(float,scenario.split(','))) for scenario in args.scenario]
    near = load_near_cap(args.raw,max(scenario[0] for scenario in scenarios),args.deadline,n)
    blocked = {}
    for line in args.block_correction:
        src,dst,lo,hi = map(float,line.split(','))
        blocked.setdefault((int(src),int(dst)),[]).append((lo,hi))
    banned = set()
    axis,_,inc,*_ = udp.tomato_orbital_parameters.T
    if args.polar_exception_ban:
        polar = np.flatnonzero((axis>1e7)&(np.rad2deg(inc)>=68)&(np.rad2deg(inc)<=122))
        banned = {(int(a),int(b)) for a in polar for b in polar}
    if args.same_shell_exception:
        allowed = {tuple(map(int,line.split(','))) for line in args.same_shell_exception}
        banned.update((a,b) for a,b in base if (axis[a]<1e7)==(axis[b]<1e7) and (a,b) not in allowed)
    nominal_banned = {tuple(map(int,line.split(','))) for line in args.nominal_ban}
    exe = args.out/'disjoint-search'
    subprocess.run(['g++','-O3','-std=c++17',Path(__file__).with_suffix('.cpp'),'-o',exe],check=True)
    best = args.incumbent
    pruning = ('none','topology','duration','both').index(args.pruning)
    for index,(margin,padding,corrections) in enumerate(scenarios):
        out = args.out/f'{index:02d}'
        out.mkdir()
        epochs,profiles = tables(base,near,minimum,args.deadline,margin,padding,args.reverse,blocked,banned,nominal_banned,args.one_sided)
        print('SCENARIO',index,'margin',margin,'padding',padding,'corrections',int(corrections),'profiles',len(profiles),'epochs',len(epochs),flush=True)
        bank,clocks,data = pack(out,epochs,profiles,n,args.reverse)
        with (out/'layers.log').open('x') as log:
            run = subprocess.run([exe,bank,clocks,str(len(epochs)),str(int(corrections)),str(args.separation),
                                  str(args.states),str(args.seconds),str(args.terminals),str(pruning)],
                                 stdout=subprocess.PIPE,stderr=log,text=True,check=True)
        bank.unlink()
        clocks.unlink()
        candidates = []
        for line in run.stdout.splitlines():
            item = report_line(line,data,args.reverse,epochs,args.deadline)
            real = candidate_schedule(item['solution'])
            if real is not None:
                report,_ = audit(udp,real)
                item['replay'] = report
                if report['strict_valid'] and report['fitness'][0]<best:
                    best = report['fitness'][0]
                    filename = out/f'{best:.14f}.json'
                    with filename.open('x') as handle:
                        json.dump(real,handle,indent=2)
                    verify = subprocess.run([sys.executable,'-B',str(ROOT/'main.py'),'--instance','easy','--mode','validate',
                                             '--require-strict','--solution',str(filename)],capture_output=True,text=True,check=True)
                    filename.with_suffix('.validation.json').write_text(verify.stdout)
                    print('IMPROVEMENT',best,filename,flush=True)
            candidates.append(item)
        (out/'candidates.json').write_text(json.dumps(candidates,indent=2)+'\n')
        for item in candidates[:4]:
            flexible = [(a,b,round(d,6),round(t,6),round(v,5),mode)
                        for (a,b,d,t,v),mode in zip(item['legs'],item['modes']) if mode>=2]
            print('CANDIDATE',index,item['relaxed_clock'],'flexible',flexible,flush=True)
        print((out/'layers.log').read_text().splitlines()[-1],flush=True)
    print('BEST',best,flush=True)


if __name__ == '__main__':
    main()
