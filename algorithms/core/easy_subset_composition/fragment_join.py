"""Exact timed complements with contiguous inner triples and measured clocks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from window_calendar import ROOT,HERE,N,INCUMBENT,DIAGNOSTIC,BANKS,load_evaluator,read_record,bank_groups,geometry
from disjoint_search import measured_clocks,tables,pack
from main import audit,candidate_schedule

HISTORICAL=ROOT/'easy_independent/run-plane-final-strict/command.json'


def historical_banks():
    command=json.loads(HISTORICAL.read_text())
    return [path for i,arg in enumerate(command) if arg=='--bank-dir'
            for path in sorted((ROOT/command[i+1]).glob('events-*.npz'))]


def analyze(args):
    udp=load_evaluator('easy')
    lower,period=geometry(udp)
    axis=udp.tomato_orbital_parameters[:,0]
    inner=axis<8e6
    g=np.argmin(abs(udp.tomato_orbital_parameters[:,2,None]-np.array([0,np.pi/2,np.pi])),axis=1)
    same=(g[:,None]==g[None,:])
    low_group=[np.flatnonzero(inner&(g==k)).tolist() for k in range(3)]
    normal=lower<=100
    extra=lower<=600
    outer=np.flatnonzero(~inner)
    graph=normal[np.ix_(outer,outer)]

    def components(remaining):
        result=[]
        while remaining:
            queue={min(remaining)}
            block=set()
            while queue:
                u=queue.pop()
                block.add(u)
                queue.update((set(np.flatnonzero(graph[u]))&remaining)-block)
            result.append(sorted(int(outer[k]) for k in block))
            remaining-=block
        return result

    articulations={}
    for k,a in enumerate(outer):
        parts=components(set(range(len(outer)))-{k})
        if len(parts)>1:
            articulations[int(a)]=parts
    _,inc,_=read_record('easy',INCUMBENT)
    _,diag,_=read_record('easy',DIAGNOSTIC)
    def record(s):
        valid,dvs=audit(udp,s)
        times=np.r_[0,np.asarray(s['dep'])+s['tof']]
        waits=np.asarray(s['dep'])-times[:-1]
        return {**valid,'flight_days':sum(s['tof']),'wait_days':float(waits.sum()),
                'special':[{'pair':s['path'][i:i+2],'delta_v':float(dvs[i]),'departure':s['dep'][i],
                            'arrival':float(times[i+1])} for i in range(N-1) if dvs[i]>100],
                'largest_waits':[(s['path'][i:i+2],float(waits[i])) for i in np.argsort(-waits)[:8]]}
    result={'inner_groups':low_group,'outer_count':len(outer),'normal_undirected_pairs':int(normal.sum()/2),
            'eligible_600_undirected_pairs':int(extra.sum()/2),'min_shell_crossing_m_s':float(lower[inner[:,None]!=inner].min()),
            'min_between_inner_groups_m_s':float(lower[(inner[:,None]&inner)&~same].min()),
            'outer_degree':[int(graph.sum(axis=1).min()),float(np.median(graph.sum(axis=1))),int(graph.sum(axis=1).max())],
            'articulation_components':articulations,'outer_short_degree_nodes':outer[graph.sum(axis=1)==2].tolist(),
            'inner_period_days':[float(period[inner].min()),float(period[inner].max())],
            'outer_period_days':[float(period[~inner].min()),float(period[~inner].max())],
            'constraints':{'min_tof':udp.min_tof,'horizon':udp.max_time,'revolutions':udp.max_revs},
            'incumbent':record(inc),'six_exception_diagnostic':record(diag)}
    with args.out.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print('GEOMETRY',len(articulations),'outer articulations',result['outer_degree'],
          'incumbent flight and wait',result['incumbent']['flight_days'],result['incumbent']['wait_days'],flush=True)


def geometry_file(udp,path):
    floor,_=geometry(udp)
    low=udp.tomato_orbital_parameters[:,0]<8e6
    group=np.argmin(abs(udp.tomato_orbital_parameters[:,2,None]-np.array([0,np.pi/2,np.pi])),axis=1)
    triples=[sum(1<<int(v) for v in np.flatnonzero(low&(group==g))) for g in range(3)]
    if any(t.bit_count()!=3 for t in triples):
        raise RuntimeError('The exact contraction assumes three disjoint triples')
    if any(floor[a,b]<=600 for a in np.flatnonzero(low) for b in np.flatnonzero(low) if group[a]!=group[b]):
        raise RuntimeError('An adjacent inner-to-inner transition breaks the contraction')
    if floor[np.ix_(low,~low)].min()<=100:
        raise RuntimeError('A sampled shell crossing cannot be counted as ordinary')
    edges=[sum(1<<int(v) for v in np.flatnonzero(row<=cap)) for cap in (100,600) for row in floor]
    np.array(edges+triples,dtype='<u8').tofile(path)


def nominate(args):
    if args.explicit_banks and not args.bank:
        raise ValueError('Explicit bank search requires at least one --bank')
    udp=load_evaluator('easy')
    reference_file=args.reference or (ROOT.parent.parent/'solutions/easy.json' if args.explicit_banks else INCUMBENT)
    _,reference,_=read_record('easy',reference_file)
    reference_audit,_=audit(udp,reference)
    if not reference_audit['strict_valid']:
        raise ValueError('The search reference must pass strict validation')
    benchmark=reference_audit['fitness'][0]
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    engine=args.out/'fragment-join'
    subprocess.run(['g++','-O3','-std=c++17',HERE/'fragment_join.cpp','-o',engine],check=True)
    shape=args.out/'geometry.bin'
    geometry_file(udp,shape)
    paths=[*args.bank] if args.explicit_banks else [*BANKS,*([] if args.base_only else historical_banks()),*args.bank]
    groups=bank_groups(paths,max(args.deadline),N)
    sources=[reference_file,*args.anchor] if args.explicit_banks else [reference_file,DIAGNOSTIC,*args.anchor]
    records=[(source,read_record('easy',source)[1]) for source in sources]
    records.extend((source,json.loads(source.read_text())) for source in args.partial)
    for source,record in records:
        admitted=0
        for a,b,d,t in zip(record['path'],record['path'][1:],record['dep'],record['tof']):
            if d<0 or t<udp.min_tof:
                continue
            cost=udp.compute_transfer(a,b,d,t)
            if 0<=cost<=600:
                row=np.asarray([[d,t,cost]])
                groups[a,b]=np.concatenate((groups[a,b],row)) if (a,b) in groups else row
                admitted+=1
        print('ANCHOR',source,admitted,'real transfers',flush=True)
    results=[]
    best=benchmark
    for k,deadline in enumerate(args.deadline):
        work=args.out/f'{k:02d}'
        work.mkdir()
        begin=time.monotonic()
        base=measured_clocks(groups,deadline)
        floor,_=geometry(udp)
        epochs,profiles=tables(base,{},floor,deadline,0.,0.,False,{},set(),set(),False)
        bank,time_file,witness=pack(work,epochs,profiles,N,False)
        del base,profiles
        with (work/'engine.log').open('x') as log:
            result=subprocess.run([engine,bank,time_file,shape,str(args.split),str(args.width),str(args.limit),
                                   str(args.seconds),str(args.draft_gap)],
                                  text=True,stdout=subprocess.PIPE,stderr=log,check=True)
        (work/'output.txt').write_text(result.stdout)
        opts=[]
        windows=[]
        drafts=[]
        for line in result.stdout.splitlines():
            kind,*fields=line.split()
            if kind=='WINDOW':
                a,b,extra,lo,hi=map(int,fields)
                windows.append([a,b,100 if extra==0 else 600,float(epochs[lo]),float(epochs[hi])])
                continue
            if kind=='DRAFT':
                score,*ids=fields
                rows=witness[list(map(int,ids))]
                path=[int(rows[0,0]),*rows[:,1].astype(int).tolist()]
                drafts.append({'path':path,'legs':rows[:,:5].tolist(),'clock_deficit_days':float(score)})
                continue
            rows=witness[list(map(int,fields))]
            path=[int(rows[0,0]),*rows[:,1].astype(int).tolist()]
            candidate=candidate_schedule({'path':path,'dep':rows[:,2].tolist(),'tof':rows[:,3].tolist()})
            if candidate is None:
                continue
            replay,_=audit(udp,candidate)
            opts.append({'solution':candidate,'strict':replay})
            if replay['strict_valid'] and replay['fitness'][0]<benchmark:
                score=replay['fitness'][0]
                encoded=(json.dumps(candidate,indent=2)+'\n').encode()
                name=work/f'{score:.13f}-{hashlib.sha256(encoded).hexdigest()[:10]}.json'
                if not name.exists():
                    name.write_bytes(encoded)
                    proof=subprocess.run([sys.executable,'-B',ROOT/'main.py','--instance','easy','--mode','validate',
                                          '--require-strict','--solution',name],text=True,capture_output=True,check=True)
                    name.with_suffix('.validation.json').write_text(proof.stdout)
                if score<best:
                    best=score
                    print('STRICT IMPROVEMENT',best,name,flush=True)
        (work/'candidates.json').write_text(json.dumps(opts,indent=2)+'\n')
        (work/'windows.json').write_text(json.dumps(windows,indent=2)+'\n')
        (work/'drafts.json').write_text(json.dumps(drafts,indent=2)+'\n')
        results.append({'deadline':deadline,'best':best,'engine':(work/'engine.log').read_text().strip(),
                        'candidates':len(opts),'windows':len(windows),'drafts':len(drafts),'seconds':time.monotonic()-begin})
        print('DEADLINE',results[-1],flush=True)
        if best<101.653:
            break
    (args.out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    geometry_command=sub.add_parser('geometry')
    search=sub.add_parser('search')
    for command in (geometry_command,search):
        command.add_argument('--out',type=Path,required=True)
    search.add_argument('--deadline',type=float,action='append',required=True)
    search.add_argument('--bank',type=Path,action='append',default=[])
    search.add_argument('--anchor',type=Path,action='append',default=[])
    search.add_argument('--partial',type=Path,action='append',default=[])
    search.add_argument('--split',type=int,default=24)
    search.add_argument('--width',type=int,default=4)
    search.add_argument('--limit',type=int,default=8_000_000)
    search.add_argument('--seconds',type=float,default=120)
    search.add_argument('--draft-gap',type=float,default=0.)
    search.add_argument('--base-only',action='store_true')
    search.add_argument('--explicit-banks',action='store_true',help='Use only --bank files and the supplied reference and anchors')
    search.add_argument('--reference',type=Path,help='Strict solution to use as the baseline')
    args=parser.parse_args()
    (analyze if args.command=='geometry' else nominate)(args)


if __name__=='__main__':
    main()
