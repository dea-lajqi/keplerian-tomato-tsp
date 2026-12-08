"""Separate flight time from synchronization loss on a fixed strict Easy order."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from window_calendar import INCUMBENT,N,geometry,load_evaluator,read_record
from main import audit


def arc_profiles(path,edges,epochs):
    raw=np.memmap(path.with_name('profiles.bin'),mode='r',dtype=np.uint8)
    offset=0
    result={}
    for cap in range(4):
        for a in range(N):
            for b in range(N):
                size=struct.unpack_from('<I',raw,offset)[0]
                offset+=4
                if (a,b,cap) in edges:
                    rows=np.ndarray((size,3),dtype='<u4',buffer=raw,offset=offset)
                    result[a,b,cap]=epochs[rows[:,:2]]
                offset+=12*size
    if offset!=len(raw):
        raise ValueError('Invalid profile length')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--record',type=Path,default=INCUMBENT)
    p.add_argument('--max-legs',type=int,default=12)
    args=p.parse_args()
    udp=load_evaluator('easy')
    _,record,_=read_record('easy',args.record)
    proof,impulse=audit(udp,record)
    floor,_=geometry(udp)
    path=record['path']
    if not proof['strict_valid']:
        raise ValueError('A strict record is required')
    mandatory=[int(floor[a,b]>100) for a,b in zip(path,path[1:])]
    if sum(mandatory)!=udp.n_dv_exception:
        raise ValueError('The blocking calculation requires a geometrically fixed exception allocation')
    keys=[(a,b,e) for a,b,e in zip(path,path[1:],mandatory)]
    epochs=np.fromfile(args.run/'epochs.bin',dtype='<f8')
    profiles=arc_profiles(args.run/'epochs.bin',set(keys),epochs)
    data=[profiles[key] for key in keys]
    d=np.asarray(record['dep'])
    arriving=d+record['tof']
    rows=[]
    span=np.full((N,N),np.nan)
    for i in range(N-1):
        start,release=data[i].T
        for j in range(i,min(N-1,i+args.max_legs)):
            if j>i:
                clocks=data[j]
                idx=np.searchsorted(clocks[:,0],release)
                valid=idx<len(clocks)
                start=start[valid]
                release=clocks[idx[valid],1]
            if len(start)==0:
                raise ValueError('A block on the strict route is missing in the bank')
            k=int(np.argmin(release-start))
            span[i,j+1]=release[k]-start[k]
            rows.append({'legs':[i,j],'start_target':path[i],'end_target':path[j+1],
                         'witness_departure':float(start[k]),'witness_arrival':float(release[k]),
                         'best_window_span':float(span[i,j+1]),'actual_span':float(arriving[j]-d[i]),
                         'excess_span':float(arriving[j]-d[i]-span[i,j+1])})
    longest=np.zeros(N)
    parents=np.zeros(N,dtype=int)
    for j in range(1,N):
        starts=np.arange(max(0,j-args.max_legs),j)
        k=int(np.argmax(longest[starts]+span[starts,j]))
        parents[j]=starts[k]
        longest[j]=longest[starts[k]]+span[starts[k],j]
    blocks=[]
    j=N-1
    while j:
        i=int(parents[j])
        blocks.append([i,j,float(span[i,j])])
        j=i
    ordered=sorted(rows,key=lambda row:-row['excess_span'])
    data={'record':str(args.record),'independent_leg_sum':float(np.trace(span[:,1:])),
          'partition_relaxation':float(longest[-1]),'blocks':blocks[::-1],
          'actual_days':proof['fitness'][0],'largest_losses':ordered[:30],'sampled_intervals':len(rows),
          'mandatory_exception_pairs':[key[:2] for key in keys if key[2]],'windows':rows}
    with args.out.open('x') as f:
        json.dump(data,f,indent=2)
        f.write('\n')
    print('PHASE PRESSURE',data['independent_leg_sum'],data['partition_relaxation'],data['actual_days'],flush=True)


if __name__=='__main__':
    main()
