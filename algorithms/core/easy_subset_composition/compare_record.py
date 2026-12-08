"""Compare strict Easy tours and locate their measured transfer witnesses."""
import argparse
import json
from pathlib import Path

import numpy as np

from window_calendar import INCUMBENT,load_evaluator,read_record
from main import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,action='append',default=[])
    args=p.parse_args()
    udp=load_evaluator('easy')
    _,old,_=read_record('easy',INCUMBENT)
    _,new,_=read_record('easy',args.record)
    decision,impulse=audit(udp,new)
    if not decision['strict_valid']:
        raise ValueError('Expected a strict complete result')
    oldedges=set(zip(old['path'],old['path'][1:]))
    original={b:d+t for b,d,t in zip(old['path'][1:],old['dep'],old['tof'])}
    sources={}
    for file in args.bank:
        with np.load(file,allow_pickle=False) as bank:
            sources[str(file)]=bank['events']
    legs=[]
    for i,(a,b,d,t,dv) in enumerate(zip(new['path'],new['path'][1:],new['dep'],new['tof'],impulse)):
        witnesses=[]
        for name,events in sources.items():
            selected=events[(events[:,0]==a)&(events[:,1]==b)]
            if len(selected) and np.any((abs(selected[:,2]-d)<1e-10)&(abs(selected[:,3]-t)<1e-10)):
                witnesses.append(name)
        legs.append({'leg':i,'pair':[a,b],'delta_v':dv,'departure':d,'arrival':d+t,
                     'original_arrival_at_target':original.get(b),'new_directed_pair':(a,b) not in oldedges,
                     'measured_input_matches':witnesses})
    info={'record':str(args.record),'validation':decision,'reference_days':old['dep'][-1]+old['tof'][-1],
          'changed_directed_pairs':sum(leg['new_directed_pair'] for leg in legs),
          'target_19':next(row for row in legs if row['pair'][1]==19),'legs':legs}
    with args.out.open('x') as f:
        json.dump(info,f,indent=2)
        f.write('\n')
    print('CHANGED DIRECTED PAIRS',info['changed_directed_pairs'], 'TARGET 19',info['target_19'],flush=True)


if __name__=='__main__':
    main()
