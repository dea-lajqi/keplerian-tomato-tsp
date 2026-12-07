"""Independently join saved conditional suffixes to a complete prefix witness."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from window_calendar import ROOT,INCUMBENT,load_evaluator,read_record
from main import audit,candidate_schedule


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--suffix',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    udp=load_evaluator('easy')
    _,prefix,_=read_record('easy',args.prefix)
    _,prior,_=read_record('easy',INCUMBENT)
    original=set(zip(prior['path'],prior['path'][1:]))
    results=[]
    for path in args.suffix:
        suffix=json.loads(path.read_text())
        gate=suffix['path'][0]
        cut=prefix['path'].index(gate)
        route=prefix['path'][:cut]+suffix['path']
        if len(route)!=49 or len(set(route))!=49:
            raise ValueError('Prefix and suffix do not cover complementary sets')
        d=prefix['dep'][:cut]+suffix['dep']
        f=prefix['tof'][:cut]+suffix['tof']
        assembled={'path':route,'dep':d,'tof':f}
        raw,_=audit(udp,assembled)
        normalized=candidate_schedule(assembled)
        new=normalized if normalized is not None else assembled
        decision,impulse=audit(udp,new)
        rows=[list(x) for x in zip(route,route[1:],d,f,impulse)]
        departures=np.r_[0.,np.array(d[:-1])+f[:-1]]
        entry=departures[cut]
        result={'suffix':str(path),'entry_target':gate,'prefix_arrival':float(entry),
                'suffix_departure':d[cut],'changed_directed_transfers':48-len(original&set(zip(route,route[1:]))),
                'raw_audit':raw,'maximum_departure_adjustment_days':max(abs(x-y) for x,y in zip(d,new['dep'])),
                'official_audit':decision,'exceptions':[{'pair':route[i:i+2],'dv':v} for i,v in enumerate(impulse) if v>100],
                'legs':rows}
        results.append(result)
        print('JOIN',path.name,'ready',entry,'departure',d[cut],decision,flush=True)
        if decision['strict_valid'] and decision['fitness'][0]<108.84770089476409:
            data=(json.dumps(new,indent=2)+'\n').encode()
            score=decision['fitness'][0]
            out=args.out/f'{score:.13f}-{hashlib.sha256(data).hexdigest()[:10]}.json'
            out.write_bytes(data)
            proof=subprocess.run([sys.executable,'-B',ROOT/'main.py','--instance','easy','--mode','validate',
                                  '--require-strict','--solution',out],text=True,capture_output=True,check=True)
            out.with_suffix('.validation.json').write_text(proof.stdout)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
