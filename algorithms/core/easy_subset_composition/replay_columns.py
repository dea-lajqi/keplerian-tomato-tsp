"""Replace candidate column costs with direct official PyKEP measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from window_calendar import load_evaluator


def init():
    global UDP
    UDP=load_evaluator('easy')


def replay(row):
    a,b,d,t,reported=row
    actual=float(UDP.compute_transfer(int(a),int(b),float(d),float(t)))
    return [int(a),int(b),float(d),float(t),actual,float(reported)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=7)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    data=[]
    for file in args.input:
        if file.suffix=='.bin':
            data.append(np.fromfile(file,dtype='<f8').reshape(-1,5))
        else:
            with np.load(file,allow_pickle=False) as bank:
                data.append(bank['events'])
    rows=np.concatenate(data,axis=0)
    before=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        revised=np.asarray(list(pool.map(replay,rows,chunksize=70)),dtype=float).reshape(-1,6)
    valid=np.isfinite(revised[:,4])&(revised[:,4]<=600.)&(revised[:,4]>=0.)
    good=revised[valid,:5]
    change=(revised[:,4]>100)!=(revised[:,5]>100)
    deviations=np.abs(revised[:,4]-revised[:,5])
    mismatches=np.flatnonzero((deviations>2e-4)|change|~valid)
    info={'rows':len(rows),'strict_arc_rows':len(good),'nominal_class_changes':int(change.sum()),
          'disagreements':len(mismatches),'maximum_cost_difference_m_s':float(deviations.max()) if len(rows) else 0.,
          'elapsed_seconds':time.monotonic()-before,'inputs':list(map(str,args.input))}
    np.savez_compressed(args.out/'events-replayed.npz',events=good)
    np.save(args.out/'discrepancies.npy',revised[mismatches],allow_pickle=False)
    (args.out/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info),flush=True)


if __name__=='__main__':
    main()
