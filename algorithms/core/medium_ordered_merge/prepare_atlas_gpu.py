"""Generate the bounded private CUDA atlas job for Medium transfer calendars."""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np

from prepare_gpu import DEVICE_FUNCTIONS, ROOT
from main import load_evaluator


SCRIPT=r'''

def states(elements, times):
    axis,ecc,inc,node,peri,m0=(elements[...,j] for j in range(6))
    mean=(m0+np.sqrt(MU/axis**3)*times*DAY)%(2*np.pi)
    anomaly=mean.copy()
    for _ in range(5):
        anomaly-=(anomaly-ecc*np.sin(anomaly)-mean)/(1-ecc*np.cos(anomaly))
    p=np.stack((np.cos(node)*np.cos(peri)-np.sin(node)*np.sin(peri)*np.cos(inc),
                np.sin(node)*np.cos(peri)+np.cos(node)*np.sin(peri)*np.cos(inc),
                np.sin(peri)*np.sin(inc)),axis=-1)
    q=np.stack((-np.cos(node)*np.sin(peri)-np.sin(node)*np.cos(peri)*np.cos(inc),
                -np.sin(node)*np.sin(peri)+np.cos(node)*np.cos(peri)*np.cos(inc),
                np.cos(peri)*np.sin(inc)),axis=-1)
    c,s=np.cos(anomaly),np.sin(anomaly)
    eta=np.sqrt(1-ecc*ecc)
    speed=np.sqrt(MU/axis)/(1-ecc*c)
    r=(axis*(c-ecc))[...,None]*p+(axis*eta*s)[...,None]*q
    v=(-speed*s)[...,None]*p+(speed*eta*c)[...,None]*q
    return np.ascontiguousarray(np.concatenate((r,v),axis=-1))


@cuda.jit(fastmath=False)
def sample(departures,arrivals,queries,lags,chosen,dvs,attempts):
    out=cuda.blockIdx.x
    lane=cuda.threadIdx.x
    selected=cuda.shared.array(1,np.int32)
    costs=cuda.shared.array(128,np.float64)
    if out>=queries.shape[0]: return
    a,b,d,cap=queries[out]
    if lane==0:
        selected[0]=2147483647
        chosen[out]=-1
        attempts[out]=0
    cuda.syncthreads()
    for lo in range(0,len(lags),128):
        slot=lo+lane
        if slot<len(lags):
            q=lags[slot]
            if d+q<arrivals.shape[1]:
                dv,_,_,_=_transfer(departures[a,d],arrivals[b,d+q],(.01+q/TICKS)*DAY,20,cap)
                costs[lane]=dv
                if dv<=cap*.99997:
                    cuda.atomic.min(selected,0,slot)
        cuda.syncthreads()
        best=selected[0]
        if best!=2147483647:
            if slot==best:
                chosen[out]=lags[best]
                dvs[out]=costs[lane]
            if lane==0: attempts[out]=min(lo+128,len(lags))
            break
        if lane==0: attempts[out]=min(lo+128,len(lags))


def jobs():
    elements=np.array(ELEMENTS)
    axis,ecc,inc,node=elements[:,:4].T
    h=np.sqrt(MU*axis*(1-ecc**2))[:,None]*np.column_stack((np.sin(inc)*np.sin(node),-np.sin(inc)*np.cos(node),np.cos(inc)))
    limit=np.linalg.norm(h[:,None]-h[None,:],axis=2)/np.maximum.outer(axis*(1+ecc),axis*(1+ecc))
    high=axis>8e6
    physical_pair=(limit<=100)&(high[:,None]&high[None,:])&~np.eye(len(axis),dtype=bool)
    out=[]
    for i,j in np.argwhere(physical_pair):
        degree=np.clip(180*inc[i]/np.pi,0,180)
        ascent=10.+degree*.75
        epochs=set()
        for center,width in [(ascent,WINDOW),(148.-ascent,REVERSE_WINDOW)]:
            if width<=0: continue
            lo=max(0,int(np.floor((center-width)*TICKS)))
            hi=min(int(HORIZON*TICKS),int(np.ceil((center+width)*TICKS)))
            # Split absolute departure aliases by pair, preserving the fine duration lattice.
            offset=(29*int(i)+17*int(j))%DEPARTURE_STEP
            epochs.update(range(lo+((offset-lo)%DEPARTURE_STEP),hi,DEPARTURE_STEP))
        out.extend((int(i),int(j),d,100) for d in sorted(epochs))
    return np.asarray(out,dtype=np.int32),int(physical_pair.sum())


def worker(index,part,dep,arr,lags):
    cuda.select_device(index)
    st0,st1=cuda.to_device(dep),cuda.to_device(arr)
    glags=cuda.to_device(lags)
    out=[]
    checked=0
    started=perf_counter()
    batch=65536
    for lo in range(0,len(part),batch):
        group=part[lo:lo+batch]
        data=cuda.to_device(group)
        best=cuda.device_array(len(group),dtype=np.int32)
        dv=cuda.device_array(len(group),dtype=np.float64)
        attempts=cuda.device_array(len(group),dtype=np.int32)
        sample[len(group),128](st0,st1,data,glags,best,dv,attempts)
        cuda.synchronize()
        chosen=best.copy_to_host()
        value=dv.copy_to_host()
        valid=chosen>=0
        out.append(np.column_stack((group[valid,:2],group[valid,2]/TICKS,.01+chosen[valid]/TICKS,value[valid])))
        checked+=int(attempts.copy_to_host().sum(dtype=np.int64))
        if lo%(batch*8)==0:
            print('ATLAS',index,lo+len(group),'/',len(part),'slots',checked,'seconds',round(perf_counter()-started,1),flush=True)
    data=np.concatenate(out) if out else np.empty((0,5))
    name=cuda.get_current_device().name
    elapsed=perf_counter()-started
    np.savez_compressed(f'/kaggle/working/events-{index}.npz',events=data)
    return {'device':index,'model':name.decode() if isinstance(name,bytes) else name,
            'departure_slots':len(part),'nominal_rows':len(data),'duration_slots_launched':checked,'seconds':elapsed}


def main():
    parallel=min(2,len(cuda.gpus))
    if not parallel: raise RuntimeError('No GPU exposed')
    matrix=np.asarray(ELEMENTS,dtype=np.float64)
    queries,pairs=jobs()
    clock=np.arange(int(HORIZON*TICKS)+1,dtype=np.float64)/TICKS
    absolute=np.arange(0,129,dtype=np.int32)
    extended=np.arange(132,int((MAX_FLIGHT-.01)*TICKS)+1,4,dtype=np.int32)
    lags=np.concatenate((absolute,extended))
    dep=states(matrix[:,None,:],clock)
    arr=states(matrix[:,None,:],clock+.01)
    parts=np.array_split(queries,parallel)
    print('INSTANCE','directed pairs',pairs,'departure queries',len(queries),'duration grid points',len(lags),flush=True)
    started=perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures=[pool.submit(worker,index,part,dep,arr,lags) for index,part in enumerate(parts)]
        performance=[f.result() for f in futures]
    result={'pairs':pairs,'devices':performance,'wall_seconds':perf_counter()-started,
            'horizon':HORIZON,'flight_limit':MAX_FLIGHT,'departure_step':DEPARTURE_STEP/TICKS,
            'phase_window':WINDOW,'reverse_window':REVERSE_WINDOW}
    Path('/kaggle/working/atlas.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--owner',required=True)
    parser.add_argument('--window',type=float,default=18.)
    parser.add_argument('--reverse-window',type=float,default=8.)
    parser.add_argument('--departure-step',type=int,default=8)
    parser.add_argument('--max-flight',type=float,default=8.25)
    parser.add_argument('--horizon',type=float,default=155.)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    elements=load_evaluator('medium').tomato_orbital_parameters.tolist()
    source=(ROOT/'kttsp_lambert_easy_global.py').read_text(encoding='utf-8')
    functions={node.name:ast.get_source_segment(source,node) for node in ast.parse(source).body
               if isinstance(node,ast.FunctionDef) and node.name in DEVICE_FUNCTIONS}
    script='''from concurrent.futures import ThreadPoolExecutor
import json, math
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import cuda
MU = 4.9048695e12
DAY = 86400.
TICKS = 256
'''
    script+=f'ELEMENTS={elements!r}\nWINDOW={args.window!r}\nREVERSE_WINDOW={args.reverse_window!r}\n'
    script+=f'DEPARTURE_STEP={args.departure_step!r}\nMAX_FLIGHT={args.max_flight!r}\nHORIZON={args.horizon!r}\n'
    script+='\n\n'.join('@cuda.jit(device=True,fastmath=False)\n'+functions[name] for name in DEVICE_FUNCTIONS)
    (args.out/'atlas.py').write_text(script+SCRIPT,encoding='utf-8')
    metadata={'id':f'{args.owner}/medium-calendar-atlas-20261207','title':'Medium Calendar Atlas 20261207','code_file':'atlas.py',
              'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':False,
              'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    (args.out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (args.out.parent/'gpu-atlas-command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    print('PRIVATE ATLAS PACKAGE',args.out,'fields',len(elements),'only public elements and numerical source',flush=True)


if __name__=='__main__': main()
