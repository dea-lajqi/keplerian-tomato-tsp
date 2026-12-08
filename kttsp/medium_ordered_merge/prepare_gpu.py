"""Build a private Kaggle Lambert benchmark from public Medium ephemerides."""
import argparse
import ast
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pykep as pk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from main import load_evaluator


DEVICE_FUNCTIONS = ('_time_of_flight','_derivatives','_root','_impulses','_sense','_transfer')


BENCHMARK = r'''

@cuda.jit
def evaluate(states, flights, result, branch, repeat):
    i = cuda.grid(1)
    if i < len(result):
        j = (i+repeat*13) % len(flights)
        result[i], branch[i,0], branch[i,1], _ = _transfer(states[j,0],states[j,1],flights[j],20,math.inf)


def device_case(device, samples, repeat=10):
    cuda.select_device(device)
    states,times = samples['states'],samples['seconds']
    target = samples['expected']
    expected_branch = samples['branches']
    st = cuda.to_device(states)
    ti = cuda.to_device(times)
    check = cuda.device_array(len(times),dtype=np.float64)
    cb = cuda.device_array((len(times),2),dtype=np.int32)
    evaluate[(len(times)+127)//128,128](st,ti,check,cb,0)
    cuda.synchronize()
    value = check.copy_to_host()
    branches = cb.copy_to_host()
    good = np.isfinite(value)&np.isfinite(target)
    mismatch = sum(int(np.count_nonzero(good & (abs(target-cap)>.02) & ((value<=cap)!=(target<=cap))))
                   for cap in (100.,600.))
    max_error = float(np.max(abs(value[good]-target[good]))) if np.any(good) else None
    size = 256*1024
    output = cuda.device_array(size,dtype=np.float64)
    counts = cuda.device_array((size,2),dtype=np.int32)
    evaluate[(size+127)//128,128](st,ti,output,counts,0)
    cuda.synchronize()
    start=perf_counter()
    for j in range(repeat):
        evaluate[(size+127)//128,128](st,ti,output,counts,j)
    cuda.synchronize()
    elapsed=perf_counter()-start
    model = cuda.get_current_device().name
    if isinstance(model,bytes): model=model.decode()
    return {'id':device,'model':model,'sample_count':len(times),'finite_count':int(good.sum()),
            'max_error_m_s':max_error,'outside_guard_mismatches':mismatch,
            'branch_count_mismatches':int(np.count_nonzero(np.any(branches!=expected_branch,axis=1))),
            'evaluations':size*repeat,'seconds':elapsed,'evaluations_per_second':size*repeat/elapsed}


def main():
    samples=np.load(BytesIO(base64.b64decode(PAYLOAD)))
    inventory=len(cuda.gpus)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=max(1,inventory)) as pool:
        result=list(pool.map(lambda i:device_case(i,samples),range(inventory)))
    details={'visible_devices':inventory,'devices':result,'wall_including_compile_seconds':perf_counter()-start}
    print(json.dumps(details,indent=2),flush=True)
    Path('/kaggle/working/benchmark.json').write_text(json.dumps(details,indent=2)+'\n')


if __name__=='__main__':
    main()
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--owner',required=True)
    parser.add_argument('--slug',default='medium-lambert-benchmark-20261207')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    udp=load_evaluator('medium')
    elements=udp.tomato_orbital_parameters
    rng=np.random.default_rng(621607)
    states=[]
    seconds=[]
    costs=[]
    counts=[]
    for k in range(960):
        a=int(rng.integers(181))
        group=np.flatnonzero((elements[:,0]<8e6)==(elements[a,0]<8e6))
        if k%5==0:
            group=np.flatnonzero((elements[:,0]<8e6)!=(elements[a,0]<8e6))
        b=int(rng.choice(group[group!=a]))
        if k%4==0:
            d,t=float(rng.uniform(0,148)),float(rng.uniform(.0101,.6))
        elif k%4==1:
            d,t=float(rng.uniform(0,148)),float(rng.uniform(.6,4))
        elif k%4==2:
            d,t=float(rng.uniform(0,148)),float(rng.uniform(4,9))
        else:
            d,t=float(rng.uniform(0,148)),float(rng.uniform(9,22))
        left=udp.tomatoes[a].eph(d)
        right=udp.tomatoes[b].eph(d+t)
        count=[len(pk.lambert_problem(left[0],right[0],t*pk.DAY2SEC,udp.tomatoes[0].mu_central_body,mode,20).get_v1()) for mode in (False,True)]
        states.append([(*left[0],*left[1]),(*right[0],*right[1])])
        seconds.append(t*pk.DAY2SEC)
        costs.append(udp.compute_transfer(a,b,d,t))
        counts.append(count)
    blob=BytesIO()
    np.savez_compressed(blob,states=states,seconds=seconds,expected=costs,branches=counts)
    encoded=base64.b64encode(blob.getvalue()).decode('ascii')
    original=(ROOT/'kttsp_lambert_easy_global.py').read_text(encoding='utf-8')
    functions={node.name:ast.get_source_segment(original,node) for node in ast.parse(original).body
               if isinstance(node,ast.FunctionDef) and node.name in DEVICE_FUNCTIONS}
    script='''import base64, json, math
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import cuda
MU = 4.9048695e12
'''
    script+=f'PAYLOAD = {encoded!r}\n'
    script+='\n\n'.join('@cuda.jit(device=True,fastmath=False)\n'+functions[name] for name in DEVICE_FUNCTIONS)
    (args.out/'benchmark.py').write_text(script+BENCHMARK,encoding='utf-8')
    metadata={'id':f'{args.owner}/{args.slug}','title':'Medium Lambert Benchmark 20261207','code_file':'benchmark.py',
              'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':False,
              'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    (args.out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('INPUT','deterministic public-instance endpoint states',len(states),'private',metadata['is_private'],flush=True)


if __name__=='__main__':
    main()
