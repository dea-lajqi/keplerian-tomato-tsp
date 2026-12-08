"""Prepare one private Easy CUDA scan with bounded, targeted phase windows."""
import argparse
import ast
import json
from pathlib import Path
import re

import numpy as np

from window_calendar import ROOT, load_evaluator, geometry


def assignment(path,name):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Could not find {name} in {path}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--owner',required=True)
    p.add_argument('--windows',type=Path,action='append',default=[])
    args=p.parse_args()
    udp=load_evaluator('easy')
    floor,_=geometry(udp)
    high=udp.tomato_orbital_parameters[:,0]>8e6
    n=len(high)
    degree=(floor<=100).sum(axis=1)
    sheets={}
    if args.windows:
        for path in args.windows:
            for a,b,cap,start,end in json.loads(path.read_text()):
                key=(a,b,cap)
                sheets.setdefault(key,[]).append((max(0.,start-.10),min(109.,end+.08)))
    else:
        # Complement the CPU departure aliases at graph separators and the
        # degree-two vertices of the outer chain in both sweep directions.
        for a,b in np.argwhere((floor<=100)&high[:,None]&high[None,:]):
            if min(degree[a],degree[b])<=2:
                sheets[int(a),int(b),100]=[(0.,109.)]
    assignments=[]
    for (a,b,cap),windows in sorted(sheets.items()):
        for lo,hi in sorted(windows):
            if hi>lo and 0<=a<n and 0<=b<n:
                assignments.append((a,b,cap,lo,hi))
    if not assignments:
        raise ValueError('No calendar queries nominated')
    original=ROOT/'medium_ordered_merge'
    template=assignment(original/'prepare_atlas_gpu.py','SCRIPT')
    names=assignment(original/'prepare_gpu.py','DEVICE_FUNCTIONS')
    template=re.sub(r'(?<![\d.])\.01(?!\d)','MINIMUM',template)
    template=template[:template.index('def jobs():')]+'''def jobs():
    events=set()
    for a,b,cap,begin,end in WINDOWS:
        lo,hi=int(begin*TICKS),int(end*TICKS)
        stride=19
        phase=(31*a+25*b+1)%stride
        for i in range(lo+(phase-lo)%stride,hi,stride):
            events.add((a,b,i,cap))
    return np.asarray(sorted(events),dtype=np.int32),len({(a,b,c) for a,b,c,_,_ in WINDOWS})


'''+template[template.index('def worker('):]
    template=template.replace("'nominal_rows'","'event_rows'")
    copied=(ROOT/'kttsp_lambert_easy_global.py').read_text(encoding='utf-8')
    definitions={node.name:ast.get_source_segment(copied,node) for node in ast.parse(copied).body
                 if isinstance(node,ast.FunctionDef) and node.name in names}
    intro='''from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import json, math
import numpy as np
from numba import cuda
MU = 4.9048695e12
DAY = 86400.
TICKS = 1024
MINIMUM = .0010000001
WINDOW = 0.
REVERSE_WINDOW = 0.
DEPARTURE_STEP = 19
HORIZON = 109.
MAX_FLIGHT = 12.75
'''
    intro+=f'ELEMENTS={udp.tomato_orbital_parameters.tolist()!r}\nWINDOWS={assignments!r}\n'
    code='\n\n'.join('@cuda.jit(device=True,fastmath=False)\n'+definitions[name] for name in names)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'atlas.py').write_text(intro+code+template,encoding='utf-8')
    metadata={'id':f'{args.owner}/easy-window-calendar-20261207','title':'Easy Window Calendar 20261207',
              'code_file':'atlas.py','language':'python','kernel_type':'script','is_private':True,
              'enable_gpu':True,'enable_internet':False,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    (args.out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('PRIVATE CUDA WORKLOAD',len(assignments),'windows',len(sheets),'pair-cap profiles',flush=True)


if __name__=='__main__':
    main()
