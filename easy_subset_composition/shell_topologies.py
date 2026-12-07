"""Enumerate structural Easy shell orders with a necessary impulse graph."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from window_calendar import geometry,load_evaluator


def bits(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask-=bit


def classify(udp):
    lower,_=geometry(udp)
    a,e,i,node=udp.tomato_orbital_parameters[:,:4].T
    normal=np.column_stack((np.sin(i)*np.sin(node),-np.sin(i)*np.cos(node),np.cos(i)))
    h=np.sqrt(udp.tomatoes[0].mu_central_body*a*(1-e*e))[:,None]*normal
    floor=np.maximum(lower,np.linalg.norm(h[:,None]-h[None,:],axis=2)/np.maximum.outer(a*(1+e),a*(1+e)))
    groups=np.argmin(abs(i[:,None]-np.array([0,np.pi/2,np.pi])),axis=1)
    inner=tuple(tuple(map(int,np.flatnonzero((a<8e6)&(groups==k)))) for k in range(3))
    masks=tuple(tuple(sum(1<<v for v in np.flatnonzero(row<=cap).tolist()) for row in floor) for cap in (100,600))
    return floor,inner,masks


class CountLimit(Exception):
    pass


def screen(job):
    order,outer_start,outer_end,inner,masks,limit=job
    ordinary,possible=masks
    groups=tuple(inner[k] for k in order)
    targets=(1<<49)-1
    low=sum(1<<a for group in groups for a in group)
    group_mask=[sum(1<<a for a in group) for group in groups]
    n=0

    @lru_cache(maxsize=None)
    def search(mask,last,used,next_group):
        nonlocal n
        n+=1
        if n>limit:
            raise CountLimit
        remaining=targets^mask
        inside=bool(low&(1<<last))
        if not remaining:
            return () if inside!=outer_end else None
        left=3-next_group
        if inside and not outer_end and not left:
            return None
        needed=2*left+int(inside)-int(not outer_end)
        if used+needed>5 or not (possible[last]&remaining):
            return None
        active=remaining|(1<<last)
        missing=int(not ordinary[last]&remaining)
        for a in bits(remaining):
            if not possible[a]&active:
                return None
            missing+=max(0,2-(ordinary[a]&active).bit_count())
        if missing>1+2*(5-used):
            return None
        outer=remaining&~low&possible[last]
        options=[]
        for a in bits(outer):
            extra=int(not ordinary[last]&(1<<a))
            if used+extra<=5:
                options.append((a,extra,(possible[a]&remaining).bit_count()))
        if next_group<3 and not inside and used<5:
            if next_group!=2 or outer_end or remaining==group_mask[next_group]:
                for group in permutations(groups[next_group]):
                    if not (possible[last]&(1<<group[0])):
                        continue
                    follow=search(mask|group_mask[next_group],group[-1],used+1,next_group+1)
                    if follow is not None:
                        return group+follow
        for a,extra,_ in sorted(options,key=lambda x:(x[1],x[2],x[0])):
            follow=search(mask|(1<<a),a,used+extra,next_group)
            if follow is not None:
                return (a,)+follow
        return None

    path=None
    status='exhausted'
    try:
        if outer_start:
            starts=((1<<a,a,0,(a,)) for a in bits(targets^low))
        else:
            starts=((group_mask[0],group[-1],1,group) for group in permutations(groups[0]))
        for visited,last,g,head in starts:
            route=search(visited,last,0,g)
            if route is not None:
                path=head+route
                status='connected'
                break
    except CountLimit:
        status='state limit'
    return {'inner_order':[list(inner[k]) for k in order],'outer_start':outer_start,'outer_end':outer_end,
            'status':status,'states':n,'path':path}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--limit',type=int,default=180000)
    args=p.parse_args()
    floor,inner,masks=classify(load_evaluator('easy'))
    jobs=[(order,a,b,inner,masks,args.limit) for order in permutations(range(3))
          for a,b in [(False,False),(True,False),(False,True)]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result=list(pool.map(screen,jobs))
    stats={'angular_and_plane_normal_pairs':int((floor<=100).sum())//2,
           'angular_and_plane_eligible_pairs':int((floor<=600).sum())//2,'topologies':result}
    with args.out.open('x') as f:
        json.dump(stats,f,indent=2)
        f.write('\n')
    print('SHELL TOPOLOGIES',[(q['status'],q['states']) for q in result],flush=True)


if __name__=='__main__':
    main()
