"""Fill phase-profile gaps in the early dense shells with native PyKEP."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from prepare_gpu import ROOT
from main import load_evaluator
from kttsp_lambert_easy_global import _orbital_states


def compile_native(out):
    env=Path(sys.prefix)
    header=(env/'include/keplerian_toolbox/lambert_problem.hpp').read_text()
    header=header.replace('#include <keplerian_toolbox/astro_constants.hpp>',
                          '#include <array>\n#include <ostream>\nnamespace kep_toolbox { using array3D=std::array<double,3>; }')
    header=header.replace('#include <keplerian_toolbox/serialization.hpp>',
                          'namespace boost::serialization { class access; }')
    header=header.replace('boost::math::constants::pi<double>() / 2','1.57079632679489661923')
    (out/'lambert_interface.hpp').write_text(header)
    exe=out/'native-calendar'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-I',out,'-I',env/'include',
                    Path(__file__).with_suffix('.cpp'),'-L',env/'lib',f'-Wl,-rpath,{env / "lib"}',
                    '-lkeplerian_toolbox','-o',exe],check=True)
    return exe


def orbital_groups(udp):
    axis,ecc,inc,node=udp.tomato_orbital_parameters[:,:4].T
    low=axis<8e6
    group=np.argmin(abs(inc[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    h=np.sqrt(udp.tomatoes[0].mu_central_body*axis*(1-ecc*ecc))[:,None]*np.column_stack((
        np.sin(inc)*np.sin(node),-np.sin(inc)*np.cos(node),np.cos(inc)))
    floor=np.linalg.norm(h[:,None]-h[None,:],axis=2)/np.maximum.outer(axis*(1+ecc),axis*(1+ecc))
    np.fill_diagonal(floor,np.inf)
    return low,group,inc,floor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--region',choices=('early','polar','terminal','high','high-special','gateways',
                                            'reverse-high','reverse-special','reverse-terminal'),default='early')
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--phase',type=int,default=0)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--ticks',type=int,choices=(256,512,1024),default=256)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp=load_evaluator('medium')
    low,group,inc,lower=orbital_groups(udp)
    intervals={'early':(0.,33.),'polar':(48.,99.),'terminal':(114.,158.),'high':(0.,155.),
               'high-special':(5.,152.),'gateways':(0.,150.5),'reverse-high':(0.,164.),
               'reverse-special':(5.,163.),'reverse-terminal':(113.,165.)}
    begin,end=intervals[args.region]
    # Absolute release windows are nominations. The terminal and polar cases
    # use the same physics with different clock ranges and shell groups.
    groups=(0,2) if args.region=='early' else (1,) if args.region=='polar' else (0,) if args.region=='reverse-terminal' else (2,)
    ticks=args.ticks
    max_tick=math.ceil(end*ticks)+1
    times=np.arange(max_tick,dtype=float)/ticks
    elem=udp.tomato_orbital_parameters
    blob=args.out/'states.bin'
    with blob.open('xb') as stream:
        for offset in (0.,.0100000001):
            st=_orbital_states(np,elem[:,None,:],times+offset)
            for node,tick in [(10,101),(167,max_tick//2),(90,max_tick-2)]:
                expected=udp.tomatoes[node].eph(times[tick]+offset)[0]
                if np.linalg.norm(st[node,tick,:3]-expected)>1e-4:
                    raise RuntimeError('Ephemeris propagation check failed')
            st.astype('<f8',copy=False).tofile(stream)
            del st
    jobs=[]
    angular_limit=.45 if args.region!='polar' else .38
    for a,b in np.argwhere(lower<=600):
        if args.region=='gateways':
            if group[a]!=group[b] or (not low[a] and not low[b]):
                continue
            g=group[a]
            window=[(0.,5.5),(56.,77.),(137.25,150.25)][g]
            if low[a]!=low[b]:
                if abs(inc[a]-inc[b])>.31 or (g==0 and not low[a]) or (g==2 and low[a]):
                    continue
                cap,span,stride=600,1.6,2
            else:
                if lower[a,b]>100:
                    continue
                cap,span,stride=100,.76,2
                window=[(0.,4.),(61.,72.),(141.,150.25)][g]
            first=int(window[0]*ticks)+(a*31+b*17+args.phase)%stride
            last=int(window[1]*ticks)-1
            last-=(last-first)%stride
            jobs.append((a,b,first,last,stride,int((span-.01)*ticks),cap))
            continue
        if args.region in ('high','high-special','reverse-high','reverse-special'):
            permissive=args.region.endswith('special')
            cap=600 if permissive else 100
            gap=abs(inc[a]-inc[b])
            # The exception campaign samples corridor shortcuts and local
            # backward returns. Dense endpoint neighborhoods already have
            # an inexpensive normal-transfer calendar.
            if low[a] or low[b] or lower[a,b]>cap:
                continue
            if permissive and (gap<.055 or gap>.52 or min(abs(inc[a]-group[a]*np.pi/2),
                                                         abs(inc[b]-group[b]*np.pi/2))<.14 and gap<.17):
                continue
            degree=np.clip(np.rad2deg(inc[a]),0,180)
            if args.region.startswith('reverse'):
                degree=180-degree
            center=8+.75*degree
            lo=max(begin,center-16)
            hi=min(end,center+(15 if permissive else 11))
            stride=11 if permissive else 5
            lag=4.6 if permissive else 10.
            first=int(lo*ticks)+(a*31+b*17+args.phase)%stride
            last=int(hi*ticks)-1
            last-=((last-first)%stride)
            if last>=first:
                jobs.append((a,b,first,last,stride,int((lag-.01)*ticks),cap))
            continue
        if group[a] not in groups or group[b] not in groups:
            continue
        if low[a]!=low[b]:
            if group[a]!=group[b] or abs(inc[a]-inc[b])>angular_limit:
                continue
            cap=600
            max_flight=1.4
            stride=6
        elif low[a] and lower[a,b]<=100:
            cap=100
            max_flight=.74
            stride=2
        elif lower[a,b]<=100 and not low[a] and abs(inc[a]-(group[a]*np.pi/2))<.25 and abs(inc[b]-(group[b]*np.pi/2))<.25:
            cap=100
            max_flight=5.8
            stride=6
        else:
            continue
        first=int(begin*ticks)+(a*31+b*17+args.phase)%stride
        last=int(end*ticks)-1
        last-=((last-first)%stride)
        jobs.append((a,b,first,last,stride,int((max_flight-.01)*ticks),cap))
    listing=args.out/'jobs.txt'
    listing.write_text(''.join(' '.join(map(str,j))+'\n' for j in jobs))
    print('JOBS',len(jobs),'time window',[begin,end],'safety margin',.004,flush=True)
    exe=compile_native(args.out)
    raw=args.out/'events.bin'
    command=[exe,blob,listing,raw,str(max_tick),str(args.workers),str(ticks)]
    if args.baseline:
        command.append(args.baseline)
    subprocess.run(command,check=True)
    blob.unlink()
    data=np.fromfile(raw,dtype='<f8').reshape(-1,5)
    rng=np.random.default_rng(8807)
    sample=data[rng.choice(len(data),size=min(1400,len(data)),replace=False)]
    error=max((abs(udp.compute_transfer(int(a),int(b),d,t)-dv) for a,b,d,t,dv in sample),default=0.)
    if error>.002 or not np.isfinite(error):
        raise RuntimeError(f'Native Lambert sample exceeded tolerance: {error}')
    np.savez_compressed(args.out/'events-native.npz',events=data)
    print('REPLAY SAMPLE',len(sample),'maximum absolute difference',error,'event rows',len(data),flush=True)


if __name__=='__main__':
    main()
