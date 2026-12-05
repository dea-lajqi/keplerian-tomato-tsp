#!/usr/bin/env python3
"""Generate README figures from packaged KTTSP records, without optimization."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SIZES = {'easy': 49, 'medium': 181, 'hard': 1051}


def read_solution(path, name):
    raw = json.loads(path.read_text(encoding='utf-8'))
    sol = raw.get('solution', raw.get('sol', raw))
    route = sol.get('path', raw.get('path'))
    n = SIZES[name]
    if not isinstance(route, list) or sorted(route) != list(range(n)):
        raise ValueError(f'{path}: invalid target permutation')
    rows = raw.get('transfers', sol.get('transfers'))
    if rows is None or len(rows) != n-1 or any(len(r)<5 or list(r[:2]) != route[i:i+2] for i,r in enumerate(rows)):
        raise ValueError(f'{path}: expected stored transfers [from,to,dep,tof,dv]')
    dep, tof, dv = np.asarray([r[2:5] for r in rows], dtype=float).T
    for key, arr in [('dep',dep),('tof',tof)]:
        if key in sol and not np.array_equal(np.asarray(sol[key],dtype=float),arr):
            raise ValueError(f'{path}: inconsistent {key}')
    arr = dep + tof
    wait = np.r_[dep[0], dep[1:]-arr[:-1]]
    if (not np.isfinite(np.r_[dep,tof,dv]).all() or min(wait)<-1e-9 or min(tof)<=0
            or min(dv)<0 or max(dv)>600 or np.count_nonzero(dv>100)>5):
        raise ValueError(f'{path}: invalid stored transfer data')
    if 'arrival_day' in raw and abs(float(raw['arrival_day'])-arr[-1])>1e-8:
        raise ValueError(f'{path}: inconsistent arrival time')
    return dep, tof, dv, arr, wait


def save(fig, out, filename):
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('SAVED', path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solutions', type=Path, default=Path('solutions'))
    p.add_argument('--out', type=Path, default=Path('docs/figures'))
    p.add_argument('--instances', nargs='+', choices=list(SIZES), default=list(SIZES))
    a=p.parse_args()
    records={name:read_solution(a.solutions/f'{name}.json',name) for name in a.instances}
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,4.6))
    for name, (dep,tof,dv,arr,wait) in records.items():
        x=100*np.arange(1,len(arr)+2)/(len(arr)+1)
        ax.plot(x,np.r_[dep[0],arr],label=f'{name.title()} — {arr[-1]:.3f} d',linewidth=2)
    ax.set(xlabel='Targets visited (%)',ylabel='Arrival epoch (days)',title='Mission progress along the saved itineraries')
    ax.grid(alpha=.25); ax.legend(frameon=False)
    save(fig,a.out,'mission_progress.png')
    fig,ax=plt.subplots(figsize=(8.5,4.3))
    names=list(records); y=np.arange(len(names)); flight=np.array([records[n][1].sum() for n in names]); total=np.array([records[n][3][-1] for n in names]); waiting=total-flight
    ax.barh(y,flight,label='Time of flight'); ax.barh(y,waiting,left=flight,label='Waiting (including initial delay)')
    for i,t in enumerate(total): ax.text(t+max(total)*.015,i,f'{t:.3f} d',va='center')
    ax.set(yticks=y,yticklabels=[n.title() for n in names],xlabel='Mission duration (days)',title='Flight time versus waiting time',xlim=(0,max(total)*1.18)); ax.invert_yaxis(); ax.legend(frameon=False,loc='lower right'); ax.grid(axis='x',alpha=.2)
    save(fig,a.out,'mission_time_breakdown.png')
    for name,(dep,tof,dv,arr,wait) in records.items():
        x=np.arange(1,len(dv)+1); mask=dv>100
        fig,ax=plt.subplots(figsize=(10,4.2))
        ax.scatter(x[~mask],dv[~mask],s=12,label='Normal transfers',alpha=.8)
        ax.scatter(x[mask],dv[mask],s=38,marker='D',label=f'Exceptional transfers ({mask.sum()}/5)',zorder=4)
        ax.axhline(100,linestyle='--',linewidth=1,label='Normal limit: 100 m/s',color='gray')
        ax.axhline(600,linestyle=':',linewidth=1,label='Absolute limit: 600 m/s',color='black')
        ax.set(xlabel='Transfer index',ylabel='Total Δv (m/s)',title=f'{name.title()} — velocity-change constraints',ylim=(0,640)); ax.legend(frameon=False,ncol=2,loc='center'); ax.grid(alpha=.18)
        save(fig,a.out,f'{name}_delta_v.png')
        print(f'{name}: {len(dv)+1} targets, {arr[-1]:.12f} days, flight={tof.sum():.6f}, waiting={arr[-1]-tof.sum():.6f}, exceptions={mask.sum()}, max_dv={max(dv):.9f}')
    print('Figures use stored numerical records; they do not independently rerun ESA validation.')


if __name__=='__main__':
    main()
