#!/usr/bin/env python3
"""Generate README figures from officially re-audited KTTSP records, without optimization."""
import argparse
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SIZES = {'easy': 49, 'medium': 181, 'hard': 1051}


def read_solution(path, name):
    from main import decode, load_evaluator, audit
    payload = path.read_bytes()
    sol = decode(json.loads(payload), SIZES[name])
    report, measured = audit(load_evaluator(name), sol)
    if not report['strict_valid'] or not report['esa_valid']:
        raise ValueError(f'{path}: official strict validation failed')
    dep, tof = np.asarray(sol['dep'], float), np.asarray(sol['tof'], float)
    dv = np.asarray(measured, float)
    arr = dep + tof
    wait = np.r_[dep[0], dep[1:] - arr[:-1]]
    if dv.shape != tof.shape or not np.isfinite(dv).all() or np.any(wait < 0):
        raise ValueError(f'{path}: invalid audited transfer data')
    stats = {'sha256': hashlib.sha256(payload).hexdigest(), **report,
             'flight_days': float(tof.sum()), 'waiting_days': float(wait.sum()),
             'initial_delay_days': float(dep[0]), 'transfer_delta_v_m_s': dv.tolist()}
    return (dep, tof, dv, arr, wait), stats



def save(fig, out, filename):
    fig.tight_layout()
    path = out / filename
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('SAVED', path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solutions', type=Path, default=Path(__file__).resolve().parents[2] / 'solutions')
    p.add_argument('--solution', type=Path, help='Override the solution for a single selected instance')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[2] / 'plots')
    p.add_argument('--instances', nargs='+', choices=list(SIZES), default=list(SIZES))
    a=p.parse_args()
    if a.solution and len(a.instances)!=1:
        p.error('--solution requires a single instance')
    loaded = {name: read_solution(a.solution or a.solutions/f'{name}.json', name) for name in a.instances}
    records = {name: item[0] for name, item in loaded.items()}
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
    ax.set(yticks=y,yticklabels=[n.title() for n in names],xlabel='Mission duration (days)',title='Flight time versus waiting time',xlim=(0,max(total)*1.18)); ax.invert_yaxis(); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2); ax.grid(axis='x',alpha=.2)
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
    stats_path = a.out / 'solution_statistics.json'
    stats_path.write_text(json.dumps({name: item[1] for name, item in loaded.items()}, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('SAVED', stats_path)
    print('All plotted transfer costs were recomputed using the original ESA evaluator and strict audit.')


if __name__=='__main__':
    main()
