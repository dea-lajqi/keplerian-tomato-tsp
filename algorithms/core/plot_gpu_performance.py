#!/usr/bin/env python3
"""Plot previously recorded KTTSP benchmarks; does not execute CUDA or Lambert.
Geometry timings are transcribed from the earlier matched screening benchmark.
Per-device counts/timings are from the Dec 5 Kaggle campaign logs.
"""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GEOMETRY = [('Easy', 536250, 0.074071, 0.056501),
            ('Medium', 536250, 0.070326, 0.055872)]
# campaign, GPU index, coarse Lambert trials (including unresolved), device seconds, unresolved
LAMBERT = [('Easy global', 0, 456179889, 220.79396161900007, 3458),
           ('Easy global', 1, 453479266, 217.91316857599998, 3376),
           ('Medium pilot', 0, 76400984, 36.16891924899983, 2265),
           ('Medium pilot', 1, 76277140, 36.09155652700019, 2188)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[2] / 'plots')
    parser.add_argument('--benchmark', type=Path, default=Path('medium_ordered_merge/kaggle-benchmark-results/benchmark.json'))
    args = parser.parse_args()
    out = args.out
    measured = json.loads(args.benchmark.read_text()) if args.benchmark.is_file() else None
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    x = list(range(len(GEOMETRY)))
    for offset, label, k in [(-.18, 'CPU', 2), (.18, 'GPU', 3)]:
        bars = ax.bar([i+offset for i in x], [r[k]*1000 for r in GEOMETRY], .34, label=label)
        ax.bar_label(bars, fmt='%.2f ms', padding=3, fontsize=9)
    for i, (_, _, cpu, gpu) in enumerate(GEOMETRY):
        ax.text(i, max(cpu,gpu)*1000+9, f'{cpu/gpu:.2f}x speedup', ha='center', fontsize=10)
    ax.set(xticks=x, xticklabels=[r[0] for r in GEOMETRY], ylabel='Elapsed time (ms)', title='CPU vs GPU — geometric transfer screening')
    ax.set_ylim(0, 105)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=.2)
    ax.set_xlabel('536,250 candidate combinations per instance; not full Lambert solving')
    fig.savefig(out/'cpu_gpu_screening.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5,4.8), layout='constrained')
    campaigns = ['Easy global','Medium pilot']
    for dev, offset in [(0,-.18),(1,.18)]:
        rows = [next(r for r in LAMBERT if r[0]==c and r[1]==dev) for c in campaigns]
        bars = ax.bar([i+offset for i in range(2)], [r[2]/r[3]/1e6 for r in rows], .34, label=f'Tesla T4 — GPU {dev}')
        ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(xticks=[0,1], xticklabels=campaigns, ylabel='Million coarse Lambert trials / device-second', title='Dual-GPU Lambert screening throughput')
    ax.set_ylim(0, 2.8)
    ax.grid(axis='y',alpha=.2)
    ax.legend(loc='upper right')
    ax.set_xlabel('Logged trial counts include unresolved cases; no matched CPU Lambert benchmark')
    fig.savefig(out/'gpu_lambert_throughput.png',dpi=180)
    plt.close(fig)
    if measured is not None:
        devices = measured['devices']
        rates = [d['evaluations']/d['seconds']/1e6 for d in devices]
        fig, ax = plt.subplots(figsize=(8.5,4.8), layout='constrained')
        bars = ax.bar([f"{d['model']} — GPU {d['id']}" for d in devices], rates)
        ax.bar_label(bars, fmt='%.3f', padding=4)
        ax.set(ylabel='Million evaluations / device-second',
               title='December 7 — numerical Lambert benchmark', ylim=(0,max(rates)*1.25))
        ax.grid(axis='y', alpha=.2)
        ax.set_xlabel(f'Sum of per-device rates: {sum(rates):.3f} M/s; compile-inclusive wall time: {measured["wall_including_compile_seconds"]:.3f} s\nSeparate workload; not a matched CPU/GPU speedup or a mission optimization run', fontsize=9)
        fig.savefig(out/'gpu_lambert_dec7_benchmark.png',dpi=180)
        plt.close(fig)
        print(f'Numerical Lambert benchmark: sum of per-device rates {sum(rates):.6f} M/s')
    else:
        print(f'Optional latest benchmark unavailable: {args.benchmark}')
    with (out/'gpu_benchmark_measurements.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['benchmark','instance_or_campaign','device','candidate_trials','elapsed_seconds','unresolved_trials','trials_per_second'])
        for name,n,cpu,gpu in GEOMETRY:
            for device,t in [('CPU',cpu),('GPU',gpu)]:
                w.writerow(['geometry_screening',name,device,n,t,'',n/t])
        for name,dev,n,t,unresolved in LAMBERT:
            w.writerow(['coarse_lambert',name,f'Tesla T4 {dev}',n,t,unresolved,n/t])
        if measured is not None:
            for d in measured['devices']:
                w.writerow(['numerical_lambert_dec7','Medium benchmark',f"{d['model']} {d['id']}",d['evaluations'],d['seconds'],'',d['evaluations']/d['seconds']])
    for name,n,cpu,gpu in GEOMETRY:
        print(f'{name}: geometry speedup {cpu/gpu:.3f}x')
    for name in campaigns:
        rows=[r for r in LAMBERT if r[0]==name]
        print(f'{name}: {sum(r[2] for r in rows):,} coarse Lambert trials, longest device runtime {max(r[3] for r in rows):.3f} s')
    print('Saved cpu_gpu_screening.png, gpu_lambert_throughput.png, gpu_benchmark_measurements.csv')

if __name__=='__main__':
    main()
