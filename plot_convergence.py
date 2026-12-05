#!/usr/bin/env python3
"""Plot documented KTTSP score milestones, not iteration-level convergence.
Historical values are transcribed from the project's Dec 3 campaign recap.
The earlier Easy values are approximate; previous records were not necessarily
strict-audited. The last point is read from the current packaged solution.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HISTORY = {
    'easy': [116.117, 111.765],
    'medium': [200.89156071, 199.68883986, 193.74569102, 192.35230654,
               188.15474328, 182.96690608, 182.25426733, 174.87920159,
               174.02635510, 173.79034124, 173.09496887, 173.01855038,
               172.99857259, 172.88785078],
    'hard': [528.2505, 390.7405, 370.746, 354.39034872, 350.2165,
             314.45984441, 313.888],
}

def packaged_score(path):
    record = json.loads(path.read_text(encoding='utf-8'))
    s = record.get('solution', record)
    from main import decode
    source = Path(path)
    sizes = {'easy': 49, 'medium': 181, 'hard': 1051}
    normalized = decode(json.loads(source.read_text()), sizes[source.stem])
    finish = float(normalized['dep'][-1]) + float(normalized['tof'][-1])
    report = record.get('validation', {})
    fitness = report.get('fitness')
    if fitness:
        if abs(float(fitness[0])-finish)>1e-7:
            raise ValueError(f'{path}: stored score differs from final arrival')
        finish = float(fitness[0])
    return finish, report.get('strict_valid') is True

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solutions', type=Path, default=Path('solutions'))
    p.add_argument('--out', type=Path, default=Path('docs/figures'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for instance, history in HISTORY.items():
        final, strict = packaged_score(args.solutions / f'{instance}.json')
        values = history + [final]
        x = list(range(1, len(values)+1))
        fig, ax = plt.subplots(figsize=(9, 4.8))
        fig.subplots_adjust(left=.11, right=.96, bottom=.22, top=.88)
        ax.plot(x, values, marker='o', linewidth=1.8, markersize=4,
                label='Reported historical milestones')
        ax.scatter([x[-1]], [final], marker='D', s=65, zorder=5,
                   label='Packaged solution (stored strict audit passed)' if strict else 'Packaged solution')
        reduction = 100*(values[0]-final)/values[0]
        ax.set_title(f'{instance.title()} — documented optimization progress')
        ax.set_xlabel('Documented milestone index (not iteration count)')
        ax.set_ylabel('Mission duration (days)')
        ax.set_xticks(x)
        ax.grid(alpha=.22)
        ax.margins(x=.07, y=.18)
        ax.annotate(f'{values[0]:.3f} d', (x[0], values[0]), xytext=(5,9), textcoords='offset points', ha='left')
        ax.annotate(f'{final:.3f} d', (x[-1], final), xytext=(-5,-14), textcoords='offset points', ha='right')
        ax.legend(loc='upper right', fontsize=8)
        fig.text(.5,.045, f'Reduction from first documented milestone: {reduction:.2f}% | Historical scores not all independently strict-audited.', ha='center', fontsize=8)
        path = args.out / f'{instance}_convergence.png'
        fig.savefig(path, dpi=170, bbox_inches='tight', pad_inches=.15)
        plt.close(fig)
        print(f'{instance}: {values[0]:.6f} -> {final:.9f} days ({reduction:.2f}% reduction); {path}')
        for k,value in enumerate(values, 1):
            rows.append((instance,k,value,'packaged' if k==len(values) else 'historical', 'true' if k==len(values) and strict else 'not established'))
    with (args.out/'convergence_milestones.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['instance','milestone','mission_days','source','stored_strict_audit'])
        writer.writerows(rows)
    print('Saved convergence_milestones.csv')

if __name__ == '__main__':
    main()
