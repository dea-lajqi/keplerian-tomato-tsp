"""Phase-independent Easy graph bounds and strict record diagnostics."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import audit, load_evaluator, read_record


def geometry(udp):
    a, e, inc, node, _, _ = udp.tomato_orbital_parameters.T
    mu = udp.tomatoes[0].mu_central_body
    normal = np.column_stack((np.sin(inc)*np.sin(node), -np.sin(inc)*np.cos(node), np.cos(inc)))
    speed = np.sqrt(mu/a) * np.sqrt((1-e)/(1+e))
    dot = np.clip(normal @ normal.T, -1, 1)
    plane = np.minimum.outer(speed, speed) * np.where(dot > 0, np.sqrt(1-dot*dot), 1)
    small, large = a*(1-e), a*(1+e)
    climbing = small[None, :] > large[:, None]
    # Departure speed from the inner endpoint, with the most favorable radii.
    climb_potential = np.sqrt(np.maximum(0, 2*mu*(1/large[:, None]-1/small[None, :])))
    maximum_speed = np.sqrt(mu/a)*np.sqrt((1+e)/(1-e))
    energy = np.where(climbing, climb_potential-maximum_speed[:, None], 0)
    floor = np.maximum(plane, np.maximum(energy, energy.T))
    np.fill_diagonal(floor, np.inf)
    return floor, 2*np.pi*np.sqrt(a**3/mu)/86400


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    udp = load_evaluator('easy')
    lower, period = geometry(udp)
    nominal = lower <= 100
    remaining = set(range(len(period)))
    while remaining:
        todo = {min(remaining)}
        component = set()
        while todo:
            node = todo.pop()
            component.add(node)
            todo.update(set(map(int,np.flatnonzero(nominal[node]))) - component)
        remaining -= component
        edges = [(a, int(b)) for a in sorted(component) for b in np.flatnonzero(nominal[a]) if a < b]
        print('COMPONENT', sorted(component), 'period', (float(min(period[list(component)])), float(max(period[list(component)]))), 'edges', edges)
    if args.record:
        _, sol, _ = read_record('easy', args.record)
        result, dvs = audit(udp, sol)
        print(result)
        release = 0
        for a,b,d,t,v in zip(sol['path'], sol['path'][1:], sol['dep'], sol['tof'], dvs):
            print(f'{a:2d} {b:2d} {d:9.5f} {d+t:9.5f} wait={d-release:8.5f} tof={t:8.5f} dv={v:8.3f} floor={lower[a,b]:7.2f}')
            release = d+t


if __name__ == '__main__':
    main()
