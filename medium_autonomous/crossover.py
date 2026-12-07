"""Exchange multi-tomato clusters learned from different validated partitions."""
from itertools import groupby, pairwise
from math import inf
import time

from medium_repartition.search import Repartition, parser
from pareto_easy import BudgetExpired, arrival


class Crossover(Repartition):
    def insert(self, arm, chunk, clock, stop):
        ranked = []
        for i in self.places(arm, chunk):
            proposal = arm[:i] + chunk + arm[i:]
            if not self.all_allowed(proposal):
                continue
            if i == 0 or i == len(arm):
                ranked.append((4., proposal))
                continue
            start, end = arm[i-1:i+1]
            if start not in clock or end not in clock:
                continue
            current = clock[start]
            for a, b in pairwise((start, *chunk, end)):
                options = self.events(a, b, current, False, False, .045,
                                      self.args.horizon, stop, 0)
                usable = [arrival(row) for row in options if row[2] >= current-1e-9]
                if not usable:
                    break
                current = min(usable)
            else:
                ranked.append((current - clock[end], proposal))
        if not ranked:
            return None
        ranked.sort()
        return self.rng.choice(ranked[:min(3, len(ranked))])[1]

    def propose(self, pieces, operator, focus=None):
        first = set(pieces[1])
        donors = [(p, legs) for p, legs in self.sources
                  if p[0] and set(p[1]) != first and set(p[2]) == set(pieces[2])]
        if not donors:
            return super().propose(pieces, operator, focus)
        donor, legs = self.rng.choice(donors)
        donor_first = set(donor[1])
        moving = (donor_first - first, first - donor_first)
        selections = []
        for src, target in zip((donor[1], donor[3]), moving):
            blocks = [tuple(group) for yes, group in groupby(src, target.__contains__) if yes]
            choices = sorted(blocks, key=lambda cluster: -len(cluster))
            selections.append(self.rng.choice(choices[:4])[:8] if choices else ())
        one, two = selections
        if len(one)+len(two) < 2:
            return super().propose(pieces, operator, focus)
        before = tuple(x for x in pieces[1] if x not in two)
        after = tuple(x for x in pieces[3] if x not in one)
        if self.phase_aware:
            return self.phase_crossover(pieces, before, after, one, two, operator, focus)
        clocks = {row[1]: arrival(row) for row in legs}
        stop = min(self.stop, time.monotonic()+2.5)
        try:
            new_before = self.insert(before, one, clocks, stop) if one else before
            new_after = self.insert(after, two, clocks, stop) if two else after
        except BudgetExpired:
            return None
        if new_before and new_after:
            self.count["measured_crossovers"] += 1
            return pieces[0], new_before, pieces[2], new_after, pieces[4]
        return None

    def timed_insertions(self, arm, chunk, arrivals, departures, available, stop):
        if not chunk:
            return [(0., 0, arm)]
        ranked = []
        for i in self.places(arm, chunk):
            proposal = arm[:i] + chunk + arm[i:]
            if not 0 < i < len(arm) or not self.all_allowed(proposal):
                continue
            start, end = arm[i-1:i+1]
            if start not in arrivals or end not in departures:
                continue
            labels = {0: arrivals[start]}
            for a, b in pairwise((start, *chunk, end)):
                if time.monotonic() >= stop:
                    raise BudgetExpired
                next_labels = {}
                for used, clock in labels.items():
                    for leg in self.events(a, b, clock, used < available, False, .045,
                                           self.args.horizon, stop, 0):
                        spend = used + int(leg[-1] > self.normal)
                        finish = arrival(leg)
                        if (leg[2] >= clock-1e-9 and leg[-1] <= self.udp.dv_threshold_exception
                                and spend <= available and finish < next_labels.get(spend, inf)):
                            next_labels[spend] = finish
                labels = next_labels
                if not labels:
                    break
            ranked.extend((clock-departures[end], used, proposal) for used, clock in labels.items())
        return sorted(ranked)

    def phase_crossover(self, pieces, before, after, one, two, operator, focus):
        # Donor membership supplies topology. Time both edits at the
        # receiving schedule and share its remaining exception allowance.
        base = self.proposal_base
        arrivals = {row[1]: arrival(row) for row in base}
        departures = {row[0]: row[2] for row in base}
        available = max(0, self.udp.n_dv_exception - self.route_floor(sum(pieces, ())))
        stop = min(self.stop, time.monotonic()+2.5)
        try:
            left = self.timed_insertions(before, one, arrivals, departures, available, stop)
            right = self.timed_insertions(after, two, arrivals, departures, available, stop)
        except BudgetExpired:
            self.count["phase_crossover_time_caps"] += 1
            return super().propose(pieces, operator, focus)
        candidates = [(max(x, y), x+y, i+j, a, b)
                      for x, i, a in left for y, j, b in right if i+j <= available]
        if not candidates:
            self.count["phase_crossover_no_joint_labels"] += 1
            return super().propose(pieces, operator, focus)
        _, _, spend, first, second = min(candidates)
        self.count["measured_crossovers"] += 1
        self.count["phase_crossovers_using_exception"] += int(spend > 0)
        return pieces[0], first, pieces[2], second, pieces[4]


if __name__ == "__main__":
    Crossover(parser().parse_args()).run()
