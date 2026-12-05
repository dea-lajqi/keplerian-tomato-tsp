"""Exchange multi-tomato clusters learned from different validated partitions."""
from itertools import groupby, pairwise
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


if __name__ == "__main__":
    Crossover(parser().parse_args()).run()
