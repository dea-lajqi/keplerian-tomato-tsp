# Easy continuous-window suffix experiment

## Result
No new complete strict-valid solution was found. The existing 108.84770089476409-day record is untouched. Two partial suffixes visit the same final 19 targets (18 transfers) as that record, starting at target 19. Their finish clocks are 107.78768923052952 and 108.7719. Both require a prefix to arrive at 19 by approximately day 65.69657318402. The existing prefix arrives at 66.37371625356127, leaving a gap of 0.67714307 days. Neither suffix is a submission or a complete solution.

The independent numerical checks (not PyKEP) report one exceptional transfer in each suffix, no negative waits, maximum impulse 599.99980006 and 599.99980001 m/s respectively. The ordinary transfer 24->6 in the faster suffix costs approximately 84.53558955 m/s (departure day 82.39786178, arrival day 88.9559326). The alternative 108.7719 suffix leaves 24 on day 82.55895710 and reaches 6 on day 88.99881888 at approximately 99.9998 m/s. These are observed numerical witnesses, not continuous lower bounds or proof of global infeasibility.

## Reproduce
Run from this directory with Python, NumPy, SciPy and Numba. Use one BLAS thread if appropriate. The numerical Lambert routines are extracted from the previously uploaded `medium_deadline_dp.py`; they are independent of the official evaluator. The routine disagrees with the existing strict-valid record on 22->13 (unresolved root), so no full-route validation claim is made. The scripts search only finite clock windows and local minima; a missed solution does not establish infeasibility. The two saved suffix records contain the actual clocks from the experiments.

```
export OPENBLAS_NUM_THREADS=1
python easy_gate.py       # gate cost minima
python easy_window.py     # backward prefix requirement and forward suffix
python easy_deadline.py   # backward search from 108.7719
python easy_middle.py     # alternative middle low-shell orders
python easy_swap.py       # move fifth exception from 31->30 to 37->30
```

The middle-shell order experiment retained the same best arrival at target 19 (66.37371625356127). Moving the exception produced a different high-shell exit (target 9, day 64.48735810216868) but its tested middle-shell continuations did not advance arrival at 19. The terminal clique search and the first high-shell clique search did not produce a meaningful clock improvement. A separate from-start clique attempt timed out after depth 2. These experiments do not certify global optimality. A full candidate, if subsequently found, must be replayed by the unchanged `main.py --instance easy --mode validate --require-strict --solution ...` in the user's PyKEP environment.
