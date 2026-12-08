"""Recompute available numerical feasibility checks for complete solutions."""
import json,hashlib
from pathlib import Path
from decimal import Decimal
import numpy as np
from medium_deadline_dp import check
from phase_lock import audit
x=np.loadtxt('medium.kttsp',comments=('c','p'));seed=json.load(open('seed.json'))['solution']['path'];edges=set(zip(seed,seed[1:]));out={}
for f in ['anchor.json','seed.json','phase_lock_candidate.json','joint_terminal_coarse.json','suffix_energy_candidate.json','global_energy_candidate.json','forward_energy/candidate.json','reverse_energy/candidate.json']:
 p=Path(f);s=json.loads(p.read_text())['solution'];q=audit(x,s);v=check(x,s);route=s['path'];q.update(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),flight_days=sum(s['tof']),waiting_and_initial_delay_days=q['finish_days']-sum(s['tof']),changed_directed_edges=len(set(zip(route,route[1:]))-edges),exception_edges=[[route[k],route[k+1],float(v[k])] for k in np.flatnonzero(v>100)],official_replay_performed=False);out[f]=q
print(json.dumps(out,indent=2))
