import json
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('--base',default='end1.json');p.add_argument('--prefix',default='g2.json');p.add_argument('--early-low',default='alt.160-165-448.json');p.add_argument('--out',default='new_combined.json');a=p.parse_args()
s=json.load(open(a.base))['solution']
for fn,l,r in [(a.prefix,89,110),(a.early_low,160,165)]:
 x=json.load(open(fn))['solution'];assert s['path'][l]==x['path'][l] and s['path'][r]==x['path'][r];s['path'][l:r+1]=x['path'][l:r+1];s['dep'][l:r]=x['dep'][l:r];s['tof'][l:r]=x['tof'][l:r]
assert len(set(s['path']))==181
with open(a.out,'x') as f:json.dump({'solution':s},f)
