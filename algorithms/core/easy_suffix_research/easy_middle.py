from easy_window import *
import itertools
start=26; release0=a[start-1]; best=1e9; cache={}
for order in itertools.permutations(p[27:30]):
 route=[p[26],*order,p[30]];release=release0;out=[]
 for i,j in zip(route,route[1:]):
  cap=600 if (E[i,0]>1e7)!=(E[j,0]>1e7) else 100
  key=(i,j,round(release,8));
  if key not in cache:
   es=events(i,j,release,release+.8,release+.001,release+1.2,cap,step=.00390625)
   for k in range(26,30):
    if (i,j)==(p[k],p[k+1]) and d[k]>=release:es.append((d[k],a[k],cost(i,j,d[k],a[k])))
   cache[key]=min(es,key=lambda x:x[1]) if es else None
  ev=cache[key];
  if ev is None:break
  out.append(ev);release=ev[1]
 if len(out)==4:
  print('MIDDLE',route,release,out,flush=True)
  if release<best:best=release;bestout=(route,out)
print('BEST',best,flush=True)
if best<1e9:
 json.dump(bestout,open('easy_middle_result.json','w'))
