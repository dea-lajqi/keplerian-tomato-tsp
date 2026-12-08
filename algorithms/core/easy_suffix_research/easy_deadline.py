from easy_window import *
D=108.7719;out=[]
for k in range(47,29,-1):
 i,j=p[k:k+2];cap=600 if k==45 else 100
 lo=max(0,d[k]-4);hi=min(D-.001,d[k]+.25);alo=max(lo+.001,D-7);ahi=D
 if hi<=lo:print('FAIL bounds',k);break
 es=events(i,j,lo,hi,alo,ahi,cap,step=.015625 if k<45 else .00390625)
 if a[k]<=D:es.append((d[k],a[k],cost(i,j,d[k],a[k])))
 if not es:print('FAIL',k,i,j,D,flush=True);break
 ev=max(es,key=lambda x:x[0]);out.insert(0,ev);D=ev[0];print(k,i,j,ev,'need advance',a[k-1]-D,flush=True)
 if D>=a[k-1]:
  c={'path':p,'dep':list(d[:k])+[x[0] for x in out],'tof':s['tof'][:k]+[x[1]-x[0] for x in out]};json.dump(c,open('easy_candidate_rank4.json','w'));print('JOIN',k,'FINISH',out[-1][1]);break
