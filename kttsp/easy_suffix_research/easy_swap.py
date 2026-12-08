from easy_window import *
route=[36,31,37,30,29,45,15,28,1,48,9]; release=a[15];out=[]
for i,j in zip(route,route[1:]):
 cap=600 if (i,j)==(37,30) else 100
 es=events(i,j,release,release+3,release+.001,release+7,cap,step=.03125)
 for k in range(48):
  if (i,j)==(p[k],p[k+1]) and d[k]>=release:es.append((d[k],a[k],cost(i,j,d[k],a[k])))
 if not es:print('FAIL',i,j,release,flush=True);break
 ev=min(es,key=lambda x:x[1]);out.append(ev);release=ev[1];print(i,j,ev,flush=True)
if len(out)==len(route)-1:
 json.dump([route,out],open('easy_swap_result.json','w'));print('ALT exit9',release,'old exit37',a[25],flush=True)
