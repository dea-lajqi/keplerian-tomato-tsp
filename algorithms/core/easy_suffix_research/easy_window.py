from easy_gate import *
from scipy.optimize import minimize
s=json.load(open('108.84770089476409.json'));p=s['path'];d=np.array(s['dep']);a=d+np.array(s['tof']);
# Find diverse feasible events by local minimization of smallest sampled costs, in separate departure/arrival cells.
def events(i,j,lo,hi,alo,ahi,cap=100,step=.015625):
 ds,ars,v=scan(i,j,lo,hi,alo,ahi,step); out=[]
 # collect minima on local 2d bins, plus lowest near earliest/latest times
 from scipy.ndimage import minimum_filter
 idx=np.argwhere((v==minimum_filter(v,size=5))&(v<cap+100))
 idx=sorted(idx,key=lambda z:v[tuple(z)])[:100]
 bounds=[(lo,hi),(alo,ahi)]
 for k,l in idx:
  x=np.array([ds[k],ars[l]]);res=minimize(lambda x:cost(i,j,*x),x,method='Nelder-Mead',bounds=bounds,options={'xatol':1e-8,'maxiter':100});
  if res.fun<=cap-.0001:
   for direction in [0,1]:
    r=minimize(lambda x:x[1] if direction==0 else -x[0],res.x,method='SLSQP',bounds=bounds,constraints=[{'type':'ineq','fun':lambda x:cap-.0002-cost(i,j,*x)},{'type':'ineq','fun':lambda x:x[1]-x[0]-.001}],options={'maxiter':80,'ftol':1e-10});
    z=r.x
    if cost(i,j,*z)<=cap-.00005 and lo-1e-9<=z[0]<=hi+1e-9 and alo-1e-9<=z[1]<=ahi+1e-9:out.append((z[0],z[1],cost(i,j,*z)))
   out.append((*res.x,res.fun))
 return out
if __name__=='__main__':
 # Backward from a newly discovered window, with incumbent-prefix release for each leg as comparison.
 deadline=82.39786178
 for k in range(35,29,-1):
  es=events(p[k],p[k+1],max(0,d[k]-5), min(deadline-.001,d[k]+.5),max(d[k]-.5,deadline-4),deadline)
  if not es: print('FAIL',k,p[k:k+2],deadline,flush=True);break
  ev=max(es,key=lambda x:x[0]);print('BACK',k,p[k:k+2],ev,'old release',a[k-1],flush=True);deadline=ev[0]
  if deadline>=a[k-1]: print('JOIN POSSIBLE',flush=True);break
 # forward from gate earlier arrival
 release=88.9559326
 for k in range(37,48):
  cap=600 if k==45 else 100
  es=events(p[k],p[k+1],release,min(release+3,a[k]+.1),release+.001,a[k]+.15,cap,step=.0078125)
  if a[k-1]<=release: pass
  if d[k]>=release and cost(p[k],p[k+1],d[k],a[k])<=cap:es.append((d[k],a[k],cost(p[k],p[k+1],d[k],a[k])))
  if not es: print('FWD FAIL',k,flush=True);break
  ev=min(es,key=lambda x:x[1]); print('FWD',k,p[k:k+2],ev,'gain',a[k]-ev[1],flush=True);release=ev[1]
