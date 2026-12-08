import numpy as np,json,glob
from medium_deadline_dp import check,MU,DAY
x=np.loadtxt('medium.kttsp',comments=('c','p')); a,e,i,r=x[:,:4].T
h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)))
g=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));np.fill_diagonal(g,np.inf)
for f in ['seed.json','anchor.json']:
 s=json.load(open(f))['solution'];p=np.array(s['path']);d=np.array(s['dep']);t=np.array(s['tof']);v=check(x,s);print(f,d[-1]+t[-1],sum(t),max(v),sum(v>100));print('exceptions',[(k,p[k],p[k+1],round(v[k],4)) for k in np.where(v>100)[0]])
print('period ranges',[(min(2*np.pi*np.sqrt(a[z]**3/MU)/DAY),max(2*np.pi*np.sqrt(a[z]**3/MU)/DAY)) for z in (a<8e6,a>8e6)])
for k in range(181):
 j=p[k]; print(k,j,round(i[j],3),round(a[j]/1e6,2),round(d[k-1]+t[k-1],3) if k else 0,round(t[k],3) if k<180 else 0,round(v[k],2) if k<180 else 0, sum(g[j]<100))
