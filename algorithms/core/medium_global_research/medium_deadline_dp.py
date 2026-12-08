#!/usr/bin/env python3
"""Independent Medium deadline-search prototype.

Requires NumPy and Numba. Uses the existing project's float64 Lambert kernel
(ported from its CUDA device code to CPU). Candidate generation is NOT official
ESA/PyKEP validation. Run the project's main.py with --require-strict separately.

Modes:
  corridor: all geometrically admissible orders within a fixed all-normal block,
      exact only relative to the sampled, successfully evaluated event set,
      fixed boundary targets, finite maximum flight duration and seed anchors.
  suffix: backward beam reconstruction of terminal high and low bands at a
      fixed deadline. Beam pruning and bounded event windows are heuristic.
  join: reconstruct suffix, then exact sampled backward corridor; report prefix gap
      or join the two to the unchanged prefix if their clocks are compatible. Assumes current route has
      the 20/50/20/71/20 shell pattern and boundary target at path position 138.

No changes to the repository or existing solution records. Output must be new.
"""
import argparse, time, sys
from decimal import Decimal
import numpy as np, json, math
from numba import njit
from pathlib import Path
MU=4.9048695e12
DAY=86400.0
@njit(cache=True)
def _time_of_flight(x, lam, rev):
    # Izzo's Lancaster, Lagrange and near-parabolic Battin expressions.
    # Reference: github.com/esa/pykep/blob/v2.6.4/src/lambert_problem.cpp
    e = x * x - 1.0
    y = math.sqrt(1.0 + lam * lam * e)
    eta = y - lam * x
    if abs(x - 1.0) < .01:
        z = (1.0 - lam - x * eta) * .5
        term, series = 1.0, 1.0
        for k in range(64):
            term *= (3.0 + k) * z / (2.5 + k)
            series += term
            if abs(term) <= 1.e-13:
                break
        extra = rev * math.pi / abs(e)**1.5 if rev else 0.0
        return (eta * eta * eta * (4.0 / 3.0) * series + 4.0 * lam * eta) * .5 + extra
    if abs(x - 1.0) < .20:
        f = math.sqrt(abs(e))
        a = 1.0 / (2.0 * f * f * f)
        if e < 0.0:
            alpha, beta = 2.0 * math.acos(x), 2.0 * math.asin(lam * f)
            return a * (alpha - math.sin(alpha) - beta + math.sin(beta) + 2.0 * rev * math.pi)
        alpha, beta = 2.0 * math.acosh(x), 2.0 * math.asinh(lam * f)
        return a * (math.sinh(alpha) - alpha - math.sinh(beta) + beta)
    f = math.sqrt(abs(e))
    g = x * y - lam * e
    if e < 0.0:
        angle = rev * math.pi + math.acos(min(1.0, max(-1.0, g)))
    else:
        angle = math.log(f * eta + g)
    return (x - lam * y - angle / f) / e


@njit(cache=True)
def _derivatives(x, lam, t):
    den = 1.0 - x * x
    l2 = lam * lam
    l3 = l2 * lam
    y = math.sqrt(1.0 - l2 * den)
    y3 = y * y * y
    dt = (3.0 * t * x - 2.0 + 2.0 * l3 * x / y) / den
    ddt = (3.0 * t + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y3) / den
    dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / (y3 * y * y)) / den
    return dt, ddt, dddt


@njit(cache=True)
def _root(target, lam, rev, x):
    for _ in range(20):
        if not math.isfinite(x) or x <= -1.0 or (rev and x >= 1.0):
            return math.nan
        t = _time_of_flight(x, lam, rev)
        err = t - target
        if abs(err) < 5.e-13 * max(1.0, target):
            return x
        if x == 1.0:
            x += 1.e-8
            continue
        dt, ddt, dddt = _derivatives(x, lam, t)
        den = dt * (dt * dt - err * ddt) + dddt * err * err / 6.0
        if den == 0.0:
            return math.nan
        step = err * (dt * dt - err * ddt * .5) / den
        x -= step
    if x > -1.0 and (rev == 0 or x < 1.0):
        if abs(_time_of_flight(x, lam, rev) - target) < 2.e-10 * max(1.0, target):
            return x
    return math.nan


@njit(cache=True)
def _impulses(x, lam, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    y = math.sqrt(1.0 - lam * lam * (1.0 - x * x))
    radial = lam * y - x
    correction = rho * (lam * y + x)
    transverse = gamma * sigma * (y + lam * x)
    a = gamma * (radial - correction) / r1 - u1
    b = transverse / r1 - v1
    c = -gamma * (radial + correction) / r2 - u2
    d = transverse / r2 - v2
    return math.sqrt(a*a + b*b + w1*w1) + math.sqrt(c*c + d*d + w2*w2)


@njit(cache=True)
def _bisect_root(target,lam,rev,l,r):
    fl=_time_of_flight(l,lam,rev)-target
    fr=_time_of_flight(r,lam,rev)-target
    if fl*fr>0:return math.nan
    for _ in range(54):
        m=(l+r)*.5
        fm=_time_of_flight(m,lam,rev)-target
        if abs(fm)<1e-12*max(1.,target):return m
        if fl*fm<=0:r=m;fr=fm
        else:l=m;fl=fm
    return (l+r)*.5

@njit(cache=True)
def _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2):
    t0=math.acos(lam)+lam*math.sqrt(1-lam*lam)
    t1=2./3.*(1-lam**3)
    if target>=t0:x=-(target-t0)/(target-t0+4.)
    elif target<=t1:x=1.+t1*(t1-target)/(.4*(1.-lam**5)*target)
    else:x=(target/t0)**(math.log(2.)/math.log(t1/t0))-1.
    x=_root(target,lam,0,x)
    if not math.isfinite(x):
        hi=2.
        while _time_of_flight(hi,lam,0)>target and hi<1e7:hi*=2.
        x=_bisect_root(target,lam,0,-.999999999,hi)
    best=math.inf;count=0
    if math.isfinite(x):
        best=_impulses(x,lam,gamma,rho,sigma,r1,r2,u1,v1,w1,u2,v2,w2);count+=1
    for rev in range(1,min(int(target/math.pi),limit)+1):
        # Independently recover both roots. A failed or duplicate Householder
        # root is replaced by a bracket on the correct side of the minimum.
        guess1=((rev+1)*math.pi/(8.*target))**(2./3.)
        guess2=(8.*target/(rev*math.pi))**(2./3.)
        left=_root(target,lam,rev,(guess1-1.)/(guess1+1.))
        right=_root(target,lam,rev,(guess2-1.)/(guess2+1.))
        if not math.isfinite(left) or not math.isfinite(right) or left>=right-1e-10:
            l,r=-.99999999,.99999999
            for _ in range(45):
                m=(l+r)*.5
                dt,_,_=_derivatives(m,lam,_time_of_flight(m,lam,rev))
                if dt<0:l=m
                else:r=m
            mid=(l+r)*.5
            if _time_of_flight(mid,lam,rev)>target:continue
            left=_bisect_root(target,lam,rev,-.999999999,mid)
            right=_bisect_root(target,lam,rev,mid,.999999999)
        for root in (left,right):
            if math.isfinite(root):
                best=min(best,_impulses(root,lam,gamma,rho,sigma,r1,r2,u1,v1,w1,u2,v2,w2));count+=1
    return best,count


@njit(cache=True)
def _transfer(a, b, seconds, limit, screening_cap):
    x, y, z = a[0], a[1], a[2]
    u, v, w = b[0], b[1], b[2]
    r1, r2 = math.sqrt(x*x+y*y+z*z), math.sqrt(u*u+v*v+w*w)
    dx, dy, dz = x-u, y-v, z-w
    chord = math.sqrt(dx*dx + dy*dy + dz*dz)
    x, y, z = x/r1, y/r1, z/r1
    u, v, w = u/r2, v/r2, w/r2
    hx, hy, hz = y*w-z*v, z*u-x*w, x*v-y*u
    h = math.sqrt(hx*hx + hy*hy + hz*hz)
    if h < 1.e-10 or hz == 0.0 or chord == 0.0:
        return math.nan, -1, -1, math.nan
    orientation = 1.0 if hz > 0.0 else -1.0
    hx, hy, hz = orientation*hx/h, orientation*hy/h, orientation*hz/h
    w1 = a[3]*hx + a[4]*hy + a[5]*hz
    w2 = b[3]*hx + b[4]*hy + b[5]*hz
    floor = abs(w1) + abs(w2)
    if floor > screening_cap:
        return math.inf, 0, 0, floor
    u1 = a[3]*x + a[4]*y + a[5]*z
    u2 = b[3]*u + b[4]*v + b[5]*w
    v1 = a[3]*(hy*z-hz*y) + a[4]*(hz*x-hx*z) + a[5]*(hx*y-hy*x)
    v2 = b[3]*(hy*w-hz*v) + b[4]*(hz*u-hx*w) + b[5]*(hx*v-hy*u)
    s = .5 * (r1 + r2 + chord)
    lam = orientation * math.sqrt(max(0.0, 1.0 - chord / s))
    rho = (r1 - r2) / chord
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    gamma = math.sqrt(.5 * MU * s)
    target = seconds * math.sqrt(2.0 * MU / (s*s*s))
    pro, np_ = _sense(target, lam, limit, gamma, rho, sigma, r1, r2, u1, v1, w1, u2, v2, w2)
    retro, nr = _sense(target, -lam, limit, gamma, rho, sigma, r1, r2, u1, -v1, w1, u2, -v2, w2)
    return min(pro, retro), np_, nr, floor


def _orbital_states(cp, elements, times):
    a, e, inc, node, peri, m0 = (elements[..., i] for i in range(6))
    mean = (m0 + cp.sqrt(MU / a**3) * times * DAY) % (2*cp.pi)
    ecc = mean.copy()
    for _ in range(12):
        ecc -= (ecc - e*cp.sin(ecc) - mean) / (1-e*cp.cos(ecc))
    p = cp.stack((cp.cos(node)*cp.cos(peri)-cp.sin(node)*cp.sin(peri)*cp.cos(inc),
                  cp.sin(node)*cp.cos(peri)+cp.cos(node)*cp.sin(peri)*cp.cos(inc),
                  cp.sin(peri)*cp.sin(inc)), axis=-1)
    q = cp.stack((-cp.cos(node)*cp.sin(peri)-cp.sin(node)*cp.cos(peri)*cp.cos(inc),
                  -cp.sin(node)*cp.sin(peri)+cp.cos(node)*cp.cos(peri)*cp.cos(inc),
                  cp.cos(peri)*cp.sin(inc)), axis=-1)
    beta = cp.sqrt(1-e*e)
    cos, sin = cp.cos(ecc), cp.sin(ecc)
    speed = cp.sqrt(MU/a) / (1-e*cos)
    pos = (a*(cos-e))[..., None]*p + (a*beta*sin)[..., None]*q
    vel = (-speed*sin)[..., None]*p + (speed*beta*cos)[..., None]*q
    return cp.ascontiguousarray(cp.concatenate((pos, vel), axis=-1))



@njit(cache=True)
def earliest(states,i,j,release,limit,cap,step,maxflight):
    for a in range(release+1,limit+1):
        for d in range(max(release,a-maxflight),a):
            v,_,_,_=_transfer(states[i,d],states[j,a],(a-d)*step*DAY,20,cap)
            if v<=cap:return d,a,v
    return -1,-1,math.inf

def check(elements,sol):
    p=np.array(sol['path']);d=np.array(sol['dep']);f=np.array(sol['tof']);
    a=_orbital_states(np,elements[p[:-1]],d);b=_orbital_states(np,elements[p[1:]],d+f)
    return np.array([_transfer(x,y,t*DAY,20,600.1)[0] for x,y,t in zip(a,b,f)])
@njit(cache=True)
def scan(states,i,j,release,limit,depart_limit,cap,step,maxflight):
    for a in range(release+1,limit+1):
        for d in range(max(release,a-maxflight),min(a,depart_limit+1)):
            v,_,_,_=_transfer(states[i,d],states[j,a],(a-d)*step*DAY,20,cap)
            if v<=cap:return d,a
    return -1,-1

def bits(m):
    while m:
        b=m&-m;yield b.bit_length()-1;m^=b

class CorridorOracle:
    def __init__(self,elems,seed,step,deadline,lower,maxflight):
        self.step=step;self.origin=math.floor(lower/step)*step;self.n=math.ceil((deadline-self.origin)/step)+1;self.maxflight=round(maxflight/step);self.states=_orbital_states(np,elems[:,None,:],self.origin+np.arange(self.n)[None,:]*step);self.cache={};self.anchors={};self.calls=0;self.hits=0
        p=seed['path'];d=seed['dep'];f=seed['tof'];v=check(elems,seed)
        for i,j,a,b,z in zip(p,p[1:],d,f,v):
            if z<=100:self.anchors[i,j]=(a,a+b)
    def grid(self,i,j,t):
        self.calls+=1;tick=max(0,math.ceil((t-self.origin)/self.step-1e-9));n=self.n
        if tick>=n-1:return None
        if (i,j) not in self.cache:
            de=np.full(n,-2,np.int32);ar=np.full(n,-2,np.int32);de[-1]=ar[-1]=-1;self.cache[i,j]=(de,ar)
        de,ar=self.cache[i,j]
        if ar[tick]!=-2:
            self.hits+=1
            return None if ar[tick]<0 else (self.origin+int(de[tick])*self.step,self.origin+int(ar[tick])*self.step)
        # Earliest arrival from nearest cached later release bounds this query.
        k=tick+int(np.flatnonzero(ar[tick:]!=-2)[0]);a0=int(ar[k]);d0=int(de[k]);lim=n-1 if a0<0 else a0-1
        d,a=scan(self.states,i,j,tick,lim,k-1,99.95,self.step,self.maxflight)
        if a<0:d,a=d0,a0
        # All releases up to the selected departure share this earliest arrival.
        end=n if a<0 else d+1
        de[tick:end]=d;ar[tick:end]=a
        return None if a<0 else (self.origin+d*self.step,self.origin+a*self.step)
    def query(self,i,j,t,deadline):
        best=self.grid(i,j,t);ref=self.anchors.get((i,j))
        if ref is not None and ref[0]>=t-1e-12 and (best is None or ref[1]<best[1]):best=ref
        return best if best is not None and best[1]<=deadline+1e-12 else None

def solve(elems,seed,lo,hi,step,seconds,maxflight,deadline=None,release=None):
    p=seed['path'];d=seed['dep'];f=seed['tof'];nodes=p[lo:hi+1];n=len(nodes);full=(1<<n)-1;end=n-1;oldrelease=0 if lo==0 else d[lo-1]+f[lo-1];oldend=d[hi-1]+f[hi-1];release=oldrelease if release is None else release;deadline=oldend if deadline is None else deadline
    a,e,i,r=elems[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));floor=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));adj=[sum(1<<j for j in range(n) if j!=k and floor[nodes[k],nodes[j]]<=100+1e-8) for k in range(n)]
    def viable(m,u):
        rem=(full^m)|(1<<u)
        for j in bits(rem):
            if (adj[j]&rem).bit_count()<(1 if j in (u,end) else 2):return False
        reach=1<<u;fr=reach
        while fr:
            new=0
            for j in bits(fr):new|=adj[j]
            fr=new&rem&~reach;reach|=fr
        return reach==rem
    st=time.monotonic();oracle=CorridorOracle(elems,seed,step,deadline,release,maxflight);front={(1,0):release};parents={};depth=0
    print('START',lo,hi,'nodes',n,'release',release,'deadline',deadline,'seed_end',oldend,flush=True)
    for depth in range(1,n):
        nxt={}; geometric=0
        for (m,u),t in front.items():
            if time.monotonic()-st>seconds:
                print('BUDGET',depth,len(nxt),'calls',oracle.calls,'hits',oracle.hits,flush=True);return None
            for v in bits(adj[u]&~m):
                if (v==end)!=(depth==n-1):continue
                q=m|1<<v
                if depth<n-1 and not viable(q,v):continue
                geometric+=1;row=oracle.query(nodes[u],nodes[v],t,deadline)
                if row is None:continue
                dep,arr=row;key=(q,v)
                if arr<nxt.get(key,math.inf)-1e-12:nxt[key]=arr;parents[key]=((m,u),dep,arr)
        front=nxt
        print('DEPTH',depth,'labels',len(front),'earliest',min(front.values(),default=None),'queries',oracle.calls,'cache_hits',oracle.hits,'elapsed',round(time.monotonic()-st,2),flush=True)
        if not front:return None
    k=(full,end);t=front[k];rows=[]
    while k!=(1,0):
        prev,dep,arr=parents[k];rows.append((nodes[prev[1]],nodes[k[1]],dep,arr));k=prev
    rows.reverse();print('COMPLETE',t,'advance',oldend-t,flush=True)
    if release<oldrelease-1e-12 or t>oldend+1e-12:return {'hypothetical':True,'arrival':t,'rows':rows}
    # Rejoin unchanged suffix exactly; it can wait for the seed clock if needed.
    new={'path':p[:lo]+[rows[0][0]]+[r[1] for r in rows]+p[hi+1:],'dep':d[:lo]+[r[2] for r in rows]+d[hi:],'tof':f[:lo]+[r[3]-r[2] for r in rows]+f[hi:]}
    # Propagate advance through the fixed suffix with fresh grid searches and seed anchors.
    olddv=check(elems,seed);finish=d[-1]+f[-1];tail=CorridorOracle(elems,seed,step,finish,t,maxflight);clock=t
    for k in range(hi,len(d)):
        cap=599.95 if olddv[k]>100 else 99.95;end0=d[k]+f[k];tick=max(0,math.ceil((clock-tail.origin)/step-1e-9));lim=min(tail.n-1,math.floor((end0-tail.origin)/step+1e-9));dd,aa=scan(tail.states,p[k],p[k+1],tick,lim,lim,cap,step,tail.maxflight) if lim>tick else (-1,-1)
        if aa>=0 and tail.origin+aa*step<end0-1e-12:nd=tail.origin+dd*step;nf=(aa-dd)*step
        else:nd=d[k];nf=f[k]
        if nd<clock-1e-10:return {'hypothetical':True,'arrival':t,'rows':rows}
        new['dep'][k]=nd;new['tof'][k]=nf;clock=nd+nf
    v=check(elems,new);w=np.array(new['dep'])-np.r_[0,(np.array(new['dep'])+new['tof'])[:-1]]
    valid=len(set(new['path']))==len(p) and min(w)>=-1e-10 and np.isfinite(v).all() and max(v)<=600 and sum(v>100)<=5
    print('FULL_CANDIDATE',clock,'independent_valid',valid,'exceptions',sum(v>100),'maxdv',max(v),flush=True)
    return {'solution':new,'independent_check':{'valid':bool(valid),'maxdv':float(max(v)),'exceptions':int(sum(v>100)),'official_validated':False},'corridor_arrival':t,'old_arrival':oldend}
@njit(cache=True)
def scan_rev(states,i,j,release,limit,dep_limit,cap,step,maxflight):
    for a in range(release+1,limit+1):
        for d in range(max(release,a-maxflight),min(a,dep_limit+1)):
            v,_,_,_=_transfer(states[j,a],states[i,d],(a-d)*step*DAY,20,cap)
            if v<=cap:return d,a
    return -1,-1
class ReverseOracle:
    def __init__(self,x,due,horizon,step=1/64):
        self.due=due;self.step=step;self.n=math.floor(horizon/step)+1;self.states=_orbital_states(np,x[:,None,:],due-np.arange(self.n)[None,:]*step);self.cache={};self.calls=0;self.hits=0;self.window=round((1.5 if horizon<=7 else 4.0)/step)
    def get(self,i,j,t,extra):
        self.calls+=1;tick=max(0,math.ceil(t/self.step-1e-9));n=self.n
        if tick>=n-1:return None
        key=(i,j,extra)
        if key not in self.cache:
            de=np.full(n,-2,np.int32);ar=np.full(n,-2,np.int32);de[-1]=ar[-1]=-1;self.cache[key]=(de,ar)
        de,ar=self.cache[key]
        if ar[tick]!=-2:
            self.hits+=1;return None if ar[tick]<0 else (int(de[tick])*self.step,int(ar[tick])*self.step)
        k=tick+int(np.flatnonzero(ar[tick:]!=-2)[0]);a0=int(ar[k]);d0=int(de[k]);local=min(n-1,tick+self.window);lim=local if a0<0 else min(local,a0-1)
        d,a=scan_rev(self.states,i,j,tick,lim,k-1,599.95 if extra else 99.95,self.step,round(6/self.step))
        if a<0 and 0<=a0<=local:d,a=d0,a0
        end=tick+1 if a<0 else d+1;de[tick:end]=d;ar[tick:end]=a
        return None if a<0 else (d*self.step,a*self.step)

def beam(x,seed,due,width,budget,step=1/64):
    start=time.monotonic();due=math.floor(due/step+1e-9)*step;p=seed['path'];low=p[161:];high=p[139:161];boundary=p[138];a,e,inc,node=x[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(inc)*np.sin(node),-np.sin(inc)*np.cos(node),np.cos(inc)));floor=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));lo=ReverseOracle(x,due,7,step);ho=ReverseOracle(x,due,35,step)
    def choose(nxt):
        z=sorted(nxt.items(),key=lambda kv:kv[1][0]);selected={};seen=set()
        for k,v in z:
            if k[1] in seen:continue
            selected[k]=v;seen.add(k[1])
            if len(selected)>=width:return selected
        for k,v in z:
            if k not in selected:selected[k]=v
            if len(selected)>=width:break
        return selected
    def stage(nodes,front,oracle,name):
        for depth in range(1,len(nodes)):
            nxt={}
            for (mask,i),(t,rows) in front.items():
                if time.monotonic()-start>budget:return None
                for k,j in enumerate(nodes):
                    if mask>>k&1 or floor[i,j]>99.95:continue
                    r=oracle.get(i,j,t,False)
                    if not r:continue
                    d,a=r;key=(mask|1<<k,j)
                    if key not in nxt or a<nxt[key][0]:nxt[key]=(a,rows+((j,i,due-a,due-d),))
            if not nxt:return None
            front=choose(nxt)
            if depth%3==0 or depth==len(nodes)-1:print(name,depth+1,'/',len(nodes),'beam',len(front),'clock',due-min(v[0] for v in front.values()),'calls',oracle.calls,'cache',oracle.hits,'elapsed',round(time.monotonic()-start,2),flush=True)
        return front
    f={(1<<k,j):(0.,()) for k,j in enumerate(low)};f=stage(low,f,lo,'LOW')
    if not f:return None
    g={}
    for (_,i),(t,rows) in f.items():
        if time.monotonic()-start>budget:return None
        for k,j in enumerate(high):
            if floor[i,j]>599.95:continue
            r=ho.get(i,j,t,True)
            if not r:continue
            d,a=r;key=(1<<k,j)
            if key not in g or a<g[key][0]:g[key]=(a,rows+((j,i,due-a,due-d),))
    print('CROSS',len(g),'best clock',due-min([v[0] for v in g.values()],default=999),'elapsed',round(time.monotonic()-start,2),flush=True)
    if not g:return None
    g=stage(high,choose(g),ho,'HIGH')
    if not g:return None
    opts=[]
    for (_,i),(t,rows) in g.items():
        if floor[i,boundary]>99.95:continue
        r=ho.get(i,boundary,t,False)
        if r:
            d,a=r;opts.append((a,rows+((boundary,i,due-a,due-d),)))
    if not opts:return None
    t,rows=min(opts,key=lambda v:v[0]);rows=list(reversed(rows));latest=due-t;old=seed['dep'][137]+seed['tof'][137]
    print('SUFFIX',due,'entry',latest,'old',old,'gap',old-latest,'elapsed',time.monotonic()-start,flush=True)
    ret={'deadline':due,'release':latest,'rows':rows,'old_release':old}
    if latest>=old-1e-12:
        new={'path':p[:138]+[rows[0][0]]+[r[1] for r in rows],'dep':seed['dep'][:138]+[r[2] for r in rows],'tof':seed['tof'][:138]+[r[3]-r[2] for r in rows]};v=check(x,new);w=np.array(new['dep'])-np.r_[0,(np.array(new['dep'])+new['tof'])[:-1]];valid=len(set(new['path']))==181 and min(w)>=-1e-10 and np.isfinite(v).all() and max(v)<=600 and sum(v>100)<=5;print('FULL',new['dep'][-1]+new['tof'][-1],valid,max(v),sum(v>100),flush=True);ret['solution']=new;ret['independent_valid']=bool(valid)
    return ret
def backward_corridor(elems,seed,lo,hi,due,lower,step,seconds):
    p=seed['path'];nodes=list(reversed(p[lo:hi+1]));n=len(nodes);full=(1<<n)-1;end=n-1
    a,e,i,r=elems[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));floor=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));adj=[sum(1<<j for j in range(n) if j!=k and floor[nodes[k],nodes[j]]<=100+1e-8) for k in range(n)]
    def viable(m,u):
        rem=(full^m)|(1<<u)
        for j in bits(rem):
            if (adj[j]&rem).bit_count()<(1 if j in (u,end) else 2):return False
        reach=1<<u;fr=reach
        while fr:
            new=0
            for j in bits(fr):new|=adj[j]
            fr=new&rem&~reach;reach|=fr
        return reach==rem
    st=time.monotonic();o=ReverseOracle(elems,due,due-lower,step);o.window=o.n-1;front={(1,0):0.};parents={}
    print('BACKWARD',lo,hi,'due',due,'lower',lower,'nodes',n,flush=True)
    for depth in range(1,n):
        nxt={}
        for (m,u),t in front.items():
            if time.monotonic()-st>seconds:print('BUDGET',depth,len(nxt),flush=True);return None
            for v in bits(adj[u]&~m):
                if (v==end)!=(depth==n-1):continue
                q=m|1<<v
                if depth<n-1 and not viable(q,v):continue
                row=o.get(nodes[u],nodes[v],t,False)
                if not row:continue
                d,a=row;key=(q,v)
                if a<nxt.get(key,math.inf)-1e-12:nxt[key]=a;parents[key]=((m,u),due-a,due-d)
        front=nxt;print('REVERSE_DEPTH',depth,'labels',len(front),'latest',due-min(front.values(),default=math.inf),'queries',o.calls,'cache',o.hits,'seconds',round(time.monotonic()-st,2),flush=True)
        if not front:return None
    k=(full,end);latest=due-front[k];rows=[]
    while k!=(1,0):
        prev,d,a=parents[k];rows.append((nodes[k[1]],nodes[prev[1]],d,a));k=prev
    print('REVERSE_COMPLETE',latest,'old entry',seed['dep'][lo-1]+seed['tof'][lo-1],flush=True)
    return {'release':latest,'deadline':due,'rows':rows}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',required=True)
    parser.add_argument('--seed',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--mode',choices=['corridor','suffix','join'],required=True)
    parser.add_argument('--lo',type=int,default=113)
    parser.add_argument('--hi',type=int,default=138)
    parser.add_argument('--deadline',type=float)
    parser.add_argument('--release',type=float)
    parser.add_argument('--step',type=float,default=1/64)
    parser.add_argument('--maxflight',type=float,default=6)
    parser.add_argument('--seconds',type=float,default=600)
    parser.add_argument('--width',type=int,default=48)
    z=parser.parse_args();out=Path(z.out)
    if out.exists():raise SystemExit('Output exists; choose another name.')
    if not 0.01<=z.step<=0.25 or z.seconds<=0 or z.width<1 or z.maxflight<=0:raise SystemExit('Invalid numerical parameters.')
    if not 0<=z.lo<z.hi<=180:raise SystemExit('Invalid path interval.')
    x=np.loadtxt(z.instance,comments=('c','p'));seed=json.load(open(z.seed))['solution']
    if x.shape!=(181,6) or sorted(seed['path'])!=list(range(181)) or len(seed['dep'])!=180 or len(seed['tof'])!=180:raise SystemExit('Wrong instance or record.')
    d=np.array(seed['dep']);f=np.array(seed['tof']);v=check(x,seed)
    if not np.isfinite(v).all() or max(v)>600 or sum(v>100)>5 or min(d-np.r_[0,(d+f)[:-1]])<-1e-10:raise SystemExit('Independent seed check failed.')
    if z.mode=='corridor':
        if np.any(v[z.lo:z.hi]>100):raise SystemExit('Selected interval contains an exception; this corridor mode uses only normal edges.')
        lower=0 if z.lo==0 else d[z.lo-1]+f[z.lo-1];release=lower if z.release is None else z.release
        deadline=d[z.hi-1]+f[z.hi-1] if z.deadline is None else z.deadline
        if not 0<=release<deadline<=500:raise SystemExit('Invalid release or deadline.')
        res=solve(x,seed,z.lo,z.hi,z.step,z.seconds,z.maxflight,deadline,release)
    else:
        if z.deadline is None or not 35<z.deadline<=500:raise SystemExit('Suffix mode needs --deadline >35 and <=500.')
        if not all(x[i,0]>8e6 for i in seed['path'][138:161]) or not all(x[i,0]<8e6 for i in seed['path'][161:]):raise SystemExit('Seed has incompatible terminal shell partition.')
        start=time.monotonic()
        res=beam(x,seed,z.deadline,z.width,z.seconds if z.mode=='suffix' else z.seconds*.5,z.step)
        if z.mode=='join' and res is not None and 'solution' not in res:
            # Optimize the narrow corridor backwards from the reconstructed suffix.
            budget=z.seconds-(time.monotonic()-start)
            if budget>0:
                q=backward_corridor(x,seed,113,138,res['release'],max(0,d[112]+f[112]-34),z.step,budget)
                if q is not None:
                    res['corridor']=q
                    if q['release']>=d[112]+f[112]:
                        rows=q['rows']+res['rows']
                        res['solution']={'path':seed['path'][:113]+[rows[0][0]]+[r[1] for r in rows],'dep':seed['dep'][:113]+[r[2] for r in rows],'tof':seed['tof'][:113]+[r[3]-r[2] for r in rows]}
                    else:print('PREFIX GAP DAYS',d[112]+f[112]-q['release'],flush=True)
    if res is None:
        print('No complete result within this sampled search/budget. This is not a continuous infeasibility proof.',flush=True);return
    if 'solution' in res:
        s=res['solution'];dd=s['dep'];ff=s['tof'];D=lambda a:Decimal(str(a));v=check(x,s)
        valid=(sorted(s['path'])==list(range(181)) and min(ff)>=.01 and min(dd)>=0 and np.isfinite(v).all() and max(v)<=600 and sum(v>100)<=5 and all(dd[i+1]>=dd[i]+ff[i] and D(dd[i+1])>=D(dd[i])+D(ff[i]) for i in range(179)))
        res['independent_check']={'valid':bool(valid),'official_validated':False,'max_dv_m_s':float(max(v)),'exceptions':int(sum(v>100)),'finish':dd[-1]+ff[-1]}
        print('INDEPENDENT CHECK',res['independent_check'],flush=True)
        if not valid:print('WARNING: candidate failed independent strict timing/physics check; do not submit.',flush=True)
    res['search_parameters']={k:v for k,v in vars(z).items() if k not in ('out',)}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as stream:json.dump(res,stream,indent=2);stream.write('\n')
    print('OUTPUT',out,flush=True)

if __name__=='__main__': main()
