#!/usr/bin/env python3
"""Find new orders on a relaxed time grid, then repair continuous time strictly.
Requires the existing easy_global_lookup.py. No modifications to packaged records.
Relaxed routes are proposals, NOT feasible solutions or lower bounds.
"""
import argparse, json, math, subprocess, tempfile, time
from pathlib import Path
from uuid import uuid4
from decimal import Decimal
import numpy as np
from easy_global_lookup import CPP, tables


def relaxed_cpp():
    s=CPP
    replacements=[
      ('if(argc!=8)return 2;', 'if(argc!=9)return 2; int slack=atoi(argv[8]);'),
      ('for(int run=0;elapsed()<secs;run++){','for(int run=0;run<3&&elapsed()<secs;run++){'),
      ('W normal=tab[idx(0,s.v,b,s.t)];','int release=max(0,int(s.t)-slack); W normal=tab[idx(0,s.v,b,release)];'),
      ('tab[idx(1,s.v,b,s.t)]','tab[idx(1,s.v,b,release)]'),
      ('if(rm&&t+lb>=best)continue;','if(rm&&t+lb-slack*pop(rm)>=best)continue;'),
      ('if(!rm){best=t;vector<S> route{z};uint32_t pi=p;for(int j=d-1;j>=0;j--){auto r=layers[j][pi];route.push_back(r);pi=r.parent;}reverse(route.begin(),route.end());cout<<"RECORD "<<best;for(auto r:route)cout<<\' \'<<int(r.v)<<\',\'<<r.t<<\',\'<<int(r.e);cout<<endl;}',''),
      ('maxdepth=max(maxdepth,d+1);if(next.size()>size_t(width))', '''if(d==n-1){sort(next.begin(),next.end(),[](const S&a,const S&b){return a.t<b.t;});int emitted=0;for(auto z:next){if(emitted++>=32)break;vector<S> route{z};uint32_t pi=z.parent;for(int j=d-1;j>=0;j--){auto r=layers[j][pi];route.push_back(r);pi=r.parent;}reverse(route.begin(),route.end());cout<<"PROPOSAL "<<z.t;for(auto r:route)cout<<' '<<int(r.v)<<','<<r.t<<','<<int(r.e);cout<<endl;}} if(next.size()>size_t(width))cerr<<"TRUNCATED "<<d+1<<" "<<next.size()<<endl; maxdepth=max(maxdepth,d+1);if(next.size()>size_t(width))''')]
    for old,new in replacements:
        if s.count(old)!=1:raise RuntimeError('Unexpected easy_global_lookup.cpp source: '+old[:65])
        s=s.replace(old,new)
    return s


def polish(udp,sol,caps,seconds,publish,margin):
    from scipy.optimize import Bounds,LinearConstraint,minimize
    n=len(caps); start=np.column_stack((sol['dep'],sol['tof'])).ravel();pairs=list(zip(sol['path'],sol['path'][1:])); deadline=time.monotonic()+seconds
    A=np.zeros((n-1,2*n))
    for i in range(n-1):A[i,2*i:2*i+3]=[-1,-1,1]
    lower=np.maximum(np.tile([0.,udp.min_tof],n),start-np.tile([margin,margin/2],n));upper=np.minimum(udp.max_time,start+np.tile([margin,margin/2],n)); x0=np.clip(start,lower,upper)
    target=np.zeros(2*n);target[-2:]=1
    last=None;vals=None
    class Expired(Exception):pass
    def dv(x):
        nonlocal last,vals
        if time.monotonic()>deadline:raise Expired()
        if last is None or not np.array_equal(last,x):
            vals=np.array([udp.compute_transfer(a,b,float(d),float(t)) for (a,b),(d,t) in zip(pairs,x.reshape(-1,2))]);last=x.copy()
        return vals
    def c(x):return (caps-dv(x))/100
    def jac(x):
        nom=dv(x).copy();J=np.zeros((n,2*n));h=1e-6
        for i,((a,b),(d,t)) in enumerate(zip(pairs,x.reshape(-1,2))):
            J[i,2*i]=-(udp.compute_transfer(a,b,float(d+h),float(t))-nom[i])/(100*h)
            J[i,2*i+1]=-(udp.compute_transfer(a,b,float(d),float(t+h))-nom[i])/(100*h)
        return J
    def accept(x):
        if np.min(A@x)<-1e-9 or np.min(c(x))<-1e-8:return
        d=list(map(float,x[::2]));t=list(map(float,x[1::2]))
        for i in range(1,n):
            exact=Decimal(str(d[i-1]))+Decimal(str(t[i-1]));d[i]=max(d[i],d[i-1]+t[i-1])
            while Decimal(str(d[i]))<exact:d[i]=math.nextafter(d[i],math.inf)
        publish({'path':sol['path'],'dep':d,'tof':t})
    try:
        fit=minimize(lambda x:float(target@x),x0,jac=lambda x:target,method='SLSQP',bounds=Bounds(lower,upper),constraints=[LinearConstraint(A,1e-9,np.inf),{'type':'ineq','fun':c,'jac':jac}],callback=accept,options={'ftol':1e-11,'maxiter':100})
        accept(fit.x)
        print('POLISH END',fit.status,round(float(target@fit.x),10),'max_dv_violation',round(max(0.,float(np.max(dv(fit.x)-caps))),7),'max_overlap_days',round(max(0.,float(-np.min(A@fit.x))),10),flush=True)
    except Expired:print('POLISH TIME LIMIT',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target',type=float,default=111.75);p.add_argument('--width',type=int,default=50000);p.add_argument('--seconds',type=float,default=180,help='total search/repair budget, excluding initialization');a=p.parse_args()
    from main_submission import load_evaluator,read_record,audit
    udp=load_evaluator('easy');_,seed,_=read_record('easy');rep,seed_dv=audit(udp,seed);best=rep['fitness'][0]
    if not rep['strict_valid'] or not 0<a.target<best:raise ValueError('Need strict seed and lower target')
    n=udp.n_tomatoes;H=math.floor(a.target*64);B=udp.n_dv_exception
    with np.load(a.bank,allow_pickle=False) as f:
        if str(f['instance'].item())!='easy' or str(f['verification'].item())!='passed':raise ValueError('Invalid bank')
        data=f['events']
    arr,data,bounds=tables(data,n,H,udp.dv_threshold,udp.dv_threshold_exception);groups={(int(data[lo,0]),int(data[lo,1])):data[lo:hi] for lo,hi in zip(bounds[:-1],bounds[1:])}
    a.out.mkdir(parents=True,exist_ok=True); proposals={}; start=time.monotonic(); deadline=start+a.seconds
    def publish(sol):
        nonlocal best
        if sol['dep'][-1]+sol['tof'][-1]>=best-1e-9:return
        try:r,dv=audit(udp,sol)
        except (ValueError,RuntimeError):return
        if not r['strict_valid'] or r['fitness'][0]>=best-1e-9:return
        best=r['fitness'][0];dest=a.out/f'easy_relaxed_{best:.12f}_{uuid4().hex[:8]}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps({'solution':sol,'path':sol['path'],'transfers':[[x,y,d,t,v] for x,y,d,t,v in zip(sol['path'],sol['path'][1:],sol['dep'],sol['tof'],dv)],'arrival_day':best,'validation':r},indent=2,allow_nan=False));tmp.replace(dest);print('NEW STRICT RECORD',best,dest,flush=True)
    with tempfile.TemporaryDirectory(prefix='easy_relaxed_') as td:
        td=Path(td);src=td/'search.cpp';exe=td/'search';bank=td/'profiles.bin';src.write_text(relaxed_cpp());arr.tofile(bank);del arr
        subprocess.run(['g++','-O3','-std=c++17',str(src),'-o',str(exe)],check=True)
        for slack in (0,1,2,4,8,16):
            left=deadline-time.monotonic()
            if left<20:break
            print('RELAXED SEARCH',slack,'ticks per transition',flush=True)
            with subprocess.Popen([str(exe),str(bank),str(n),str(H),str(B),str(a.width),str(min(12,max(2,left/8))),'512',str(slack)],stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
                for line in proc.stdout:
                    if not line.startswith('PROPOSAL '):continue
                    parts=line.split();route=[tuple(map(int,r.split(','))) for r in parts[2:]];path=tuple(r[0] for r in route);dep=[];tof=[];caps=[]
                    for (x,t,e),(y,finish,ee) in zip(route,route[1:]):
                        r=groups[x,y];mask=(r[:,2]*64>=max(0,t-slack))&((r[:,2]+r[:,3])*64==finish)&((r[:,4]>udp.dv_threshold)==(ee>e))&(r[:,4]<=udp.dv_threshold_exception);choices=r[mask]
                        if not len(choices):raise RuntimeError('Could not reconstruct proposal')
                        z=choices[np.argmax(choices[:,2])];dep.append(float(z[2]));tof.append(float(z[3]));caps.append((udp.dv_threshold_exception if ee>e else udp.dv_threshold)-1e-4)
                    overlap=sum(max(0.,dep[i-1]+tof[i-1]-dep[i]) for i in range(1,len(dep)));score=dep[-1]+tof[-1]+overlap
                    key=(path,tuple(caps));old=proposals.get(key)
                    if old is None or score<old[0]:proposals[key]=(score,overlap,{'path':list(path),'dep':dep,'tof':tof},np.array(caps))
                if proc.wait():raise RuntimeError('C++ search failed')
            print('PROPOSALS',len(proposals),'after slack',slack,flush=True)
    ranked=sorted(proposals.values(),key=lambda q:(q[0],q[1]));print('UNIQUE PROPOSALS',len(ranked),flush=True)
    # Keep proposals as diagnostics separate from any valid solution.
    dest=a.out/f'relaxed_proposals_{uuid4().hex[:8]}.json';dest.write_text(json.dumps([{'heuristic_score':q[0],'overlap_days':q[1],'proposal':q[2],'caps':q[3].tolist()} for q in ranked],indent=2));print('PROPOSALS ARCHIVE (NOT VALID SOLUTIONS)',dest,flush=True)
    for i,(score,overlap,sol,caps) in enumerate(ranked):
        left=deadline-time.monotonic()
        if left<1:break
        print('POLISH',i+1,'of',len(ranked),'raw_finish',sol['dep'][-1]+sol['tof'][-1],'overlap_days',overlap,'same_order',sol['path']==seed['path'],flush=True)
        polish(udp,sol,caps,min(18,left),publish,max(.55,min(2.,overlap+.25)))
    print('DONE STRICT BEST',best,'proposals',len(ranked),'elapsed',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':main()
