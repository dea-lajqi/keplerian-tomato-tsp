"""Global fixed-order clock compression using sparse sequential linear programming.
Run from repository root with PyKEP 2.x. Never overwrites the incumbent.
"""
import argparse, json, math, time
from pathlib import Path
from itertools import pairwise
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def linear_step(x, dv, grad, caps, min_tof, horizon, radius, weight, feasibility=False, release_time=0.):
    n=len(dv); m=2*n
    # Variables: clock increments, per-leg nonnegative feasibility slacks.
    rr=[]; cc=[]; vv=[]; rhs=[]
    def row(items,b):
        k=len(rhs); rhs.append(b)
        for j,v in items: rr.append(k); cc.append(j); vv.append(v)
    for i in range(n):
        row([(2*i,grad[i,0]/100),(2*i+1,grad[i,1]/100),(m+i,-1)],(caps[i]-dv[i])/100)
        if i+1<n:
            row([(2*i,1),(2*i+1,1),(2*i+2,-1)],x[i+1,0]-sum(x[i])-1e-10)
    row([(m-2,1),(m-1,1)],horizon-sum(x[-1]))
    if release_time:
        row([(0,-1)],x[0,0]-release_time)
    size=3*n+int(feasibility)
    c=np.zeros(size)
    if feasibility:
        for i in range(n):
            row([(m+i,1),(3*n,-1)],0.)
        c[m:3*n]=.035
        c[-1]=1.
    else:
        c[:m:2]=weight/n; c[1:m:2]=weight/n; c[m-2:m]+=1; c[m:]=1000
    bounds=[]
    for d,f in x:
        bounds.extend([(max(-radius,-d),radius),(max(-radius/2,min_tof-f),radius/2)])
    bounds += [(0,None)]*(n+int(feasibility))
    return linprog(c,A_ub=coo_matrix((vv,(rr,cc)),shape=(len(rhs),size)).tocsr(),b_ub=rhs,bounds=bounds,method='highs')


def projected_start(base, target, region):
    """Use real waiting slack to enter a different full-mission clock basin."""
    waits = np.maximum(0., base[:, 0] - np.r_[0., base[:-1].sum(axis=1)])
    pull = float(base[-1].sum()) - target + 1e-7
    lo, hi = region
    focus = waits[lo:hi]
    if pull <= 0. or focus.sum() <= pull:
        return None
    waits[lo:hi] *= 1. - pull / focus.sum()
    x = base.copy()
    x[:, 0] = np.cumsum(waits + np.r_[0., base[:-1, 1]])
    return x


def impulses(udp, edges, clocks):
    return np.array([udp.compute_transfer(a, b, float(d), float(t)) for (a, b), (d, t) in zip(edges, clocks)])


def feasibility_merit(dv, caps):
    res = np.maximum(0., dv - caps)
    return float(res.max() + .035 * res.sum())


def project(udp, edges, x, caps, target, stop, release_time=0.):
    dv = impulses(udp, edges, x)
    initial = feasibility_merit(dv, caps)
    radius = .08
    for _ in range(55):
        if time.monotonic() >= stop or not np.isfinite(dv).all() or radius < 2e-7:
            break
        cost = feasibility_merit(dv, caps)
        if cost == 0.:
            break
        grad = np.empty((len(x), 2))
        h = 1.e-6
        for j in range(2):
            y = x.copy()
            y[:, j] += h
            grad[:, j] = (impulses(udp, edges, y) - dv) / h
        if not np.isfinite(grad).all():
            break
        fit = linear_step(x, dv, grad, caps, udp.min_tof, target, radius, 0., feasibility=True,
                          release_time=release_time)
        good = False
        if fit.success:
            delta = fit.x[:2*len(x)].reshape(x.shape)
            for scale in (1., .5, .25, .08):
                y = x + scale * delta
                vals = impulses(udp, edges, y)
                if np.isfinite(vals).all() and feasibility_merit(vals, caps) < cost - 1e-7:
                    x, dv, good = y, vals, True
                    break
        radius = min(.16, radius * 1.35) if good else radius * .35
    return x, dv, initial


def probe_deadlines(args, udp, seed, stop):
    from medium_autonomous.storage import atomic_json
    from medium_frontier.sampled_corridor import publish
    from medium_frontier.timed_corridor import normalize

    edges = tuple(pairwise(seed["path"]))
    base = np.column_stack((seed["dep"], seed["tof"]))
    best = float(base[-1].sum())
    caps = np.where(impulses(udp, edges, base) > udp.dv_threshold, udp.dv_threshold_exception, udp.dv_threshold) - 3e-5
    seed_finish = best
    regions = [(86, 179), (128, 180), (20, 179), (101, 153), (143, 179)]
    goals = args.target
    results = []
    actx = SimpleNamespace(out=args.out)
    for target in goals:
        if target >= best or time.monotonic() >= stop:
            continue
        for region in regions:
            if time.monotonic() >= stop:
                break
            x = projected_start(base, target, region)
            if x is None:
                continue
            t0 = time.monotonic()
            x, dv, initial = project(udp, edges, x, caps, target, min(stop, t0 + 12.))
            changed = normalize({"path": seed["path"], "dep": x[:, 0], "tof": x[:, 1]})
            rows = [(*edge, d, t, float(v)) for edge, d, t, v in zip(edges, changed["dep"], changed["tof"], dv)]
            if feasibility_merit(dv, caps) == 0.:
                best = publish(actx, rows, best, {"strategy": "hard-deadline feasibility projection",
                                                  "target": target, "wait_region": region})
            violations = dv - caps
            row = {"target": target, "region": region, "initial": initial, "merit": feasibility_merit(dv, caps),
                   "seconds": round(time.monotonic() - t0, 2), "max_excess": float(max(0., max(violations))),
                   "blocking": [(*edges[i], float(violations[i])) for i in np.argsort(violations)[-6:][::-1]
                                if violations[i] > 0.]}
            results.append(row)
            print("PROJECTION", row, "best", best, flush=True)
            if row["max_excess"] < 65.:
                atomic_json(args.out / "near" / f"{target:.6f}_{region[0]}-{region[1]}.json",
                            {"diagnostic": row, "path": seed["path"], "transfers": rows,
                             "caps": caps.tolist()})
    atomic_json(args.out / "projection.json", {"seed_finish": seed_finish, "best": best, "trials": results})


def main():
    from main_submission import read_record
    from medium_overnight.validation import official_udp, solution_payload
    from medium_frontier.timed_corridor import normalize, strict_replay
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--seconds',type=float,default=900); p.add_argument('--rng',type=int,default=42)
    p.add_argument('--target', type=float, action='append', help='Run feasibility projection with this hard finish day')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True); stop=time.monotonic()+a.seconds
    udp=official_udp(Path(__file__).resolve().parent); _,seed,_=read_record('medium',a.seed); path=seed['path']; edges=list(pairwise(path)); n=len(edges)
    if a.target:
        probe_deadlines(a, udp, seed, stop)
        return
    rng=np.random.default_rng(a.rng)
    def measure(x):
        return np.array([udp.compute_transfer(u,v,float(d),float(f)) for (u,v),(d,f) in zip(edges,x)])
    def sol(x): return normalize({'path':path,'dep':x[:,0].tolist(),'tof':x[:,1].tolist()})
    base=np.column_stack((seed['dep'],seed['tof'])); flags=measure(base)>udp.dv_threshold
    if sum(flags)>udp.n_dv_exception: raise ValueError('Seed exception budget exceeded')
    caps=np.where(flags,udp.dv_threshold_exception,udp.dv_threshold)-2e-6
    best=float(sum(base[-1])); incumbent=base.copy(); count=0; records=0
    print('START',best,'exceptions',sum(flags),flush=True)
    def publish(x):
        nonlocal best,incumbent,records
        q=sol(x); finish=q['dep'][-1]+q['tof'][-1]
        if finish>=best-1e-8: return
        try: fit,rows=strict_replay(udp,q)
        except ValueError: return
        payload=solution_payload(q,fit,provenance={'method':'global_sparse_clock_lp','seed':str(a.seed),'rng':a.rng},udp=udp)
        payload['solution']=q
        dest=a.out/f'{fit[0]:.12f}_{uuid4().hex[:8]}.json'
        tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(payload)); tmp.replace(dest)
        best=fit[0]; incumbent=np.column_stack((q['dep'],q['tof'])); records+=1
        print('RECORD',best,dest,flush=True)
    try:
        while time.monotonic()<stop:
            count+=1; weight=[0.0,.03,.2,1.0][(count-1)%4]; radius=[.005,.025,.1,.3][((count-1)//4)%4]
            x=incumbent.copy();
            if count>16:
                # Smooth clock perturbation to explore a different local basin.
                x[:,0]+=rng.uniform(-.15,.15)*np.sin(np.linspace(0,np.pi,n)); x[:,0]=np.maximum(x[:,0],0)
            dv=measure(x)
            def merit(z,v):
                gaps=z[1:,0]-z[:-1].sum(axis=1)
                return z[-1].sum()+weight*z.sum(axis=1).mean()+1000*(np.maximum(v-caps,0).sum()/100+np.maximum(-gaps,0).sum())
            for it in range(80):
                if time.monotonic()>=stop: break
                if not np.isfinite(dv).all(): break
                grad=np.empty((n,2)); h=3e-7
                for j in range(2):
                    y=x.copy(); y[:,j]+=h; grad[:,j]=(measure(y)-dv)/h
                if not np.isfinite(grad).all(): break
                fit=linear_step(x,dv,grad,caps,udp.min_tof,udp.max_time,radius,weight)
                if not fit.success: radius*=.5; continue
                delta=fit.x[:2*n].reshape(n,2); old=merit(x,dv); accepted=False
                for scale in (1.,.5,.25,.1,.025):
                    y=x+scale*delta; v=measure(y)
                    if np.isfinite(v).all() and merit(y,v)<old-1e-10:
                        x,dv=y,v; accepted=True; publish(x); break
                radius=min(.4,radius*1.25) if accepted else radius*.35
                if radius<1e-7: break
            print('ROUND',count,'weight',weight,'candidate',float(x[-1].sum()),'max_excess',float(max(dv-caps)),'best',best,flush=True)
    except KeyboardInterrupt: pass
    print('DONE',best,'rounds',count,'records',records,flush=True)

if __name__=='__main__': main()
