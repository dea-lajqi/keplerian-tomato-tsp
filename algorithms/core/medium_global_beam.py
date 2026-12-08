"""Global topology-adaptive beam search for ESA Medium. Run at repository root.
Only complete strictly replayed ESA improvements are written to records/.
"""
import argparse
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, asdict
from decimal import Decimal
from pathlib import Path
import json, math, random, signal, time
from uuid import uuid4
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = ROOT / 'results/esa/medium/172.824590447472_9163a9ed32137d0d.json'
MU = 4.9048695e12
N = 181
FULL = (1 << N) - 1


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask ^= b


def maskof(nodes):
    return sum(1 << int(i) for i in nodes)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(obj, allow_nan=False) + '\n')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Label:
    mask: int
    node: int
    used: int
    clock: float
    legs: tuple
    groups: tuple


class Geometry:
    def __init__(self, elements, normal=100., special=600.):
        a,e,i,r = elements[:,:4].T
        self.i = i
        self.high = maskof(np.flatnonzero(a >= 8e6))
        self.low = FULL ^ self.high
        low_ids = sorted(bits(self.low), key=lambda v: i[v])
        self.groups = tuple(maskof(v for v in low_ids if abs(i[v]-center)<.1)
                            for center in (0., math.pi/2, math.pi))
        assert tuple(g.bit_count() for g in self.groups)==(20,20,20)
        assert self.high.bit_count()==121 and sum(self.groups)==self.low
        self.group = {v:k for k,g in enumerate(self.groups) for v in bits(g)}
        self.portal = {v: N+k for v,k in self.group.items()}
        normals = np.column_stack((np.sin(i)*np.sin(r), -np.sin(i)*np.cos(r), np.cos(i)))
        h = np.sqrt(MU*a*(1-e*e))[:,None]*normals
        apo = a*(1+e)
        self.floor = np.linalg.norm(h[:,None,:]-h[None,:,:],axis=-1)/np.maximum.outer(apo,apo)
        self.normal = [maskof(j for j in range(N) if j!=v and self.floor[v,j]<=normal+1e-6) for v in range(N)]
        self.special = [maskof(j for j in range(N) if j!=v and self.floor[v,j]<=special+1e-6) for v in range(N)]
        # Collapse each low group into a portal for optimistic connectivity tests.
        # This deliberately permits all possible exit vertices of a low group.
        self.adj = []
        for original in (self.normal,self.special):
            graph=[0]*(N+3)
            for v in range(N):
                p=self.portal.get(v,v)
                for u in bits(original[v]):
                    q=self.portal.get(u,u)
                    if p!=q: graph[p] |= 1<<q
            self.adj.append(graph)

    def reserve(self, remaining, node):
        # Optimistic lower bound on future low/high crossings for contiguous low groups.
        active=self.group.get(node,-1)
        r=sum(bool(remaining&g) for k,g in enumerate(self.groups) if k!=active)
        h=bool(remaining&self.high)
        if active>=0:
            if not h: return 99 if r else 0
            return 2*r if r else 1
        return max(0,2*r-1)

    def possible(self, remaining, node, budget):
        if self.reserve(remaining,node)>budget: return False
        if not remaining: return True
        start=self.portal.get(node,node)
        vertices=(remaining&self.high)|(1<<start)
        for k,g in enumerate(self.groups):
            if remaining&g: vertices |= 1<<(N+k)
        # At most one remaining vertex can have degree 1, since current node is
        # already the start of the remaining path. Optimistic portal graph only.
        if vertices.bit_count()>1:
            adj=self.adj[1]
            leaves=0
            for v in bits(vertices):
                d=(adj[v]&vertices).bit_count()
                if not d: return False
                if d==1 and v!=start: leaves+=1
                if leaves>1: return False
        def components(graph, limit):
            left=vertices; count=0
            while left:
                count+=1
                if count>limit: return count
                front=left&-left; left^=front
                while front:
                    nxt=0
                    for v in bits(front): nxt |= graph[v]
                    front=nxt&left; left^=front
            return count
        return components(self.adj[1],1)==1 and components(self.adj[0],budget+1)<=budget+1


class Search:
    def __init__(self, udp, args, stop, gridclass, expired, incumbent):
        self.udp=udp; self.args=args; self.stop=stop; self.gridclass=gridclass; self.expired=expired
        self.geo=Geometry(udp.tomato_orbital_parameters,udp.dv_threshold,udp.dv_threshold_exception)
        self.best=incumbent['arrival_day']; self.grids=OrderedDict(); self.count=Counter()
        self.anchors=defaultdict(list)
        for row in incumbent['transfers']: self.anchors[tuple(row[:2])].append(tuple(row))
        self.rng=random.Random(args.random_seed); self.trial=0; self.deadline=stop
        self.pos={}; self.floor=self.geo.floor

    def check(self):
        if time.monotonic()>=self.deadline: raise self.expired()

    def grid(self, clock, step, phase):
        origin=math.floor(clock/4)*4
        key=(origin,step,phase)
        if key not in self.grids:
            if len(self.grids)>=5:
                _,old=self.grids.popitem(last=False)
                old.options.cache_clear(); old.ephemeris.cache_clear(); old.positions.clear()
            g=self.gridclass(self.udp,origin,min(self.udp.max_time,origin+21.),step,phase,self.deadline)
            self.grids[key]=g
        g=self.grids[key]; self.grids.move_to_end(key); g.deadline=self.deadline
        return g

    def events(self, a,b,clock,extra,wide=False):
        self.check(); self.count['queries']+=1
        low=a in self.geo.group and b in self.geo.group
        cross=(a in self.geo.group)!=(b in self.geo.group)
        step=(.019 if low else .055)*self.mesh*(.69 if wide else 1.)
        wait,flight=((.7,1.0) if low else (2.5,4.8)) if not wide else ((1.8,2.4) if low else (5.,8.))
        if cross: wait,flight=(2.5,2.8) if not wide else (5.,5.)
        phase=step*self.phase
        g=self.grid(clock,step,phase)
        # Move release just beyond the lattice method's built-in 9e-7 tolerance.
        rows=[]
        for l in g.edges(a,b,clock-g.origin+1e-6,wait,flight,extra):
            if l is None: continue
            d,f=g.origin+l[2],l[3]
            if d<clock or f<self.udp.min_tof: continue
            v=float(self.udp.compute_transfer(a,b,d,f))
            if math.isfinite(v) and v<=(self.udp.dv_threshold_exception if extra else self.udp.dv_threshold):
                rows.append((a,b,d,f,v))
        for row in self.anchors[a,b]:
            if row[2]>=clock and row[2]+row[3]<=clock+wait+flight and row[4]<=(self.udp.dv_threshold_exception if extra else self.udp.dv_threshold):
                rows.append(row)
        best={}
        for row in rows:
            k=int(row[4]>self.udp.dv_threshold)
            if k not in best or row[2]+row[3]<best[k][2]+best[k][3]: best[k]=row
        return list(best.values())

    def position(self,node,clock):
        key=(node,clock)
        if key not in self.pos:
            r=np.asarray(self.udp.tomatoes[node].eph(clock)[0]); self.pos[key]=r/np.linalg.norm(r)
        return self.pos[key]

    def candidates(self, s):
        geo=self.geo; remaining=FULL^s.mask; active=geo.group.get(s.node,-1)
        if active>=0 and remaining&geo.groups[active]:
            pool=remaining&geo.groups[active]&geo.normal[s.node]
        else:
            pool=remaining&geo.special[s.node]
            if active>=0: pool &= geo.high
        p=self.position(s.node,s.clock)
        options=[]
        for b in bits(pool):
            left=remaining^(1<<b)
            mandatory=int(not (geo.normal[s.node]&(1<<b)))
            if s.used+mandatory>5 or not geo.possible(left,b,5-s.used-mandatory): continue
            degree=(geo.normal[b]&left).bit_count()
            phase=float(np.linalg.norm(p-self.position(b,s.clock)))
            metric=phase+self.style*self.floor[s.node,b]/100.+.025*min(degree,10)+self.rng.random()*.06
            options.append((metric,b,mandatory))
        # Separate topology-changing moves from ordinary moves so the optional
        # high-shell jump and polar entry do not disappear in phase ranking.
        categories=defaultdict(list)
        for v,b,m in options:
            cat=(geo.group.get(b,-1),m)
            categories[cat].append((v,b,m))
        result=[]
        for cat,rows in categories.items():
            rows.sort()
            limit=self.branch if cat[1]==0 else (3 if cat[0]>=0 else 2)
            result.extend(rows[:limit])
            if cat[1]==0 and len(rows)>limit:
                rare=min(rows,key=lambda t:((geo.normal[t[1]]&remaining).bit_count(),t[0]))
                if rare not in result: result.append(rare)
        return sorted(result)

    def rank(self,s):
        left=FULL^s.mask
        return (s.clock+self.high_price*(left&self.geo.high).bit_count()+.18*(left&self.geo.low).bit_count()
                +self.exception_price*(s.used+self.geo.reserve(left,s.node)))

    def select(self, update, beam):
        ordered=sorted(update.values(),key=self.rank)
        selected=[]; used=set(); shapes=Counter()
        for s in ordered:
            shape=(s.groups,s.used,(s.mask&self.geo.high).bit_count()//5,
                   round(float(self.geo.i[s.node])/.25), self.geo.group.get(s.node,-1))
            if shapes[shape]>=max(1,beam//4): continue
            selected.append(s); used.add((s.mask,s.node,s.used)); shapes[shape]+=1
            if len(selected)>=beam: return selected
        for s in ordered:
            if (s.mask,s.node,s.used) not in used:
                selected.append(s)
                if len(selected)>=beam: break
        return selected

    def checkpoint(self, frontier, depth, beam):
        save(self.args.out/'frontier.json',{'trial':self.trial,'depth':depth,'beam':beam,
            'mesh':self.mesh,'phase':self.phase,'style':self.style,'high_price':self.high_price,
            'exception_price':self.exception_price,'branch':self.branch,
            'frontier':[asdict(s) for s in frontier]})

    def run_trial(self, beam, branch, trial_seconds, resume=None):
        self.trial+=1; self.deadline=min(self.stop,time.monotonic()+trial_seconds)
        self.mesh=self.rng.choice([.83,1.,1.15]); self.phase=self.rng.uniform(.05,.95)
        self.style=self.rng.choice([.35,.8,1.35]); self.high_price=self.rng.choice([.95,1.25,1.5]); self.exception_price=self.rng.choice([.25,.7,1.2])
        self.branch=branch
        # Fresh roots in all low groups and at high-shell inclinations near both ends.
        roots=[]
        for k,g in enumerate(self.geo.groups):
            for b in self.rng.sample(list(bits(g)),min(3,g.bit_count())):
                roots.append(Label(1<<b,b,0,0.,(),(k,)))
        high=sorted(bits(self.geo.high),key=lambda v:self.geo.i[v])
        for b in (self.rng.choice(high[:20]),self.rng.choice(high[-20:]),self.rng.choice(high[48:70])):
            roots.append(Label(1<<b,b,0,0.,(),()))
        frontier=self.select({(s.mask,s.node,s.used):s for s in roots},beam)
        print('TRIAL',self.trial,'beam',beam,'branch',branch,'mesh',self.mesh,'high_price',self.high_price,flush=True)
        depth=1
        if resume is not None:
            for name in ('trial','mesh','phase','style','high_price','exception_price','branch'):
                setattr(self,name,resume[name])
            beam=resume['beam']; depth=resume['depth']
            frontier=[Label(r['mask'],r['node'],r['used'],r['clock'],tuple(map(tuple,r['legs'])),tuple(r['groups'])) for r in resume['frontier']]
            print('RESUME',self.trial,'visited',depth,flush=True)
        try:
            for depth in range(depth,N):
                self.check(); self.pos.clear(); update={}
                for s in frontier:
                    proposals=self.candidates(s)
                    for _,b,mandatory in proposals:
                        left=FULL^(s.mask|(1<<b)); budget=5-s.used
                        extra=budget>0 and self.geo.possible(left,b,budget-1)
                        if mandatory and not extra: continue
                        rows=self.events(s.node,b,s.clock,extra)
                        if not rows and (len(proposals)<=4 or not update): rows=self.events(s.node,b,s.clock,extra,True)
                        for row in rows:
                            used=s.used+int(row[4]>self.udp.dv_threshold)
                            finish=row[2]+row[3]
                            if used>5 or finish>=self.best or not self.geo.possible(left,b,5-used): continue
                            groups=s.groups
                            k=self.geo.group.get(b,-1)
                            if k>=0 and k!=self.geo.group.get(s.node,-1): groups=(*groups,k)
                            mask=s.mask|(1<<b); key=(mask,b,used)
                            old=update.get(key)
                            if old is None or finish<old.clock:
                                update[key]=Label(mask,b,used,finish,(*s.legs,row),groups)
                if not update:
                    print('BLOCKED',depth,'queries',self.count['queries'],flush=True); (self.args.out/'frontier.json').unlink(missing_ok=True); return None,depth
                frontier=self.select(update,beam)
                if depth%10==0 or depth==N-1:
                    s=min(frontier,key=self.rank)
                    status={'trial':self.trial,'visited':depth+1,'clock':s.clock,'high_visited':(s.mask&self.geo.high).bit_count(),'exceptions':s.used,'groups':s.groups,'frontier':len(frontier),'queries':self.count['queries'],'best':self.best,'target':self.args.target}
                    print('PROGRESS',json.dumps(status),flush=True)
                    save(self.args.out/'progress.json',status)
                    if depth+1<N: self.checkpoint(frontier,depth+1,beam)
            (self.args.out/'frontier.json').unlink(missing_ok=True)
            return min(frontier,key=lambda s:s.clock),N
        except (self.expired,KeyboardInterrupt) as e:
            # Only the last completed layer is checkpointed, never a partial update.
            completed=frontier[0].mask.bit_count()
            if completed<N: self.checkpoint(frontier,completed,beam)
            if isinstance(e,KeyboardInterrupt): raise
            print('TRIAL_TIME_LIMIT',completed,flush=True); return None,completed


def normalize_and_validate(udp, s, verify):
    path=[s.legs[0][0]]+[l[1] for l in s.legs]
    dep=[]; tof=[]; rows=[]; ready=0.; exact=Decimal(0)
    for a,b,d,f,_ in s.legs:
        d=max(float(d),ready); f=float(f)
        while Decimal(str(d))<exact: d=math.nextafter(d,math.inf)
        v=float(udp.compute_transfer(a,b,d,f)); ready=d+f; exact=Decimal(str(d))+Decimal(str(f))
        if not math.isfinite(v) or v>udp.dv_threshold_exception or f<udp.min_tof or ready>udp.max_time or exact>Decimal(str(udp.max_time)):
            raise ValueError('strict timing/dv check failed')
        dep.append(d); tof.append(f); rows.append([a,b,d,f,v])
    sol={'path':path,'dep':dep,'tof':tof}
    count=sum(l[4]>udp.dv_threshold for l in rows)
    fit=verify(udp,sol)
    if count>udp.n_dv_exception or fit[1:]!=[0.,0.,0.,0.]: raise ValueError('strict exception/ESA check failed')
    return {'solution':sol,'path':path,'transfers':rows,'arrival_day':fit[0],'exceptions':count,'validation':{'fitness':fit,'valid':True,'source':'original ESA Medium fitness'},'provenance':{'method':'global_topology_adaptive_beam'}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=Path,default=SEED); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=1800); p.add_argument('--trial-seconds',type=float,default=1800)
    p.add_argument('--beam',type=int,default=8); p.add_argument('--branch',type=int,default=4)
    p.add_argument('--target',type=float,default=140.); p.add_argument('--random-seed',type=int,default=404)
    args=p.parse_args()
    if min(args.seconds,args.trial_seconds,args.beam,args.branch)<=0: p.error('positive budgets required')
    from medium_overnight.validation import official_udp, verify, to_solution
    from medium_coupled.endgame import WindowGrid
    from pareto_easy import BudgetExpired
    incumbent=json.loads(args.seed.read_text()); udp=official_udp(ROOT)
    fit=verify(udp,to_solution(incumbent)); incumbent['arrival_day']=fit[0]
    args.out.mkdir(parents=True,exist_ok=True)
    search=Search(udp,args,time.monotonic()+args.seconds,WindowGrid,BudgetExpired,incumbent)
    def interrupt(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    # Resume benchmark from verified records only; each new trial starts fresh.
    for file in sorted((args.out/'records').glob('*.json')):
        data=json.loads(file.read_text()); f=verify(udp,to_solution(data)); search.best=min(search.best,f[0])
    summary=args.out/'summary.json'; ckpt=args.out/'frontier.json'
    old=json.loads(summary.read_text()) if summary.exists() else {}
    trials=old.get('trials',[]); deepest=old.get('deepest',0)
    search.trial=max((t['trial'] for t in trials),default=0)
    search.count.update(old.get('counts',{}))
    resume=json.loads(ckpt.read_text()) if ckpt.exists() else None
    if resume: search.trial=max(search.trial,resume['trial']-1)
    print('START',search.best,'target',args.target,'output',args.out,flush=True)
    try:
        while time.monotonic()<search.stop and search.best>args.target:
            beam=max(4,args.beam+((search.trial%3)-1)*2)
            # Different reproducible trial parameters across process restarts.
            search.rng.seed(args.random_seed+1009*search.trial)
            candidate,depth=search.run_trial(beam,args.branch,args.trial_seconds,resume)
            resume=None
            deepest=max(deepest,depth); outcome={'trial':search.trial,'depth':depth,'arrival':None}
            if candidate is not None:
                try:
                    record=normalize_and_validate(official_udp(ROOT),candidate,verify)
                    outcome['arrival']=record['arrival_day']
                    if record['arrival_day']<search.best-1e-7:
                        path=args.out/'records'/f"{record['arrival_day']:.12f}_{uuid4().hex[:8]}.json"
                        save(path,record); search.best=record['arrival_day']; print('RECORD',search.best,path,flush=True)
                except ValueError as e:
                    print('REJECTED',e,flush=True)
            trials.append(outcome); save(summary,{'best':search.best,'deepest':deepest,'trials':trials,'counts':dict(search.count)})
            # A timed-out trial is resumed on the next invocation; if time remains
            # in this campaign, start a distinct trial instead of retrying forever.
            if ckpt.exists() and time.monotonic()+5<search.stop:
                ckpt.unlink()
            elif ckpt.exists():
                break
    except KeyboardInterrupt:
        print('INTERRUPTED',flush=True)
    finally:
        print('DONE',search.best,'deepest',deepest,'trials',len(trials),'queries',search.count['queries'],flush=True)

if __name__=='__main__': main()
