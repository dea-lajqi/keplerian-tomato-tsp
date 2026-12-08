#!/usr/bin/env python3
"""Unrestricted topology DP on sampled events plus strict incumbent. No beam.
Stops explicitly on memory/time limit; never claims continuous optimality.
"""
import argparse,json,math,subprocess,tempfile
from pathlib import Path
from uuid import uuid4
import numpy as np
from easy_block_dp import release
CPP=r'''
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>
using namespace std;using U=uint64_t;using W=uint32_t;const W INF=UINT32_MAX;
struct S{U m;uint32_t p;W t;uint8_t v,e;};
struct Transfer{W dep,arr;};
struct K{U m;uint8_t v,e;bool operator==(const K&x)const{return m==x.m&&v==x.v&&e==x.e;}};
struct Hash{size_t operator()(K x)const{U z=x.m^(U(x.v+64*x.e)*0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}};
int n,H,B;U all;vector<uint16_t> tab;vector<double> ep;vector<U> norm,anyg;
vector<vector<Transfer>> sparse;
size_t ix(int k,int a,int b,int t){return (((size_t)k*n+a)*n+b)*H+t;}
W lookup(int k,int a,int b,W t){
 if(sparse.empty()){auto z=tab[ix(k,a,b,t)];return z==65535?INF:z;}
 const auto& row=sparse[(k*n+a)*n+b];
 auto q=lower_bound(row.begin(),row.end(),t,[](const Transfer& x,W y){return x.dep<y;});
 return q==row.end()?INF:q->arr;
}
int bit(U x){return __builtin_ctzll(x);}int pop(U x){return __builtin_popcountll(x);}
bool possible(U rem,int v,int left){if(!rem)return true;if(!(anyg[v]&rem))return false;U active=rem|(1ULL<<v);int deficit=(norm[v]&rem)?0:1;for(U q=rem;q;q&=q-1){int a=bit(q);if(!(anyg[a]&active))return false;deficit+=max(0,2-pop(norm[a]&active));}if(max(0,deficit-1)>2*left)return false;U unseen=active;int c=0;while(unseen){if(++c>left+1)return false;U todo=unseen&-unseen;unseen^=todo;while(todo){int a=bit(todo);todo&=todo-1;U z=norm[a]&unseen;unseen^=z;todo|=z;}}return true;}
int main(int argc,char**argv){if(argc!=8&&argc!=9&&argc!=12&&argc!=13)return 2;n=atoi(argv[3]);H=atoi(argv[4]);B=atoi(argv[5]);double secs=atof(argv[6]);size_t limit=stoull(argv[7]);bool use_sparse=argc==9||argc==13;if(n<2||n>63||H<1||(!use_sparse&&H>=65535))return 3;all=(1ULL<<n)-1;ep.resize(H);ifstream f(argv[1],ios::binary),g(argv[2],ios::binary);
 if(use_sparse){sparse.resize(2*n*n);for(auto& row:sparse){W count=0;f.read((char*)&count,sizeof(W));if(!f||count>W(H))return 4;row.resize(count);f.read((char*)row.data(),count*sizeof(Transfer));}}
 else{tab.resize((size_t)2*n*n*H);f.read((char*)tab.data(),tab.size()*sizeof(uint16_t));}
 g.read((char*)ep.data(),H*sizeof(double));if(!f||!g)return 4;
 bool profile=argc>=12;int max_depth=profile?atoi(argv[9]):n;double margin=profile?atof(argv[10]):0.;ofstream dump;
 if(profile){dump.open(argv[8],ios::binary);ifstream a(argv[11],ios::binary);norm.resize(n);anyg.resize(n);a.read((char*)norm.data(),n*sizeof(U));a.read((char*)anyg.data(),n*sizeof(U));if(!dump||!a)return 5;}
 else{norm.assign(n,0);anyg.assign(n,0);}for(int a=0;a<n;a++)for(int b=0;b<n;b++)if(a!=b){if(lookup(0,a,b,0)!=INF)norm[a]|=1ULL<<b,norm[b]|=1ULL<<a;if(lookup(0,a,b,0)!=INF||lookup(1,a,b,0)!=INF)anyg[a]|=1ULL<<b,anyg[b]|=1ULL<<a;}
 // Admissible Lagrangian duration bounds. Use several penalties and take maximum.
 const int P=5;double lam[P]={0,0.75,1.5,2.5,4};double in[P][64],out[P][64];for(int j=0;j<P;j++)for(int a=0;a<n;a++)in[j][a]=out[j][a]=1e9;
 for(int a=0;a<n;a++)for(int b=0;b<n;b++)if(a!=b)for(int k=0;k<2;k++){double m=1e9;
 if(use_sparse){for(auto z:sparse[(k*n+a)*n+b])m=min(m,ep[z.arr]-ep[z.dep]);}
 else{for(int t=0;t<H;t++){W z=lookup(k,a,b,t);if(z!=INF)m=min(m,ep[z]-ep[t]);}}
 for(int j=0;j<P;j++){double q=m+lam[j]*k;in[j][b]=min(in[j][b],q);out[j][a]=min(out[j][a],q);}}
 auto start=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
 auto lb=[&](U rem,int v,int left){double ans=0;for(int j=0;j<P;j++){double si=0,so=out[j][v],mx=0;for(U q=rem;q;q&=q-1){int a=bit(q);si+=in[j][a];so+=out[j][a];mx=max(mx,out[j][a]);}ans=max(ans,max(si,so-mx)-lam[j]*left);}return ans;};
 vector<vector<S>> layers(1);for(int a=0;a<n;a++)if(possible(all^(1ULL<<a),a,B))layers[0].push_back({1ULL<<a,0,0,(uint8_t)a,0});size_t total=layers[0].size();int best=H;string stop="COMPLETE";
 for(int d=1;d<max_depth;d++){auto&prev=layers.back();vector<S> next;unordered_map<K,uint32_t,Hash> seen;seen.reserve(min(limit,prev.size()*4+100));bool cut=false;
 for(uint32_t p=0;p<prev.size();p++){if((p&255)==0&&elapsed()>=secs){stop="TIME_LIMIT";cut=true;break;}auto s=prev[p];U rem=all^s.m;for(U q=rem;q;q&=q-1){int b=bit(q);U rm=rem^(1ULL<<b);W normal=lookup(0,s.v,b,s.t);for(int k=0;k<2;k++){int e=s.e+k;if(e>B)continue;W t=k?lookup(1,s.v,b,s.t):normal;if(t==INF||t>=W(best)||(k&&normal<=t))continue;K key{s.m|(1ULL<<b),(uint8_t)b,(uint8_t)e};auto it=seen.find(key);if(it!=seen.end()&&next[it->second].t<=t)continue;if(rm&&ep[t]+lb(rm,b,B-e)>ep[best<H?best:H-1]+margin+1e-6)continue;if(it==seen.end()&&!possible(rm,b,B-e))continue;S z{key.m,p,t,key.v,key.e};if(it==seen.end()){seen.emplace(key,next.size());next.push_back(z);}else next[it->second]=z;
 if(!rm){best=t;vector<S> route{z};uint32_t pi=p;for(int j=d-1;j>=0;j--){auto r=layers[j][pi];route.push_back(r);pi=r.p;}reverse(route.begin(),route.end());cout<<"CANDIDATE "<<best;for(auto r:route)cout<<' '<<int(r.v)<<','<<r.t<<','<<int(r.e);cout<<endl;}
 if(total+next.size()>=limit){stop="STATE_LIMIT";cut=true;break;}}
 if(cut)break;}if(cut)break;}
 total+=next.size();cerr<<"LAYER "<<d+1<<" states "<<next.size()<<" total "<<total<<" elapsed "<<elapsed()<<endl;layers.push_back(move(next));if(cut||layers.back().empty())break;}
 if(profile){static_assert(sizeof(S)==24);for(auto& layer:layers)dump.write((const char*)layer.data(),layer.size()*sizeof(S));if(!dump)return 6;}
 cerr<<"GLOBAL "<<stop<<" best_epoch "<<(best<H?best:-1)<<" elapsed "<<elapsed()<<endl;
}
'''

def make_tables(data,extras,n,normal,special,min_t,horizon,reverse=False,sparse=False):
    # All bank times are dyadic grid values; extras include exact incumbent.
    if not np.all(data[:,2:4]*64==np.rint(data[:,2:4]*64)):raise ValueError('Expected grid bank')
    epochs=np.unique(np.r_[np.arange(math.floor(horizon*64)+1)/64, horizon, [x for rows in extras.values() for d,t,v in rows if release(d,t)<=horizon for x in (d,release(d,t))]])
    if not sparse and len(epochs)>=65535:raise ValueError('Too many epochs for dense lookup')
    arr={} if sparse else np.full((2,n,n,len(epochs)),65535,dtype=np.uint16)
    groups={}
    pair=data[:,0].astype(np.int32)*n+data[:,1].astype(np.int32)
    if np.any(pair[1:]<pair[:-1]):idx=np.argsort(pair,kind='stable');data=data[idx];pair=pair[idx]
    cuts=np.r_[0,np.flatnonzero(pair[1:]!=pair[:-1])+1,len(data)]
    for l,h in zip(cuts[:-1],cuts[1:]):
        if h>l:groups[tuple(map(int,data[l,:2]))]=data[l:h,2:5]
    for a,b in set(groups)|set(extras):
        r=groups.get((a,b),np.empty((0,3)));x=np.asarray(extras.get((a,b),[]),dtype=float).reshape(-1,3)
        ends=r[:,0]+r[:,1]
        if len(x):r=np.concatenate((r,x));ends=np.r_[ends,[release(float(d),float(t)) for d,t,v in x]]
        good=np.isfinite(r).all(axis=1)&(r[:,0]>=0)&(r[:,1]>=min_t)&(r[:,2]>=0)&(r[:,2]<=special)&(ends<=horizon)
        r=r[good];ends=ends[good];d=np.searchsorted(epochs,r[:,0]);t=np.searchsorted(epochs,ends)
        if not np.all(epochs[d]==r[:,0]) or not np.all(epochs[t]==ends):raise ValueError('Unmapped epoch')
        for k,m in enumerate((r[:,2]<=normal,r[:,2]>normal)):
            if sparse:
                if not m.any():
                    continue
                if reverse:
                    clocks, finishes = len(epochs)-1-t[m], len(epochs)-1-d[m]
                    key = (k,b,a)
                else:
                    clocks, finishes = d[m], t[m]
                    key = (k,a,b)
                order = np.lexsort((finishes, -clocks))
                clocks, finishes = clocks[order], finishes[order]
                prev = np.r_[len(epochs), np.minimum.accumulate(finishes[:-1])]
                keep = finishes < prev
                arr[key] = np.column_stack((clocks[keep][::-1], finishes[keep][::-1])).astype("<u4")
                continue
            if reverse:
                z=arr[k,b,a];np.minimum.at(z,len(epochs)-1-t[m],(len(epochs)-1-d[m]).astype(np.uint16))
            else:
                z=arr[k,a,b];np.minimum.at(z,d[m],t[m].astype(np.uint16))
            z[:]=np.minimum.accumulate(z[::-1])[::-1]
        groups[a,b]=(r,d,t)
    return epochs,arr,groups


def write_sparse(tables, path, n):
    with path.open("wb") as stream:
        for k in range(2):
            for a in range(n):
                for b in range(n):
                    rows = tables.get((k,a,b))
                    np.array([0 if rows is None else len(rows)], dtype="<u4").tofile(stream)
                    if rows is not None:
                        rows.tofile(stream)


def main():
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--seed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=float,default=120);p.add_argument('--max-states',type=int,default=2000000)
    p.add_argument('--augmentation', type=Path, action='append', default=[],
                   help='Additional off-grid events. Every event is replayed before search.')
    p.add_argument('--augmentation-dir', type=Path, action='append', default=[],
                   help='Load every events-*.npz checkpoint in each directory.')
    p.add_argument('--verified-dir', type=Path, action='append', default=[],
                   help='Load every verified-*.npz archive in each directory.')
    p.add_argument('--sparse', action='store_true', help='Use sparse clock profiles.')
    p.add_argument('--diagnostic-cap', type=float,
                   help='Explore a higher nominal normal cap. All candidates still face strict replay.')
    p.add_argument('--diagnostic-target', type=float,
                   help='Limit a diagnostic run to this finish day.')
    a=p.parse_args()
    from main_submission import load_evaluator,read_record,audit
    from pareto_easy import write_json
    u=load_evaluator('easy');_,s,_=read_record('easy',a.seed);rep,dvs=audit(u,s);assert rep['strict_valid'];best=rep['fitness'][0];n=u.n_tomatoes;B=u.n_dv_exception
    extras={}
    for x,y,d,t,v in zip(s['path'],s['path'][1:],s['dep'],s['tof'],dvs):extras.setdefault((x,y),[]).append((d,t,v))
    normal = u.dv_threshold if a.diagnostic_cap is None else a.diagnostic_cap
    if not u.dv_threshold <= normal < u.dv_threshold_exception:
        p.error('Diagnostic cap must lie between the normal and exception caps')
    if a.diagnostic_target is not None and not 0 < a.diagnostic_target <= best:
        p.error('Diagnostic target must be positive and no later than the seed')
    horizon = (max(best,release(s['dep'][-1],s['tof'][-1]))
               if a.diagnostic_target is None else a.diagnostic_target)
    seen = set()
    files = a.augmentation + [path for directory in a.augmentation_dir
                             for path in sorted(directory.glob('events-*.npz'))]
    files += [path for directory in a.verified_dir for path in sorted(directory.glob('verified-*.npz'))]
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            events = f['events']
        if events.ndim != 2 or events.shape[1] != 5 or not np.isfinite(events).all():
            raise ValueError(f'Invalid augmentation: {path}')
        count = 0
        for x,y,d,t,_ in events:
            if not (x == int(x) and y == int(y) and 0 <= x < n and 0 <= y < n
                    and x != y and d >= 0 and t >= u.min_tof):
                raise ValueError(f'Invalid transfer in {path}')
            x,y,d,t = int(x),int(y),float(d),float(t)
            key = (x,y,d,t)
            if key in seen or release(d,t) > horizon:
                continue
            seen.add(key)
            dv = float(u.compute_transfer(x,y,d,t))
            if not (0 <= dv <= u.dv_threshold_exception):
                raise ValueError(f'Augmentation failed strict replay in {path}: {key}, {dv}')
            extras.setdefault((x,y), []).append((d,t,dv))
            count += 1
        print('AUGMENTATION', path, 'events', count, flush=True)
    with np.load(a.bank,allow_pickle=False) as f:
        if str(f['instance'].item())!='easy' or str(f['verification'].item())!='passed':raise ValueError('Invalid bank')
        epochs,arr,groups=make_tables(f['events'],extras,n,normal,u.dv_threshold_exception,u.min_tof,horizon,sparse=a.sparse)
    missing = len(epochs)
    st={0:0}
    for x,y in zip(s['path'],s['path'][1:]):
        nxt={}
        for e,t in st.items():
            for k in range(min(1,B-e)+1):
                if a.sparse:
                    rows = arr.get((k,x,y))
                    if rows is None:
                        continue
                    i = np.searchsorted(rows[:,0],t)
                    z = int(rows[i,1]) if i < len(rows) else missing
                else:
                    z = min(int(arr[k,x,y,t]),missing)
                if z != missing:nxt[e+k]=min(nxt.get(e+k,missing),z)
        st=nxt
    if not st and a.diagnostic_target is None:
        raise RuntimeError('Seed control failed')
    print('CONTROL',epochs[min(st.values())] if st else None,'seed',best,'epochs',len(epochs),
          'search_cap',normal,flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);src=tmp/'s.cpp';src.write_text(CPP);exe=tmp/'s';tab=tmp/'t';ep=tmp/'e'
        if a.sparse:
            write_sparse(arr,tab,n)
        else:
            arr.tofile(tab)
        epochs.tofile(ep);del arr
        subprocess.run(['g++','-O3','-std=c++17',str(src),'-o',str(exe)],check=True)
        command = [str(exe),str(tab),str(ep),str(n),str(len(epochs)),str(B),str(a.seconds),str(a.max_states)]
        if a.sparse:
            command.append('sparse')
        with subprocess.Popen(command,stdout=subprocess.PIPE,text=True) as proc:
            for line in proc.stdout:
                print(line.strip(),flush=True)
                if not line.startswith('CANDIDATE '):continue
                route=[tuple(map(int,z.split(','))) for z in line.split()[2:]];path=[z[0] for z in route];ds=[];ts=[]
                for (x,t,e),(y,z,ee) in zip(route,route[1:]):
                    r,d,h=groups[x,y]
                    m=(d>=t)&(h==z)&((r[:,2]>normal)==(ee>e))
                    choices = r[m]
                    q = choices[np.argmin(choices[:,0] + choices[:,1])]
                    ds.append(float(q[0]))
                    ts.append(float(q[1]))
                cand={'path':path,'dep':ds,'tof':ts};rr,v=audit(u,cand);print('AUDIT',json.dumps(rr),flush=True)
                if rr['strict_valid'] and rr['fitness'][0]>=best:
                    continue
                from easy_adaptive_windows import independent_schedule
                payload = {'solution':cand,'arrival_day':rr['fitness'][0],'validation':rr,
                           'transfers':[[x,y,d,t,dv] for x,y,d,t,dv in zip(path,path[1:],ds,ts,v)]}
                if rr['strict_valid'] and independent_schedule(u,cand):
                    best=rr['fitness'][0];dest=a.out/f'easy_exact_global_{best:.12f}_{uuid4().hex[:8]}.json'
                    write_json(dest,payload)
                    print('NEW STRICT RECORD',best,dest,flush=True)
                else:
                    dest = a.out / f'easy_exact_global_invalid_{uuid4().hex[:8]}.json'
                    write_json(dest,payload)
                    print('INVALID CANDIDATE',dest,flush=True)
            if proc.wait():raise RuntimeError('Search failed')
    print('STRICT BEST',best,flush=True)
if __name__=='__main__':main()
