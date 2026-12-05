#!/usr/bin/env python3
"""Easy: exact time-grid lookup + bounded topology beam. No solver or bank mutation."""
import argparse, json, math, subprocess, tempfile, time
from pathlib import Path
from uuid import uuid4
import numpy as np

CPP=r'''
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>
using namespace std;
using U=uint64_t; using W=uint16_t;
const W INF=65535;
struct S{U mask; uint32_t parent; W t; uint8_t v,e; float rank;};
struct Key{U m; uint8_t v,e; bool operator==(const Key& x)const{return m==x.m&&v==x.v&&e==x.e;}};
struct Hash{size_t operator()(Key x)const{U z=x.m^(U(x.v+64*x.e)*0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}};
int n,H,B,width; U all; vector<W> tab; vector<U> norm,anyg; vector<float> in,out; float lambda=96; int best; 
size_t idx(int k,int a,int b,int t){return (((size_t)k*n+a)*n+b)*(H+1)+t;}
int pop(U x){return __builtin_popcountll(x);} int bit(U x){return __builtin_ctzll(x);}
bool possible(U rem,int v,int left){
 if(!rem)return true;
 if(!(anyg[v]&rem))return false;
 U active=rem|(1ULL<<v); int deficit=(norm[v]&rem)?0:1;
 for(U q=rem;q;q&=q-1){int a=bit(q);if(!(anyg[a]&active))return false; deficit+=max(0,2-pop(norm[a]&active));}
 if(max(0,deficit-1)>2*left)return false;
 // Normal-edge connected components require at least c-1 special transfers.
 U unseen=active; int c=0;
 while(unseen){if(++c>left+1)return false;U todo=unseen&-unseen;unseen^=todo;while(todo){int a=bit(todo);todo&=todo-1;U z=norm[a]&unseen;unseen^=z;todo|=z;}}
 return true;
}
float bound(U rem,int v,int left){
 float si=0,so=out[v],mx=out[v];
 for(U q=rem;q;q&=q-1){int a=bit(q);si+=in[a];so+=out[a];mx=max(mx,out[a]);}
 return max(0.f,max(si,so-mx)-lambda*left);
}
int main(int argc,char**argv){
 if(argc!=8)return 2;n=atoi(argv[2]);H=atoi(argv[3]);B=atoi(argv[4]);width=atoi(argv[5]);double secs=atof(argv[6]);int seed=atoi(argv[7]);
 if(n<2||n>63||H<1||H>=INF||B<0||width<1)return 3;
 all=(1ULL<<n)-1;best=H+1;tab.resize((size_t)2*n*n*(H+1));ifstream f(argv[1],ios::binary);f.read((char*)tab.data(),tab.size()*sizeof(W));if(!f)return 4;
 norm.assign(n,0);anyg.assign(n,0);for(int a=0;a<n;a++)for(int b=0;b<n;b++)if(a!=b){if(tab[idx(0,a,b,0)]!=INF)norm[a]|=1ULL<<b,norm[b]|=1ULL<<a;if(tab[idx(0,a,b,0)]!=INF||tab[idx(1,a,b,0)]!=INF)anyg[a]|=1ULL<<b,anyg[b]|=1ULL<<a;}
 // Input table has only earliest-arrival profiles, which are sufficient for
 // exact scheduling of a fixed order with a fixed exception allocation.
 // Minimum observed arr-t is a lower bound for any usable transfer duration.
 vector<int> mins(2*n*n,INF);for(int k=0;k<2;k++)for(int a=0;a<n;a++)for(int b=0;b<n;b++)for(int t=0;t<=H;t++){W x=tab[idx(k,a,b,t)];if(x!=INF)mins[(k*n+a)*n+b]=min(mins[(k*n+a)*n+b],int(x)-t);}
 auto start=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};mt19937 rng(seed);
 int maxdepth=0;
 for(int run=0;elapsed()<secs;run++){
  lambda= float(array<int,5>{96,160,48,224,0}[run%5]);
  in.assign(n,INF);out.assign(n,INF);for(int a=0;a<n;a++)for(int b=0;b<n;b++)if(a!=b)for(int k=0;k<2;k++){float c=mins[(k*n+a)*n+b]+lambda*k;out[a]=min(out[a],c);in[b]=min(in[b],c);}
  vector<vector<S>> layers;layers.emplace_back();for(int a=0;a<n;a++)if(possible(all^(1ULL<<a),a,B))layers[0].push_back({1ULL<<a,0,0,(uint8_t)a,0,0});
  float weight=array<float,6>{1.f,0.65f,1.35f,1.8f,0.25f,1.f}[run%6];float ep=array<float,6>{0,32,64,-24,96,-48}[run%6];
  cerr<<"PASS "<<run<<" width "<<width<<" weight "<<weight<<" exception_penalty "<<ep<<endl;
  for(int d=1;d<n&&elapsed()<secs;d++){
   auto &prev=layers.back();if(prev.empty())break;vector<S> next;unordered_map<Key,uint32_t,Hash> seen;seen.reserve((size_t)width*5);
   for(uint32_t p=0;p<prev.size();p++){if((p&1023)==0&&elapsed()>=secs)break;const auto &s=prev[p];U rem=all^s.mask;
    for(U q=rem;q;q&=q-1){int b=bit(q);U rm=rem^(1ULL<<b);U mask=s.mask|(1ULL<<b);W normal=tab[idx(0,s.v,b,s.t)];
     for(int k=0;k<=1;k++){int ex=s.e+k;if(ex>B)continue;W t=k?tab[idx(1,s.v,b,s.t)]:normal;if(t==INF||t>=best||(k&&normal<=t))continue;
      float lb=bound(rm,b,B-ex);if(rm&&t+lb>=best)continue;
      Key key{mask,(uint8_t)b,(uint8_t)ex};auto it=seen.find(key);if(it!=seen.end()){auto &old=next[it->second];if(t>=old.t)continue;}
      else if(!possible(rm,b,B-ex))continue;
      float noise=run?float(rng()%1000)*.004f:0.f;
      S z{mask,p,t,(uint8_t)b,(uint8_t)ex,t+weight*lb+ep*ex+noise};
      if(it==seen.end()){seen.emplace(key,next.size());next.push_back(z);}else next[it->second]=z;
      if(!rm){best=t;vector<S> route{z};uint32_t pi=p;for(int j=d-1;j>=0;j--){auto r=layers[j][pi];route.push_back(r);pi=r.parent;}reverse(route.begin(),route.end());cout<<"RECORD "<<best;for(auto r:route)cout<<' '<<int(r.v)<<','<<r.t<<','<<int(r.e);cout<<endl;}
     }
    }
   }
   maxdepth=max(maxdepth,d+1);if(next.size()>size_t(width)){nth_element(next.begin(),next.begin()+width,next.end(),[](const S&a,const S&b){return a.rank<b.rank;});next.resize(width);}
   cerr<<"LAYER "<<d+1<<" states "<<next.size()<<" earliest "<<(next.empty()?-1:int(min_element(next.begin(),next.end(),[](const S&a,const S&b){return a.t<b.t;})->t))<<" elapsed "<<elapsed()<<endl;
   layers.push_back(move(next));
  }
 }
 cerr<<"DONE depth "<<maxdepth<<" best_tick "<<(best<=H?best:-1)<<endl;
}
'''

def tables(data,n,H,normal_cap,special_cap):
    arr=np.full((2,n,n,H+1),65535,dtype=np.uint16)
    pair=data[:,0].astype(np.int32)*n+data[:,1].astype(np.int32)
    if np.any(pair[1:]<pair[:-1]):
        ix=np.argsort(pair,kind='stable');data=data[ix];pair=pair[ix]
    bounds=np.r_[0,np.flatnonzero(pair[1:]!=pair[:-1])+1,len(pair)]
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        r=data[lo:hi];a,b=map(int,r[0,:2]);d=np.rint(r[:,2]*64).astype(np.int32);t=np.rint((r[:,2]+r[:,3])*64).astype(np.int32)
        if not np.all(r[:,2]*64==d) or not np.all((r[:,2]+r[:,3])*64==t):raise ValueError('Not a 1/64 day grid')
        good=(d>=0)&(t<=H)&(t>d)&(r[:,4]>=0)&(r[:,4]<=special_cap)
        for k,mask in enumerate((r[:,4]<=normal_cap,r[:,4]>normal_cap)):
            ix=good&mask;z=arr[k,a,b];np.minimum.at(z,d[ix],t[ix].astype(np.uint16));z[:]=np.minimum.accumulate(z[::-1])[::-1]
    return arr,data,bounds

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target',type=float,default=111.75);p.add_argument('--seconds',type=float,default=180);p.add_argument('--width',type=int,default=30000);p.add_argument('--seed',type=int,default=512);a=p.parse_args()
    from main_submission import load_evaluator,read_record,audit
    udp=load_evaluator('easy');_,seed,_=read_record('easy');rep,_=audit(udp,seed);best=rep['fitness'][0]
    if not rep['strict_valid'] or not 0<a.target<best:raise ValueError('Need strict seed and lower target')
    n=udp.n_tomatoes;H=math.floor(a.target*64);B=udp.n_dv_exception
    with np.load(a.bank,allow_pickle=False) as f:
        if str(f['instance'].item())!='easy' or str(f['verification'].item())!='passed':raise ValueError('Invalid bank')
        data=f['events']
    arr,data,bounds=tables(data,n,H,udp.dv_threshold,udp.dv_threshold_exception)
    print('LOOKUP',len(data),'events',arr.nbytes//1024**2,'MiB','deadline',H/64,flush=True)
    groups={(int(data[lo,0]),int(data[lo,1])):data[lo:hi] for lo,hi in zip(bounds[:-1],bounds[1:])}
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='easy_lookup_') as td:
        td=Path(td);src=td/'search.cpp';exe=td/'search';bank=td/'profiles.bin';src.write_text(CPP);arr.tofile(bank);del arr
        subprocess.run(['g++','-O3','-std=c++17',str(src),'-o',str(exe)],check=True)
        with subprocess.Popen([str(exe),str(bank),str(n),str(H),str(B),str(a.width),str(a.seconds),str(a.seed)],stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                print(line.strip(),flush=True)
                if not line.startswith('RECORD '):continue
                parts=line.split();route=[tuple(map(int,r.split(','))) for r in parts[2:]];path=[r[0] for r in route];dep=[];tof=[]
                for (x,t,e),(y,arrive,ee) in zip(route,route[1:]):
                    r=groups[x,y];mask=(r[:,2]*64>=t)&((r[:,2]+r[:,3])*64==arrive)&((r[:,4]>udp.dv_threshold)==(ee>e))&(r[:,4]<=udp.dv_threshold_exception)
                    choices=r[mask];z=choices[np.argmax(choices[:,2])];dep.append(float(z[2]));tof.append(float(z[3]))
                sol={'path':path,'dep':dep,'tof':tof};report,dvs=audit(udp,sol);print('FINAL ESA REPLAY',json.dumps(report),flush=True)
                if report['strict_valid'] and report['fitness'][0]<best:
                    best=report['fitness'][0];dest=a.out/f'easy_lookup_{best:.12f}_{uuid4().hex[:8]}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps({'solution':sol,'path':path,'transfers':[[x,y,d,t,dv] for x,y,d,t,dv in zip(path,path[1:],dep,tof,dvs)],'arrival_day':best,'validation':report},indent=2));tmp.replace(dest);print('NEW STRICT RECORD',best,dest,flush=True)
            if proc.wait():raise RuntimeError('C++ search failed')

if __name__=='__main__':main()
