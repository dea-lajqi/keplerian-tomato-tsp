"""Build a finite Medium atlas and search exact interleavings of target lists."""
import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from main import audit, candidate_schedule, load_evaluator, read_record


N=181
INCUMBENT=ROOT/'records/medium/medium_strict_153.293932865065.json'
RESEARCH=ROOT/'medium_global_research'
ARC_DTYPE=np.dtype([('departure','<f8'),('release','<f8'),('witness','<u4'),('reserved','<u4')])


def release(d,t):
    end=d+t
    exact=Decimal(str(d))+Decimal(str(t))
    while Decimal(str(end))<exact:
        end=math.nextafter(end,math.inf)
    return end


def raw_groups(rows,path,horizon,guard=.002):
    def consume(entry):
        a,b=int(entry['i']),int(entry['j'])
        records=[]
        for d,e,v in entry['events']:
            if (math.isfinite(d) and math.isfinite(e) and math.isfinite(v) and 0<=d
                and e<=horizon and e-d>=.01-1e-12 and 0<=v<=600-guard):
                records.append((float(d),float(max(.01,e-d)),float(v)))
        rows[a,b].extend(records)
        return len(records)
    if path.suffix=='.npz':
        with np.load(path) as bank:
            data=bank['events']
        count=0
        for a,b,d,f,v in data:
            if 0<=d and .01<=f and d+f<=horizon and 0<=v<=600-guard:
                rows[int(a),int(b)].append((float(d),float(f),float(v)))
                count+=1
        return count
    with path.open() as stream:
        if path.suffix=='.jsonl':
            return sum(consume(json.loads(line)) for line in stream if line.strip())
        return sum(consume(entry) for entry in json.load(stream))


def reference_rows(rows,udp,path,partial=False):
    if partial:
        s=json.loads(path.read_text())
    else:
        _,s,_=read_record('medium',path)
    count=0
    for a,b,d,t in zip(s['path'],s['path'][1:],s['dep'],s['tof']):
        if d>=0 and t>=udp.min_tof:
            v=float(udp.compute_transfer(a,b,d,t))
            if 0<=v<=600:
                rows[a,b].append((d,t,v))
                count+=1
    return count


def source_records():
    return [INCUMBENT,RESEARCH/'anchor.json',RESEARCH/'prior_inputs/anchor155.json',
            RESEARCH/'prior_inputs/anchor153586.json',RESEARCH/'prior_inputs/anchor153342.json',
            RESEARCH/'forward_energy/candidate.json',RESEARCH/'reverse_energy/candidate.json',
            RESEARCH/'suffix_energy_candidate.json']


def source_banks():
    return sorted(RESEARCH.glob('*.jsonl'))+sorted((RESEARCH/'prior_inputs').glob('*.jsonl'))+sorted((RESEARCH/'prior_inputs').glob('dense_*.json'))


def atlas(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    udp=load_evaluator('medium')
    rows=defaultdict(list)
    total=0
    if args.prior_atlas:
        stored=np.load(args.prior_atlas/'witnesses.npy',mmap_mode='r')
        codes=(stored[:,0]*N+stored[:,1]).astype(np.int32)
        groups=np.split(stored,np.flatnonzero(codes[1:]!=codes[:-1])+1)
        for segment in groups:
            a,b=map(int,segment[0,:2])
            rows[a,b].extend(map(tuple,segment[:,2:5]))
        total+=len(stored)
        print('PRIOR ATLAS',args.prior_atlas,'retained',len(stored),flush=True)
    for path in (source_banks() if not args.prior_atlas and not args.explicit_inputs else [])+args.bank:
        count=raw_groups(rows,path,args.horizon)
        total+=count
        print('INPUT',path,'events',count,flush=True)
    for path in ([] if args.explicit_inputs else source_records())+args.anchor:
        print('WITNESS',path,reference_rows(rows,udp,path),flush=True)
    for path in args.partial:
        print('PARTIAL',path,reference_rows(rows,udp,path,True),flush=True)
    data=[]
    offset=0
    compact={}
    for (a,b),trials in rows.items():
        z=np.asarray(trials,dtype=np.float64).reshape(-1,3)
        d,t,v=z.T
        finish=d+t
        decimal=(d*1048576!=np.rint(d*1048576)) | (t*1048576!=np.rint(t*1048576))
        for i in np.flatnonzero(decimal):
            finish[i]=release(float(d[i]),float(t[i]))
        for extra in (0,1):
            ids=np.flatnonzero(((v>100)==extra)&(finish<=args.horizon))
            order=ids[np.lexsort((finish[ids],-d[ids]))]
            if not len(order):
                continue
            end=finish[order]
            order=order[np.r_[True,end[1:]<np.minimum.accumulate(end[:-1])]][::-1]
            keys=np.arange(offset,offset+len(order),dtype='<u4')
            arcs=np.zeros(len(keys),dtype=ARC_DTYPE)
            arcs['departure'],arcs['release'],arcs['witness']=d[order],finish[order],keys
            compact[extra,a,b]=arcs
            data.append(np.column_stack((np.full(len(keys),a),np.full(len(keys),b),z[order],finish[order])))
            offset+=len(keys)
    with (out/'profiles.bin').open('xb') as stream:
        for extra in (0,1):
            for a in range(N):
                for b in range(N):
                    events=compact.get((extra,a,b))
                    np.array([0 if events is None else len(events)],dtype='<u4').tofile(stream)
                    if events is not None:
                        events.tofile(stream)
    if not data:
        raise ValueError('No usable transfer events or anchor legs in the atlas')
    np.save(out/'witnesses.npy',np.concatenate(data),allow_pickle=False)
    summary={'input_rows':total,'profile_count':len(compact),'retained_rows':offset,'horizon':args.horizon,
             'command':sys.argv}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('ATLAS',summary,flush=True)


def augment(args):
    """Merge new measured columns without materializing the old bank as tuples."""
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(list)
    stored=np.load(args.prior_atlas/'witnesses.npy',mmap_mode='r')
    old_pairs=(stored[:,0]*N+stored[:,1]).astype(np.int32)
    divisions=np.r_[0,np.flatnonzero(old_pairs[1:]!=old_pairs[:-1])+1,len(stored)]
    for i,j in zip(divisions[:-1],divisions[1:]):
        groups[int(old_pairs[i])].append((stored[i:j,2:5],stored[i:j,5]))
    total=len(stored)
    del old_pairs

    for filename in args.bank:
        with np.load(filename) as source:
            data=source['events']
        if data.ndim!=2 or data.shape[1]!=5:
            raise ValueError(f'Expected five fields in {filename}')
        a,b,d,t,v=data.T
        valid=(np.isfinite(data).all(axis=1)&(a>=0)&(a<N)&(a==np.floor(a))&(b>=0)&(b<N)&(b==np.floor(b))
               &(a!=b)&(d>=0)&(t>=.01)&(d+t<=args.horizon)&(v>=0)&(v<=599.998))
        new=data[valid]
        total+=len(new)
        print('AUGMENT INPUT',filename,len(new),flush=True)
        if not len(new):
            continue
        keys=(new[:,0]*N+new[:,1]).astype(np.int32)
        permutation=np.argsort(keys,kind='stable')
        keys_sorted=keys[permutation]
        splits=np.r_[0,np.flatnonzero(keys_sorted[1:]!=keys_sorted[:-1])+1,len(new)]
        for i,j in sorted(zip(splits[:-1],splits[1:]),key=lambda row:permutation[row[0]]):
            columns=new[permutation[i:j],2:5]
            times=np.fromiter((release(float(d),float(t)) for d,t in columns[:,:2]),dtype=np.float64,count=len(columns))
            groups[int(keys_sorted[i])].append((columns,times))

    index=0
    compact={}
    witnesses=[]
    for key,parts in groups.items():
        a,b=divmod(key,N)
        trial=np.concatenate([row[0] for row in parts])
        ready=np.concatenate([row[1] for row in parts])
        d,_,v=trial.T
        for special in (0,1):
            items=np.flatnonzero(((v>100)==special)&(ready<=args.horizon))
            order=items[np.lexsort((ready[items],-d[items]))]
            if not len(order):
                continue
            finish=ready[order]
            order=order[np.r_[True,finish[1:]<np.minimum.accumulate(finish[:-1])]][::-1]
            count=len(order)
            arcs=np.zeros(count,dtype=ARC_DTYPE)
            arcs['departure'],arcs['release'],arcs['witness']=d[order],ready[order],np.arange(index,index+count,dtype='<u4')
            compact[special,a,b]=arcs
            witnesses.append(np.column_stack((np.full(count,a),np.full(count,b),trial[order],ready[order])))
            index+=count

    with (out/'profiles.bin').open('xb') as stream:
        for special in (0,1):
            for a in range(N):
                for b in range(N):
                    arcs=compact.get((special,a,b))
                    stream.write((0 if arcs is None else len(arcs)).to_bytes(4,'little'))
                    if arcs is not None:
                        arcs.tofile(stream)
    output=np.lib.format.open_memmap(out/'witnesses.npy',mode='w+',dtype=np.float64,shape=(index,6))
    offset=0
    for block in witnesses:
        output[offset:offset+len(block)]=block
        offset+=len(block)
    output.flush()
    summary={'input_rows':total,'profile_count':len(compact),'retained_rows':index,'horizon':args.horizon,
             'command':sys.argv}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('AUGMENT',summary,flush=True)


def split_orders(path, donors, weights, error_region, rng, count):
    positions={node:k for k,node in enumerate(path)}
    yield 'control',[path]
    for k in range(count):
        family=k%12
        donor=donors[(k//12)%len(donors)]
        if family==0:
            bins=np.repeat(rng.integers(0,2,math.ceil(N/3)),3)[:N]
            decks=[[node for node,g in zip(path,bins) if g==tag] for tag in range(2)]
            family_name='short_blocks'
        elif family in (1,2,3):
            size=int(rng.integers(9,62))
            mobile=set(rng.choice(path,size=size,replace=False,p=weights).tolist())
            backbone=[node for node in path if node not in mobile]
            if family==1:
                decks=[backbone,[node for node in path if node in mobile]]
                family_name='weighted_mobility'
            elif family==2:
                decks=[backbone,[node for node in donor if node in mobile]]
                family_name='donor_mobility'
            else:
                mobile_order=[node for node in donor if node in mobile]
                decks=[backbone,mobile_order[::2],mobile_order[1::2]]
                family_name='three_way_mobility'
        elif family in (4,5):
            size=int(rng.integers(13,55))
            step=int(rng.integers(0,N-size+1))
            available=set(path[step:step+size])
            mobile=set(rng.choice(sorted(available),size=max(1,len(available)//2),replace=False).tolist())
            skeleton=[node for node in path if node not in mobile]
            column=[node for node in donor if node in mobile]
            if family==5:
                column=column[::-1]
            decks=[skeleton,column]
            family_name='window_crossover' if family==4 else 'reversed_column'
        elif family in (6,7,8):
            mobile=set()
            for pivot in rng.choice(error_region,size=3,replace=False):
                radius=int(rng.integers(2,10))
                mobile.update(path[max(0,pivot-radius):min(N,pivot+radius+1)])
            fixed=[node for node in path if node not in mobile]
            extension=[node for node in (donor if family!=6 else path) if node in mobile]
            if family==8:
                buckets=[extension[::2],extension[1::2]]
            else:
                buckets=[extension]
            decks=[fixed]+buckets
            family_name='separated_regions'
        elif family in (9,10):
            size=int(rng.integers(20,80))
            moves=set(rng.choice(path,size=size,replace=False).tolist())
            if family==9:
                decks=[[node for node in donor if node not in moves],[node for node in path if node in moves]]
                family_name='donor_backbone'
            else:
                decks=[[node for node in donor if node not in moves],[node for node in path if node in moves][::-1]]
                family_name='donor_reversed'
        else:
            begins=int(rng.integers(20,145))
            available=path[begins:begins+int(rng.integers(8,20))]
            dropped={node for node in available if rng.random()<.62}
            movable=[node for node in sorted(dropped,key=positions.get)]
            rng.shuffle(movable)
            decks=[[node for node in path if node not in dropped],movable[::3],movable[1::3],movable[2::3]]
            family_name='four_way_ejection'
        yield family_name,[deck for deck in decks if deck]


def block_orders(path,donors,orbital,rng,count):
    low=orbital[:,0]<8e6
    inclination=orbital[:,2]
    group=np.argmin(abs(inclination[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    high=[node for node in path if not low[node]]
    seeds=[path]+donors
    blocks=[list(dict.fromkeys(tuple(node for node in seed if low[node] and group[node]==g) for seed in seeds))
            for g in range(3)]
    if sorted(map(sum, (low&(group==g) for g in range(3)))) != [20,20,20]:
        raise RuntimeError('Unexpected low-shell groups')
    low_tokens=[[N+i] for i in range(3)]
    for k in range(count):
        family=k%9
        donor=donors[(k//9)%len(donors)]
        right=[node for node in donor if not low[node]]
        chosen=[]
        for g,pool in enumerate(blocks):
            order=list(pool[0] if k%5==0 else pool[int(rng.integers(len(pool)))])
            if k%8==4 and g==k//8%3:
                rotate=int(rng.integers(20))
                order=order[rotate:]+order[:rotate]
            if k%17==6 and g==k//17%3:
                order=order[::-1]
            chosen.append(order)
        if family in (0,1):
            decks=[high if family==0 else right]
            tag='free_low_excursions'
        elif family in (2,3,4):
            if family==2:
                mobile={node for node in high if rng.random()<.34}
            elif family==3:
                weight=np.exp(-abs(inclination[high]-np.pi/2)*2.8)+.09
                mobile=set(rng.choice(high,size=int(rng.integers(17,60)),replace=False,p=weight/weight.sum()).tolist())
            else:
                mobile={node for node in high if (abs(inclination[node]-np.pi/2)<.2 or rng.random()<.08)}
            decks=[[node for node in high if node not in mobile], [node for node in right if node in mobile]]
            tag='joint_central_partition'
        elif family in (5,6):
            level=int(rng.integers(8,16))
            selected=set(rng.choice(high,size=2*level,replace=False).tolist())
            movable=[node for node in right if node in selected]
            if family==6:
                movable=movable[::2]+movable[1::2][::-1]
            decks=[[node for node in high if node not in selected],movable[:level],movable[level:]]
            tag='three_high_paths'
        elif family==7:
            natural=sorted(high,key=lambda node:inclination[node],reverse=(k%2==0))
            selected=set(rng.choice(high,size=int(rng.integers(24,67)),replace=False).tolist())
            decks=[[node for node in natural if node not in selected],[node for node in right if node in selected]]
            tag='inclination_donor'
        else:
            subset=set(rng.choice(high,size=int(rng.integers(29,56)),replace=False).tolist())
            decks=[[node for node in right if node not in subset],[node for node in high if node in subset]]
            tag='alternate_high_passages'
        yield tag,[deck for deck in decks if deck]+low_tokens,chosen


def terminal_orders(path,donors,orbital,rng,count,suffix):
    frozen=set(suffix)
    low=orbital[:,0]<8e6
    incl=orbital[:,2]
    group=np.argmin(abs(incl[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    prefix=[node for node in path if node not in frozen and not low[node]]
    for k in range(count):
        donor=donors[k%len(donors)]
        other=[node for node in donor if node not in frozen and not low[node]]
        blocks=[]
        for g in range(3):
            p=path if k%4==0 else donor
            group_path=[node for node in p if low[node] and group[node]==g and node not in frozen]
            if group_path:
                blocks.append(group_path)
        special=[[N+i] for i in range(len(blocks)+1)]
        blocks.append(suffix)
        if k%5==0:
            decks=[prefix]
        else:
            size=int(rng.integers(10,min(len(prefix),57)))
            chosen=set(rng.choice(prefix,size=size,replace=False).tolist())
            decks=[[node for node in prefix if node not in chosen],[node for node in other if node in chosen]]
            if k%5==2:
                column=decks.pop()
                decks.extend((column[::2],column[1::2]))
        yield 'terminal_deadline',decks+special,blocks


def exact_insertions(path,weights,regions,rng,count,mobile_count):
    yield 'control',[path],[]
    for k in range(count):
        length=int(rng.integers(max(3,mobile_count-3),mobile_count+1))
        if k%3==0:
            mobile=set(rng.choice(path,size=length,replace=False,p=weights).tolist())
        elif k%3==1:
            pivots=rng.choice(regions,size=3,replace=False)
            available=sorted({i for p in pivots for i in range(max(0,p-6),min(N,p+7))})
            mobile={path[i] for i in rng.choice(available,size=length,replace=False)}
        else:
            a,b=sorted(rng.choice(regions,size=2,replace=False).tolist())
            available=sorted(set(range(max(a-5,0),min(a+6,N)))|set(range(max(b-7,0),min(b+8,N))))
            mobile={path[i] for i in rng.choice(available,size=min(length,len(available)),replace=False)}
        yield 'unordered_reinsertion',[[node for node in path if node not in mobile],*[[node] for node in sorted(mobile)]],[]


def frontier_orders(path,donors,orbital,rng,count,suffix=None):
    low=orbital[:,0]<8e6
    inc=orbital[:,2]
    group=np.argmin(abs(inc[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    frozen=set(suffix or [])
    seeds=[path]+[donor for donor in donors if donor!=path]
    block_choices=[]
    for g in range(3):
        orders={tuple(node for node in seed if node not in frozen and low[node] and group[node]==g)
                for seed in seeds}
        parents=sorted(order for order in orders if order)
        if parents:
            reference=tuple(node for node in path if node not in frozen and low[node] and group[node]==g)
            block_choices.append([reference]+[p for p in parents if p!=reference])
    for k in range(count):
        ref=seeds[k%len(seeds)]
        order=[node for node in ref if node not in frozen and not low[node]]
        type_='anchor_rank'
        variant=k//len(seeds)
        if variant and variant%4 in (0,1):
            sign=1 if variant%8<4 else -1
            noise=rng.normal(0,.035 if variant%4==0 else .08,N)
            order.sort(key=lambda a:sign*inc[a]+noise[a])
            type_='orbital_rank'
        elif variant and variant%4==3:
            index={a:i for i,a in enumerate(order)}
            noise=rng.normal(0,2.8,N)
            order.sort(key=lambda a:index[a]+noise[a])
            type_='perturbed_rank'
        blocks=[]
        for choices in block_choices:
            selected=list(choices[0 if variant<2 else int(rng.integers(len(choices)))])
            if variant%8==7:
                point=int(rng.integers(len(selected)))
                selected=selected[point:]+selected[:point]
            blocks.append(selected)
        if suffix:
            blocks.append(suffix)
        assert len(blocks)==3
        yield type_,[order,*[[N+i] for i in range(len(blocks))]],blocks


def subset_partitions(path,donors,orbital,rng,count):
    low=orbital[:,0]<8e6
    inc=orbital[:,2]
    group=np.argmin(abs(inc[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    seeds=list(map(list,dict.fromkeys(map(tuple,[path]+donors))))
    for k in range(count):
        reference=seeds[k%len(seeds)]
        variant=k//len(seeds)
        high=[i for i in reference if not low[i]]
        blocks=[[i for i in reference if low[i] and group[i]==g] for g in range(3)]
        joints={}
        outer_count=0
        for a in reference:
            if low[a]:
                joints.setdefault(int(group[a]),outer_count)
            else:
                outer_count+=1
        kind='fixed_shell_partition'
        if variant%6 in (1,3,5):
            delta=int(rng.integers(1,8))*(-1 if k%2 else 1)
            central=min(joints,key=lambda g:abs(joints[g]-len(high)/2))
            joints[central]=int(np.clip(joints[central]+delta,1,len(high)-1))
            kind='mobile_central_partition'
        if variant%6==5:
            boundary=min(joints,key=joints.get) if k%2 else max(joints,key=joints.get)
            joints[boundary]=int(np.clip(joints[boundary]+(-1 if joints[boundary]>len(high)/2 else 1),0,len(high)))
            kind='high_endpoint_partition'
        if variant%6==4:
            sign=np.sign(inc[high[-1]]-inc[high[0]])
            noise=rng.normal(0,.044,N)
            high.sort(key=lambda node:sign*inc[node]+noise[node])
            kind='inclination_partition'
        deck=[]
        previous=0
        for coordinate,g in sorted((pos,g) for g,pos in joints.items())+[(len(high),None)]:
            portion=high[previous:coordinate]
            if portion:
                divisor=int(rng.integers(13,18)) if variant else 15
                if variant%6==2:
                    divisor=19
                count_parts=math.ceil(len(portion)/divisor)
                base,remainder=divmod(len(portion),count_parts)
                lengths=[base+(i<remainder) for i in range(count_parts)]
                if variant:
                    rng.shuffle(lengths)
                j=0
                for length in lengths:
                    deck.append(portion[j:j+length])
                    j+=length
            if g is not None:
                deck.append([N+g])
            previous=coordinate
        if len(deck)<=13:
            yield kind,deck,blocks


def sliding_partitions(path,donors,orbital,rng,count):
    low=orbital[:,0]<8e6
    inc=orbital[:,2]
    group=np.argmin(abs(inc[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    seeds=list(map(list,dict.fromkeys(map(tuple,[path]+donors))))
    for k in range(count):
        reference=seeds[k%len(seeds)]
        high=[i for i in reference if not low[i]]
        visit_order=list(dict.fromkeys(int(group[i]) for i in reference if low[i]))
        blocks=[[i for i in reference if low[i] and group[i]==g] for g in visit_order]
        first_polar=reference.index(blocks[1][0])
        center=sum(not low[i] for i in reference[:first_polar])
        variant=k//len(seeds)
        if variant%3==1:
            center+=int(rng.integers(-4,5))
        if variant%3==2:
            ranks={a:i for i,a in enumerate(high)}
            noise=rng.normal(0,1.6,N)
            high.sort(key=lambda a:ranks[a]+noise[a])
        if 6<center<len(high)-6:
            yield 'joint_partition_cuts',[high,[N],[N+1],[N+2]],blocks,center


def overlapping_partitions(path,donors,orbital,rng,count,parent_count):
    low=orbital[:,0]<8e6
    inc=orbital[:,2]
    group=np.argmin(abs(inc[:,None]-np.array([0,np.pi/2,np.pi])[None,:]),axis=1)
    seeds=list(map(list,dict.fromkeys(map(tuple,[path]+donors))))
    templates=[]
    for order in seeds:
        high=[a for a in order if not low[a]]
        orientation=tuple(dict.fromkeys(int(group[a]) for a in order if low[a]))
        low_orders=[[a for a in order if low[a] and group[a]==g] for g in orientation]
        center=sum(not low[a] for a in order[:order.index(low_orders[1][0])])
        if 6<center<len(high)-6:
            templates.append((orientation,high,low_orders,center))
    for k in range(count):
        orientation,high,blocks,center=templates[k%len(templates)]
        peers=[(p,rank) for o,rank,_,p in templates if o==orientation and rank!=high]
        peers=list(dict.fromkeys((p,tuple(rank)) for p,rank in peers))
        if k>=len(templates):
            rng.shuffle(peers)
        peers=peers[:parent_count]
        coordinates=[t for p,rank in peers for t in (p,*rank)]
        yield 'compatible_partition_subsets',[high,[N],[N+1],[N+2]],blocks,center,len(peers),*coordinates


def replay_candidate(stream,record,udp):
    rows=record['rows']
    path=[int(rows[0,0])]+rows[:,1].astype(int).tolist()
    s=candidate_schedule({'path':path,'dep':rows[:,2].tolist(),'tof':rows[:,3].tolist()})
    if s is None:
        return None,None
    decision,_=audit(udp,s)
    stream.write(json.dumps({'task':record['id'],'atlas_finish':record['score'],'strict':decision,
                             'solution':s})+'\n')
    stream.flush()
    return s,decision


def publish(directory,solution,score):
    payload=json.dumps(solution,indent=2)+'\n'
    fingerprint=hashlib.sha256(payload.encode()).hexdigest()[:10]
    filename=directory/f'{score:.14f}-{fingerprint}.json'
    proof_path=filename.with_suffix('.validation.json')
    if not filename.exists():
        with filename.open('x') as stream:
            stream.write(payload)
    if not proof_path.exists():
        proof=subprocess.run([sys.executable,'-B',ROOT/'main.py','--instance','medium','--mode','validate',
                              '--require-strict','--solution',filename],text=True,capture_output=True,check=True)
        with proof_path.open('x') as stream:
            stream.write(proof.stdout)
    return filename


def snapshot(args):
    if args.limit is None:
        _,reference,_=read_record('medium',INCUMBENT)
        args.limit=reference['dep'][-1]+reference['tof'][-1]
    data=np.load(args.atlas/'witnesses.npy',mmap_mode='r')
    options=[]
    with (args.run/'candidate_indices.txt').open() as stream:
        for line in stream:
            values=line.split()
            if len(values)!=5+N-1 or not line.endswith('\n'):
                continue
            task,score=int(values[0]),float(values[1])
            if score<args.limit:
                options.append((score,task,tuple(map(int,values[5:]))))
    if not options:
        print('SNAPSHOT no complete witness below',args.limit,flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    udp=load_evaluator('medium')
    with (args.out/'audits.jsonl').open('a') as log:
        for score,task,ids in sorted(set(options)):
            s,decision=replay_candidate(log,{'id':task,'score':score,'rows':data[list(ids)]},udp)
            if decision and decision['strict_valid'] and decision['fitness'][0]<args.limit:
                record=publish(args.out,s,decision['fitness'][0])
                print('SNAPSHOT',decision['fitness'][0],record,flush=True)
                if args.best_only:
                    break


def search(args):
    udp=load_evaluator('medium')
    args.seed_record=args.seed_record or (ROOT.parent.parent/'solutions/medium.json' if args.explicit_inputs else INCUMBENT)
    reference_file=args.reference or (args.seed_record if args.explicit_inputs else INCUMBENT)
    _,reference,_=read_record('medium',reference_file)
    pres, _ = audit(udp,reference)
    if not pres['strict_valid']:
        raise ValueError('The search reference must pass strict validation')
    baseline=pres['fitness'][0]
    if args.deadline is None:
        args.deadline=baseline+1e-10
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    _,current,_=read_record('medium',args.seed_record)
    old=np.r_[0,np.array(current['dep'])+current['tof']]
    duration=np.diff(old)
    magnitude=np.r_[duration[0],np.maximum(duration[:-1],duration[1:]),duration[-1]]
    labels=np.asarray(current['path'])
    # Delayed arcs nominate mobile targets but every vertex retains nonzero probability.
    weights=np.maximum(magnitude,.15)
    weights=weights/weights.sum()
    regions=np.unique(np.r_[np.argsort(magnitude)[-18:],np.arange(15,N-5,6)])
    donors=[]
    for path in ([] if args.explicit_inputs else source_records())+args.donor+[args.seed_record]:
        _,s,_=read_record('medium',path)
        if s['path'] not in donors:
            donors.append(s['path'])
    rng=np.random.default_rng(args.seed)
    tasks={}
    text=[]
    unique=set()
    if args.family=='insertion':
        schedules=exact_insertions(labels.tolist(),weights,regions,rng,args.tasks,args.mobile)
    elif args.family=='frontier':
        suffix=json.loads(args.terminal.read_text())['path'] if args.terminal else None
        schedules=frontier_orders(labels.tolist(),donors,udp.tomato_orbital_parameters,rng,args.tasks,suffix)
    elif args.family=='subsets':
        schedules=subset_partitions(labels.tolist(),donors,udp.tomato_orbital_parameters,rng,args.tasks)
    elif args.family=='grid':
        schedules=sliding_partitions(labels.tolist(),donors,udp.tomato_orbital_parameters,rng,args.tasks)
    elif args.family=='cover':
        nominated=[read_record('medium',filename)[1]['path'] for filename in args.donor]
        schedules=overlapping_partitions(labels.tolist(),nominated+donors,udp.tomato_orbital_parameters,rng,
                                         args.tasks,args.parents)
    elif args.family=='tail':
        if not args.terminal:
            raise ValueError('A partial terminal record is required for terminal search')
        suffix=json.loads(args.terminal.read_text())['path']
        schedules=terminal_orders(labels.tolist(),donors,udp.tomato_orbital_parameters,rng,args.tasks,suffix)
    elif args.family=='blocks':
        schedules=block_orders(labels.tolist(),donors,udp.tomato_orbital_parameters,rng,args.tasks)
    else:
        schedules=((family,decks,[]) for family,decks in split_orders(labels.tolist(),donors,weights,regions,rng,args.tasks))
    for family,decks,blocks,*metadata in schedules:
        signature=(tuple(tuple(deck) for deck in decks),tuple(tuple(deck) for deck in blocks),tuple(metadata))
        if signature in unique or (args.family!='subsets' and math.prod(len(deck)+1 for deck in decks)>args.cells):
            continue
        unique.add(signature)
        index=len(tasks)
        tasks[index]=family
        parts=[index,-len(decks) if blocks else len(decks)]
        if blocks:
            parts.append(len(blocks))
            for j,block in enumerate(blocks):
                locked=args.terminal and args.family in ('tail','frontier') and j==len(blocks)-1
                parts.extend([(-1 if locked else 1)*len(block),*block])
        for deck in decks:
            parts.extend([len(deck),*deck])
        parts.extend(metadata)
        text.append(' '.join(map(str,parts)))
    listing=args.out/'jobs.txt'
    listing.write_text('\n'.join(text)+'\n')
    (args.out/'families.json').write_text(json.dumps(tasks)+'\n')
    exe=args.out/'ordered-merge'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp',Path(__file__).with_name('ordered_merge.cpp'),'-o',exe],check=True)
    data=np.load(args.atlas/'witnesses.npy',mmap_mode='r')
    print('SEARCH','jobs',len(tasks),'deadline',args.deadline,'workers',args.workers,flush=True)
    begin=time.monotonic()
    with (args.out/'engine.log').open('x') as log, (args.out/'candidate_indices.txt').open('x') as raw:
        command=[exe,args.atlas/'profiles.bin',listing,str(args.deadline),str(args.cells),str(args.workers),
                 str(args.seconds),str(args.budget)]
        if args.family=='frontier':
            command.extend(map(str,(args.width,args.beam,args.lag_weight)))
        elif args.family=='subsets':
            command.extend(('-1','0','0'))
        elif args.family=='grid':
            command.extend(('-2',str(args.grid_step),str(args.jitter),str(args.tail_span)))
        elif args.family=='cover':
            command.extend(('-3',str(args.grid_step),str(args.jitter),str(args.tail_span)))
        subprocess.run(command,stdout=raw,stderr=log,check=True)
    strict_best=baseline
    stats=defaultdict(lambda:[0,0,0,0,math.inf])
    nominees=[]
    seen=set()
    with (args.out/'candidate_indices.txt').open() as stream:
        for line in stream:
            i,s,e,labels,lookups,*ids=line.split()
            i,s,e=int(i),float(s),int(e)
            bucket=stats[tasks[i]]
            bucket[0]+=1
            bucket[2]+=int(labels)
            bucket[3]+=int(lookups)
            if math.isfinite(s):
                bucket[1]+=1
                bucket[4]=min(bucket[4],s)
                sig=tuple(map(int,ids))
                if sig not in seen:
                    seen.add(sig)
                    nominees.append((s,i,sig))
    nominees.sort(key=lambda row:(row[0],row[1]))
    best_order=None
    donor_orders=set()
    retained=0
    if args.retain:
        (args.out/'variants').mkdir()
    with (args.out/'audits.jsonl').open('x') as stream:
        selection=nominees[:args.audit_limit] if args.audit_limit else nominees
        for s,i,ids in selection:
            if s>=baseline and best_order is not None and retained>=args.retain:
                break
            witnesses=data[list(ids)]
            order=(int(witnesses[0,0]),*witnesses[:,1].astype(int).tolist())
            if s>=baseline and order in donor_orders:
                continue
            result,decision=replay_candidate(stream,{'id':i,'score':s,'rows':witnesses},udp)
            if result is not None and i==nominees[0][1] and args.budget>5:
                (args.out/'diagnostic.json').write_text(json.dumps({'solution':result,'strict_replay':decision},indent=2)+'\n')
            if decision and decision['strict_valid']:
                donor_orders.add(order)
                if retained<args.retain:
                    with (args.out/'variants'/f'{retained:03d}.json').open('x') as record:
                        json.dump(result,record,indent=2)
                    retained+=1
                if best_order is None:
                    best_order=result
                    with (args.out/'best_verified.json').open('x') as record:
                        json.dump(best_order,record,indent=2)
                score=decision['fitness'][0]
                if score<baseline:
                    filename=publish(args.out,result,score)
                    if score<strict_best:
                        strict_best=score
                        print('STRICT IMPROVEMENT',score,filename,flush=True)
    report={'best':strict_best,'best_finite':nominees[0][0] if nominees else None,'unique_complete':len(nominees),'retained_routes':retained,'seconds':time.monotonic()-begin,
            'families':{name:[*row[:4],row[4] if math.isfinite(row[4]) else None] for name,row in stats.items()}}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('RESULT',report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('atlas')
    prepare.add_argument('--out',type=Path,required=True)
    prepare.add_argument('--bank',type=Path,action='append',default=[])
    prepare.add_argument('--prior-atlas',type=Path)
    prepare.add_argument('--anchor',type=Path,action='append',default=[])
    prepare.add_argument('--partial',type=Path,action='append',default=[])
    prepare.add_argument('--horizon',type=float,default=165)
    prepare.add_argument('--explicit-inputs',action='store_true',help='Build with supplied banks and anchors only')
    incremental=commands.add_parser('augment')
    incremental.add_argument('--out',type=Path,required=True)
    incremental.add_argument('--prior-atlas',type=Path,required=True)
    incremental.add_argument('--bank',type=Path,action='append',required=True)
    incremental.add_argument('--horizon',type=float,default=165)
    run=commands.add_parser('search')
    run.add_argument('--out',type=Path,required=True)
    run.add_argument('--atlas',type=Path,required=True)
    run.add_argument('--seed-record',type=Path)
    run.add_argument('--donor',type=Path,action='append',default=[])
    run.add_argument('--deadline',type=float)
    run.add_argument('--reference',type=Path,help='Strict solution to use as the baseline')
    run.add_argument('--explicit-inputs',action='store_true',help='Use only the seed and explicit donors')
    run.add_argument('--tasks',type=int,default=8000)
    run.add_argument('--cells',type=int,default=380000)
    run.add_argument('--workers',type=int,default=8)
    run.add_argument('--seconds',type=float,default=720)
    run.add_argument('--seed',type=int,default=261207)
    run.add_argument('--family',choices=('shuffles','blocks','tail','insertion','frontier','subsets','grid','cover'),default='shuffles')
    run.add_argument('--terminal',type=Path)
    run.add_argument('--budget',type=int,choices=(5,6),default=5)
    run.add_argument('--audit-limit',type=int,default=0)
    run.add_argument('--retain',type=int,default=0)
    run.add_argument('--mobile',type=int,choices=range(4,13),default=10)
    run.add_argument('--width',type=int,choices=range(1,31),default=14)
    run.add_argument('--beam',type=int,default=1400,help='labels per shell set and layer, or zero for exact width search')
    run.add_argument('--lag-weight',type=float,default=.035)
    run.add_argument('--grid-step',type=int,choices=range(10,19),default=15)
    run.add_argument('--jitter',type=int,choices=range(4),default=1)
    run.add_argument('--parents',type=int,choices=range(1,6),default=3)
    run.add_argument('--tail-span',type=int,choices=(0,18,19,20,21,22),default=0)
    checkpoint=commands.add_parser('snapshot')
    checkpoint.add_argument('--atlas',type=Path,required=True)
    checkpoint.add_argument('--run',type=Path,required=True)
    checkpoint.add_argument('--out',type=Path,required=True)
    checkpoint.add_argument('--limit',type=float)
    checkpoint.add_argument('--best-only',action='store_true')
    args=parser.parse_args()
    {'atlas':atlas,'augment':augment,'search':search,'snapshot':snapshot}[args.command](args)


if __name__=='__main__':
    main()
