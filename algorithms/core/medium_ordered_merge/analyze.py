"""Report the orbital shell bound and audited changes between complete tours."""
import argparse
import json
from pathlib import Path

import numpy as np

from campaign import INCUMBENT, load_evaluator, read_record
from native_calendar import orbital_groups


def describe(udp,path):
    _,route,_=read_record('medium',path)
    vertices=route['path']
    release=np.r_[0,np.asarray(route['dep'])+route['tof']]
    impulse=np.asarray([udp.compute_transfer(a,b,d,t) for a,b,d,t in
                        zip(vertices,vertices[1:],route['dep'],route['tof'])])
    return vertices,release,impulse


def exceptions(vertices,clock,impulse,low,lower):
    stages=[]
    for i in np.flatnonzero(impulse>100):
        a,b=vertices[i:i+2]
        stages.append({'leg':int(i),'pair':[a,b],'ready':float(clock[i]),'arrival':float(clock[i+1]),
                       'delta_v_m_s':float(impulse[i]),'geometric_floor_m_s':float(lower[a,b]),
                       'shell_crossing':bool(low[a]!=low[b])})
    return stages


def compare(udp,reference,record):
    base,old_clock,old_v=describe(udp,reference)
    path,clock,v=describe(udp,record)
    low,group,inc,lower=orbital_groups(udp)
    cross=low[:,None]!=low[None,:]
    between=low[:,None]&low[None,:]&(group[:,None]!=group[None,:])
    outer=~low
    degree=np.count_nonzero(lower[outer][:,outer]<=100,axis=1)
    period=2*np.pi*np.sqrt(udp.tomato_orbital_parameters[:,0]**3/udp.tomatoes[0].mu_central_body)/86400
    old_index={a:i for i,a in enumerate(base)}
    same=set(zip(base,base[1:]))&set(zip(path,path[1:]))
    transitions=[]
    for i,(a,b) in enumerate(zip(path,path[1:])):
        if low[a]!=low[b]:
            transitions.append({'leg':i,'pair':[a,b],'arrival':float(clock[i+1]),
                                'reference_arrival_at_target':float(old_clock[old_index[b]])})
    largest=sorted(({'target':a,'gain_days':float(old_clock[old_index[a]]-clock[i]),
                     'reference_arrival':float(old_clock[old_index[a]]),'arrival':float(clock[i])}
                    for i,a in enumerate(path)),key=lambda row:-row['gain_days'])[:12]
    return {
        'reference':str(reference),'record':str(record),'finish':float(clock[-1]),
        'gain_days':float(old_clock[-1]-clock[-1]),'changed_directed_transfers':180-len(same),
        'orbit':{'target_count':len(path),'group_sizes':[int(np.count_nonzero(low&(group==k))) for k in range(3)],
                 'high_count':int(np.count_nonzero(outer)),'minimum_shell_crossing_m_s':float(lower[cross].min()),
                 'minimum_between_low_groups_m_s':float(lower[between].min()),
                 'high_degree_min_median_max':[int(degree.min()),float(np.median(degree)),int(degree.max())],
                 'low_period_days':[float(period[low].min()),float(period[low].max())],
                 'high_period_days':[float(period[outer].min()),float(period[outer].max())]},
        'exceptions':exceptions(path,clock,v,low,lower),'reference_exceptions':exceptions(base,old_clock,old_v,low,lower),
        'crossing_times':transitions,'largest_target_advances':largest,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',type=Path)
    parser.add_argument('--reference',type=Path,default=INCUMBENT)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    data=json.dumps(compare(load_evaluator('medium'),args.reference,args.record),indent=2)+'\n'
    if args.out:
        with args.out.open('x') as stream:
            stream.write(data)
    print(data,end='')


if __name__=='__main__':
    main()
