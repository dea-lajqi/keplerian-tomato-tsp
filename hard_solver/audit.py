"""Independently replay Hard records and measure the principal bottlenecks."""
import argparse
from collections import defaultdict
from pathlib import Path
from decimal import Decimal
import hashlib
import json
import math
import runpy
import sys



def audit(directory: Path):
    from hard_solver.solver import official, structure, validate, save

    udp=official()
    low,high,bounds=structure(udp)
    sparse={group[0] for group in high if len(group)==1}
    results=[]
    for file in sorted(directory.glob("*/record_*.json")):
        raw=json.loads(file.read_text())
        fit,legs=validate(udp,raw["path"],raw["transfers"])
        sections=defaultdict(lambda: {"flight_days":0., "wait_days":0., "legs":0})
        clock=0.
        for a,b,d,f,dv in legs:
            h1=udp.tomato_orbital_parameters[a,0]>8e6
            h2=udp.tomato_orbital_parameters[b,0]>8e6
            shell=("crossing" if h1!=h2 else ("low_shell" if not h1 else
                   ("high_corridors" if a in sparse or b in sparse else "high_clusters")))
            row=sections[shell]
            row["flight_days"]+=f
            row["wait_days"]+=d-clock
            row["legs"]+=1
            clock=d+f
        results.append({"path":str(file),"fitness":fit,"method":raw["method"],
                        "exceptions":[leg for leg in legs if leg[4]>100],
                        "sections":sections, "longest_flights":sorted(legs,key=lambda l:-l[3])[:10]})
    best=min(results,key=lambda row:row["fitness"][0])
    runs=[{"directory":str(file.parent),**json.loads(file.read_text())}
          for file in sorted(directory.glob("*/checkpoint*.json"))]
    data={"best":best,"records":results,"runs":runs,"geometry":bounds,
          "low_group_sizes":list(map(len,low)),
          "dense_high_sizes":[len(g) for g in high if len(g)>1],
          "sparse_high_count":len(sparse)}
    save(directory/"report.json",data)
    print(best["fitness"],best["path"],flush=True)


def kepler_state(elements, days, mu, np):
    """Evaluate the official mean-anomaly convention independently of planet.eph."""
    a, e, inc, raan, peri, mean = elements
    mean = math.remainder(mean + math.sqrt(mu/a**3)*86400*days, math.tau)
    anomaly = mean
    for _ in range(6):
        anomaly -= (anomaly-e*math.sin(anomaly)-mean)/(1-e*math.cos(anomaly))
    c, s = math.cos(anomaly), math.sin(anomaly)
    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(peri), math.sin(peri)
    u = np.array([co*cw-so*sw*ci, so*cw+co*sw*ci, sw*si])
    v = np.array([-co*sw-so*cw*ci, -so*sw+co*cw*ci, cw*si])
    ratio = math.sqrt(1-e*e)
    return (a*((c-e)*u+ratio*s*v),
            (math.sqrt(mu/a)/(1-e*c))*(-s*u+ratio*c*v))


def final_audit(fresh: Path, solution: Path):
    """Replay and independently check a single saved record in an isolated process."""
    import numpy as np
    import pykep as pk
    import scipy

    evaluator = fresh/"evaluator.py"
    instance = fresh/"data/spoc4/kttsp/problems/hard.kttsp"
    env = runpy.run_path(str(evaluator))
    udp = env["udp"]
    if udp.file_path.resolve()!=instance.resolve():
        raise ValueError("Evaluator resolved an instance outside the isolated bundle")
    lines = instance.read_text().splitlines()
    header = next(line.split() for line in lines if line.startswith("p "))
    epoch, min_flight, horizon, normal, exceptional, budget = map(Decimal,header[2:])
    elements = np.array([[float(x) for x in line.split()] for line in lines
                         if line.strip() and not line.startswith(("p ","c"))])
    raw = json.loads(solution.read_text(),parse_float=Decimal)
    order, legs = raw["path"], raw["transfers"]
    n = len(elements)
    if n!=1051 or len(order)!=n or len(legs)!=n-1:
        raise ValueError("Invalid chromosome dimensions")
    if any(type(x) is not int for x in order) or sorted(order)!=list(range(n)):
        raise ValueError("Invalid permutation")
    if any(len(row)!=5 or any(type(x) is not int for x in row[:2])
           or row[:2]!=order[i:i+2] for i,row in enumerate(legs)):
        raise ValueError("Transfer endpoints do not match zero-based order")
    if any(not isinstance(x,(int,Decimal)) or not math.isfinite(x)
           for row in legs for x in row[2:]):
        raise ValueError("Non-finite transfer field")
    if not np.isfinite(elements).all() or pk.DAY2SEC!=86400 or epoch!=0:
        raise ValueError("Unexpected units or non-finite orbital elements")
    departures, flights, recorded = ([float(row[i]) for row in legs] for i in (2,3,4))
    fields = departures+flights+order
    official = udp.fitness(fields)
    low, high = udp.get_bounds()
    bounds_bad = sum(not lo<=x<=hi for lo,x,hi in zip(low,fields,high))
    horizon_bad = sum(d+f>float(horizon) for d,f in zip(departures,flights))
    arrival = departures[-1]+flights[-1]
    waits = [departures[i+1]-(d+f) for i,(d,f) in enumerate(zip(departures[:-1],flights))]
    decimal_waits = [legs[i+1][2]-row[2]-row[3] for i,row in enumerate(legs[:-1])]
    mus = env["MU_MOON"]
    computed = []
    exceptions = []
    ephemeris_error = [0.,0.]
    closure_error = [0.,0.]
    global_pericentre = math.inf
    for i,(a,b,*_) in enumerate(legs):
        d,f = departures[i],flights[i]
        r0,v0 = kepler_state(elements[a],d,mus,np)
        r1,v1 = kepler_state(elements[b],d+f,mus,np)
        for body,clock,r,v in ((a,d,r0,v0),(b,d+f,r1,v1)):
            pr,pv = udp.tomatoes[body].eph(clock)
            ephemeris_error[0] = max(ephemeris_error[0],math.dist(r,pr))
            ephemeris_error[1] = max(ephemeris_error[1],math.dist(v,pv))
        choices=[]
        for clockwise in (False,True):
            try:
                arc=pk.lambert_problem(tuple(r0),tuple(r1),f*86400,mus,clockwise,udp.max_revs)
            except (ValueError,RuntimeError):
                continue
            for velocity,landing in zip(arc.get_v1(),arc.get_v2()):
                dv=math.dist(velocity,v0)+math.dist(landing,v1)
                if math.isfinite(dv):
                    choices.append((dv,velocity,landing))
        dv,velocity,landing=min(choices,key=lambda x:x[0])
        measured=float(udp.compute_transfer(a,b,d,f))
        computed.append((measured,dv))
        if measured>float(normal) or dv>float(normal):
            exceptions.append({"index":i,"edge":[a,b],"official_dv":measured,
                               "independent_dv":dv,"margin":float(exceptional)-max(measured,dv)})
        end_r,end_v=pk.propagate_lagrangian(tuple(r0),velocity,f*86400,mus)
        closure_error[0]=max(closure_error[0],math.dist(end_r,r1))
        closure_error[1]=max(closure_error[1],math.dist(end_v,landing))
        angular=np.cross(r0,velocity)
        eccentric=np.linalg.norm(np.cross(velocity,angular)/mus-r0/np.linalg.norm(r0))
        global_pericentre=min(global_pericentre,float(np.dot(angular,angular)/(mus*(1+eccentric))))
    normals=[(max(pair),i) for i,pair in enumerate(computed)
             if max(pair)<=float(normal)]
    max_normal, normal_index=max(normals)
    print(json.dumps({
        "official_fitness":official,"independent_arrival":arrival,
        "decimal_arrival_days":str(legs[-1][2]+legs[-1][3]),
        "maximum_esa_chronology_violation_days":max(0.,-min(waits)-1e-6),
        "strict_decimal_chronology_pass":min(decimal_waits)>=0,
        "input_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (evaluator,instance,solution)},
        "versions":{"python":sys.version.split()[0],"pykep":pk.version,
                    "numpy":np.__version__,"scipy":scipy.__version__},
        "unique_targets":len(set(order)),"transfer_count":len(legs),
        "time":{"bound_violations":bounds_bad,"arrival_after_horizon":horizon_bad,
                "minimum_departure":min(departures),"minimum_flight_seconds":min(flights)*86400,
                "minimum_float_wait_days":min(waits),"float_negative_waits":sum(x<0 for x in waits),
                "minimum_decimal_wait_days":str(min(decimal_waits)),
                "decimal_negative_waits":sum(x<0 for x in decimal_waits),
                "negative_decimal_wait_indices":[i for i,x in enumerate(decimal_waits) if x<0],
                "flight_days":math.fsum(flights),"wait_including_initial_days":arrival-math.fsum(flights),
                "mission_horizon_margin_days":float(horizon)-arrival},
        "impulses":{"normal_count":len(normals),"normal_max":max_normal,
                    "normal_limiting_edge":legs[normal_index][:2],
                    "normal_margin":float(normal)-max_normal,
                    "exceptions":exceptions,"exception_budget":int(budget),
                    "maximum_official_vs_independent_delta":max(abs(x-y) for x,y in computed),
                    "threshold_class_disagreements":sum((x>float(normal))!=(y>float(normal)) for x,y in computed),
                    "maximum_saved_vs_official_delta":max(abs(z-x) for z,(x,y) in zip(recorded,computed))},
        "position_velocity_errors":{"independent_ephemeris":ephemeris_error,
                                    "lambert_coast_closure":closure_error},
        "minimum_transfer_conic_pericentre_m":global_pericentre,
        "reference_moon_radius_m":env["R_MOON"],
    },indent=2,allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path)
    p.add_argument("--fresh",type=Path)
    p.add_argument("--solution",type=Path)
    args=p.parse_args()
    if args.fresh and args.solution and not args.directory:
        final_audit(args.fresh.resolve(),args.solution.resolve())
    elif args.directory and not args.fresh and not args.solution:
        audit(args.directory)
    else:
        p.error("Specify --directory or both --fresh and --solution")
