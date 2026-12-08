#!/usr/bin/env python3
"""Plot orbital geometry and rendezvous order from saved KTTSP solutions.

The dashed straight connections are schematic, NOT Lambert trajectories.
No optimization or new solution validation is performed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

MU = 4.9048695e12  # m^3 / s^2, ESA evaluator
R_MOON = 1737.4  # km
SIZES = {'easy':49, 'medium':181, 'hard':1051}


def read_problem(path):
    rows, epoch = [], None
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('c'):
            continue
        if line.startswith('p '):
            epoch = float(line.split()[2])
        else:
            rows.append([float(x) for x in line.split()])
    elements = np.asarray(rows, dtype=float)
    if epoch is None or elements.ndim != 2 or elements.shape[1] != 6 or not np.isfinite(elements).all():
        raise ValueError(f'Invalid orbital data: {path}')
    if np.any(elements[:,0] <= 0) or np.any((elements[:,1]<0)|(elements[:,1]>=1)):
        raise ValueError(f'Expected elliptic Keplerian orbits: {path}')
    return epoch, elements


def basis(elements):
    _, _, inc, node, peri, _ = np.moveaxis(elements, -1, 0)
    p = np.stack((np.cos(node)*np.cos(peri)-np.sin(node)*np.sin(peri)*np.cos(inc),
                  np.sin(node)*np.cos(peri)+np.cos(node)*np.sin(peri)*np.cos(inc),
                  np.sin(peri)*np.sin(inc)), axis=-1)
    q = np.stack((-np.cos(node)*np.sin(peri)-np.sin(node)*np.cos(peri)*np.cos(inc),
                  -np.sin(node)*np.sin(peri)+np.cos(node)*np.cos(peri)*np.cos(inc),
                  np.cos(peri)*np.sin(inc)), axis=-1)
    return p,q


def points(elements, ecc):
    a,e = elements[...,0], elements[...,1]
    p,q = basis(elements)
    return (a*(np.cos(ecc)-e))[...,None]*p/1000 + (a*np.sqrt(1-e*e)*np.sin(ecc))[...,None]*q/1000


def read_record(path, n):
    raw = json.loads(path.read_text(encoding='utf-8'))
    from main import decode
    sol = decode(raw, n)
    route = np.asarray(sol.get('path', raw.get('path')))
    if route.shape != (n,) or route.dtype.kind not in 'iu' or not np.array_equal(np.sort(route), np.arange(n)):
        raise ValueError(f'Invalid path: {path}')
    dep,tof = np.asarray(sol['dep'],float),np.asarray(sol['tof'],float)
    if dep.shape != (n-1,) or tof.shape != (n-1,) or not np.isfinite(np.r_[dep,tof]).all():
        raise ValueError(f'Invalid schedule: {path}')
    if np.any(dep<0) or np.any(tof<=0) or np.any(dep[1:]<dep[:-1]+tof[:-1]-1e-9):
        raise ValueError(f'Invalid chronology: {path}')
    return route,dep,tof


def render(name, elements, positions, epochs, out, max_orbits):
    n = len(elements)
    # Sample orbit curves evenly across sorted inclination, not visit markers.
    order = np.argsort(elements[:,2], kind='stable')
    selected = order[np.linspace(0,n-1,min(n,max_orbits),dtype=int)]
    theta = np.linspace(0,2*np.pi,181)
    curves = points(elements[selected,None,:], theta[None,:])
    fig = plt.figure(figsize=(10,8), facecolor='white')
    ax = fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Line3DCollection(curves, colors='#8a96a4', linewidths=.55, alpha=.19))
    u,v = np.meshgrid(np.linspace(0,2*np.pi,50), np.linspace(0,np.pi,26))
    ax.plot_surface(R_MOON*np.cos(u)*np.sin(v), R_MOON*np.sin(u)*np.sin(v), R_MOON*np.cos(v), color='#b9bfc6',alpha=.85,linewidth=0)
    ax.plot(*positions.T, color='#53647b',linestyle='--',linewidth=.65,alpha=.30)
    scatter = ax.scatter(*positions.T,c=epochs,cmap='viridis',norm=Normalize(0,epochs[-1]),s=24 if n<100 else 9,depthshade=False,linewidths=0)
    ax.scatter(*positions[0],c='#0072b2',s=72,marker='^',edgecolors='white',depthshade=False)
    ax.scatter(*positions[-1],c='#d55e00',s=72,marker='s',edgecolors='white',depthshade=False)
    radius = float(np.max(elements[:,0]*(1+elements[:,1]))/1000)*1.05
    ax.set(xlim=(-radius,radius),ylim=(-radius,radius),zlim=(-radius,radius),xlabel='X (km)',ylabel='Y (km)',zlabel='Z (km)')
    ax.set_box_aspect((1,1,1)); ax.view_init(elev=25,azim=40)
    ax.set_title(f'{name.title()} | {n:,} targets | {epochs[-1]:.3f} days',fontsize=15,pad=20)
    fig.colorbar(scatter,ax=ax,shrink=.65,pad=.08,label='Rendezvous epoch (days)')
    ax.legend(handles=[Line2D([0],[0],color='#8a96a4',label=f'Target orbits ({len(selected)} of {n})'),Line2D([0],[0],color='#53647b',ls='--',label='Visit order (schematic)'),Line2D([0],[0],marker='^',color='#0072b2',ls='None',label='Start'),Line2D([0],[0],marker='s',color='#d55e00',ls='None',label='Finish')],loc='upper left',frameon=False,fontsize=9)
    fig.text(.5,.025,'Moon-centered inertial coordinates. Straight connections are not spacecraft trajectories.',ha='center',fontsize=9,color='#4b5563')
    fig.subplots_adjust(left=.02,right=.93,bottom=.09,top=.93)
    path=out/f'{name}_orbits_3d.png'; fig.savefig(path,dpi=160,facecolor='white'); plt.close(fig)
    print('SAVED',path,flush=True)



def render_interactive(name, elements, positions, epochs, route, out, max_orbits):
    import plotly.graph_objects as go

    n = len(elements)
    order = np.argsort(elements[:, 2], kind="stable")
    selected = order[np.linspace(
        0, n-1, min(n, max_orbits), dtype=int
    )]

    theta = np.linspace(0, 2*np.pi, 181)
    curves = points(elements[selected, None, :], theta[None, :])

    fig = go.Figure()

    x, y, z = [], [], []
    for curve in curves:
        x.extend(curve[:, 0].tolist() + [None])
        y.extend(curve[:, 1].tolist() + [None])
        z.extend(curve[:, 2].tolist() + [None])

    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode="lines",
        line=dict(color="#94a3b8", width=1),
        opacity=0.25,
        name=f"Target orbits ({len(selected)}/{n})",
        hoverinfo="skip"
    ))

    u, v = np.meshgrid(
        np.linspace(0, 2*np.pi, 60),
        np.linspace(0, np.pi, 30)
    )

    fig.add_trace(go.Surface(
        x=R_MOON*np.cos(u)*np.sin(v),
        y=R_MOON*np.sin(u)*np.sin(v),
        z=R_MOON*np.cos(v),
        colorscale=[[0, "#a1a1aa"], [1, "#a1a1aa"]],
        showscale=False,
        opacity=0.95,
        name="Moon",
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode="lines",
        line=dict(color="#64748b", width=2, dash="dash"),
        name="Visit order (schematic)",
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode="markers",
        marker=dict(
            size=5 if n < 100 else 3,
            color=epochs,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Day")
        ),
        customdata=np.column_stack((route, np.arange(1, n+1))),
        hovertemplate=(
            "Target: %{customdata[0]:.0f}<br>"
            "Visit: %{customdata[1]:.0f}<br>"
            "Day: %{marker.color:.6f}<br>"
            "X: %{x:.2f} km<br>"
            "Y: %{y:.2f} km<br>"
            "Z: %{z:.2f} km<extra></extra>"
        ),
        name="Rendezvous"
    ))

    for i, label, color in [
        (0, "Start", "#22c55e"),
        (-1, "Finish", "#ef4444")
    ]:
        fig.add_trace(go.Scatter3d(
            x=[positions[i, 0]],
            y=[positions[i, 1]],
            z=[positions[i, 2]],
            mode="markers",
            marker=dict(size=8, color=color, symbol="diamond"),
            name=label
        ))

    radius = float(np.max(elements[:, 0] *
                           (1 + elements[:, 1])) / 1000) * 1.05

    fig.update_layout(
        title=f"KTTSP | {name.title()} | {n:,} targets | "
              f"{epochs[-1]:.6f} days",
        template="plotly_dark",
        scene=dict(
            xaxis=dict(title="X (km)", range=[-radius, radius]),
            yaxis=dict(title="Y (km)", range=[-radius, radius]),
            zaxis=dict(title="Z (km)", range=[-radius, radius]),
            aspectmode="cube"
        ),
        margin=dict(l=0, r=0, t=65, b=50),
        annotations=[dict(
            text="Moon-centered inertial coordinates. "
                 "Dashed connections are schematic, not Lambert trajectories.",
            x=0.5, y=0, xref="paper", yref="paper",
            showarrow=False
        )]
    )


    # Animate mission progress using actual rendezvous epochs.
    frame_times = np.linspace(0, epochs[-1], 101)
    frames = []

    fig.data[3].marker.cmin = 0
    fig.data[3].marker.cmax = float(epochs[-1])

    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[],
        mode="markers",
        marker=dict(size=9, color="#facc15"),
        name="Latest rendezvous"
    ))

    for i, day in enumerate(frame_times):
        k = int(np.searchsorted(epochs, day, side="right"))
        visited = positions[:k]
        latest = positions[k-1:k] if k else positions[:0]

        frames.append(go.Frame(
            name=str(i),
            traces=[2, 3, 6],
            data=[
                go.Scatter3d(
                    x=visited[:, 0],
                    y=visited[:, 1],
                    z=visited[:, 2]
                ),
                go.Scatter3d(
                    x=visited[:, 0],
                    y=visited[:, 1],
                    z=visited[:, 2],
                    marker=dict(color=epochs[:k]),
                    customdata=np.column_stack(
                        (route[:k], np.arange(1, k+1))
                    )
                ),
                go.Scatter3d(
                    x=latest[:, 0],
                    y=latest[:, 1],
                    z=latest[:, 2]
                )
            ],
            layout=go.Layout(
                title_text=(
                    f"KTTSP | {name.title()} | "
                    f"Day {day:.2f} | "
                    f"Visited {k}/{n}"
                )
            )
        ))

    fig.frames = frames

    # Start with the complete itinerary visible; Reset shows the first epoch.
    for index, trace in zip(frames[-1].traces, frames[-1].data):
        fig.data[index].update(trace.to_plotly_json())

    fig.update_layout(
        title_text=frames[-1].layout.title.text,
        uirevision="mission-camera",
        margin=dict(l=0, r=0, t=110, b=120),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0, y=1.08,
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=100, redraw=True),
                        transition=dict(duration=0),
                        fromcurrent=False
                    )]
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=False),
                        transition=dict(duration=0)
                    )]
                ),
                dict(
                    label="Reset",
                    method="animate",
                    args=[["0"], dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0)
                    )]
                )
            ]
        )],
        sliders=[dict(
            active=len(frame_times)-1,
            currentvalue=dict(prefix="Mission day: "),
            steps=[
                dict(
                    label=f"{day:.1f}",
                    method="animate",
                    args=[[str(i)], dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0)
                    )]
                )
                for i, day in enumerate(frame_times)
            ]
        )]
    )

    fig.layout.annotations[0].y = -0.18

    target = out / f"{name}_orbits_3d.html"
    fig.write_html(str(target), include_plotlyjs=True, auto_open=False)
    print("SAVED", target, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'problems')
    p.add_argument('--solutions',type=Path,default=Path(__file__).resolve().parents[2] / 'solutions')
    p.add_argument('--solution',type=Path,help='Override the solution for a single selected instance')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2] / 'plots')
    p.add_argument('--instances',nargs='+',choices=list(SIZES),default=list(SIZES))
    p.add_argument('--max-orbits',type=int,default=100)
    p.add_argument("--interactive", action="store_true")
    args=p.parse_args()
    if args.max_orbits<1: p.error('--max-orbits must be positive')
    if args.solution and len(args.instances)!=1: p.error('--solution requires a single instance')
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.instances:
        t0,elements=read_problem(args.data/f'{name}.kttsp')
        if len(elements)!=SIZES[name]: raise ValueError(f'Unexpected target count for {name}')
        route,dep,tof=read_record(args.solution or args.solutions/f'{name}.json',len(elements))
        epochs=np.r_[dep[0],dep+tof]
        e=elements[route]
        # Same mean-anomaly convention as the PyKEP-integrated GPU generator.
        mean=(e[:,5]+np.sqrt(MU/e[:,0]**3)*(epochs-t0)*86400)%(2*np.pi)
        ecc=mean.copy()
        for _ in range(16): ecc-=(ecc-e[:,1]*np.sin(ecc)-mean)/(1-e[:,1]*np.cos(ecc))
        if np.max(np.abs(ecc-e[:,1]*np.sin(ecc)-mean))>1e-10: raise RuntimeError('Kepler solve did not converge')
        pos=points(e,ecc)
        render(name,elements,pos,epochs,args.out,args.max_orbits)
        if args.interactive:
            render_interactive(name,elements,pos,epochs,route,args.out,args.max_orbits)

if __name__=='__main__': main()
