"""Periodic graph topology and explicit geometric D–H···A searches."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from .periodic_scene import adjacency,wrap_fractional,value_measure
from .site_science import matches,validate_selector,lattice_matrix

@dataclass
class Component:
    sites:list
    images:dict
    winding_vectors:list
    dimension:int

def periodic_components(n,edges):
    """Classify connected periodic nets by rank of independent cycle winding
    vectors. Finite rank-0 molecules may straddle the input-cell boundary."""
    graph=adjacency(n,edges);seen=set();out=[]
    for root in range(n):
        if root in seen:continue
        potentials={root:np.zeros(3,dtype=int)};queue=deque([root]);winds=set();seen.add(root)
        while queue:
            i=queue.popleft()
            for j,t,_ in graph[i]:
                predicted=potentials[i]+t
                if j not in potentials:
                    potentials[j]=predicted;seen.add(j);queue.append(j)
                else:
                    w=tuple(int(x) for x in predicted-potentials[j])
                    if any(w):winds.add(min(w,tuple(-x for x in w)))
        dimension=int(np.linalg.matrix_rank(np.array(sorted(winds),float),tol=1e-8)) if winds else 0
        out.append(Component(sorted(potentials),{i:tuple(map(int,t)) for i,t in potentials.items()},sorted(winds),dimension))
    return out

@dataclass(frozen=True)
class HydrogenBond:
    donor:int
    hydrogen:int
    acceptor:int
    donor_image:tuple
    acceptor_image:tuple
    dh:float
    ha:float
    da:float
    angle:float

def hydrogen_bonds(frac,lattice,sites,edges,donors=("O","N","F"),acceptors=("O","N","F"),dh_max=1.3,ha_max=2.5,da_max=3.5,angle_min=150.):
    """Geometric candidates only; no chemical valence/energy assignment.
    H is in the reference cell; D and A explicitly use periodic images."""
    f=wrap_fractional(frac);a=lattice_matrix(lattice);g=adjacency(len(f),edges)
    if not np.isfinite([dh_max,ha_max,da_max,angle_min]).all() or not (.1<dh_max<=3 and .1<ha_max<=6 and .1<da_max<=8 and 0<angle_min<=180):
        raise ValueError("Invalid geometric H-bond thresholds.")
    donors=tuple(validate_selector(s) for s in donors);acceptors=tuple(validate_selector(s) for s in acceptors)
    if not donors or not acceptors:raise ValueError("Supply donor and acceptor selectors.")
    out=[]
    for h,site in enumerate(sites):
        if not matches("H",*site):continue
        dlist=[(i,t,d) for i,t,d in g[h] if .1<d<=dh_max and any(matches(s,*sites[i]) for s in donors)]
        alist=[(i,t,d) for i,t,d in g[h] if .1<d<=ha_max and any(matches(s,*sites[i]) for s in acceptors)]
        for d,dt,dh in dlist:
            for ac,at,ha in alist:
                if d==ac and np.array_equal(dt,at):continue
                # An acceptor within the donor-bond cutoff may be covalently
                # attached; reject proximity rather than claim it is H-bonded.
                if ha<=dh_max:continue
                p=(f[d]+dt)@a;q=f[h]@a;r=(f[ac]+at)@a
                da=float(np.linalg.norm(p-r))
                if da>da_max:continue
                try:_,angle,_=value_measure([p,q,r])
                except ValueError:continue
                if angle+1e-9>=angle_min:
                    out.append(HydrogenBond(d,h,ac,tuple(map(int,dt)),tuple(map(int,at)),float(dh),float(ha),da,angle))
                    if len(out)>100000:raise ValueError("H-bond candidate limit exceeded.")
    return out
