"""Pure numerical geometry for LatticeView's persistent periodic scene.
Lattice rows are Cartesian Å. Site positions and clipping planes are fractional
within each phase's own input cell. Atom-center clipping, not surface trimming.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from .site_science import lattice_matrix,finite_vector,choose_rule

MAX_INSTANCES=10000
MAX_CANDIDATES=2_000_000
MAX_SEGMENTS=100_000

def wrap_fractional(frac):
    f=np.asarray(frac,float)
    if f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(f).all():raise ValueError("Expected finite fractional coordinates (N×3).")
    f=f%1.;f[f>=1.]=0.
    return f

@dataclass(frozen=True)
class ClipPlane:
    hkl:tuple
    offset:float
    keep_below:bool=True
    enabled:bool=True
    show:bool=True
    def __post_init__(self):
        h=finite_vector(self.hkl,3)
        if not np.any(h):raise ValueError("Plane normal cannot be zero.")
        if not np.isfinite(self.offset):raise ValueError("Plane offset must be finite.")
        object.__setattr__(self,"hkl",tuple(float(x) for x in h))
        object.__setattr__(self,"offset",float(self.offset))
    def halfspace(self):
        sign=1 if self.keep_below else -1
        return sign*np.array(self.hkl),sign*self.offset

def bounds_array(bounds):
    b=np.asarray(bounds,float)
    if b.shape!=(3,2) or not np.isfinite(b).all() or np.any(b[:,1]<=b[:,0]):
        raise ValueError("Specify three finite min/max fractional ranges with max > min.")
    if np.any(np.abs(b)>100) or np.any(b[:,1]-b[:,0]>40):raise ValueError("Fractional range limits: ±100, width ≤40 per axis.")
    return b

def inside(point,bounds,planes=(),inclusive=False,tol=1e-9):
    p=finite_vector(point,3); b=bounds_array(bounds)
    upper=p<=b[:,1]+tol if inclusive else p<b[:,1]-tol
    if not (np.all(p>=b[:,0]-tol) and np.all(upper)):return False
    return all(n@p <= off+tol for pl in planes if pl.enabled for n,off in [pl.halfspace()])

def atom_instances(frac,bounds,planes=(),inclusive=False,limit=MAX_INSTANCES):
    """Explicit (site,image,frac) instances; source frac wrapped to [0,1).
    Default half-open upper boundaries prevent double populations on edges."""
    f=wrap_fractional(frac);b=bounds_array(bounds)
    if len(planes)>24:raise ValueError("At most 24 clipping planes per phase.")
    lo=np.ceil(b[:,0][None,:]-f-1e-9).astype(int)
    # upper inclusive: floor; half-open: largest integer strictly below.
    hi=(np.floor(b[:,1][None,:]-f+1e-9) if inclusive else np.ceil(b[:,1][None,:]-f-1e-9)-1).astype(int)
    counts=np.maximum(hi-lo+1,0).prod(axis=1)
    if int(counts.sum())>MAX_CANDIDATES:raise ValueError("Too many candidate periodic atom images. Reduce the bounds.")
    ids=[];images=[];coords=[]
    halfspaces=[pl.halfspace() for pl in planes if pl.enabled]
    for i,p in enumerate(f):
        for t in product(*(range(lo[i,k],hi[i,k]+1) for k in range(3))):
            q=p+t
            if any(n@q>off+1e-9 for n,off in halfspaces):continue
            ids.append(i);images.append(t);coords.append(q)
            if len(ids)>limit:raise ValueError(f"More than {limit:,} visible positions. Reduce the fractional bounds.")
    return np.asarray(ids,int),np.asarray(images,int).reshape(-1,3),np.asarray(coords,float).reshape(-1,3)

def clip_segment(start,end,bounds,planes=(),tol=1e-10):
    """Liang–Barsky-style halfspace clipping in fractional coordinates."""
    a,b=finite_vector(start,3),finite_vector(end,3);box=bounds_array(bounds)
    d=b-a; low=0.; high=1.
    constraints=[]
    for j in range(3):
        e=np.eye(3)[j]; constraints.extend([(e,box[j,1]),(-e,-box[j,0])])
    constraints += [pl.halfspace() for pl in planes if pl.enabled]
    for n,offset in constraints:
        q=offset-n@a; den=n@d
        if abs(den)<=tol:
            if q< -tol:return None
        elif den>0:high=min(high,q/den)
        else:low=max(low,q/den)
        if high-low<=tol:return None
    return a+low*d,a+high*d

def box_edges(bounds):
    b=bounds_array(bounds);corners=np.array(list(product(*b.tolist())))
    return [(u,v) for i,u in enumerate(corners) for v in corners[i+1:] if np.count_nonzero(u!=v)==1]

def plane_polygon(plane,bounds,other_planes=()):
    """Convex polygon of a plane within the fractional display box."""
    n=np.asarray(plane.hkl,float);offset=plane.offset
    pts=[]
    for p,q in box_edges(bounds):
        d0=n@p-offset;d1=n@q-offset
        if abs(d0)<=1e-9:pts.append(p)
        if abs(d1)<=1e-9:pts.append(q)
        if d0*d1<0:pts.append(p+(q-p)*(-d0/(d1-d0)))
    if len(pts)<3:return np.empty((0,3))
    p=np.unique(np.round(pts,10),axis=0)
    if len(p)<3:return np.empty((0,3))
    c=p.mean(axis=0);_,_,vh=np.linalg.svd(p-c);xy=(p-c)@vh[:2].T
    polygon=p[np.argsort(np.arctan2(xy[:,1],xy[:,0]))]
    # Clip polygon to every other enabled halfspace.
    for pl in other_planes:
        if not pl.enabled:continue
        n2,o2=pl.halfspace();out=[]
        if not len(polygon):break
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            x=n2@a-o2;y=n2@b-o2
            ia=x<=1e-9;ib=y<=1e-9
            if ia:out.append(a)
            if ia!=ib and abs(x-y)>1e-12:out.append(a+(b-a)*(x/(x-y)))
        polygon=np.asarray(out,float).reshape(-1,3)
    return polygon if len(polygon)>=3 else np.empty((0,3))

@dataclass(frozen=True)
class Edge:
    i:int
    j:int
    image:tuple
    distance:float

def periodic_edges(frac,lattice,cutoff):
    """Enumerate unique undirected periodic edges including self-image edges.
    The exact Cartesian distances, not minimum fractional component distances,
    determine neighbors. General nonorthogonal cells are supported."""
    f=wrap_fractional(frac);a=lattice_matrix(lattice)
    if not np.isfinite(cutoff) or not 0<cutoff<=12:raise ValueError("Neighbor cutoff must be in (0,12] Å.")
    if not len(f):return []
    extent=cutoff*np.linalg.norm(np.linalg.inv(a),axis=0)
    if not np.isfinite(extent).all() or np.max(extent)>10000:raise ValueError("Ill-conditioned lattice produces an excessive periodic image search.")
    n=np.ceil(extent+1e-10).astype(int)
    ncells=int(np.prod(2*n.astype(float)+1))
    if ncells*len(f)>MAX_CANDIDATES:raise ValueError("Periodic image search too large. Reduce cutoff or unit-cell size.")
    translations=np.array(list(product(*(range(-v,v+1) for v in n))),int)
    xyz=f@a; shifts=translations@a
    images=(xyz[None,:,:]+shifts[:,None,:]).reshape(-1,3)
    tree=cKDTree(images)
    counts=tree.query_ball_point(xyz,cutoff+1e-9,return_length=True)
    if int(counts.sum())>MAX_CANDIDATES:raise ValueError("Neighbor search exceeds two million directed candidates.")
    out=[]
    for i,indices in enumerate(tree.query_ball_point(xyz,cutoff+1e-9)):
        for k in indices:
            cell,j=divmod(k,len(f));t=tuple(int(x) for x in translations[cell])
            # Canonical representative of (i,j,t) and (j,i,-t).
            if (i,j,t)>=(j,i,tuple(-x for x in t)):continue
            d=float(np.linalg.norm(images[k]-xyz[i]))
            if 1e-8<d<=cutoff+1e-8:out.append(Edge(i,j,t,d))
    return sorted(out,key=lambda e:(e.i,e.j,e.image))

def adjacency(n,edges):
    graph=[[] for _ in range(n)]
    for e in edges:
        if not 0<=e.i<n or not 0<=e.j<n:raise ValueError("Invalid edge index.")
        t=np.asarray(e.image,int)
        graph[e.i].append((e.j,t,e.distance));graph[e.j].append((e.i,-t,e.distance))
    return graph

def repeat_segment(p,q,bounds,planes=(),limit=MAX_SEGMENTS):
    """Translate a base segment by integer images and clip to drawing bounds."""
    p,q=finite_vector(p,3),finite_vector(q,3);b=bounds_array(bounds)
    low=np.ceil(b[:,0]-np.maximum(p,q)-1e-9).astype(int)
    high=np.floor(b[:,1]-np.minimum(p,q)+1e-9).astype(int)
    total=int(np.prod(np.maximum(high-low+1,0)))
    if total>MAX_CANDIDATES:raise ValueError("Too many bond-image candidates.")
    segments=[]
    for shift in product(*(range(low[k],high[k]+1) for k in range(3))):
        cut=clip_segment(p+shift,q+shift,b,planes)
        if cut is not None and np.linalg.norm(cut[1]-cut[0])>1e-9:segments.append(cut)
        if len(segments)>limit:raise ValueError("Too many visible segments.")
    return segments

def bond_segments(frac,lattice,sites,edges,rules,bounds,planes=(),visible=None):
    f=wrap_fractional(frac);a=lattice_matrix(lattice);groups={};total=0
    if visible is None:visible=[True]*len(f)
    for e in edges:
        if not visible[e.i] or not visible[e.j]:continue
        idx=choose_rule(rules,sites[e.i],sites[e.j],e.distance)
        if idx is None or not rules[idx].visible:continue
        seg=repeat_segment(f[e.i],f[e.j]+e.image,bounds,planes,MAX_SEGMENTS-total)
        if not seg:continue
        total+=len(seg)
        groups.setdefault(idx,[]).extend(np.asarray(seg).reshape(-1,3)@a)
    return {i:np.asarray(p,float) for i,p in groups.items()}

def value_measure(points):
    """Explicit world-coordinate measurement (no hidden minimum-image choice).
    Signed torsion uses the right-hand convention about the middle bond."""
    p=np.asarray(points,float)
    if p.shape not in ((2,3),(3,3),(4,3)) or not np.isfinite(p).all():raise ValueError("Select 2, 3 or 4 finite positions.")
    if len(p)==2:return "Distance",float(np.linalg.norm(p[1]-p[0])),"Å"
    if len(p)==3:
        u=p[0]-p[1];v=p[2]-p[1]
        den=np.linalg.norm(u)*np.linalg.norm(v)
        if den<1e-12:raise ValueError("Angle is undefined for coincident points.")
        return "Angle",float(np.degrees(np.arccos(np.clip(u@v/den,-1,1)))),"°"
    b0=p[0]-p[1];b1=p[2]-p[1];b2=p[3]-p[2]
    n=np.linalg.norm(b1)
    if n<1e-12:raise ValueError("Zero middle bond.")
    b1/=n
    v=b0-(b0@b1)*b1;w=b2-(b2@b1)*b1
    if min(np.linalg.norm(v),np.linalg.norm(w))<1e-12:raise ValueError("Dihedral is undefined for collinear points.")
    return "Signed dihedral",float(np.degrees(np.arctan2(np.cross(b1,v)@w,v@w))),"°"
