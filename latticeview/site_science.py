"""Crystallographic site metadata and geometry, independent of PySide/pymatgen.

Lattice vectors are rows (Å); covariance matrices are in orthonormal Cartesian
coordinates (Å²). CIF U_ij uses the reciprocal-axis convention, not Cartesian
components in a nonorthogonal lattice.
"""
from dataclasses import dataclass
import re
import numpy as np
from scipy.stats import chi2

ELEMENTS = frozenset("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og""".split())
TOKEN = re.compile(r"^([A-Z][a-z]?)(?:(\d+(?:\.\d+)?)([+-])|([+-]))?$")
COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")

def finite_vector(values,n):
    v=np.asarray(values,float)
    if v.shape!=(n,) or not np.isfinite(v).all():raise ValueError(f"Require {n} finite numbers.")
    return v

def element_of(species):
    m=TOKEN.fullmatch(str(species).strip())
    if not m or m.group(1) not in ELEMENTS:raise ValueError(f"Invalid species {species!r}; use element or e.g. Fe2+, O2-.")
    return m.group(1)

def parse_species(text):
    """Al:0.75, Sc:0.25 is one average site. Total below 1 is a vacancy fraction."""
    result={}
    for part in str(text).split(","):
        part=part.strip()
        if not part:raise ValueError("Empty species entry.")
        if ":" in part:
            token,value=part.split(":",1); token=token.strip(); occ=float(value)
        else:token,occ=part,1.
        element_of(token)
        if token in result or not np.isfinite(occ) or occ<=0 or occ>1:
            raise ValueError("Species must be distinct; each occupancy must be in (0, 1].")
        result[token]=occ
    total=sum(result.values())
    if total>1+1e-9:raise ValueError(f"Total occupancy {total:.8g} exceeds 1. A mixed site must not contain more than one atom on average.")
    if total>1:result={k:v/total for k,v in result.items()} # roundoff only
    return result

def format_species(species):
    return ", ".join(f"{k}:{float(v):.10g}" for k,v in species.items())

def symbol_weights(species):
    """Combine different oxidation states of the same element for display."""
    out={}
    for k,v in species.items():
        el=element_of(k); out[el]=out.get(el,0.)+float(v)
    return out

def occupancy_sectors(species):
    """Angular sectors around the visual sphere (not distinct microscopic atoms)."""
    weights=symbol_weights(species)
    out=[]; start=0.
    for el,w in sorted(weights.items()):
        end=min(360.,start+360.*w); out.append((el,start,end)); start=end
    if 360.-start>1e-6:out.append(("Vacancy",start,360.))
    return out

def matrix6(v):
    a,b,c,d,e,f=finite_vector(v,6)
    return np.array([[a,d,e],[d,b,f],[e,f,c]])

def six(matrix):
    m=np.asarray(matrix,float)
    return [float(m[i,j]) for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]]

def validate_covariance(matrix):
    u=np.asarray(matrix,float)
    if u.shape!=(3,3) or not np.isfinite(u).all() or not np.allclose(u,u.T,atol=1e-11,rtol=1e-10):
        raise ValueError("ADP must be a finite symmetric 3×3 matrix.")
    eigen=np.linalg.eigvalsh(u)
    if eigen[0]<-1e-10:raise ValueError("ADP is not positive semidefinite (negative principal displacement).")
    return (u+u.T)*.5

def lattice_matrix(lattice):
    a=np.asarray(lattice,float)
    if a.shape!=(3,3) or not np.isfinite(a).all() or abs(np.linalg.det(a))<1e-10:
        raise ValueError("Lattice must be a finite nondegenerate 3×3 matrix.")
    return a

def cif_u_to_cart(uij,lattice):
    a=lattice_matrix(lattice)
    # h @ A^-T is the Cartesian reciprocal vector in Å^-1 without 2π.
    # h D U D h^T = (h A^-T) U_cart (h A^-T)^T.
    reciprocal=np.linalg.inv(a).T
    d=np.diag(np.linalg.norm(reciprocal,axis=1))
    b=d@a
    return validate_covariance(b.T@validate_covariance(uij)@b)

def cart_to_cif_u(ucart,lattice):
    a=lattice_matrix(lattice); d=np.diag(np.linalg.norm(np.linalg.inv(a).T,axis=1))
    inv=np.linalg.inv(d@a)
    return validate_covariance(inv.T@validate_covariance(ucart)@inv)

def covariance_from_entry(kind,values,lattice):
    kind=str(kind).strip().lower()
    if not kind or kind=="none":
        if str(values).strip():raise ValueError("ADP type none requires an empty value field.")
        return None
    vals=[float(x) for x in str(values).replace(","," ").split()]
    if kind in ("uiso","biso"):
        v=finite_vector(vals,1)[0]
        if v<0:raise ValueError("Isotropic ADP cannot be negative.")
        return np.eye(3)*v/(8*np.pi**2 if kind=="biso" else 1.)
    if kind in ("ucart","ucif","bcif"):
        u=matrix6(vals)
        if kind=="ucart":return validate_covariance(u)
        return cif_u_to_cart(u/(8*np.pi**2 if kind=="bcif" else 1.),lattice)
    raise ValueError("ADP type: none / Uiso / Biso / Ucart / Ucif / Bcif.")

def ellipsoid_axes(covariance,probability=.5):
    """Probability contour of a 3D Gaussian: axes sqrt(chi2_3(P) * eigenvalues)."""
    if not np.isfinite(probability) or not 0<probability<1:raise ValueError("Probability must be strictly between 0 and 1.")
    u=validate_covariance(covariance)
    eigen,axes=np.linalg.eigh(u)
    return np.sqrt(np.maximum(eigen,0)*chi2.ppf(probability,df=3)),axes

def ellipsoid_vertices(unit_vertices,center,covariance,probability=.5):
    lengths,axes=ellipsoid_axes(covariance,probability)
    return np.asarray(unit_vertices,float)*lengths@axes.T+finite_vector(center,3)

def rotate_covariance(covariance,rotation_fractional,lattice):
    """Push an ADP through a crystallographic point operation in Cartesian space."""
    a=lattice_matrix(lattice); r=np.asarray(rotation_fractional,float)
    rc=a.T@r@np.linalg.inv(a.T)
    if not np.allclose(rc@rc.T,np.eye(3),atol=1e-5):
        raise ValueError("Operation is not a Cartesian isometry for this cell.")
    return validate_covariance(rc@validate_covariance(covariance)@rc.T)

def validate_label(label):
    label=str(label).strip()
    if not label or len(label)>80 or any(ord(c)<32 for c in label):raise ValueError("Site label must contain 1–80 printable characters.")
    return label

def validate_style(color="",radius=None,opacity=None,visible=True):
    color=str(color or "").strip()
    if color and not COLOR.fullmatch(color):raise ValueError("Use a hex color (#RRGGBB) or empty for element colors.")
    for name,v,low,high in [("radius",radius,.01,10),("opacity",opacity,.01,1)]:
        if v is not None and (not np.isfinite(v) or not low<=v<=high):raise ValueError(f"{name} must be within {low}–{high}.")
    return {"color":color,"radius":None if radius is None else float(radius),"opacity":None if opacity is None else float(opacity),"visible":bool(visible)}

def optional_float(value):
    return None if not str(value).strip() else float(value)

def matches(selector,label,species):
    if selector=="*":return True
    if selector.startswith("@"):return selector[1:]==label
    return selector in symbol_weights(species)

def validate_selector(value):
    s=str(value).strip()
    if s=="*":return s
    if s.startswith("@"):return "@"+validate_label(s[1:])
    if s not in ELEMENTS:raise ValueError("Selector must be an element, @site-label, or *.")
    return s

@dataclass(frozen=True)
class BondRule:
    first:str
    second:str
    minimum:float
    maximum:float
    color:str="#aab4c0"
    radius:float=.075
    opacity:float=1.
    visible:bool=True
    def __post_init__(self):
        object.__setattr__(self,"first",validate_selector(self.first))
        object.__setattr__(self,"second",validate_selector(self.second))
        self._validate_range()
        validate_style(self.color,self.radius,self.opacity,self.visible)
        if not COLOR.fullmatch(self.color):raise ValueError("Bond rules require an explicit hex color.")
    def _validate_range(self):
        if not np.isfinite([self.minimum,self.maximum]).all() or not 0<=self.minimum<self.maximum<=12:
            raise ValueError("Bond search requires 0 ≤ min < max ≤ 12 Å.")
    def selects(self,a,b,d):
        return self.minimum<=d<=self.maximum and (
            matches(self.first,*a) and matches(self.second,*b) or matches(self.second,*a) and matches(self.first,*b))

@dataclass(frozen=True)
class PolyRule:
    center:str
    neighbor:str
    minimum:float
    maximum:float
    color:str="#e6ac54"
    opacity:float=.35
    edges:bool=True
    visible:bool=True
    def __post_init__(self):
        object.__setattr__(self,"center",validate_selector(self.center))
        object.__setattr__(self,"neighbor",validate_selector(self.neighbor))
        if not np.isfinite([self.minimum,self.maximum]).all() or not 0<=self.minimum<self.maximum<=12:
            raise ValueError("Polyhedron search requires 0 ≤ min < max ≤ 12 Å.")
        validate_style(self.color,None,self.opacity,self.visible)
        if not COLOR.fullmatch(self.color):raise ValueError("Polyhedron rules require an explicit hex color.")
    def selects(self,a,b,d):
        return self.visible and self.minimum<=d<=self.maximum and matches(self.center,*a) and matches(self.neighbor,*b)

def choose_rule(rules,a,b,d):
    """First matching rule wins, including an intentionally hidden rule."""
    return next((i for i,r in enumerate(rules) if r.selects(a,b,d)),None)

def clip_segment_to_cell(start,end):
    """Fractional segment clipping to the closed unit cube."""
    a,b=finite_vector(start,3),finite_vector(end,3); delta=b-a
    low,high=0.,1.
    for x,dx in zip(a,delta):
        if abs(dx)<1e-14:
            if x< -1e-9 or x>1+1e-9:return None
        else:
            t0,t1=sorted((-x/dx,(1-x)/dx)); low=max(low,t0); high=min(high,t1)
            if high-low<=1e-12:return None
    return np.clip(a+low*delta,0,1),np.clip(a+high*delta,0,1)

def typed_bond_segments(frac,lattice,sites,neighbor_list,rules):
    """One visible segment per possible site-center bond. Directed periodic
    image neighbors are clipped at both applicable faces; deduplicate geometry."""
    a=lattice_matrix(lattice); f=np.asarray(frac,float)
    groups={i:[] for i in range(len(rules))}; seen=set()
    centers,neighbors,images,distances=neighbor_list
    for i,j,img,d in zip(centers,neighbors,images,distances):
        if d<=1e-8:continue
        idx=choose_rule(rules,sites[i],sites[j],float(d))
        if idx is None or not rules[idx].visible:continue
        uv=clip_segment_to_cell(f[i],f[j]+img)
        if uv is None:continue
        p,q=np.asarray(uv)@a
        if np.linalg.norm(p-q)<=1e-8:continue
        key=tuple(sorted((tuple(np.round(p,8)),tuple(np.round(q,8)))))
        if key in seen:continue
        seen.add(key); groups[idx].extend([p,q])
    return {i:np.asarray(pts).reshape(-1,3) for i,pts in groups.items() if pts}

def convex_coordination(points):
    from scipy.spatial import ConvexHull
    p=np.unique(np.round(np.asarray(points,float),9),axis=0)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():raise ValueError("Require at least four distinct finite neighbors.")
    if np.linalg.matrix_rank(p-p.mean(axis=0))<3:raise ValueError("Neighbor geometry is coplanar.")
    hull=ConvexHull(p); triangles=hull.simplices.copy()
    for i,tri in enumerate(triangles):
        v=p[tri]
        if np.dot(np.cross(v[1]-v[0],v[2]-v[0]),hull.equations[i,:3])<0:triangles[i,[1,2]]=triangles[i,[2,1]]
    return p,triangles,float(hull.volume)
