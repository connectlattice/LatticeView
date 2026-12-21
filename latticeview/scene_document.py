"""Portable standalone scene document, independent of desktop and pymatgen.

A scene snapshots the display-relevant structure metadata. It is not an
electronic-structure calculation or replacement for the full .lvproj model.
"""
from dataclasses import dataclass,field,asdict
from pathlib import Path
import json,os,tempfile,uuid
import numpy as np
from .site_science import (BondRule,PolyRule,validate_label,validate_style,
    parse_species,format_species,validate_covariance,lattice_matrix,finite_vector)
from .periodic_scene import ClipPlane,bounds_array,atom_instances,wrap_fractional,value_measure
from .scenes import place_points
from .site_io import LABEL,ADP,STYLE,MOMENT,label_for,species_map
from .vector_symmetry import POLAR,AXIAL

def new_id():return uuid.uuid4().hex

@dataclass
class SiteData:
    label:str
    species:dict
    frac:list
    style:dict=field(default_factory=dict)
    adp:object=None
    moment:object=None
    polar:object=None
    axial:object=None
    def __post_init__(self):
        self.label=validate_label(self.label)
        self.species=parse_species(format_species(self.species))
        self.frac=wrap_fractional([finite_vector(self.frac,3)])[0].tolist()
        st=self.style or {}
        self.style=validate_style(st.get("color",""),st.get("radius"),st.get("opacity"),st.get("visible",True))
        if self.adp is not None:self.adp=validate_covariance(self.adp).tolist()
        for key in ("moment","polar","axial"):
            v=getattr(self,key)
            if v is not None:setattr(self,key,finite_vector(v,3).tolist())

@dataclass
class PhaseData:
    name:str
    lattice:list
    sites:list
    id:str=field(default_factory=new_id)
    bounds:list=field(default_factory=lambda:[[0,1],[0,1],[0,1]])
    planes:list=field(default_factory=list)
    angles:list=field(default_factory=lambda:[0,0,0])
    shift:list=field(default_factory=lambda:[0,0,0])
    opacity:float=1.
    visible:bool=True
    inclusive:bool=False
    labels:bool=False
    ellipsoids:bool=False
    probability:float=.5
    show_moments:bool=True
    vector_scale:float=.3
    show_bonds:bool=True
    bond_rules:list=field(default_factory=lambda:[BondRule("*","*",.2,2.2)])
    poly_rules:list=field(default_factory=list)
    show_hbonds:bool=False
    hbond_options:dict=field(default_factory=lambda:dict(donors=["O","N","F"],acceptors=["O","N","F"],dh_max=1.3,ha_max=2.5,da_max=3.5,angle_min=150.))
    def __post_init__(self):
        self.name=validate_label(self.name[:80])
        if not isinstance(self.id,str) or len(self.id)>80 or not self.id:raise ValueError("Invalid phase identifier.")
        self.lattice=lattice_matrix(self.lattice).tolist()
        if not 1<=len(self.sites)<=10000:raise ValueError("Phase requires 1–10,000 source sites.")
        self.sites=[x if isinstance(x,SiteData) else SiteData(**x) for x in self.sites]
        self.bounds=bounds_array(self.bounds).tolist()
        self.angles=finite_vector(self.angles,3).tolist()
        self.shift=finite_vector(self.shift,3).tolist()
        if not np.isfinite([self.opacity,self.probability,self.vector_scale]).all() or not (.05<=self.opacity<=1 and .01<=self.probability<=.99 and .001<=self.vector_scale<=10):
            raise ValueError("Invalid phase opacity, ellipsoid probability or vector scale.")
        self.planes=[p if isinstance(p,ClipPlane) else ClipPlane(**p) for p in self.planes]
        self.bond_rules=[r if isinstance(r,BondRule) else BondRule(**r) for r in self.bond_rules]
        self.poly_rules=[r if isinstance(r,PolyRule) else PolyRule(**r) for r in self.poly_rules]
        if len(self.planes)>24 or len(self.bond_rules)>100 or len(self.poly_rules)>100:raise ValueError("Too many clipping/bond/polyhedron rules.")
        from .site_science import validate_selector
        opts=dict(self.hbond_options)
        if set(opts)!=set(("donors","acceptors","dh_max","ha_max","da_max","angle_min")):raise ValueError("Unexpected H-bond settings.")
        for key in ("donors","acceptors"):
            if not isinstance(opts[key],(list,tuple)) or not 1<=len(opts[key])<=30:raise ValueError("Invalid H-bond selector list.")
            opts[key]=[validate_selector(v) for v in opts[key]]
        for key,lo,hi in (("dh_max",.1,3),("ha_max",.1,6),("da_max",.1,8),("angle_min",0,180)):
            v=float(opts[key])
            if not np.isfinite(v) or not lo<v<=hi:raise ValueError("Invalid H-bond geometry setting.")
            opts[key]=v
        self.hbond_options=opts
    @property
    def frac(self):return np.array([s.frac for s in self.sites])
    @property
    def identities(self):return [(s.label,s.species) for s in self.sites]
    def world(self,points):return place_points(np.asarray(points,float)@np.asarray(self.lattice),self.angles,self.shift)
    def instances(self,limit=10000):
        ids,images,coords=atom_instances(self.frac,self.bounds,self.planes,self.inclusive,limit)
        keep=np.array([self.sites[i].style["visible"] for i in ids],bool)
        return ids[keep],images[keep],self.world(coords[keep])

@dataclass(frozen=True)
class SiteRef:
    phase:str
    site:int
    image:tuple
    def __post_init__(self):
        if not isinstance(self.phase,str) or type(self.site) is not int or self.site<0:raise ValueError("Invalid atom reference.")
        x=finite_vector(self.image,3)
        if not np.array_equal(x,x.astype(int)) or np.any(np.abs(x)>10000):raise ValueError("Atom image must contain three integers.")
        object.__setattr__(self,"image",tuple(map(int,x)))

@dataclass
class Measurement:
    refs:list
    id:str=field(default_factory=new_id)
    visible:bool=True
    def __post_init__(self):
        self.refs=[r if isinstance(r,SiteRef) else SiteRef(**r) for r in self.refs]
        if not 2<=len(self.refs)<=4 or len(set(self.refs))!=len(self.refs):raise ValueError("Measurement requires 2–4 distinct explicit positions.")
        if not isinstance(self.id,str) or not self.id:raise ValueError("Invalid measurement ID.")

@dataclass
class SceneDocument:
    phases:list=field(default_factory=list)
    measurements:list=field(default_factory=list)
    camera:dict=field(default_factory=dict)
    colors:dict=field(default_factory=dict)
    def __post_init__(self):
        self.phases=[p if isinstance(p,PhaseData) else PhaseData(**p) for p in self.phases]
        self.measurements=[m if isinstance(m,Measurement) else Measurement(**m) for m in self.measurements]
        if len(self.phases)>12 or sum(len(p.sites) for p in self.phases)>10000:raise ValueError("Up to 12 phases and 10,000 source sites per scene.")
        if len(self.measurements)>500:raise ValueError("Up to 500 measurements.")
        if len({p.id for p in self.phases})!=len(self.phases) or len({m.id for m in self.measurements})!=len(self.measurements):raise ValueError("Duplicate scene IDs.")
        for m in self.measurements:
            for ref in m.refs:self.position(ref)
        if self.camera:
            pos=np.asarray(self.camera.get("position"),float)
            scale=float(self.camera.get("parallel_scale",1.))
            if pos.shape!=(3,3) or not np.isfinite(pos).all() or not np.isfinite(scale) or scale<=0:raise ValueError("Invalid scene camera.")
            self.camera=dict(position=pos.tolist(),parallel_scale=scale,parallel=bool(self.camera.get("parallel",False)))
        if not isinstance(self.colors,dict) or any(not isinstance(k,str) or not isinstance(v,str) or len(v)>32 for k,v in self.colors.items()):raise ValueError("Invalid scene colors.")
    def phase(self,id):
        p=next((x for x in self.phases if x.id==id),None)
        if p is None:raise ValueError("Referenced phase not found.")
        return p
    def position(self,ref):
        p=self.phase(ref.phase)
        if ref.site>=len(p.sites):raise ValueError("Referenced site index out of range.")
        return p.world(np.array(p.sites[ref.site].frac)+ref.image)
    def measure(self,m):return value_measure([self.position(r) for r in m.refs])
    def remove_phase(self,id):
        self.phases=[p for p in self.phases if p.id!=id]
        self.measurements=[m for m in self.measurements if all(r.phase!=id for r in m.refs)]
    def save(self,path):
        # Validate complete scene before replacing its file.
        validated=SceneDocument(**asdict(self))
        body=json.dumps(dict(version=1,**asdict(validated)),indent=2,allow_nan=False)
        p=Path(path);fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+".",suffix=".tmp")
        try:
            with os.fdopen(fd,"w",encoding="utf8") as fh:fh.write(body)
            os.replace(tmp,p)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    @classmethod
    def load(cls,path):
        p=Path(path)
        if p.stat().st_size>50_000_000:raise ValueError("Scene file exceeds 50 MB.")
        d=json.loads(p.read_text(encoding="utf8"))
        if d.pop("version",None)!=1:raise ValueError("Unsupported scene version.")
        return cls(**d)

def phase_from_structure(s,name,**kwargs):
    sites=[]
    for i,a in enumerate(s):
        p=a.properties
        sites.append(SiteData(label_for(a,i),species_map(a),a.frac_coords.tolist(),p.get(STYLE) or {},
                              p.get(ADP),p.get(MOMENT),p.get(POLAR),p.get(AXIAL)))
    return PhaseData(name[:80],s.lattice.matrix.tolist(),sites,**kwargs)
