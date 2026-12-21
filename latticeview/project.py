"""Native project v2 stores structure metadata and scene settings. v1 is read-compatible."""
import json
from pathlib import Path
import tempfile
import os
from dataclasses import asdict
import numpy as np
from .site_science import BondRule,PolyRule

def validate_scene(settings):
    """Return validated scene settings and typed rule objects; accept v1 defaults."""
    s=dict(settings)
    required=("name","colors","reps","mode","radius","cutoff","cell","bonds","background","parallel")
    if any(k not in s for k in required):raise ValueError("Project is missing required viewer settings.")
    r=s["reps"]
    if not isinstance(r,list) or len(r)!=3 or any(type(v) is not int or not 1<=v<=8 for v in r):
        raise ValueError("Invalid repetition counts.")
    mode=s["mode"]
    if type(mode) is not int or not 0<=mode<=5:raise ValueError("Unknown display mode.")
    if not np.isfinite([s["radius"],s["cutoff"]]).all() or not .1<=s["radius"]<=2 or not .5<=s["cutoff"]<=5:raise ValueError("Invalid radius or cutoff.")
    if not isinstance(s["colors"],dict) or not isinstance(s["background"],str):raise ValueError("Invalid palette.")
    if any(not isinstance(k,str) or not isinstance(v,str) or len(v)>32 for k,v in s["colors"].items()):raise ValueError("Invalid palette entry.")
    for key in ("cell","bonds","parallel"):
        if not isinstance(s[key],bool):raise ValueError(f"Invalid {key} setting.")
    pub=dict(s.get("publication") or {})
    for key,lo,hi in (("atom_opacity",.05,1),("ambient",0,1),("specular",0,1),("bond_radius",.01,.5),("sphere_resolution",12,48)):
        if key in pub:
            value=float(pub[key])
            if not np.isfinite(value) or not lo<=value<=hi:raise ValueError(f"Invalid {key} setting.")
            pub[key]=int(value) if key=="sphere_resolution" else value
    if "cell_color" in pub and (not isinstance(pub["cell_color"],str) or len(pub["cell_color"])>32):raise ValueError("Invalid unit-cell color.")
    for key in ("gradient","labels","legend","ao"):
        if key in pub and not isinstance(pub[key],bool):raise ValueError(f"Invalid {key} setting.")
    s["publication"]=pub
    camera=dict(s.get("camera") or {})
    if camera:
        pos=np.asarray(camera.get("position",[]),float);zoom=float(camera.get("parallel_scale",1.))
        if pos.shape!=(3,3) or not np.isfinite(pos).all() or not np.isfinite(zoom) or zoom<=0:raise ValueError("Invalid camera state.")
        s["camera"]={"position":pos.tolist(),"parallel_scale":zoom}
    extra=dict(s.get("crystal_scene") or {})
    bond=[BondRule(**r) for r in extra.get("bond_rules",[])]
    poly=[PolyRule(**r) for r in extra.get("poly_rules",[])]
    if len(bond)>100 or len(poly)>100:raise ValueError("At most 100 rules per type.")
    chance=float(extra.get("probability",.5)); scale=float(extra.get("moment_scale",.3))
    if not np.isfinite([chance,scale]).all() or not .01<=chance<=.99 or not .001<=scale<=10:raise ValueError("Invalid ellipsoid or moment settings.")
    extra.update(bond_rules=bond,poly_rules=poly,probability=chance,moment_scale=scale,
                 use_typed_bonds=bool(extra.get("use_typed_bonds",False)),show_moments=bool(extra.get("show_moments",False)))
    s["crystal_scene"]=extra
    return s

def serializable_scene(s):
    out=dict(s); extra=dict(s.get("crystal_scene") or {})
    for name in ("bond_rules","poly_rules"):
        extra[name]=[asdict(r) if isinstance(r,(BondRule,PolyRule)) else dict(r) for r in extra.get(name,[])]
    out["crystal_scene"]=extra
    return out

def save(path, structure, settings):
    from pymatgen.core import Structure
    from monty.json import MontyEncoder
    target=Path(path)
    data={"version":2,"periodic":isinstance(structure,Structure),"structure":structure.as_dict(),"settings":serializable_scene(settings)}
    # Atomic replace only after serialization succeeds.
    content=json.dumps(data,indent=2,cls=MontyEncoder,allow_nan=False)
    fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:handle.write(content)
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load(path):
    from pymatgen.core import Structure,Molecule
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") not in (1,2):raise ValueError("Unsupported project version.")
    obj=(Structure if data["periodic"] else Molecule).from_dict(data["structure"])
    if not 1<=len(obj)<=10000:raise ValueError("Project site count outside 1–10,000.")
    return obj,validate_scene(data["settings"])
