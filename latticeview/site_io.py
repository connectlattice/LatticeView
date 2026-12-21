"""Site metadata interchange. P1 export is intentionally an expanded cell, not
an attempt to reconstruct an asymmetric unit or a original CIF setting."""
from pathlib import Path
from fractions import Fraction
import re
import numpy as np
from scipy.spatial import cKDTree
from .site_science import (parse_species,format_species,element_of,symbol_weights,
    validate_label,validate_style,validate_covariance,cif_u_to_cart,cart_to_cif_u,
    matrix6,six,rotate_covariance,lattice_matrix)

LABEL="lv_label"; ADP="lv_adp_cart"; STYLE="lv_style"; MOMENT="lv_moment_cart"; COMPONENT_LABELS="lv_component_labels"

def species_map(site):
    return {str(k):float(v) for k,v in site.species.items()}

def label_for(site,index):
    return str(site.properties.get(LABEL) or getattr(site,"label",None) or f"{site.species_string}{index+1}")

def site_identity(site,index):
    return label_for(site,index),species_map(site)

def meaningful_metadata(s):
    return any(any(a.properties.get(k) is not None for k in (ADP,MOMENT,"lv_polar_vector_cart","lv_axial_vector_cart")) for a in s)

def number(value):
    if value is None:return None
    t=str(value).strip()
    if t in ("",".","?"):return None
    t=re.sub(r"\(\d+\)(?=(?:[eEdD][+-]?\d+)?$)","",t)
    n=float(Fraction(t)) if "/" in t else float(t.replace("D","E").replace("d","e"))
    if not np.isfinite(n):raise ValueError("Nonfinite CIF number.")
    return n

def _column(block,key,length,default=None):
    value=block.get(key)
    if value is None:return [default]*length
    if not isinstance(value,(list,tuple)):value=[value]
    if len(value)!=length:raise ValueError(f"CIF column {key} has incorrect length.")
    return list(value)

def assign_metadata(block,frac,species,lattice,operations):
    """Match metadata to already-expanded sites by explicit supplied symops.
    Species entries must refer to the same sites as frac, and each element is
    checked. Incompatible tensors on the same averaged site are rejected.
    Returns metadata per site plus warnings; structural occupancies are not altered.
    """
    b={str(k).lower():v for k,v in block.items()}
    labels=b.get("_atom_site_label")
    default=[{} for _ in frac]; warnings=[]
    if labels is None:return default,["CIF has no atom-site labels; no metadata was matched."]
    if isinstance(labels,str):labels=[labels]
    n=len(labels)
    if n>10000:raise ValueError("Too many source CIF sites.")
    f=np.array([[number(v) for v in _column(b,k,n)] for k in
                ("_atom_site_fract_x","_atom_site_fract_y","_atom_site_fract_z")],float).T
    if not np.isfinite(f).all():return default,["Incomplete atom-site coordinates; metadata not imported."]
    types=_column(b,"_atom_site_type_symbol",n)
    us=_column(b,"_atom_site_u_iso_or_equiv",n)
    bs=_column(b,"_atom_site_b_iso_or_equiv",n)
    occs=_column(b,"_atom_site_occupancy",n,1)
    anis={}
    anis_labels=b.get("_atom_site_aniso_label",[])
    if isinstance(anis_labels,str):anis_labels=[anis_labels]
    if len(anis_labels):
        for prefix,scale in (("_atom_site_aniso_u_",1.),("_atom_site_aniso_b_",8*np.pi**2)):
            keys=[prefix+k for k in ("11","22","33","12","13","23")]
            if not all(k in b for k in keys):continue
            columns=[_column(b,k,len(anis_labels)) for k in keys]
            for j,lab in enumerate(anis_labels):
                try:
                    vals=[number(col[j]) for col in columns]
                    if any(v is None for v in vals):continue
                    value=cif_u_to_cart(matrix6(vals)/scale,lattice)
                    if lab in anis and (anis[lab] is None or not np.allclose(anis[lab],value,atol=1e-8)):raise ValueError("conflicting U/B tensors")
                    anis[str(lab)]=value
                except ValueError as exc:warnings.append(f"{lab}: anisotropic ADP not imported ({exc})."); anis[str(lab)]=None
    target=np.asarray(frac,float)%1; target[target>=1.]=0.; tree=cKDTree(target,boxsize=1.0)
    target_species=[symbol_weights(x) for x in species]
    candidates=[[] for _ in target]
    for i,lab in enumerate(labels):
        lab=str(lab); element=None
        try:element=element_of(types[i])
        except ValueError:
            raw=re.match(r"[A-Z][a-z]?",lab)
            if raw:
                try:element=element_of(raw.group())
                except ValueError:pass
        if element is None:
            warnings.append(f"{lab}: unknown element, metadata skipped.");continue
        adp=anis.get(lab)
        if lab not in anis:
            try:
                u=number(us[i]); bv=number(bs[i])
                if u is None and bv is not None:u=bv/(8*np.pi**2)
                if u is not None:adp=validate_covariance(np.eye(3)*u)
            except ValueError as exc:warnings.append(f"{lab}: isotropic ADP not imported ({exc}).")
        occ=number(occs[i]); occ=1. if occ is None else occ
        for rot,shift in operations:
            pos=(np.asarray(rot)@f[i]+shift)%1; pos[pos>=1.]=0.
            hits=tree.query_ball_point(pos,5e-4)
            for hit in hits:
                if element not in target_species[hit]:continue
                cart=None
                if adp is not None:
                    try:cart=rotate_covariance(adp,rot,lattice)
                    except ValueError as exc:warnings.append(f"{lab}: invalid ADP symmetry operation ({exc}).")
                candidates[hit].append((i,lab,element,occ,cart))
    unmatched=0; conflicts=0
    for k,entries in enumerate(candidates):
        if not entries:unmatched+=1;continue
        rows={e[0]:e for e in entries}
        aggregate={}
        for row in rows.values():aggregate[row[2]]=aggregate.get(row[2],0)+row[3]
        if set(aggregate)!=set(target_species[k]) or any(abs(aggregate[x]-target_species[k][x])>1e-4 for x in aggregate):
            conflicts+=1;continue
        meta={LABEL:"/".join(dict.fromkeys(x[1] for x in rows.values()))[:80]}
        per_element={}
        for row in rows.values():per_element.setdefault(row[2],[]).append(row[1])
        meta[COMPONENT_LABELS]=per_element
        tensors=[x[4] for x in entries]
        if all(x is not None for x in tensors) and all(np.allclose(tensors[0],x,rtol=1e-4,atol=1e-7) for x in tensors[1:]):
            meta[ADP]=tensors[0].tolist()
        elif any(x is not None for x in tensors):
            warnings.append(f"{meta[LABEL]}: partial or conflicting component/symmetry ADPs; no single tensor assigned.")
        default[k]=meta
    if unmatched:warnings.append(f"{unmatched} expanded sites could not be matched to explicit source symmetry/labels.")
    if conflicts:warnings.append(f"{conflicts} expanded sites have ambiguous component occupancies; metadata was not assigned.")
    return default,list(dict.fromkeys(warnings))

def read_cif_structure(path):
    # Maintained parser handles crystallographic syntax/structure expansion.
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifFile
    from pymatgen.core.operations import SymmOp
    st=Structure.from_file(path,primitive=False)
    warnings=[]
    try:
        blocks=list(CifFile.from_file(str(path)).data.values())
        atom_blocks=[block for block in blocks if any(str(k).lower()=="_atom_site_fract_x" for k in block.data)]
        if len(atom_blocks)!=1:return st,["Metadata import requires exactly one structural CIF data block; structure only was loaded."]
        block={str(k).lower():v for k,v in atom_blocks[0].data.items()}
        ops=block.get("_space_group_symop_operation_xyz",block.get("_symmetry_equiv_pos_as_xyz"))
        if isinstance(ops,str):ops=[ops]
        if ops:
            operations=[]
            for op in ops:
                sym=SymmOp.from_xyz_str(str(op))
                operations.append((sym.rotation_matrix,sym.translation_vector))
        else:
            operations=[(np.eye(3),np.zeros(3))]
            warnings.append("CIF has no explicit symmetry operations; metadata can only be matched at direct listed coordinates.")
        meta,notes=assign_metadata(block,st.frac_coords,[species_map(a) for a in st],st.lattice.matrix,operations)
        for key in (LABEL,ADP,COMPONENT_LABELS):
            if any(key in row for row in meta):st.add_site_property(key,[row.get(key) for row in meta])
        warnings.extend(notes)
    except Exception as exc:
        warnings.append(f"CIF structure loaded, but extended metadata import was not completed: {exc}")
    return st,warnings

def lattice_parameters(lattice):
    a=lattice_matrix(lattice); lengths=np.linalg.norm(a,axis=1)
    angles=[]
    for i,j in ((1,2),(0,2),(0,1)):
        angles.append(float(np.degrees(np.arccos(np.clip(a[i]@a[j]/(lengths[i]*lengths[j]),-1,1)))))
    return (*lengths,*angles)

def p1_cif_text(lattice,records):
    """records contain label, species mapping, frac, optional Cartesian ADP.
    P1 expanded export uses unique sanitized component labels. Site style and
    user-defined vectors belong to the native project, not CIF."""
    a=lattice_matrix(lattice); lines=["data_LatticeView","_audit_creation_method 'LatticeView expanded P1 export'"]
    for key,val in zip(("length_a","length_b","length_c","angle_alpha","angle_beta","angle_gamma"),lattice_parameters(a)):
        lines.append(f"_cell_{key} {val:.10g}")
    lines.extend(["_space_group_name_H-M_alt 'P 1'","_space_group_IT_number 1","loop_","_space_group_symop_operation_xyz","'x,y,z'","loop_",
        "_atom_site_label","_atom_site_type_symbol","_atom_site_fract_x","_atom_site_fract_y","_atom_site_fract_z","_atom_site_occupancy","_atom_site_U_iso_or_equiv"])
    used=set(); anis=[]
    for i,row in enumerate(records):
        species=parse_species(format_species(row["species"])); f=np.asarray(row["frac"],float)%1
        if f.shape!=(3,) or not np.isfinite(f).all():raise ValueError("Invalid fractional site position.")
        u=None if row.get("adp") is None else validate_covariance(row["adp"])
        # For a disordered crystallographic site emit one row per component.
        for j,(sp,occ) in enumerate(species.items()):
            component=row.get("component_labels") or {}
            candidates=component.get(element_of(sp),[])
            original=candidates[0] if len(candidates)==1 else row["label"]
            base=re.sub(r"[^A-Za-z0-9_+-]","_",str(original)).strip("_") or element_of(sp)
            label=base if len(species)==1 else f"{base}_{element_of(sp)}"
            if not label[0].isalpha():label="S_"+label
            if label in used:label=f"{label}_{i+1}_{j+1}"
            while label in used:label+="_"
            used.add(label)
            ueq="." if u is None else f"{np.trace(u)/3:.10g}"
            lines.append(f"{label} {sp} {' '.join(f'{x:.12g}' for x in f)} {occ:.12g} {ueq}")
            if u is not None:anis.append(label+" "+" ".join(f"{x:.12g}" for x in six(cart_to_cif_u(u,a))))
    if anis:lines.extend(["loop_","_atom_site_aniso_label"]+["_atom_site_aniso_U_"+k for k in ("11","22","33","12","13","23")]+anis)
    return "\n".join(lines)+"\n"

def export_cif(path,structure):
    records=[{"label":label_for(a,i),"species":species_map(a),"frac":a.frac_coords,
              "adp":a.properties.get(ADP),"component_labels":a.properties.get(COMPONENT_LABELS)}
             for i,a in enumerate(structure)]
    Path(path).write_text(p1_cif_text(structure.lattice.matrix,records),encoding="utf-8")

def read_structure(path):
    from pymatgen.core import Structure
    return read_cif_structure(path) if str(path).lower().endswith(".cif") else (Structure.from_file(path),[])
