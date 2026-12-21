"""Symmetry propagation of Cartesian polar, axial and magnetic vectors.
An operation list is a specified model, not inferred magnetic order."""
import numpy as np
from scipy.spatial import cKDTree
from .site_science import lattice_matrix,finite_vector
from .periodic_scene import wrap_fractional

POLAR="lv_polar_vector_cart"
AXIAL="lv_axial_vector_cart"

def cartesian_operation(rotation_fractional,lattice):
    a=lattice_matrix(lattice);r=np.asarray(rotation_fractional,float)
    if r.shape!=(3,3) or not np.isfinite(r).all():raise ValueError("Invalid symmetry rotation.")
    rc=a.T@r@np.linalg.inv(a.T)
    if not np.allclose(rc@rc.T,np.eye(3),atol=1e-6,rtol=1e-6):
        raise ValueError("Fractional operation is not an isometry of this lattice.")
    det=float(np.linalg.det(rc))
    if not np.isclose(abs(det),1.,atol=1e-6):raise ValueError("Invalid operation determinant.")
    return rc,1 if det>0 else -1

def transform_vector(vector,rotation_fractional,lattice,kind="polar",time=1):
    if kind not in ("polar","axial","magnetic"):raise ValueError("Vector kind must be polar, axial or magnetic.")
    if time not in (-1,1):raise ValueError("Time-reversal sign must be +1 or -1.")
    v=finite_vector(vector,3);rc,det=cartesian_operation(rotation_fractional,lattice)
    sign=1 if kind=="polar" else det
    if kind=="magnetic":sign*=time
    return sign*(rc@v)

def same_occupation(a,b,tol=1e-6):
    return set(a)==set(b) and all(abs(float(a[k])-float(b[k]))<=tol for k in a)

def propagate_orbit(frac,lattice,species,source,vector,operations,kind="magnetic",tol=1e-5):
    """Apply explicit fractional affine operations to a chosen site.
    Resolve to unique matching occupation rows; special-position conflicts
    (including antiunitary operations) are errors, not silently averaged.
    Identity anchors the user-specified vector. The supplied list is not
    assumed to be closed or a full magnetic space group."""
    f=wrap_fractional(frac)
    if not 0<=source<len(f):raise ValueError("Source site index out of range.")
    if len(species)!=len(f):raise ValueError("Site occupation list length mismatch.")
    ops=list(operations)
    if len(ops)>384:raise ValueError("At most 384 symmetry operations.")
    if not 0<tol<=.01:raise ValueError("Invalid fractional site-match tolerance.")
    tree=cKDTree(f,boxsize=1.)
    result={int(source):finite_vector(vector,3)}
    for rot,shift,time in ops:
        r=np.asarray(rot,float);t=finite_vector(shift,3)
        v=transform_vector(vector,r,lattice,kind,time)
        target=(r@f[source]+t)%1.;target[target>=1.]=0.
        found=[j for j in tree.query_ball_point(target,tol) if same_occupation(species[source],species[j])]
        if len(found)!=1:raise ValueError(f"Operation does not identify exactly one occupation-matched target at {target.tolist()}.")
        j=found[0]
        if j in result and not np.allclose(result[j],v,atol=1e-7,rtol=1e-6):
            raise ValueError(f"Conflicting vectors at site {j}. The supplied vector is incompatible with the selected operations.")
        result[int(j)]=v
    return result
