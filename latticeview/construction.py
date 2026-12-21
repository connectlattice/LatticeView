"""Geometry-only crystal construction tools."""
import numpy as np
from pymatgen.core import Structure, Element, Lattice
from pymatgen.core.surface import SlabGenerator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def transform(s, matrix):
    m=np.asarray(matrix,dtype=float)
    if m.shape!=(3,3) or not np.isfinite(m).all() or not np.equal(m,np.rint(m)).all():
        raise ValueError('Enter nine integer matrix entries.')
    m=m.astype(int); det=round(np.linalg.det(m))
    if det<=0 or len(s)*det>10000: raise ValueError('Require positive determinant and at most 10000 sites.')
    out=s.copy(); out.make_supercell(m); return out


def surfaces(s,hkl,thickness,vacuum):
    if len(hkl)!=3 or not any(hkl) or thickness<=0 or vacuum<0: raise ValueError('Invalid slab parameters.')
    return SlabGenerator(s,hkl,thickness,vacuum,center_slab=True).get_slabs()


def stack(bottom,top,gap,vacuum,tolerance):
    # Require aligned in-plane vectors; coherently strain the upper slab.
    a=np.asarray(bottom.lattice.matrix); b=np.asarray(top.lattice.matrix)
    mismatch=np.linalg.norm(b[:2]-a[:2],axis=1)/np.linalg.norm(a[:2],axis=1)
    if max(mismatch)>tolerance: raise ValueError('In-plane vectors differ beyond tolerance. Align and transform the slabs first.')
    normal=np.cross(a[0],a[1]); normal/=np.linalg.norm(normal)
    if gap<0 or vacuum<0: raise ValueError('Gap and vacuum must be nonnegative.')
    def coords(s,mat):
        f=np.asarray(s.frac_coords); z=np.asarray(s.cart_coords)@normal
        if abs(np.dot(mat[2],normal))/np.linalg.norm(mat[2])<.999: raise ValueError('Use slabs with c perpendicular to the surface.')
        return f[:,:2]@a[:2],z-z.min()
    xy1,z1=coords(bottom,a); xy2,z2=coords(top,b)
    z2+=z1.max()+gap; height=z2.max()+vacuum
    if height<=0: raise ValueError('Invalid cell height.')
    xyz=np.vstack([xy1+(z1+vacuum/2)[:,None]*normal,xy2+(z2+vacuum/2)[:,None]*normal])
    return Structure(Lattice([a[0],a[1],height*normal]),list(bottom.species)+list(top.species),xyz,coords_are_cartesian=True,to_unit_cell=True),mismatch


def multi_alloy(s,host,parts,seed):
    host=Element(host); parts=[(Element(e),float(f)) for e,f in parts]
    if len({e for e,f in parts})!=len(parts) or any(e==host or not np.isfinite(f) or f<0 for e,f in parts) or sum(f for e,f in parts)>1+1e-12: raise ValueError('Use distinct dopants and nonnegative fractions totaling at most one.')
    ids=[i for i,p in enumerate(s) if p.specie.symbol==host.symbol]
    if not ids: raise ValueError('Host absent.')
    rng=np.random.default_rng(seed); ids=rng.permutation(ids); n=len(ids)
    fractions=np.array([f for e,f in parts]+[max(0,1-sum(f for e,f in parts))]); raw=fractions*n; counts=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-counts),kind='stable')[:n-counts.sum()]: counts[i]+=1
    out=s.copy(); start=0
    for (e,f),count in zip(parts,counts):
        for i in ids[start:start+count]: out.replace(int(i),e)
        start+=count
    return out,dict(zip([str(e) for e,f in parts]+[str(host)],map(int,counts)))
