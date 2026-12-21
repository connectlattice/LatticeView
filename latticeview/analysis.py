"""Periodic structural analysis; distances in angstroms."""
import numpy as np

def neighbors(s, cutoff):
    if not np.isfinite(cutoff) or not 0 < cutoff <= 20: raise ValueError('Cutoff must be in (0, 20] Å.')
    if len(s)>10000: raise ValueError('Analysis limited to 10000 sites.')
    i,j,images,d=s.get_neighbor_list(cutoff)
    keep=d>1e-8
    return i[keep],j[keep],images[keep],d[keep]

def rdf(s, cutoff, bins=100):
    if not 1<=bins<=1000: raise ValueError('Use 1–1000 bins.')
    _,_,_,d=neighbors(s,cutoff)
    counts,edges=np.histogram(d,bins=bins,range=(0,cutoff))
    shell=4*np.pi/3*np.diff(edges**3)
    return (edges[1:]+edges[:-1])/2, counts/(len(s)**2/s.volume*shell)

def coordination(s,cutoff):
    i,_,_,_=neighbors(s,cutoff)
    return np.bincount(i,minlength=len(s))

def geometry(s, ids, images):
    if len(ids) not in (2,3,4): raise ValueError('Select 2, 3 or 4 sites.')
    if any(i<0 or i>=len(s) for i in ids): raise ValueError('Invalid site index.')
    p=s.lattice.get_cartesian_coords(s.frac_coords[ids]+np.asarray(images))
    v=np.diff(p,axis=0)
    if np.any(np.linalg.norm(v,axis=1)<1e-10): raise ValueError('Coincident sites.')
    if len(ids)==2:return np.linalg.norm(v[0])
    if len(ids)==3:return np.degrees(np.arccos(np.clip(np.dot(-v[0],v[1])/np.linalg.norm(v[0])/np.linalg.norm(v[1]),-1,1)))
    b=v[1]/np.linalg.norm(v[1]); x=-v[0]+np.dot(v[0],b)*b; y=v[2]-np.dot(v[2],b)*b
    if min(np.linalg.norm(x),np.linalg.norm(y))<1e-10: raise ValueError('Undefined dihedral for collinear sites.')
    return np.degrees(np.arctan2(np.dot(np.cross(b,x),y),np.dot(x,y)))
