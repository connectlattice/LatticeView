"""Convex crystal habit and crystallographic geometry; Cartesian Å convention."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, ConvexHull

def plane_normal(lattice, hkl):
    a=np.asarray(lattice,float); h=np.asarray(hkl,float)
    if a.shape!=(3,3) or h.shape!=(3,) or not np.isfinite(h).all() or not np.any(h):
        raise ValueError("Require a nonzero plane index and valid lattice.")
    n=h@np.linalg.inv(a).T
    return n/np.linalg.norm(n)

def habit(lattice, faces):
    """faces: rows of signed h,k,l and positive perpendicular offset (Å).
    A face is a halfspace n·r <= offset. No implicit symmetry expansion.
    """
    f=np.asarray(faces,float)
    if f.ndim!=2 or f.shape[1]!=4 or len(f)<4 or len(f)>100 or not np.isfinite(f).all():
        raise ValueError("Enter 4–100 face rows: h k l distance.")
    if np.any(f[:,3]<=0) or not np.array_equal(f[:,:3],np.rint(f[:,:3])):
        raise ValueError("Miller indices must be integers; distances must be positive.")
    normals=np.array([plane_normal(lattice,row[:3]) for row in f])
    d=f[:,3]
    # Finite extents in every Cartesian direction are necessary for a bounded solid.
    for axis in np.vstack((np.eye(3),-np.eye(3))):
        r=linprog(axis,A_ub=normals,b_ub=d,bounds=[(None,None)]*3,method="highs")
        if not r.success: raise ValueError("Face set does not enclose a bounded convex solid.")
    h=HalfspaceIntersection(np.column_stack((normals,-d)),np.zeros(3))
    vertices=h.intersections
    hull=ConvexHull(vertices)
    triangles=hull.simplices.copy()
    # Orient triangles so normals point outwards.
    for i,(a,b,c) in enumerate(triangles):
        if np.dot(np.cross(vertices[b]-vertices[a],vertices[c]-vertices[a]),hull.equations[i,:3])<0:
            triangles[i,[1,2]]=triangles[i,[2,1]]
    return vertices,triangles,float(hull.volume),float(hull.area)

def plane_fit(points):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all():
        raise ValueError("At least three finite Cartesian points are required.")
    center=p.mean(axis=0); _,s,v=np.linalg.svd(p-center,full_matrices=False)
    if s[1]<=1e-10: raise ValueError("Points are collinear.")
    normal=v[-1]
    residual=(p-center)@normal
    return center,normal,float(np.sqrt(np.mean(residual**2)))

def face_angle(lattice,h1,h2):
    return float(np.degrees(np.arccos(np.clip(plane_normal(lattice,h1)@plane_normal(lattice,h2),-1,1))))

def expand_faces(lattice,seeds,rotations):
    """Transform plane covectors using the inverse transpose, retaining polarity."""
    a=np.asarray(lattice,float)
    ops=[np.eye(3),*rotations]
    found={}
    for row in seeds:
        if len(row)!=4 or not np.isfinite(row).all() or row[3]<=0:
            raise ValueError("Each row needs three indices and a positive distance.")
        h=np.array(row[:3],float)
        if not np.any(h) or not np.array_equal(h,np.rint(h)):
            raise ValueError("Enter nonzero integer Miller indices.")
        for R in ops:
            R=np.asarray(R,float)
            if R.shape!=(3,3) or not np.allclose(R.T@(a@a.T)@R,a@a.T,rtol=1e-5,atol=1e-5):
                raise ValueError("Operation does not preserve the lattice metric.")
            k=np.linalg.solve(R.T,h)
            if not np.allclose(k,np.rint(k),rtol=0,atol=1e-7): raise ValueError("Noninteger equivalent face.")
            v=np.rint(k).astype(int)
            key=tuple(v//np.gcd.reduce(np.abs(v)))
            if key in found and not np.isclose(found[key],row[3],rtol=1e-9,atol=1e-10):
                raise ValueError("Equivalent faces have conflicting distances.")
            found[key]=row[3]
    return [[*key,float(d)] for key,d in found.items()]
