"""Scalar grid calculations. Lattice vectors are rows, distances in Å."""
from itertools import product
from math import prod
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from .fields import ScalarField, MAX_POINTS
from .periodic_scene import ClipPlane, plane_polygon

def integral(f):
    """Periodic rectangle rule or tensor trapezoid on an endpoint-inclusive box."""
    a = f.values
    if f.periodic:
        total = a.sum(dtype=float)
    else:
        for axis in range(2,-1,-1):
            a = a.sum(axis=axis) - .5*(a[...,0]+a[...,-1])
        total = a
    return float(total*abs(np.linalg.det(f.steps)))

def stats(f):
    a = f.values
    return dict(minimum=float(a.min()), maximum=float(a.max()), mean=float(a.mean()),
                std=float(a.std()), volume=float(abs(np.linalg.det(f.span))), integral=integral(f))

def gradient(f):
    a = f.values
    if min(a.shape)<3:
        raise ValueError("Derivatives require at least three samples on each axis.")
    inv = np.linalg.inv(f.steps)
    result = np.zeros_like(a)
    for j in range(3):
        part = np.zeros_like(a)
        for i in range(3):
            if inv[j,i] == 0: continue
            d = ((np.roll(a,-1,i)-np.roll(a,1,i))*.5 if f.periodic
                 else np.gradient(a,axis=i,edge_order=2))
            part += inv[j,i]*d
        result += part**2
    return f.derived(np.sqrt(result),f"|∇{f.name}|",f"({f.unit})/Å")

def chunks(shape):
    for start in range(0,prod(shape),65536):
        sl = slice(start,min(start+65536,prod(shape)))
        yield sl,np.stack(np.unravel_index(np.arange(sl.start,sl.stop),shape),axis=-1)

def registered(source, target, translation=(0,0,0), angles=(0,0,0), method="linear"):
    """Rotate about the source origin (extrinsic xyz in degrees), translate in Å.
    Evaluate source at inverse-transformed target nodes. No extrapolation.
    """
    from scipy.spatial.transform import Rotation
    shift,angles = (np.asarray(v,float) for v in (translation,angles))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (shift,angles)):
        raise ValueError("Use three finite components for translation and rotation.")
    R = Rotation.from_euler("xyz",angles,degrees=True).as_matrix()
    if target.periodic:
        if not source.periodic:
            raise ValueError("A finite map cannot establish periodic boundary conditions.")
        repeats = target.span@R@np.linalg.inv(source.span)
        if not np.allclose(repeats,np.rint(repeats),atol=1e-7,rtol=0):
            raise ValueError("Target translations must be whole source lattice translations.")
    shape = target.values.shape
    if method=="fourier":
        if not (target.periodic and source.periodic and np.allclose(source.span@R.T,target.span,atol=1e-8,rtol=1e-9)
                and np.allclose(source.origin+shift,target.origin,atol=1e-8,rtol=0)):
            raise ValueError("Fourier resizing requires coincident periodic origins and cell vectors after placement.")
        from scipy.signal import resample
        values = source.values
        for axis in sorted(range(3),key=lambda i:shape[i]/source.values.shape[i]):
            if shape[axis]!=values.shape[axis]:
                values = resample(values,shape[axis],axis=axis)
        values = values.copy()
    elif method=="linear":
        values = np.empty(shape)
        for sl,idx in chunks(shape):
            x = target.origin+idx@target.steps
            y = (x-shift-source.origin)@R+source.origin
            data = source.sample_xyz(y)
            if not np.isfinite(data).all():
                raise ValueError("The finite source does not cover all target samples after placement.")
            values.ravel()[sl] = data
    else:
        raise ValueError("Unknown interpolation method.")
    return target.derived(values,f"{source.name} → {target.name} ({method})",source.unit)

def section(f,hkl,offset,n=181):
    """Rectangular physical raster masked to the intersection with the unit cell."""
    h = np.asarray(hkl,float)
    if h.shape!=(3,) or not np.isfinite(h).all() or not np.array_equal(h,np.rint(h)) or not np.any(h):
        raise ValueError("Use three integer indices, at least one nonzero.")
    if not 5<=n<=601: raise ValueError("Resolution must be 5–601.")
    polygon = plane_polygon(ClipPlane(h,offset),[(0,1)]*3)
    if len(polygon)<3: raise ValueError("This plane does not cut an area through the field box.")
    points = f.xyz(polygon)
    normal = np.linalg.solve(f.span,h)
    normal /= np.linalg.norm(normal)
    projected = f.span - (f.span@normal)[:,None]*normal
    u = projected[np.argmax(np.linalg.norm(projected,axis=1))]
    u /= np.linalg.norm(u)
    v = np.cross(normal,u)
    xy = (points-f.origin)@np.stack((u,v)).T
    a,b = xy.min(axis=0),xy.max(axis=0)
    x,y = np.meshgrid(np.linspace(a[0],b[0],n),np.linspace(a[1],b[1],n))
    xyz = f.origin+x[...,None]*u+y[...,None]*v+((points[0]-f.origin)@normal)*normal
    frac = (xyz-f.origin)@np.linalg.inv(f.span)
    data = f.sample_xyz(xyz)
    data[np.any((frac < -1.e-9)|(frac>1+1.e-9),axis=-1)] = np.nan
    if not np.isfinite(data).any(): raise ValueError("Empty section.")
    return x,y,xyz,data

def projection(f,axis):
    """Line integral along one cell vector onto perpendicular Cartesian plane."""
    if axis not in (0,1,2): raise ValueError("Invalid projection axis.")
    length = np.linalg.norm(f.span[axis])
    w = f.span[axis]/length
    a,b = (axis+1)%3,(axis+2)%3
    v1 = f.span[a]-w*(w@f.span[a])
    u = v1/np.linalg.norm(v1)
    v = np.cross(w,u)
    if f.span[b]@v < 0: v = -v
    z = np.transpose(f.values,(b,a,axis))
    if f.periodic:
        m = np.pad(z.mean(axis=-1)*length,((0,1),(0,1)),mode="wrap")
    else:
        m = (z.sum(axis=-1)-.5*(z[...,0]+z[...,-1]))*length/(z.shape[-1]-1)
    t,s = np.meshgrid(np.linspace(0,1,m.shape[1]),np.linspace(0,1,m.shape[0]))
    d = t[...,None]*f.span[a]+s[...,None]*f.span[b]
    return d@u,d@v,m

def contour_levels(spec,data):
    z = np.asarray(data)
    lo,hi = np.nanmin(z),np.nanmax(z)
    if not spec.strip(): return np.linspace(lo,hi,11)[1:-1] if hi>lo else np.array([])
    a = np.unique([float(x) for x in spec.replace(","," ").split()])
    if not 1<=len(a)<=64 or not np.all(np.isfinite(a)) or np.any((a<=lo)|(a>=hi)):
        raise ValueError(f"Choose 1–64 levels strictly between {lo:.6g} and {hi:.6g}.")
    return a

def extrema(f,sign=1,limit=50):
    """26-neighbor local extrema. Merge equal plateaus, including wrapped faces."""
    if sign not in (-1,1) or not 1<=limit<=1000: raise ValueError("Invalid sign or count.")
    z = f.values if sign==1 else -f.values
    if np.ptp(z)==0: return np.empty((0,5))
    mask = z==maximum_filter(z,3,mode="wrap" if f.periodic else "nearest")
    local = mask.copy()
    candidates = np.flatnonzero(mask)
    if len(candidates)>300000: raise ValueError("Too many plateau samples. Use a smaller grid.")
    candidates = candidates[np.argsort(-z.ravel()[candidates],kind="stable")]
    offsets = np.array(list(product((-1,0,1),repeat=3)))
    out = []
    for i in candidates:
        idx = np.unravel_index(i,z.shape)
        if not mask[idx]: continue
        value = z[idx]
        stack = [idx]
        mask[idx] = False
        count = 0
        valid = True
        while stack:
            p = stack.pop()
            count += 1
            q = offsets+p
            if f.periodic: q %= z.shape
            else: q = q[np.all((q>=0)&(q<z.shape),axis=1)]
            equal = q[z[tuple(q.T)]==value]
            for r in map(tuple,equal):
                if mask[r]:
                    mask[r] = False
                    stack.append(r)
                elif not local[r]:
                    valid = False
        if valid:
            out.append([*(f.origin+np.array(idx)@f.steps),value*sign,count])
            if len(out)>=limit: break
    return np.asarray(out,float).reshape(-1,5)

def voronoi(f,sites):
    """Periodic nearest-site grid quadrature. Equidistant sites share a node."""
    sites = np.asarray(sites,float)
    if not f.periodic or sites.ndim!=2 or sites.shape[1]!=3 or not 1<=len(sites)<=10000 or not np.isfinite(sites).all():
        raise ValueError("Supply 1–10,000 finite fractional sites on a periodic field.")
    sites = sites%1
    # Rounding an image gives a distance bounded by the longest half-cell diagonal.
    # The reciprocal column norms convert this bound into safe image ranges.
    A = f.span
    radius = max(np.linalg.norm(np.array(v)@A) for v in product((-.5,.5),repeat=3))
    widths = np.ceil(radius*np.linalg.norm(np.linalg.inv(A),axis=0)+1e-10)
    if np.max(widths)>64 or np.prod(2*widths+1)*len(sites)>1500000:
        raise ValueError("Too many site images for this cell. Reduce the number of sites or cell skew.")
    shifts = np.array(list(product(*(range(-int(k),int(k)+1) for k in widths))))
    tree = cKDTree(((shifts[:,None]+sites)@A).reshape(-1,3))
    if len(sites)>1 and np.min(tree.query(sites@A,k=2)[0][:,1])<1e-8:
        raise ValueError("Overlapping sites. Give one coordinate per distinct site.")
    sums = np.zeros((len(sites),2))
    flat=f.values.ravel()
    for sl,idx in chunks(f.values.shape):
        points = idx@f.steps
        dist,nearest = tree.query(points,k=2)
        tol = 1e-10*max(1.,radius)
        ties = dist[:,1]-dist[:,0]<=tol
        val = flat[sl]
        ids = nearest[~ties,0]%len(sites)
        sums[:,0] += np.bincount(ids,minlength=len(sites))
        sums[:,1] += np.bincount(ids,weights=val[~ties],minlength=len(sites))
        for j in np.flatnonzero(ties):
            ids = np.unique(np.asarray(tree.query_ball_point(points[j],dist[j,0]+tol))%len(sites))
            sums[ids,0] += 1/len(ids)
            sums[ids,1] += val[j]/len(ids)
    return sums*abs(np.linalg.det(f.steps))

def read_xsf(path,periodic=False,unit="unspecified"):
    """Single XSF DATAGRID_3D. First index is fastest. Endpoints are included."""
    with open(path,encoding="utf-8-sig") as fh:
        rows = (r.strip() for r in fh if r.strip() and not r.lstrip().startswith("#"))
        header = next((r for r in rows if r.upper().startswith("BEGIN_DATAGRID_3D")),None)
        if header is None: raise ValueError("No XSF DATAGRID_3D found.")
        shape = tuple(map(int,next(rows,"").split()))
        if len(shape)!=3 or min(shape)<2 or prod(shape)>MAX_POINTS: raise ValueError("Invalid XSF dimensions.")
        def nums(row): return [float(x) for x in row.replace("D","E").replace("d","e").split()]
        o,*vectors = [nums(next(rows,"")) for _ in range(4)]
        a = np.empty(prod(shape))
        index = 0
        for r in rows:
            if r.upper()=="END_DATAGRID_3D": break
            v = nums(r)
            if index+len(v)>len(a): raise ValueError("XSF has excess samples.")
            a[index:index+len(v)] = v
            index += len(v)
        else: raise ValueError("Missing END_DATAGRID_3D.")
        if index!=len(a): raise ValueError("Truncated XSF field.")
        if any(r.upper().startswith("BEGIN_DATAGRID_3D") for r in rows):
            raise ValueError("Select a file containing a single XSF grid.")
    data = a.reshape(shape,order="F")
    if periodic:
        if min(shape)<3 or any(not np.allclose(np.take(data,0,i),np.take(data,-1,i),atol=1e-10,rtol=1e-7) for i in range(3)):
            raise ValueError("Periodic XSF requires matching endpoint planes along all three axes.")
        data = data[:-1,:-1,:-1].copy()
    return ScalarField(data,o,np.asarray(vectors)/(np.array(shape)[:,None]-1),periodic,Path(path).stem,unit)

def write_xsf(f,path):
    data = np.pad(f.values,((0,1),)*3,mode="wrap") if f.periodic else f.values
    if data.size>MAX_POINTS: raise ValueError("Endpoint-padded export exceeds the XSF size limit.")
    with open(path,"w",encoding="utf-8") as fh:
        fh.write("BEGIN_BLOCK_DATAGRID_3D\nLatticeView\nBEGIN_DATAGRID_3D_field\n")
        print(*data.shape,file=fh)
        for row in [f.origin,*f.span]: print(*row,file=fh)
        flat = data.ravel(order="F")
        for i in range(0,len(flat),6): print(*flat[i:i+6],file=fh)
        fh.write("END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D\n")

def demo(n=36):
    """Positive toy density and signed perturbation with known cell integrals."""
    A = np.array([[3.112,0,0],[-1.556,np.sqrt(3)*1.556,0],[0,0,4.982]])
    i,j,k = np.indices((n,n,n))*2*np.pi/n
    base = (8+np.cos(i)+np.cos(j)+np.cos(i+j)+2*np.cos(2*k))/abs(np.linalg.det(A))
    f = ScalarField(base,np.zeros(3),A/n,True,"Synthetic reference","e/Å³")
    return f,f.derived(base+.015*np.sin(k)*(np.cos(i)+np.cos(j)+np.cos(i+j)),"Synthetic perturbed")

def save_collection(path,fields,active=0):
    if not 1<=len(fields)<=32 or not 0<=active<len(fields): raise ValueError("Select 1–32 grids and one active grid.")
    if sum(f.values.size for f in fields)>32000000: raise ValueError("Combined limit is 32 million samples.")
    entries = dict(version=1,count=len(fields),active=active)
    for i,f in enumerate(fields):
        for key in ("name","unit","periodic","origin","steps","values"):
            entries[f"{key}_{i}"] = getattr(f,key)
    with open(path,"wb") as fh: np.savez_compressed(fh,**entries)

def load_collection(path):
    from zipfile import ZipFile
    with ZipFile(path) as package:
        sizes = [item.file_size for item in package.infolist()]
        if len(sizes)>195 or sum(sizes)>260000000 or max(sizes,default=0)>65000000:
            raise ValueError("Invalid or oversized field collection.")
    with np.load(path,allow_pickle=False) as d:
        count,active = int(d["count"]),int(d["active"])
        if int(d["version"])!=1 or not 1<=count<=32 or not 0<=active<count:
            raise ValueError("Invalid field collection metadata.")
        fields = [ScalarField(*(d[f"{key}_{i}"] for key in ("values","origin","steps","periodic","name","unit"))) for i in range(count)]
        if sum(f.values.size for f in fields)>32000000: raise ValueError("Too many samples.")
    return fields,active

def section_mesh(xyz,z):
    """Triangular surface over finite raster samples, excluding masked corners."""
    from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
    ij = np.arange(z.size).reshape(z.shape)
    a,b,c,d = ij[:-1,:-1],ij[:-1,1:],ij[1:,1:],ij[1:,:-1]
    faces = np.stack([a,b,c,a,c,d],axis=-1).reshape(-1,3)
    valid = np.isfinite(z.ravel())
    faces = faces[valid[faces].all(axis=1)]
    if not len(faces): raise ValueError("No triangles in this section. Increase resolution.")
    faces = (np.cumsum(valid)-1)[faces]
    cells = vtkCellArray()
    cells.SetData(3,numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces.ravel(),dtype=np.int64),deep=True))
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(xyz.reshape(-1,3)[valid]),deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(pts)
    mesh.SetPolys(cells)
    val = numpy_to_vtk(z.ravel()[valid],deep=True)
    val.SetName("Section")
    mesh.GetPointData().SetScalars(val)
    return mesh
