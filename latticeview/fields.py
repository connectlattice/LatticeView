"""Independent affine scalar-grid model for Field Studio.

All lengths are Å; grid step vectors are rows. Values[i,j,k] is at
origin + (i,j,k) @ steps. Periodic grids omit duplicated endpoint planes.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
BOHR = 0.529177210903
MAX_POINTS = 8_000_000

@dataclass
class ScalarField:
    values: np.ndarray
    origin: np.ndarray
    steps: np.ndarray
    periodic: bool = False
    name: str = "Scalar field"
    unit: str = "unspecified"

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        self.origin = np.asarray(self.origin, dtype=float)
        self.steps = np.asarray(self.steps, dtype=float)
        if (self.values.ndim != 3 or min(self.values.shape) < 2
                or self.values.size > MAX_POINTS or not np.isfinite(self.values).all()):
            raise ValueError("Grid must contain 2–8,000,000 finite samples in three dimensions, with at least two samples per axis.")
        if (self.origin.shape != (3,) or self.steps.shape != (3,3)
                or not np.isfinite(self.origin).all() or not np.isfinite(self.steps).all()
                or np.linalg.matrix_rank(self.steps) != 3):
            raise ValueError("Require a finite origin and three independent grid step vectors.")
        self.periodic = bool(self.periodic)
        self.name, self.unit = str(self.name), str(self.unit)

    @property
    def span(self):
        return (np.array(self.values.shape) - (not self.periodic))[:,None] * self.steps

    def xyz(self, fraction):
        return np.asarray(fraction) @ self.span + self.origin

    def compatible(self, other):
        return (self.values.shape == other.values.shape and self.periodic == other.periodic
                and np.allclose(self.steps, other.steps, atol=1e-9, rtol=1e-8)
                and np.allclose(self.origin, other.origin, atol=1e-9, rtol=1e-8))

    def derived(self, values, name, unit=None):
        return ScalarField(values, self.origin.copy(), self.steps.copy(), self.periodic,
                           name, self.unit if unit is None else unit)

    def combine(self, other, operation):
        if not self.compatible(other):
            raise ValueError("Grids differ in shape, origin, spacing or periodicity; alignment/resampling is required.")
        if operation in ("add","subtract") and self.unit != other.unit:
            raise ValueError("Addition/subtraction requires identical units.")
        if operation in ("add","subtract") and self.unit == "unspecified":
            raise ValueError("Set the same explicit physical unit for both fields before addition/subtraction.")
        if operation == "divide" and np.any(other.values == 0):
            raise ValueError("Denominator has zero samples; division is undefined.")
        operations = {"add":np.add, "subtract":np.subtract, "multiply":np.multiply, "divide":np.divide}
        if operation not in operations: raise ValueError("Unknown field operation.")
        unit = self.unit
        if operation == "multiply": unit = f"({self.unit})·({other.unit})"
        if operation == "divide": unit = "dimensionless" if self.unit == other.unit and self.unit != "unspecified" else f"({self.unit})/({other.unit})"
        return self.derived(operations[operation](self.values,other.values),f"{self.name} {operation} {other.name}",unit)

    def sample_xyz(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.shape[-1:] != (3,) or not np.isfinite(pts).all(): raise ValueError("Invalid sampling points.")
        idx = (pts - self.origin) @ np.linalg.inv(self.steps)
        if not self.periodic:
            # Correct floating roundoff at grid boundaries without extrapolating.
            upper = np.array(self.values.shape)-1
            idx = np.where(abs(idx)<1e-9,0,idx)
            idx = np.where(abs(idx-upper)<1e-9,upper,idx)
        out = map_coordinates(self.values, idx.reshape(-1,3).T, order=1,
                              mode="grid-wrap" if self.periodic else "constant", cval=np.nan, prefilter=False)
        return out.reshape(pts.shape[:-1])

    def profile(self, a, b, samples=201):
        a,b = np.asarray(a,float),np.asarray(b,float)
        if a.shape!=(3,) or b.shape!=(3,) or not 2<=samples<=10000: raise ValueError("Specify two fractional endpoints and 2–10000 points.")
        start,end = self.xyz(a),self.xyz(b)
        if np.linalg.norm(end-start)<=1e-12: raise ValueError("Profile endpoints must differ.")
        t = np.linspace(0,1,samples)
        pts = start+t[:,None]*(end-start)
        return t*np.linalg.norm(end-start),self.sample_xyz(pts)

    def slice(self, origin, u, v, resolution=201):
        """Parallelogram from fractional origin and two fractional displacement vectors."""
        origin,u,v = (np.asarray(x,float) for x in (origin,u,v))
        if any(x.shape!=(3,) for x in (origin,u,v)) or not 2<=resolution<=501: raise ValueError("Invalid slice vectors/resolution.")
        ur,vr = u@self.span,v@self.span
        if np.linalg.norm(np.cross(ur,vr))<=1e-12: raise ValueError("Slice vectors must be independent.")
        t = np.linspace(0,1,resolution)
        p,q = np.meshgrid(t,t,indexing="xy")
        xyz = self.xyz(origin+p[...,None]*u+q[...,None]*v)
        return xyz,self.sample_xyz(xyz)

    def periodic_laplacian(self):
        """Cartesian Laplacian from central differences, including skew-cell mixed terms."""
        if not self.periodic or min(self.values.shape)<3:
            raise ValueError("Laplacian requires a periodic grid with at least three points per axis.")
        f=self.values
        inv=np.linalg.inv(self.steps)
        metric=inv.T@inv
        result=np.zeros_like(f)
        for i in range(3):
            result+=metric[i,i]*(np.roll(f,-1,i)-2*f+np.roll(f,1,i))
            for j in range(i):
                mixed=(np.roll(np.roll(f,-1,i),-1,j)-np.roll(np.roll(f,-1,i),1,j)
                       -np.roll(np.roll(f,1,i),-1,j)+np.roll(np.roll(f,1,i),1,j))/4
                result+=2*metric[i,j]*mixed
        return self.derived(result,f"Laplacian of {self.name}",f"({self.unit})/Å²")

    def peaks(self, limit=50, threshold=None):
        """Grid-node local maxima (not interpolated critical points or basin integration)."""
        if not 1<=limit<=1000: raise ValueError("Peak count must be 1–1000.")
        f=self.values
        if np.ptp(f)==0: return np.empty((0,4))
        if threshold is None: threshold=float(f.min())
        idx=np.argwhere((f==maximum_filter(f,size=3,mode="wrap" if self.periodic else "nearest")) & (f>threshold))
        if not len(idx): return np.empty((0,4))
        vals=f[tuple(idx.T)]
        order=np.argsort(-vals,kind="stable")[:limit]
        return np.column_stack((self.origin+idx[order]@self.steps,vals[order]))

    def save(self, path):
        np.savez_compressed(path,values=self.values,origin=self.origin,steps=self.steps,
                            periodic=np.array(self.periodic),name=np.array(self.name),unit=np.array(self.unit))

def load_npz(path):
    with np.load(path,allow_pickle=False) as d:
        return ScalarField(d["values"],d["origin"],d["steps"],bool(d["periodic"].item()),
                           str(d["name"].item()),str(d["unit"].item()))

def _numbers(line):
    return [float(x.replace("D","E").replace("d","e")) for x in line.split()]

def read_cube(path):
    """Read single-scalar CUBE files, preserving scalar units (not inferred).
    Positive voxel counts => Bohr geometry, negative => Å geometry.
    Multi-orbital variants are explicitly rejected.
    """
    with open(path,encoding="utf-8",errors="strict") as fh:
        name=fh.readline().strip() or Path(path).name
        fh.readline()
        head=_numbers(fh.readline())
        if len(head) not in (4,5) or head[0]!=int(head[0]) or head[0]<0 or (len(head)==5 and head[4]!=1):
            raise ValueError("Only single-dataset CUBE with nonnegative atom count is supported.")
        nat=int(head[0]); origin=np.array(head[1:4])
        rows=np.array([_numbers(fh.readline()) for _ in range(3)])
        if rows.shape!=(3,4): raise ValueError("Invalid CUBE grid header.")
        counts=rows[:,0].astype(int)
        if not np.array_equal(counts,rows[:,0]) or not (np.all(counts>0) or np.all(counts<0)):
            raise ValueError("Mixed or invalid CUBE axis count signs.")
        factor=BOHR if counts[0]>0 else 1.
        shape=tuple(abs(counts))
        if min(shape)<2 or np.prod(shape,dtype=np.float64)>MAX_POINTS: raise ValueError("Unsupported CUBE grid size.")
        from math import prod
        n=prod(shape)
        for _ in range(nat):
            if len(_numbers(fh.readline()))<5: raise ValueError("Invalid CUBE atom header.")
        values=np.empty(n); offset=0
        for line in fh:
            arr=_numbers(line)
            if offset+len(arr)>n: raise ValueError("CUBE contains more than one scalar grid or trailing data.")
            values[offset:offset+len(arr)]=arr; offset+=len(arr)
        if offset!=n: raise ValueError("Truncated CUBE grid.")
    return ScalarField(values.reshape(shape),origin*factor,rows[:,1:]*factor,False,name,"unspecified")

def read_vasp(path, kind, channel="total"):
    """Use pymatgen's parser; normalize charge × cell volume to e/Å³."""
    from pymatgen.io.vasp.outputs import Chgcar, Locpot
    if kind not in ("charge","potential","ELF"): raise ValueError("Select the VASP dataset type.")
    data=(Locpot if kind=="potential" else Chgcar).from_file(str(path))
    if channel not in data.data: raise ValueError("Requested channel unavailable; available: "+", ".join(data.data))
    vals=np.asarray(data.data[channel],float)
    if kind=="charge": vals=vals/data.structure.volume
    unit={"charge":"e/Å³","potential":"eV","ELF":"dimensionless"}[kind]
    return ScalarField(vals,np.zeros(3),data.structure.lattice.matrix/np.array(vals.shape)[:,None],
                       True,Path(path).name+" / "+channel,unit),data.structure

def example_field():
    """A synthetic (not experimental/DFT) smooth signed field in a skew periodic cell."""
    n=40
    i,j,k=np.meshgrid(*(np.arange(n)/n for _ in range(3)),indexing="ij")
    val=np.cos(2*np.pi*i)+np.cos(2*np.pi*j)+np.cos(2*np.pi*k)
    return ScalarField(val,np.zeros(3),np.array([[4,0,0],[1,4,0],[0,0,5]])/n,True,"Synthetic periodic cosine field","arbitrary units")

def make_isosurface(field, level):
    """Contour in voxel-index space, then affine-transform to real Cartesian Å.
    Uses native VTK without a GUI; normals are recomputed by the renderer.
    """
    from vtkmodules.vtkCommonDataModel import vtkImageData,vtkPolyData
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkFiltersCore import vtkContourFilter
    from vtkmodules.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    if not np.isfinite(level):raise ValueError("Isovalue must be finite.")
    data=np.pad(field.values,((0,1),(0,1),(0,1)),mode="wrap") if field.periodic else field.values
    if data.size>MAX_POINTS+1_500_000:raise ValueError("Padded grid exceeds rendering limit.")
    grid=vtkImageData(); grid.SetDimensions(*data.shape)
    scalars=numpy_to_vtk(data.ravel(order="F"),deep=True); scalars.SetName("value")
    grid.GetPointData().SetScalars(scalars)
    contour=vtkContourFilter(); contour.SetInputData(grid); contour.SetValue(0,float(level))
    contour.ComputeNormalsOff(); contour.ComputeGradientsOff(); contour.Update()
    result=vtkPolyData(); result.DeepCopy(contour.GetOutput())
    if result.GetNumberOfPoints():
        xyz=vtk_to_numpy(result.GetPoints().GetData()).astype(float)@field.steps+field.origin
        points=vtkPoints(); points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz),deep=True)); result.SetPoints(points)
    return result
