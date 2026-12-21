import unittest
import tempfile
from pathlib import Path
import numpy as np
from latticeview.fields import ScalarField,make_isosurface
from latticeview import volume as v
from latticeview.morphology import expand_faces,habit

class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.a,self.b=v.demo(16)
        self.step=np.array([[.5,0,0],[-.3,.4,0],[.15,.15,.6]])
        i=np.indices((4,5,6)).transpose(1,2,3,0)
        self.linear=ScalarField((i@self.step)@[1,2,-2]+4,[2,3,4],self.step)
    def test_analytic_charge(self):
        self.assertAlmostEqual(v.integral(self.a),8)
        self.assertAlmostEqual(v.integral(self.b),8)
        self.assertAlmostEqual(v.integral(self.b.combine(self.a,"subtract")),0)
    def test_finite_trapezoid(self):
        f=self.linear
        self.assertAlmostEqual(v.integral(f),abs(np.linalg.det(f.span))*(4+.5*f.span.sum(axis=0)@[1,2,-2]))
    def test_gradient(self):
        np.testing.assert_allclose(v.gradient(self.linear).values,3)
    def test_periodic_gradient(self):
        f=self.a
        i=np.indices(f.values.shape)[0]
        g=f.derived(np.sin(2*np.pi*i/16),"sine")
        expected=np.sin(2*np.pi/16)*np.abs(np.cos(2*np.pi*i/16))*np.linalg.norm(np.linalg.inv(g.steps)[:,0])
        np.testing.assert_allclose(v.gradient(g).values,expected,atol=1.e-13)
    def test_fft_up_down(self):
        for n in [11,17,24]:
            target=v.demo(n)[1]
            result=v.registered(self.b,target,method="fourier")
            np.testing.assert_allclose(result.values,target.values,atol=1e-12)
            self.assertAlmostEqual(v.integral(result),8)
    def test_periodic_shift(self):
        r=v.registered(self.a,self.a,self.a.steps[0])
        np.testing.assert_allclose(r.values,np.roll(self.a.values,1,axis=0),atol=1e-12)
    def test_rotation(self):
        f=self.linear
        m=np.array([[0,1,0],[-1,0,0],[0,0,1]])
        t=ScalarField(f.values,f.origin+[1,2,3],f.steps@m)
        g=v.registered(f,t,[1,2,3],[0,0,90])
        np.testing.assert_allclose(g.values,f.values,atol=1e-12)
    def test_unsupported_registration(self):
        with self.assertRaises(ValueError): v.registered(self.linear,self.a)
        with self.assertRaises(ValueError): v.registered(self.linear,self.linear,[1,0,0])
        with self.assertRaises(ValueError): v.registered(self.a,self.a,[1,0,0],method="fourier")
        with self.assertRaises(ValueError): v.registered(self.a,self.a,angles=[0,0,5])
    def test_section_geometry(self):
        for f in [self.a,self.linear]:
            x,y,xyz,z=v.section(f,[1,1,1],1.2,75)
            self.assertTrue(np.isnan(z).any())
            frac=(xyz-f.origin)@np.linalg.inv(f.span)
            np.testing.assert_allclose(frac.sum(axis=2),1.2,atol=1e-10)
            ok=np.isfinite(z)
            np.testing.assert_allclose(z[ok],f.sample_xyz(xyz[ok]))
            np.testing.assert_allclose(np.linalg.norm(xyz[1,1]-xyz[0,0]),np.hypot(x[0,1]-x[0,0],y[1,0]-y[0,0]))
    def test_bad_section(self):
        for h,c in [([0,0,0],.5),([1,0,0],3),([1,1,1],0),([.5,0,0],.5)]:
            with self.assertRaises(ValueError): v.section(self.a,h,c)
    def test_projection_integral(self):
        for axis in range(3):
            for f in [self.a,self.linear]:
                x,y,z=v.projection(f,axis)
                area=abs((x[0,-1]-x[0,0])*(y[-1,0]-y[0,0]))
                average=(z[:-1,:-1]+z[1:,:-1]+z[:-1,1:]+z[1:,1:]).mean()/4
                self.assertAlmostEqual(area*average,v.integral(f))
    def test_contour_levels(self):
        np.testing.assert_allclose(v.contour_levels("3, 2 2",[1,4]),[2,3])
        self.assertEqual(len(v.contour_levels("",[1,4])),9)
        self.assertEqual(len(v.contour_levels("",[1,1])),0)
        with self.assertRaises(ValueError): v.contour_levels("nan",[1,4])
    def test_signed_mesh(self):
        try: import vtkmodules
        except ImportError: self.skipTest("VTK missing")
        f=self.b.combine(self.a,"subtract")
        for level in [-.02,.02]:
            s=make_isosurface(f,level)
            self.assertGreater(s.GetNumberOfCells(),0)
        x,y,xyz,z=v.section(f,[1,1,1],1.3,45)
        mesh=v.section_mesh(xyz,z)
        self.assertEqual(mesh.GetNumberOfPoints(),np.isfinite(z).sum())
        self.assertGreater(mesh.GetNumberOfPolys(),0)
    def test_periodic_plateau(self):
        a=np.zeros((7,7,7))
        a[0,0,0]=a[-1,0,0]=3
        a[3,3,3]=-2
        f=ScalarField(a,[1,2,3],np.eye(3),True)
        np.testing.assert_allclose(v.extrema(f),[[1,2,3,3,2]])
        np.testing.assert_allclose(v.extrema(f,-1),[[4,5,6,-2,1]])
    def test_flat_extrema(self):
        self.assertEqual(len(v.extrema(self.a.derived(np.ones_like(self.a.values),"constant"))),0)
    def test_voronoi_ties(self):
        f=ScalarField(np.ones((4,4,4))*3,[1,2,3],np.eye(3),True)
        data=v.voronoi(f,[[0,0,0],[.5,0,0]])
        np.testing.assert_allclose(data,[[32,96],[32,96]])
        with self.assertRaises(ValueError): v.voronoi(f,[[0,0,0],[1,0,0]])
    def test_skew_voronoi_oracle(self):
        from itertools import product
        a=np.array([[1.,0,0],[1.83,.5,0],[0,.05,1.]])
        sites=np.array([[.03,.07,.1],[.45,.19,.5],[.93,.82,.83]])
        f=ScalarField(np.arange(125.).reshape(5,5,5),np.zeros(3),a/5,True)
        result=v.voronoi(f,sites)
        images=np.array(list(product(range(-5,6),repeat=3)))
        brute=np.zeros_like(result)
        for idx in np.ndindex(f.values.shape):
            d=np.min(np.linalg.norm((sites[:,None,:]+images-np.array(idx)/5)@a,axis=2),axis=1)
            mask=np.isclose(d,d.min(),rtol=0,atol=1e-10)
            brute[mask]+=np.array([1,f.values[idx]])/mask.sum()
        np.testing.assert_allclose(result,brute*abs(np.linalg.det(f.steps)))
        self.assertAlmostEqual(result[:,1].sum(),v.integral(f))
    def test_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"grids.lvfields"
            v.save_collection(path,[self.a,self.linear],1)
            fields,i=v.load_collection(path)
            self.assertEqual(i,1)
            for a,b in zip(fields,[self.a,self.linear]):
                self.assertTrue(a.compatible(b))
                self.assertEqual(a.unit,b.unit)
                np.testing.assert_array_equal(a.values,b.values)
    def test_xsf_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.xsf"
            path.write_text("BEGIN_DATAGRID_3D_a\n2 2 2\n0 0 0\n2 0 0\n1 3 0\n0 1 4\n0 1 2 3 4 5 6 7\nEND_DATAGRID_3D\n")
            f=v.read_xsf(path)
            self.assertEqual(f.values[1,0,0],1)
            self.assertEqual(f.values[0,0,1],4)
            with self.assertRaises(ValueError):v.read_xsf(path,True)
    def test_xsf_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.xsf"
            for a in [self.linear,self.a]:
                v.write_xsf(a,path)
                b=v.read_xsf(path,a.periodic)
                self.assertTrue(a.compatible(b))
                np.testing.assert_array_equal(a.values,b.values)
            with path.open("a") as fh: fh.write("BEGIN_DATAGRID_3D_b\n")
            with self.assertRaises(ValueError):v.read_xsf(path)
    def test_rocksalt_faces(self):
        from itertools import permutations
        ops=[sign*np.eye(3)[list(order)] for order in permutations(range(3)) for sign in [-1,1]]
        faces=expand_faces(np.eye(3),[[1,0,0,2]],ops)
        self.assertEqual(len(faces),6)
        self.assertAlmostEqual(habit(np.eye(3),faces)[2],64)
        with self.assertRaises(ValueError): expand_faces(np.eye(3),[[1,0,0,2],[0,1,0,3]],ops)
    def test_polar_faces(self):
        R=np.array([[1,-1,0],[1,0,0],[0,0,1]])
        ops=[np.linalg.matrix_power(R,k) for k in range(6)]
        rows=expand_faces(self.a.span,[[1,0,0,2],[0,0,1,1]],ops)
        self.assertEqual(len(rows),7)
        self.assertFalse(any(row[2]==-1 for row in rows))
        with self.assertRaises(ValueError):habit(self.a.span,rows)

class VaspImportTests(unittest.TestCase):
    def test_chgcar_scaling(self):
        try:
            from pymatgen.io.vasp.outputs import Chgcar
        except ImportError: self.skipTest("VASP parser missing")
        from latticeview.fields import read_vasp
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CHGCAR"
            p.write_text("Synthetic charge fixture\n1\n2 0 0\n0 2 0\n0 0 2\nH\n1\nDirect\n0 0 0\n\n2 2 2\n1 2 3 4 5\n6 7 8\n")
            f,s=read_vasp(p,"charge")
            self.assertAlmostEqual(s.volume,8)
            self.assertAlmostEqual(f.values[1,0,0],2/8)
            self.assertAlmostEqual(v.integral(f),4.5)
            g,_=read_vasp(p,"potential")
            self.assertAlmostEqual(g.values[0,1,0],3)
            self.assertEqual(g.unit,"eV")
    def test_detected_face_family(self):
        try:
            from pymatgen.core import Structure,Lattice
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        except ImportError: self.skipTest("No pymatgen")
        s=Structure(Lattice.cubic(3),["Si"],[[0,0,0]])
        ops=[op.rotation_matrix for op in SpacegroupAnalyzer(s,symprec=.001).get_point_group_operations(cartesian=False)]
        self.assertEqual(len(expand_faces(s.lattice.matrix,[[1,0,0,2]],ops)),6)
