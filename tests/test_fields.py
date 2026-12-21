import unittest
import tempfile
from pathlib import Path
import numpy as np
from latticeview.fields import ScalarField,load_npz,read_cube,BOHR,example_field
from latticeview.morphology import habit,plane_fit,plane_normal,face_angle

class FieldTests(unittest.TestCase):
    def test_affine_sampling_and_order(self):
        i,j,k=np.indices((5,6,7))
        steps=np.array([[.3,0,0],[.15,.2,0],[.02,0,.4]])
        field=ScalarField(2*i-3*j+4*k,[1,2,3],steps)
        q=np.array([1.2,2.3,3.4])
        self.assertAlmostEqual(float(field.sample_xyz(field.origin+q@steps)),float(q@[2,-3,4]))
        self.assertEqual(float(field.sample_xyz(field.xyz([1,1,1]))),17)
        self.assertTrue(np.isnan(field.sample_xyz(field.xyz([1.1,1,1]))))

    def test_periodic_boundary(self):
        f=example_field()
        np.testing.assert_allclose(f.sample_xyz(f.xyz([[0,0,0],[1,1,1],[-1,2,-3]])),[3,3,3])
        np.testing.assert_allclose(f.sample_xyz(f.xyz([-.0125,0,0])),(3+2+np.cos(2*np.pi/40))/2)

    def test_line_profile_and_slice(self):
        i,j,k=np.indices((4,5,6)); f=ScalarField(i+2*j+3*k,np.zeros(3),np.eye(3))
        d,y=f.profile([0,0,0],[1,1,1],8)
        np.testing.assert_allclose(y,np.linspace(0,26,8))
        self.assertAlmostEqual(d[-1],np.sqrt(50))
        p,v=f.slice([0,0,.4],[1,0,0],[0,1,0],11)
        self.assertEqual(p.shape,(11,11,3))
        np.testing.assert_allclose(v[[0,-1],[0,-1]],[6,17])

    def test_combine_and_validation(self):
        f=ScalarField(np.ones((3,3,3)),np.zeros(3),np.eye(3),True,"a","e/Å³")
        g=f.derived(f.values*3,"b")
        np.testing.assert_allclose(f.combine(g,"add").values,4)
        np.testing.assert_allclose(f.combine(g,"subtract").values,-2)
        self.assertEqual(f.combine(g,"divide").unit,"dimensionless")
        with self.assertRaises(ValueError):f.combine(g.derived(g.values,"x","eV"),"subtract")
        with self.assertRaises(ValueError):f.combine(g.derived(g.values*0,"zero"),"divide")
        with self.assertRaises(ValueError):f.combine(ScalarField(g.values,[1,0,0],g.steps,True,"x",f.unit),"add")

    def test_periodic_laplacian_skew(self):
        n=36; i,j,k=np.indices((n,n,n))
        lattice=np.array([[4,0,0],[1,3,0],[0,1,5]])
        h=np.array([1,2,1])
        v=np.cos(2*np.pi*(h[0]*i+h[1]*j+h[2]*k)/n)
        field=ScalarField(v,np.zeros(3),lattice/n,True)
        # Compare with continuum Cartesian Laplacian; second-order FD discretization.
        expected=-(2*np.pi)**2*np.linalg.norm(h@np.linalg.inv(lattice).T)**2*v
        self.assertLess(np.max(np.abs(field.periodic_laplacian().values-expected))/np.max(abs(expected)),.025)
        np.testing.assert_allclose(field.derived(np.ones_like(v),"constant").periodic_laplacian().values,0)

    def test_npz_roundtrip_and_cube(self):
        with tempfile.TemporaryDirectory() as d:
            f=example_field(); p=Path(d)/"test.npz"; f.save(p); r=load_npz(p)
            self.assertTrue(f.compatible(r)); np.testing.assert_array_equal(f.values,r.values)
            cube=Path(d)/"simple.cube"
            cube.write_text("fixture\nscalar\n0 1 2 3\n2 1 0 0\n2 0 1 0\n2 0 0 1\n0 1 2 3 4 5 6 7\n")
            c=read_cube(cube); np.testing.assert_allclose(c.origin,np.array([1,2,3])*BOHR)
            np.testing.assert_allclose(c.steps,np.eye(3)*BOHR); self.assertEqual(c.values[1,0,1],5)
            self.assertEqual(c.unit,"unspecified")
            cube.write_text("fixture\nscalar\n0 0 0 0\n2 1 0 0\n2 0 1 0\n2 0 0 1\n0 1\n")
            with self.assertRaises(ValueError):read_cube(cube)

    def test_peaks(self):
        f=example_field()
        peaks=f.peaks()
        self.assertEqual(len(peaks),1); np.testing.assert_allclose(peaks[0],[0,0,0,3])

class MorphologyTests(unittest.TestCase):
    def test_cube(self):
        faces=np.column_stack((np.vstack([np.eye(3),-np.eye(3)]),np.ones(6)*2))
        v,t,vol,area=habit(np.eye(3),faces)
        self.assertEqual(len(v),8); self.assertEqual(len(t),12)
        self.assertAlmostEqual(vol,64); self.assertAlmostEqual(area,96)
        with self.assertRaises(ValueError):habit(np.eye(3),faces[:-1])

    def test_normal_and_angle(self):
        lattice=np.array([[3,0,0],[1,4,0],[0,0,2]])
        normal=plane_normal(lattice,[1,0,0])
        self.assertAlmostEqual(float(normal@lattice[1]),0)
        self.assertAlmostEqual(face_angle(lattice,[1,0,0],[0,0,1]),90)

    def test_fit(self):
        p=[[0,0,2],[2,0,2],[0,3,2],[2,3,2]]
        center,n,rms=plane_fit(p)
        np.testing.assert_allclose(center,[1,1.5,2])
        self.assertAlmostEqual(abs(n[2]),1); self.assertAlmostEqual(rms,0)
        with self.assertRaises(ValueError):plane_fit([[0,0,0],[1,1,1],[2,2,2]])

class SceneTests(unittest.TestCase):
    def test_rigid_rotation_and_translation(self):
        from latticeview.scenes import place_points
        p=np.array([[0,0,0],[1,0,0],[0,1,0]])
        q=place_points(p,[0,0,90],[1,2,3])
        np.testing.assert_allclose(q,[[1,2,3],[1,3,3],[0,2,3]],atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(p[0]-p[1]),np.linalg.norm(q[0]-q[1]))

class ContourTests(unittest.TestCase):
    def test_actual_vtk_contour_in_skew_cell(self):
        try:
            from vtkmodules.util.numpy_support import vtk_to_numpy
        except ImportError:
            self.skipTest("VTK unavailable")
        from latticeview.fields import make_isosurface
        i,j,k=np.indices((5,6,7)); steps=np.array([[.3,0,0],[.15,.2,0],[.02,0,.4]])
        f=ScalarField(i.astype(float),[1,2,3],steps)
        mesh=make_isosurface(f,1.5)
        self.assertGreater(mesh.GetNumberOfCells(),0)
        xyz=vtk_to_numpy(mesh.GetPoints().GetData())
        idx=(xyz-f.origin)@np.linalg.inv(steps)
        np.testing.assert_allclose(idx[:,0],1.5,atol=1e-7)
        np.testing.assert_allclose(f.sample_xyz(xyz),1.5,atol=1e-7)
