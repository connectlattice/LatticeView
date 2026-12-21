import unittest
import tempfile
from pathlib import Path
from itertools import product
import numpy as np
from latticeview.periodic_scene import (ClipPlane,atom_instances,clip_segment,plane_polygon,
    periodic_edges,Edge,bond_segments,repeat_segment,value_measure)
from latticeview.connectivity import periodic_components,hydrogen_bonds
from latticeview.site_science import BondRule,PolyRule
from latticeview.vector_symmetry import transform_vector,propagate_orbit
from latticeview.scene_document import SiteData,PhaseData,SceneDocument,SiteRef,Measurement

class BoundsTests(unittest.TestCase):
    def test_negative_fractional_range_half_open(self):
        ids,imgs,pts=atom_instances([[0,0,0]],[[-1,1],[0,1],[0,1]])
        np.testing.assert_array_equal(imgs,[[-1,0,0],[0,0,0]])
        np.testing.assert_allclose(pts,[[-1,0,0],[0,0,0]])
    def test_inclusive_faces(self):
        ids,images,pts=atom_instances([[0,0,0]],[[0,1],[0,1],[0,1]],inclusive=True)
        self.assertEqual(len(ids),8);self.assertEqual(len({tuple(v) for v in images}),8)
    def test_oblique_halfspace(self):
        f=[[.2,.2,.2],[.8,.8,.2]]
        a,_,_=atom_instances(f,[[0,1]]*3,[ClipPlane((1,1,0),1)])
        self.assertEqual(a.tolist(),[0])
        b,_,_=atom_instances(f,[[0,1]]*3,[ClipPlane((1,1,0),1,False)])
        self.assertEqual(b.tolist(),[1])
    def test_fractional_segment_clip(self):
        cut=clip_segment([-.5,.5,.5],[1.5,.5,.5],[[0,1]]*3,[ClipPlane((1,0,0),.5)])
        np.testing.assert_allclose(cut,[[0,.5,.5],[.5,.5,.5]])
        self.assertIsNone(clip_segment([-.5,.2,.5],[-.1,.2,.5],[[0,1]]*3))
    def test_plane_in_skew_box(self):
        p=plane_polygon(ClipPlane((1,1,0),1),[[0,1]]*3,[ClipPlane((0,0,1),.4)])
        self.assertEqual(len(p),4)
        np.testing.assert_allclose(p[:,0]+p[:,1],1)
        self.assertLessEqual(p[:,2].max(),.4+1e-9)
    def test_repeated_clipped_bond(self):
        p=repeat_segment([.9,.5,.5],[1.1,.5,.5],[[0,1]]*3)
        self.assertEqual(len(p),2);self.assertAlmostEqual(sum(np.linalg.norm(b-a) for a,b in p),.2)
    def test_instance_limit(self):
        with self.assertRaises(ValueError):atom_instances([[0,0,0]],[[0,3]]*3,limit=5)

class PeriodicTopologyTests(unittest.TestCase):
    def test_cubic_self_image_edges(self):
        e=periodic_edges([[0,0,0]],np.eye(3)*3,3.1)
        self.assertEqual(len(e),3)
        self.assertTrue(all(x.i==x.j==0 and np.isclose(x.distance,3.) for x in e))
        c=periodic_components(1,e)[0]
        self.assertEqual(c.dimension,3)
    def test_skew_exact_edges_vs_brute_force(self):
        a=np.array([[2.8,0,0],[2.2,1.9,0],[.4,.3,3.1]])
        f=np.array([[.1,.8,.2],[.9,.1,.35],[.44,.52,.62]])
        cutoff=2.2;actual={(e.i,e.j,e.image) for e in periodic_edges(f,a,cutoff)}
        expected=set()
        for i,j in product(range(len(f)),repeat=2):
            for t in product(range(-4,5),repeat=3):
                if (i,j,t)>=(j,i,tuple(-x for x in t)):continue
                d=np.linalg.norm((f[j]+t-f[i])@a)
                if 1e-8<d<=cutoff+1e-8:expected.add((i,j,t))
        self.assertEqual(expected,actual)
    def test_finite_cluster_straddles_boundary(self):
        e=periodic_edges([[.95,.5,.5],[.05,.5,.5]],np.eye(3)*10,1.1)
        self.assertEqual(len(e),1)
        c=periodic_components(2,e)[0]
        self.assertEqual(c.dimension,0);self.assertEqual(len(c.sites),2)
        self.assertEqual(c.images[1],(1,0,0))
    def test_network_rank(self):
        for dim in range(4):
            edges=[Edge(0,0,tuple(np.eye(3,dtype=int)[i]),1) for i in range(dim)]
            self.assertEqual(periodic_components(1,edges)[0].dimension,dim)
    def test_two_independent_components(self):
        e=[Edge(0,1,(0,0,0),1),Edge(2,2,(1,0,0),1)]
        c=periodic_components(4,e)
        self.assertEqual([(v.sites,v.dimension) for v in c],[([0,1],0),([2],1),([3],0)])
    def test_typed_periodic_clipping_cartesian(self):
        f=[[.9,.5,.5],[.1,.5,.5]];a=np.eye(3)*10
        edges=periodic_edges(f,a,2.1)
        sites=[("Al1",{"Al":1}),("N1",{"N":1})]
        groups=bond_segments(f,a,sites,edges,[BondRule("Al","N",1,2.1)],[[0,1]]*3,[ClipPlane((1,0,0),.95)])
        self.assertEqual(len(groups[0]),4)
        self.assertAlmostEqual(sum(np.linalg.norm(b-c) for c,b in groups[0].reshape(-1,2,3)),1.5)
    def test_hbond_linear(self):
        # D at x=2 Å, H at 3 Å, A at 5 Å. D-H-A is 180 degrees.
        f=[[.2,.5,.5],[.3,.5,.5],[.5,.5,.5]]
        a=np.eye(3)*10;s=[("D",{"O":1}),("H",{"H":1}),("A",{"O":1})]
        e=periodic_edges(f,a,2.6)
        h=hydrogen_bonds(f,a,s,e)
        self.assertEqual(len(h),1);self.assertAlmostEqual(h[0].angle,180);self.assertAlmostEqual(h[0].ha,2)
    def test_hbond_periodic_images(self):
        f=[[.85,.5,.5],[.95,.5,.5],[.15,.5,.5]]
        a=np.eye(3)*10;s=[("D",{"O":1}),("H",{"H":1}),("A",{"N":1})]
        h=hydrogen_bonds(f,a,s,periodic_edges(f,a,2.6))
        self.assertEqual(len(h),1);self.assertEqual(h[0].acceptor_image,(1,0,0))
    def test_hbond_reject_wrong_angle(self):
        f=[[.2,.5,.5],[.3,.5,.5],[.3,.7,.5]]
        a=np.eye(3)*10;s=[("D",{"O":1}),("H",{"H":1}),("A",{"O":1})]
        self.assertFalse(hydrogen_bonds(f,a,s,periodic_edges(f,a,2.6)))

class SymmetryTests(unittest.TestCase):
    def test_inversion_polar_axial(self):
        a=np.eye(3)*4;r=-np.eye(3);v=[1,2,3]
        np.testing.assert_allclose(transform_vector(v,r,a,"polar"),[-1,-2,-3])
        np.testing.assert_allclose(transform_vector(v,r,a,"axial"),v)
        np.testing.assert_allclose(transform_vector(v,r,a,"magnetic",-1),[-1,-2,-3])
    def test_mirror_axial(self):
        r=np.diag([-1,1,1])
        np.testing.assert_allclose(transform_vector([1,2,3],r,np.eye(3),"magnetic"),[1,-2,-3])
    def test_hexagonal_twofold_metric(self):
        a=[[3,0,0],[-1.5,3*np.sqrt(3)/2,0],[0,0,5]]
        r=np.diag([-1,-1,1])
        np.testing.assert_allclose(transform_vector([1,2,3],r,a,"polar"),[-1,-2,3],atol=1e-10)
    def test_orbit_antiferro_translation(self):
        f=[[0,0,0],[.5,0,0]];s=[{"Fe":1},{"Fe":1}]
        result=propagate_orbit(f,np.eye(3)*4,s,0,[0,0,2],[(np.eye(3),[.5,0,0],-1)],"magnetic")
        np.testing.assert_allclose(result[0],[0,0,2]);np.testing.assert_allclose(result[1],[0,0,-2])
    def test_conflicting_special_position(self):
        with self.assertRaises(ValueError):propagate_orbit([[0,0,0]],np.eye(3),[{"Fe":1}],0,[0,0,1],[(np.eye(3),[0,0,0],-1)],"magnetic")
    def test_species_and_metric_validation(self):
        with self.assertRaises(ValueError):propagate_orbit([[0,0,0],[.5,0,0]],np.eye(3),[{"Fe":1},{"O":1}],0,[0,0,1],[(np.eye(3),[.5,0,0],1)])
        with self.assertRaises(ValueError):transform_vector([1,0,0],[[1,1,0],[0,1,0],[0,0,1]],np.eye(3),"polar")

class SceneTests(unittest.TestCase):
    def test_measurement_values(self):
        self.assertAlmostEqual(value_measure([[0,0,0],[1,2,2]])[1],3)
        self.assertAlmostEqual(value_measure([[1,0,0],[0,0,0],[0,1,0]])[1],90)
        self.assertAlmostEqual(value_measure([[0,1,0],[0,0,0],[1,0,0],[1,0,1]])[1],90)
        with self.assertRaises(ValueError):value_measure([[0,0,0],[1,0,0],[2,0,0],[3,0,0]])
    def test_scene_roundtrip_and_moving_measurement(self):
        a=PhaseData("Al phase",np.eye(3).tolist(),[SiteData("Al1",{"Al":.7,"Sc":.3},[0,0,0],adp=(np.eye(3)*.01).tolist(),moment=[0,0,2])],planes=[ClipPlane((1,0,0),.7)],
                    bond_rules=[BondRule("Al","N",1,2)],poly_rules=[PolyRule("Al","N",1,2)])
        b=PhaseData("N phase",np.eye(3).tolist(),[SiteData("N1",{"N":1},[.5,0,0])],shift=[1,0,0])
        r1=SiteRef(a.id,0,(0,0,0));r2=SiteRef(b.id,0,(0,0,0));m=Measurement([r1,r2])
        doc=SceneDocument([a,b],[m],colors={"Al":"#adb6cc"})
        self.assertAlmostEqual(doc.measure(m)[1],1.5)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"scene.lvscene";doc.save(p);loaded=SceneDocument.load(p)
            self.assertEqual(len(loaded.phases),2);self.assertEqual(loaded.phases[0].bond_rules,a.bond_rules)
            self.assertEqual(loaded.phases[0].planes,a.planes)
            self.assertEqual(loaded.phases[0].sites[0].species,a.sites[0].species)
            self.assertAlmostEqual(loaded.measure(loaded.measurements[0])[1],1.5)
            loaded.phases[1].shift=[2,0,0];self.assertAlmostEqual(loaded.measure(loaded.measurements[0])[1],2.5)
            loaded.remove_phase(a.id);self.assertEqual(len(loaded.measurements),0)
    def test_scene_layer_rotation_and_image(self):
        p=PhaseData("test",np.eye(3).tolist(),[SiteData("N1",{"N":1},[.25,0,0])],angles=[0,0,90],shift=[2,3,0])
        doc=SceneDocument([p])
        np.testing.assert_allclose(doc.position(SiteRef(p.id,0,(1,0,0))),[2,4.25,0],atol=1e-10)
    def test_scene_invalid_references(self):
        p=PhaseData("test",np.eye(3).tolist(),[SiteData("N1",{"N":1},[0,0,0])])
        with self.assertRaises(ValueError):SceneDocument([p],[Measurement([SiteRef(p.id,0,(0,0,0)),SiteRef("unknown",0,(0,0,0))])])
    def test_vtk_line_coordinates(self):
        try:
            from vtkmodules.vtkCommonCore import vtkPoints
            from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
            from vtkmodules.util.numpy_support import numpy_to_vtk,vtk_to_numpy
        except ImportError:self.skipTest("VTK unavailable")
        a=np.array([[3,0,0],[-1.5,2.598,0],[0,0,5.]])
        cut=clip_segment([-.2,.2,.5],[1.2,.2,.5],[[0,1]]*3,[ClipPlane((1,0,0),.7)])
        xyz=np.asarray(cut)@a
        points=vtkPoints();points.SetData(numpy_to_vtk(xyz,deep=True));lines=vtkCellArray()
        lines.InsertNextCell(2);lines.InsertCellPoint(0);lines.InsertCellPoint(1)
        mesh=vtkPolyData();mesh.SetPoints(points);mesh.SetLines(lines)
        np.testing.assert_allclose(vtk_to_numpy(mesh.GetPoints().GetData()),xyz)
        self.assertAlmostEqual(np.linalg.norm(xyz[1]-xyz[0]),2.1)
