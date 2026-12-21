import unittest
import numpy as np
from dataclasses import asdict
from latticeview.site_science import (parse_species,symbol_weights,occupancy_sectors,covariance_from_entry,
    cif_u_to_cart,cart_to_cif_u,validate_covariance,ellipsoid_axes,ellipsoid_vertices,rotate_covariance,
    matrix6,six,BondRule,PolyRule,choose_rule,clip_segment_to_cell,typed_bond_segments,convex_coordination,validate_style)
from latticeview.site_io import assign_metadata,p1_cif_text,number,LABEL,ADP
from latticeview.project import validate_scene,serializable_scene

class SiteTests(unittest.TestCase):
    def test_mixed_and_vacancy(self):
        species=parse_species("Al:0.67, Sc:0.25")
        np.testing.assert_allclose(sum(species.values()),.92)
        sectors=occupancy_sectors(species)
        self.assertEqual([r[0] for r in sectors],["Al","Sc","Vacancy"])
        np.testing.assert_allclose([r[2]-r[1] for r in sectors],[241.2,90.,28.8])
        self.assertAlmostEqual(sum(r[2]-r[1] for r in sectors),360)
    def test_oxidation_states(self):
        sp=parse_species("Fe2+:0.4, Fe3+:0.6")
        self.assertEqual(symbol_weights(sp),{"Fe":1.})
        self.assertEqual(len(occupancy_sectors(sp)),1)
    def test_invalid_occupancies(self):
        for t in ("Al:1.1","Al:0","Al:0.6,Sc:0.6","Al:-0.2","Xx:1","Al:0.3,Al:0.4","Al:nan","Al,"):
            with self.subTest(t=t),self.assertRaises(ValueError):parse_species(t)
    def test_style(self):
        s=validate_style("#2367af",.3,.8,False)
        self.assertEqual(s["radius"],.3); self.assertFalse(s["visible"])
        for args in (("blue",None,None),("",-1,None),("",None,1.2)):
            with self.assertRaises(ValueError):validate_style(*args)

class AdpTests(unittest.TestCase):
    def test_biso_uiso(self):
        a=np.eye(3)
        np.testing.assert_allclose(covariance_from_entry("Biso",str(8*np.pi**2*.012),a),np.eye(3)*.012)
        np.testing.assert_allclose(covariance_from_entry("Uiso",".012",a),np.eye(3)*.012)
    def test_nonorthogonal_reciprocal_invariant(self):
        a=np.array([[3,0,0],[-1.5,2.598076,0],[.4,.2,5.]])
        u=matrix6([.01,.015,.025,.003,.001,-.002])
        cart=cif_u_to_cart(u,a)
        np.testing.assert_allclose(cart_to_cif_u(cart,a),u,rtol=1e-12,atol=1e-12)
        h=np.array([2,-1,3]); rec=np.linalg.inv(a).T; d=np.diag(np.linalg.norm(rec,axis=1))
        q=h@rec
        self.assertAlmostEqual(q@cart@q,h@d@u@d@h,places=12)
        isotropic=np.eye(3)*.01
        np.testing.assert_allclose(cif_u_to_cart(cart_to_cif_u(isotropic,a),a),isotropic,atol=1e-12)
    def test_probability_axes(self):
        u=np.diag([.01,.04,.09]); axes,basis=ellipsoid_axes(u,.5)
        # 50% chi-square quantile with 3 degrees of freedom ≈2.365973884.
        np.testing.assert_allclose(axes,np.sqrt(2.365973884)*np.array([.1,.2,.3]),rtol=1e-8)
        p=ellipsoid_vertices(np.eye(3),[1,2,3],u,.5)-[1,2,3]
        np.testing.assert_allclose(np.einsum("ij,jk,ik->i",p,np.linalg.inv(u),p),[2.365973884]*3,rtol=1e-8)
        self.assertGreater(ellipsoid_axes(u,.9)[0][0],axes[0])
    def test_rotation(self):
        a=np.diag([4.,4.,6.]);r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        u=np.diag([.01,.03,.02]);np.testing.assert_allclose(rotate_covariance(u,r,a),np.diag([.03,.01,.02]))
    def test_invalid_tensor(self):
        for u in (np.diag([-.01,.01,.02]),np.ones((2,2)),np.array([[.1,.03,0],[.02,.1,0],[0,0,.1]])):
            with self.assertRaises(ValueError):validate_covariance(u)
        with self.assertRaises(ValueError):ellipsoid_axes(np.eye(3),1.)
    def test_native_vtk_ellipsoid(self):
        try:
            from vtkmodules.vtkFiltersSources import vtkSphereSource
            from vtkmodules.util.numpy_support import vtk_to_numpy
        except ImportError:self.skipTest("VTK unavailable")
        src=vtkSphereSource();src.SetRadius(1.);src.SetThetaResolution(32);src.SetPhiResolution(24);src.Update()
        unit=vtk_to_numpy(src.GetOutput().GetPoints().GetData()).astype(float)
        u=np.array([[.02,.005,0],[.005,.035,.002],[0,.002,.07]])
        p=ellipsoid_vertices(unit,[0,0,0],u,.9)
        from scipy.stats import chi2
        np.testing.assert_allclose(np.einsum("ij,jk,ik->i",p,np.linalg.inv(u),p),chi2.ppf(.9,3),rtol=2e-7)

class RuleTests(unittest.TestCase):
    def test_rule_order_and_mixed(self):
        a=("mixed",{"Al":.7,"Sc":.3});b=("N1",{"N":1})
        rules=[BondRule("@mixed","N",1,3,visible=False),BondRule("Sc","N",1,3)]
        self.assertEqual(choose_rule(rules,a,b,2),0);self.assertEqual(choose_rule(rules,b,a,2),0)
        self.assertIsNone(choose_rule(rules,a,b,.9))
        self.assertEqual(choose_rule(rules[1:],a,b,2),0)
        with self.assertRaises(ValueError):BondRule("Al","Xx",1,3)
    def test_segment_clipping(self):
        p,q=clip_segment_to_cell([.9,.5,.5],[1.1,.5,.5])
        np.testing.assert_allclose(p,[.9,.5,.5]);np.testing.assert_allclose(q,[1,.5,.5])
        self.assertIsNone(clip_segment_to_cell([-2,.3,.3],[-1,.3,.3]))
    def test_periodic_bonds(self):
        f=np.array([[.05,.5,.5],[.95,.5,.5],[.45,.5,.5]])
        a=np.diag([10.,10.,10.]);ids=[("Al1",{"Al":1}),("N1",{"N":1}),("N2",{"N":1})]
        raw=(np.array([0,1,0,2]),np.array([1,0,2,0]),np.array([[-1,0,0],[1,0,0],[0,0,0],[0,0,0]]),np.array([1,1,4,4]))
        r=[BondRule("Al","N",.5,2)]
        result=typed_bond_segments(f,a,ids,raw,r)
        self.assertEqual(len(result[0]),4)
        self.assertAlmostEqual(sum(np.linalg.norm(v[0]-v[1]) for v in result[0].reshape(-1,2,3)),1.)
    def test_internal_dup_bond(self):
        f=np.array([[.1,.1,.1],[.2,.1,.1]]);a=np.eye(3)*10
        raw=(np.array([0,1]),np.array([1,0]),np.zeros((2,3),int),np.ones(2))
        sites=[("Al1",{"Al":1}),("N",{"N":1})]
        r=typed_bond_segments(f,a,sites,raw,[BondRule("*","*",.1,2)])
        self.assertEqual(len(r[0]),2)
    def test_polyhedron(self):
        p=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
        v,t,volume=convex_coordination(p)
        self.assertEqual(len(t),4);self.assertAlmostEqual(volume,8/3)
        for tri in t:
            x=v[tri]
            self.assertGreater(np.dot(np.cross(x[1]-x[0],x[2]-x[0]),x.mean(axis=0)),0)
        with self.assertRaises(ValueError):convex_coordination([[0,0,0],[1,0,0],[0,1,0],[1,1,0]])
        rule=PolyRule("Al","N",1,3)
        self.assertTrue(rule.selects(("a",{"Al":1}),("b",{"N":1}),2))
        self.assertFalse(rule.selects(("b",{"N":1}),("a",{"Al":1}),2))

class CifMetadataTests(unittest.TestCase):
    def test_su_number(self):
        self.assertAlmostEqual(number("1.234(5)"),1.234);self.assertAlmostEqual(number("2.0(1)e-2"),.02)
        self.assertEqual(number("?"),None);self.assertAlmostEqual(number("1/3"),1/3)
    def test_explicit_symmetry_rotation(self):
        block={"_atom_site_label":["Al1"],"_atom_site_type_symbol":["Al"],"_atom_site_fract_x":["0.2"],
            "_atom_site_fract_y":["0.1"],"_atom_site_fract_z":["0.0"],"_atom_site_aniso_label":["Al1"]}
        for k,x in zip(("11","22","33","12","13","23"),(.01,.03,.02,0,0,0)):block["_atom_site_aniso_U_"+k]=[str(x)]
        rot=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        metadata,notes=assign_metadata(block,[[.2,.1,0],[.9,.2,0]],[{"Al":1}]*2,np.diag([4.,4.,6.]),[(np.eye(3),np.zeros(3)),(rot,np.zeros(3))])
        self.assertFalse(notes);self.assertEqual(metadata[0][LABEL],"Al1")
        np.testing.assert_allclose(metadata[0][ADP],np.diag([.01,.03,.02]))
        np.testing.assert_allclose(metadata[1][ADP],np.diag([.03,.01,.02]))
    def test_mixed_adp_conflict_no_silent_average(self):
        block={"_atom_site_label":["Al1","Sc1"],"_atom_site_type_symbol":["Al","Sc"],"_atom_site_fract_x":[".2",".2"],
               "_atom_site_fract_y":[".1",".1"],"_atom_site_fract_z":["0","0"],"_atom_site_occupancy":[".67",".33"],
               "_atom_site_U_iso_or_equiv":[".01",".02"]}
        metadata,notes=assign_metadata(block,[[.2,.1,0]],[{"Al":.67,"Sc":.33}],np.eye(3)*4,[(np.eye(3),np.zeros(3))])
        self.assertEqual(metadata[0][LABEL],"Al1/Sc1");self.assertNotIn(ADP,metadata[0]);self.assertTrue(notes)
        block["_atom_site_U_iso_or_equiv"]=[".01",".01"]
        metadata,notes=assign_metadata(block,[[.2,.1,0]],[{"Al":.67,"Sc":.33}],np.eye(3)*4,[(np.eye(3),np.zeros(3))])
        np.testing.assert_allclose(metadata[0][ADP],np.eye(3)*.01);self.assertFalse(notes)
    def test_expanded_cif_rows(self):
        text=p1_cif_text(np.eye(3)*4,[{"label":"M1","species":{"Al":.67,"Sc":.33},"frac":[.25,.5,.75],"adp":np.eye(3)*.01}])
        self.assertIn("M1_Al Al 0.25 0.5 0.75 0.67",text);self.assertIn("M1_Sc Sc 0.25 0.5 0.75 0.33",text)
        self.assertIn("_atom_site_aniso_U_23",text)
    def test_actual_pymatgen_cif_and_project_roundtrip(self):
        try:from pymatgen.core import Structure,Lattice
        except ImportError:self.skipTest("pymatgen unavailable")
        import tempfile
        from pathlib import Path
        from latticeview.site_io import export_cif,read_cif_structure,STYLE
        from latticeview import project
        a=Lattice.hexagonal(3.112,4.982)
        u=np.diag([.01,.02,.03])
        structure=Structure(a,[{"Al":.67,"Sc":.33},"N"],[[.333,.667,0],[.333,.667,.382]],
            site_properties={ADP:[u.tolist(),None],LABEL:["M1","N1"],STYLE:[{"visible":True},{}]})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.cif";export_cif(path,structure);out,notes=read_cif_structure(path)
            self.assertFalse(out.is_ordered);self.assertAlmostEqual(out.composition["Sc"],.33)
            mixed=next(s for s in out if not s.is_ordered)
            np.testing.assert_allclose(mixed.properties[ADP],u,atol=1e-7)
            p=Path(tmp)/"test.lvproj";settings=sample_settings()
            settings["crystal_scene"]={"bond_rules":[BondRule("Al","N",1,3)],"poly_rules":[PolyRule("Al","N",1,3)],"use_typed_bonds":True}
            project.save(p,structure,settings); loaded,s=project.load(p)
            np.testing.assert_allclose(loaded[0].properties[ADP],u);self.assertEqual(s["crystal_scene"]["bond_rules"][0],BondRule("Al","N",1,3))

def sample_settings():
    return {"name":"test","colors":{},"reps":[1,1,1],"mode":0,"radius":1.,"cutoff":2.2,
            "cell":True,"bonds":True,"background":"#17202b","parallel":False}

class ProjectTests(unittest.TestCase):
    def test_old_scene_defaults(self):
        s=validate_scene(sample_settings());self.assertFalse(s["crystal_scene"]["use_typed_bonds"])
        self.assertEqual(s["crystal_scene"]["probability"],.5)
    def test_rules_roundtrip(self):
        s=sample_settings();s["crystal_scene"]={"bond_rules":[BondRule("Al","N",1,3)],"poly_rules":[PolyRule("Al","N",1,3)],"use_typed_bonds":True}
        s=validate_scene(serializable_scene(s))
        self.assertEqual(s["crystal_scene"]["bond_rules"],[BondRule("Al","N",1,3)])
        self.assertEqual(s["crystal_scene"]["poly_rules"],[PolyRule("Al","N",1,3)])
    def test_invalid_settings(self):
        s=sample_settings();s["reps"]=[-1,1,1]
        with self.assertRaises(ValueError):validate_scene(s)
