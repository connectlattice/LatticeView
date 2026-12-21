"""Checks for the tools added in 1.4.3. Reference numbers for CaTiO3 come from the VESTA manual, section 11.4.3."""
import tempfile, unittest, warnings
from pathlib import Path
import numpy as np
from pymatgen.core import Lattice, Structure
from latticeview import coordination as co, file_formats as ff, grid_formats as gf, map_tools as mt, powder, reflections as rf
from latticeview.bonding import automatic_polyhedra, automatic_rules, build_scene, coordination_centers, suggested_outside
from latticeview.site_io import ADP, site_identity
warnings.simplefilter("ignore")
ALN = Structure(Lattice.hexagonal(3.112, 4.982), ["Al", "Al", "N", "N"], [[1/3, 2/3, 0], [2/3, 1/3, .5], [1/3, 2/3, .382], [2/3, 1/3, .882]])
NACL = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [.5, .5, .5]])
CATIO3 = Structure.from_spacegroup("Pbnm", Lattice.orthorhombic(5.3796, 5.4423, 7.6401), ["Ca", "Ti", "O", "O"],
                                   [[-.0068, .0359, .25], [0, .5, 0], [.0711, .4839, .25], [.7103, .2888, .0373]])

def scene(s, outside=1):
    symbols = {a.specie.symbol for a in s}
    rules, centers = automatic_rules(symbols), coordination_centers(symbols)
    ids, raw = [site_identity(a, i) for i, a in enumerate(s)], s.get_neighbor_list(max(r.maximum for r in rules))
    return build_scene(s.frac_coords, s.lattice.matrix, ids, raw, rules, outside, centers), automatic_polyhedra, (raw, ids, rules, centers)

class Drawing(unittest.TestCase):
    def test_cell_faces(self):
        sc, _, _ = scene(NACL, 0)
        self.assertEqual(len(sc.index), 27)
        self.assertTrue(sc.inside.all())
        self.assertEqual(len(sc.bonds), 54)
    def test_full_coordination(self):
        sc, poly, args = scene(ALN)
        links = poly(sc, *args)
        self.assertTrue(links and all(len(v) == 4 for v in links.values()))
        ends = {tuple(sorted(b[:2])) for b in sc.bonds.tolist()}
        self.assertEqual(len(ends), len(sc.bonds))
        d = np.linalg.norm(sc.coords[sc.bonds[:, 0]]-sc.coords[sc.bonds[:, 1]], axis=1)
        self.assertTrue(((d > 1.88) & (d < 1.91)).all())
    def test_alloy_centers(self):
        self.assertEqual(coordination_centers({"Al", "Sc", "N"}), {"Al", "Sc"})
        self.assertFalse(any({r.first, r.second} == {"Al", "Sc"} for r in automatic_rules({"Al", "Sc", "N"})))
    def test_molecule_kept_whole(self):
        # An O–H pair split across the cell face
        s = Structure(Lattice.cubic(8), ["O", "H"], [[.98, .5, .5], [.1, .5, .5]])
        whole, _, _ = scene(s, 2); cut, _, _ = scene(s, 0)
        self.assertEqual((len(whole.bonds), len(cut.bonds)), (2, 0))
        self.assertEqual(suggested_outside({"C", "H", "O"}), 2)
        self.assertEqual(suggested_outside({"Al", "N"}), 1)

class Polyhedra(unittest.TestCase):
    def test_manual_octahedron(self):
        i, j, t, d = CATIO3.get_neighbor_list(2.2)
        k = next(n for n, a in enumerate(CATIO3) if a.specie.symbol == "Ti")
        use = i == k
        r = co.describe(CATIO3[k].coords, (CATIO3.frac_coords[j[use]]+t[use])@CATIO3.lattice.matrix)
        self.assertEqual(r["shape"], "octahedron")
        for key, value, tol in (("average", 1.9546, .001), ("volume", 9.9546, .01), ("distortion", .00168, 5e-5), ("elongation", 1.0001, 5e-5), ("variance", .3773, .02), ("econ", 5.9994, 5e-4)):
            self.assertAlmostEqual(r[key], value, delta=tol, msg=key)
        self.assertAlmostEqual(co.valence_sum(r["lengths"], 1.815), 4.115, delta=.01)
        self.assertAlmostEqual(co.expected_length(4, 6, 1.815), 1.965, places=3)
    def test_manual_charges(self):
        i, j, _, d = CATIO3.get_neighbor_list(3.3)
        el = np.array([a.specie.symbol for a in CATIO3])
        use = (el[j] == "O") & (((el[i] == "Ti") & (d < 2.2)) | (el[i] == "Ca"))
        Q, _ = co.charge_distribution(len(el), i[use], j[use], d[use], [{"Ca": 2, "Ti": 4, "O": -2}[e] for e in el])
        self.assertAlmostEqual(Q.sum(), 0, places=8)
        self.assertAlmostEqual(max(Q[el == "O"]), -1.994, delta=.002)
        self.assertAlmostEqual(min(Q[el == "O"]), -2.013, delta=.002)
    def test_regular_solids(self):
        cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        p = (1+5**.5)/2
        ico = np.array([v for a in (-1, 1) for b in (-p, p) for v in ((0, a, b), (a, b, 0), (b, 0, a))])
        dode = np.concatenate((cube, [v for a in (-1/p, 1/p) for b in (-p, p) for v in ((0, a, b), (a, b, 0), (b, 0, a))]))
        for pts, name in ((cube, "cube"), (ico, "icosahedron"), (dode, "dodecahedron")):
            r = co.describe([0, 0, 0], pts)
            self.assertEqual(r["shape"], name)
            self.assertAlmostEqual(r["elongation"], 1, places=6)
            self.assertAlmostEqual(r["variance"], 0, places=6)

class Diffraction(unittest.TestCase):
    def test_against_pymatgen(self):
        from pymatgen.analysis.diffraction.neutron import NDCalculator
        from pymatgen.analysis.diffraction.xrd import XRDCalculator
        for s in (ALN, NACL):
            for beam, calc in (("X-ray", XRDCalculator), ("Neutron", NDCalculator)):
                ref = calc(1.54056).get_pattern(s, two_theta_range=(10, 120))
                ours = [(p["two_theta"], p["intensity"]) for p in powder.reflections(s, beam, 1.54056, 10, 120) if p["intensity"] > .01]
                np.testing.assert_allclose(ours, [(x, y) for x, y in zip(ref.x, ref.y) if y > .01], atol=1e-6)
    def test_first_aln_peak(self):
        p = powder.reflections(ALN, "X-ray", 1.54056, 20, 40)
        self.assertEqual([powder.index_text(q["hkl"][0][0], True) for q in p], ["(1 0 -1 0)", "(0 0 0 2)", "(1 0 -1 1)"])
        self.assertAlmostEqual(p[1]["two_theta"], 36.03, places=2)
    def test_dispersion_breaks_friedel(self):
        try: import xraydb
        except ImportError: self.skipTest("xraydb not installed")
        a, b = abs(mt.factors(ALN, [[0, 0, 2], [0, 0, -2]], "X-ray", 0, 1.54056))
        self.assertGreater(abs(a-b), .05)

class Fourier(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name)
    def test_symmetry_expansion_and_formats(self):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        ops = [(o.rotation_matrix, o.translation_vector) for o in SpacegroupAnalyzer(ALN, .01).get_symmetry_operations()]
        h, _ = powder.indices_to(ALN.lattice.matrix, .7)
        F = mt.factors(ALN, h)
        part = (h[:, 0] >= 0) & (h[:, 2] >= 0)
        rows = np.column_stack((h[part], abs(F[part])*1.1, abs(F[part]), F[part].real, F[part].imag, np.ones(part.sum())))
        np.savetxt(self.path/"a.txt", rows)
        fcf = "data_x\nloop_\n _refln_index_h\n _refln_index_k\n _refln_index_l\n _refln_F_meas\n _refln_F_sigma\n _refln_A_calc\n _refln_B_calc\n"
        fcf += "\n".join(" ".join(f"{v:.8f}" if n > 2 else str(int(v)) for n, v in enumerate(r)) for r in rows[:, [0, 1, 2, 3, 7, 5, 6]])
        (self.path/"a.fcf").write_text(fcf)
        for name in ("a.txt", "a.fcf"):
            k, fo, fc = rf.read_reflections(self.path/name)
            np.testing.assert_allclose(abs(rf.coefficients(fo, fc, 2)), .1*abs(fc), atol=1e-5)
            K, Z = rf.expand(k, fc, ops)
            self.assertEqual(len(K), len(h))
            np.testing.assert_allclose(Z, mt.factors(ALN, K), atol=1e-5)
        with self.assertRaises(ValueError): rf.expand(h, F*np.exp(1j*h[:, 0]), ops)
    def test_rectangular_grid(self):
        h, _ = powder.indices_to(ALN.lattice.matrix, .6)
        h = np.vstack(([[0, 0, 0]], h))
        f = mt.synthesis(ALN.lattice.matrix, h, mt.factors(ALN, h), 4*np.max(abs(h), axis=0)+1)
        self.assertAlmostEqual(float(f.values.mean()*ALN.volume), 40, places=6)
        gf.write_grd(f, self.path/"m.grd")
        g = gf.read_grid(self.path/"m.grd")
        np.testing.assert_allclose(g.values, f.values, atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(g.steps), np.linalg.det(f.steps), rtol=1e-6)
    def test_general_grid_drops_end_planes(self):
        n = 6; x = np.arange(n+1)/n
        a = np.cos(2*np.pi*x)[:, None, None]+np.sin(2*np.pi*x)[None, :, None]+np.zeros(n+1)
        (self.path/"a.led").write_text("t\n4 4 4 90 90 90\n7 7 7\n"+" ".join(f"{v:.9e}" for v in a.ravel()))
        f = gf.read_grid(self.path/"a.led")
        self.assertEqual(f.values.shape, (6, 6, 6)); np.testing.assert_allclose(f.values, a[:-1, :-1, :-1], atol=1e-8)
    def test_xplor(self):
        a = np.arange(4*5*6, dtype=float).reshape(4, 5, 6)
        t = "\n       1 !NTITLE\n REMARK x\n"+"".join(f"{v:8d}" for v in (4, 0, 3, 5, 0, 4, 6, 0, 5))+"\n"+"".join(f"{v:12.5E}" for v in (4, 5, 6, 90, 90, 90))+"\nZYX\n"
        for k in range(6):
            v = a[:, :, k].T.ravel(); t += f"{k:8d}\n"+"\n".join("".join(f"{x:12.5E}" for x in v[i:i+6]) for i in range(0, 20, 6))+"\n"
        (self.path/"a.xplor").write_text(t+"   -9999\n")
        np.testing.assert_allclose(gf.read_grid(self.path/"a.xplor").values, a)

class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
    def write(self, name, text):
        p = Path(self.dir.name)/name; p.write_text(text, encoding="utf-8"); return p
    def test_vesta_round_trip(self):
        s = Structure(ALN.lattice, [{"Al": .67, "Sc": .33}]*2+["N"]*2, ALN.frac_coords, site_properties={ADP: [(np.eye(3)*.01).tolist()]*4})
        q, notes, extra = ff.read_any(self.write("a.vesta", ff.vesta_text(s, "film", {"Al": "#010203"}, automatic_rules({"Al", "Sc", "N"}))))
        self.assertEqual(q.composition.almost_equals(s.composition), True)
        self.assertLess(np.abs(q.distance_matrix-s.distance_matrix).max(), 1e-5)
        self.assertAlmostEqual(q[0].properties[ADP][0][0], .01, places=6)
        self.assertEqual((extra["comment"], extra["colors"]["Al"], len(extra["bond_rules"])), ("film", "#010203", len(automatic_rules({"Al", "Sc", "N"}))))
    def test_shelx(self):
        t = "TITL salt\nCELL 1.54 5.64 5.64 5.64 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT 4\nSYMM Y,Z,X\nSYMM Z,X,Y\nSFAC NA CL\nUNIT 4 4\nFVAR 1.0\nNA1 1 0 0 0 10.166667 0.02\nCL1 2 0.5 0.5 0.5 10.166667 0.03\nHKLF 4\nEND\n"
        s, _, _ = ff.read_any(self.write("a.ins", t))
        self.assertEqual(dict(s.composition.as_dict()), {"Na": 4, "Cl": 4})
    def test_amc(self):
        t = "Halite\nSomeone\nJournal 1\n5.64 5.64 5.64 90 90 90 {}\natom x y z\nNa 0 0 0\nCl .5 .5 .5\n"
        s, _, extra = ff.read_any(self.write("a.amc", t.format("Fm3m")))
        self.assertEqual(len(s), 8); self.assertIn("Halite", extra["comment"])
        with self.assertRaises(ValueError): ff.read_any(self.write("b.amc", t.format("Fd3m")))
    def test_castep_and_xtl(self):
        s, _, _ = ff.read_any(self.write("a.cell", "%BLOCK LATTICE_ABC\nang\n3.1 3.1 4.98\n90 90 120\n%ENDBLOCK LATTICE_ABC\n%BLOCK POSITIONS_FRAC\nAl 1/3 2/3 0\nN 0.3333 0.6667 0.38\n%ENDBLOCK POSITIONS_FRAC\n"))
        self.assertEqual(s.composition.reduced_formula, "AlN")
        s, _, _ = ff.read_any(self.write("a.xtl", "TITLE salt\nCELL\n5.64 5.64 5.64 90 90 90\nSYMMETRY NUMBER 225\nATOMS\nNAME X Y Z\nNa 0 0 0\nCl .5 .5 .5\nEOF\n"))
        self.assertEqual(len(s), 8)
    def test_overlap_is_rejected(self):
        with self.assertRaises(ValueError): ff.read_any(self.write("a.xtl", "CELL\n4 4 4 90 90 90\nSYMMETRY NUMBER 1\nATOMS\nNAME X Y Z\nNa 0 0 0\nCl 0 0 0\nEOF\n"))

class Electrostatics(unittest.TestCase):
    def test_mixed_site_carries_mean_charge(self):
        self.assertAlmostEqual(-mt.electrostatic(NACL, {"Na": 1, "Cl": -1})[0]/4/14.399645*2.82, 1.747565, places=5)
        mixed = NACL.copy(); mixed.replace_species({"Na": {"Na": .5, "K": .5}})
        self.assertAlmostEqual(mt.electrostatic(mixed, {"Na": 1, "K": 1, "Cl": -1})[0], mt.electrostatic(NACL, {"Na": 1, "Cl": -1})[0], places=6)
        with self.assertRaises(ValueError): mt.electrostatic(NACL, {"Na": 1, "Cl": -2})

if __name__ == "__main__": unittest.main()
