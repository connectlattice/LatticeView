import unittest
import numpy as np
try:
    from pymatgen.core import Structure,Lattice
except ImportError: Structure=None
from latticeview.analysis import coordination
@unittest.skipIf(Structure is None,'pymatgen unavailable')
class CrystalTests(unittest.TestCase):
    def test_fcc(self):
        s=Structure(Lattice.cubic(4),['Cu']*4,[[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]])
        np.testing.assert_array_equal(coordination(s,3),[12]*4)
    def test_aln(self):
        s=Structure(Lattice.hexagonal(3.112,4.982),['Al','Al','N','N'],[[1/3,2/3,0],[2/3,1/3,.5],[1/3,2/3,.382],[2/3,1/3,.882]])
        np.testing.assert_array_equal(coordination(s,2.2),[4]*4); self.assertAlmostEqual(s.volume,41.79,places=1)
    def test_reciprocal(self):
        from latticeview.diffraction import reciprocal_points
        s=Structure(Lattice.cubic(4),['Cu'],[[0,0,0]])
        h,p=reciprocal_points(s,1); np.testing.assert_allclose(p,h*np.pi/2)
