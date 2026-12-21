import unittest
import numpy as np
from latticeview.analysis import geometry,coordination,rdf
class Lattice:
    def get_cartesian_coords(self,x):return np.asarray(x)*2
class Fixture:
    lattice=Lattice(); frac_coords=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[.5,.5,.5]]); volume=8
    def __len__(self):return 4
    def get_neighbor_list(self,r):return np.array([0,1]),np.array([1,0]),np.zeros((2,3)),np.ones(2)
class AnalysisTests(unittest.TestCase):
    def test_distance(self):self.assertAlmostEqual(geometry(Fixture(),[0,1],np.zeros((2,3))),1)
    def test_angle(self):self.assertAlmostEqual(geometry(Fixture(),[0,1,2],np.zeros((3,3))),90)
    def test_dihedral(self):self.assertAlmostEqual(abs(geometry(Fixture(),[0,1,2,3],np.zeros((4,3)))),90)
    def test_coordination(self):np.testing.assert_array_equal(coordination(Fixture(),2),[1,1,0,0])
    def test_rdf(self):
        x,y=rdf(Fixture(),2,2); self.assertAlmostEqual(y[1]*(4*np.pi/3*7)*2,2)
    def test_bad_cutoff(self):
        with self.assertRaises(ValueError):coordination(Fixture(),0)
