import unittest
import numpy as np
from latticeview import map_tools as m
from latticeview.fields import ScalarField,BOHR
from latticeview.volume import integral
from pymatgen.core import Lattice,Structure

class Maps(unittest.TestCase):
    def setUp(self):
        self.s=Structure(Lattice.cubic(4),["Na","Cl"],[[0,0,0],[.5,.5,.5]])
        self.h=m.indices(3)
    def test_zero_f(self):
        self.assertAlmostEqual(m.factors(self.s,[[0,0,0]])[0].real,28)
    def test_fcc_absences(self):
        a=Structure.from_spacegroup("Fm-3m",Lattice.cubic(4),["Al"],[[0,0,0]])
        z=m.factors(a,[[1,0,0],[1,1,0],[1,1,1]])
        np.testing.assert_allclose(z[:2],0,atol=1e-9)
        self.assertGreater(abs(z[2]),1)
    def test_mixed(self):
        a=Structure(self.s.lattice,[{"Al":.67,"Sc":.33}],[[0,0,0]])
        self.assertAlmostEqual(m.factors(a,[[0,0,0]])[0].real,13*.67+21*.33)
    def test_neutron(self):
        a=Structure(self.s.lattice,["N"],[[.25,0,0]])
        z=m.factors(a,[[1,0,0]],"Neutron")
        np.testing.assert_allclose(z,9.36j,atol=1e-8)
    def test_adp(self):
        s=self.s.copy()
        s.add_site_property("lv_adp_cart",[(.01*np.eye(3)).tolist()]*2)
        ratio=m.factors(s,[[2,0,0]])/m.factors(self.s,[[2,0,0]])
        self.assertAlmostEqual(ratio[0].real,np.exp(-2*np.pi**2*.01*.25))
    def test_fourier(self):
        a=Structure(Lattice.hexagonal(3.1,5),["Al","N"],[[.17,.3,.21],[.22,.39,.55]])
        z=m.factors(a,self.h)
        f=m.synthesis(a.lattice.matrix,self.h,z,17)
        self.assertAlmostEqual(integral(f),20)
        np.testing.assert_allclose(m.grid_factors(f,self.h),z,atol=1e-10)
    def test_missing_pair(self):
        f=m.synthesis(np.eye(3),[[1,0,0]],[1j],9)
        np.testing.assert_allclose(f.values[:,0,0],2*np.sin(2*np.pi*np.arange(9)/9),atol=1e-11)
    def test_bad_pair(self):
        with self.assertRaises(ValueError):m.synthesis(np.eye(3),[[1,0,0],[-1,0,0]],[1j,1j],7)
        with self.assertRaises(ValueError):m.synthesis(np.eye(3),[[1,0,0],[1,0,0]],[1,1],7)
    def test_patterson(self):
        z=m.factors(self.s,self.h)
        f=m.synthesis(self.s.lattice.matrix,self.h,z,15)
        p=m.synthesis(self.s.lattice.matrix,self.h,z,15,patterson=True)
        np.testing.assert_allclose(p.values,m.grid_patterson(f).values,atol=1e-10)
        self.assertAlmostEqual(integral(p),28**2,places=8)
    def test_origin(self):
        f=ScalarField(np.ones((5,6,8)),[1,2,3],np.eye(3),True)
        p=m.grid_patterson(f)
        np.testing.assert_allclose(p.values,240)
        np.testing.assert_allclose(p.origin,0)
    def test_charge(self):
        s=Structure.from_spacegroup("Fm-3m",Lattice.cubic(5.64),["Na","Cl"],[[0,0,0],[.5,.5,.5]])
        energy,rows=m.electrostatic(s,{"Na":1,"Cl":-1})
        self.assertAlmostEqual(energy,rows[:,3].sum())
        self.assertAlmostEqual(energy,.5*(rows[:,1]*rows[:,2]).sum())
        self.assertAlmostEqual(-energy*2.82/(4*14.39964548),1.747565,places=5)
        with self.assertRaises(ValueError):m.electrostatic(s,{"Na":1,"Cl":-2})
    def test_energy(self):
        f=ScalarField(np.ones((5,6,8))/BOHR**3,[1,2,3],np.eye(3),True,"uniform","e/Å³")
        g,v,total=m.energies(f)
        np.testing.assert_allclose(g.values,.3*(3*np.pi**2)**(2/3))
        np.testing.assert_allclose(v.values,-2*g.values)
        np.testing.assert_allclose(total.values,-g.values)
        with self.assertRaises(ValueError):m.energies(f.derived(-f.values,"negative"))
    def test_sampling(self):
        f=ScalarField(np.ones((5,6,8)),[1,2,3],np.eye(3),True)
        with self.assertRaises(ValueError):m.grid_factors(f,m.indices(3))
        with self.assertRaises(ValueError):m.grid_patterson(ScalarField(f.values,f.origin,f.steps))
