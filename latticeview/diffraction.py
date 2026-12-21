import numpy as np
from scipy.spatial import Voronoi
from pymatgen.analysis.diffraction.xrd import XRDCalculator


def pattern(structure, wavelength, low, high, width, eta):
    if not (0 < low < high < 180 and 0.005 <= width <= 10 and 0 <= eta <= 1 and wavelength > 0):
        raise ValueError('Invalid diffraction parameters.')
    p = XRDCalculator(wavelength=wavelength).get_pattern(structure, two_theta_range=(low, high))
    x = np.linspace(low, high, min(100000, max(2000, int((high-low)/width*15))))
    y = np.zeros_like(x)
    for pos, intensity in zip(p.x, p.y):
        z = (x-pos)/width
        y += intensity*((1-eta)*np.sqrt(4*np.log(2)/np.pi)*np.exp(-4*np.log(2)*z*z)+eta*2/np.pi/(1+4*z*z))/width
    if y.max()>0: y *= 100/y.max()
    return x,y,p


def reciprocal_points(structure,n):
    if not 1<=n<=8: raise ValueError('Range must be 1–8.')
    hkl=np.array(np.meshgrid(*[np.arange(-n,n+1)]*3,indexing='ij')).reshape(3,-1).T
    return hkl, hkl @ structure.lattice.reciprocal_lattice.matrix


def brillouin_vertices(structure):
    # pymatgen constructs the Wigner-Seitz cell of the reciprocal lattice.
    return structure.lattice.reciprocal_lattice.get_wigner_seitz_cell()
