"""Model and grid utilities. Row lattices in Å, positive phase for F(hkl).
See the supplied manual, §§14.7–14.11 and 14.15, for transform conventions.
"""
import numpy as np
from .fields import ScalarField, BOHR
from .site_io import ADP

def indices(limit):
    if type(limit) is not int or not 1<=limit<=40:raise ValueError("Choose an index limit from 1 to 40.")
    m=np.arange(-limit,limit+1)
    return np.stack(np.meshgrid(m,m,m,indexing="ij"),axis=-1).reshape(-1,3)

def dispersion(symbol,wavelength):
    """f' and f'' (Chantler tables, through the optional xraydb package)."""
    try:import xraydb
    except ImportError:raise ValueError("Anomalous dispersion needs the xraydb package. Install it with: python -m pip install xraydb")
    energy=12398.4198/wavelength
    return float(xraydb.f1_chantler(symbol,energy))+1j*float(xraydb.f2_chantler(symbol,energy))

def factors(s,hkl,beam="X-ray",extra_b=0.,wavelength=None):
    from pymatgen.analysis.diffraction.xrd import ATOMIC_SCATTERING_PARAMS
    from pymatgen.analysis.diffraction.neutron import ATOMIC_SCATTERING_LEN
    h=np.asarray(hkl,float)
    if h.ndim!=2 or h.shape[1]!=3 or not np.isfinite(h).all() or not np.array_equal(h,np.rint(h)):
        raise ValueError("Supply integer h k l rows.")
    if len(h)*len(s)>15000000:raise ValueError("Reduce the reflection range or use a smaller input cell.")
    if beam not in ("X-ray","Neutron") or not np.isfinite(extra_b) or extra_b<0:raise ValueError("Check beam and extra B.")
    g=h@np.linalg.inv(s.lattice.matrix).T
    t=(g*g).sum(axis=1)/4
    out=np.zeros(len(h),complex)
    cache={}
    for site in s:
        weight=np.zeros(len(h),complex if wavelength else float)
        for el,occ in site.species.items():
            name=el.symbol
            if name not in cache:
                if beam=="X-ray":
                    if name not in ATOMIC_SCATTERING_PARAMS:raise ValueError("No X-ray parameters for "+name)
                    table=ATOMIC_SCATTERING_PARAMS[name]
                    cache[name]=el.Z-41.78214*t*sum(a*np.exp(-b*t) for a,b in table)
                    if wavelength:cache[name]=cache[name]+dispersion(name,wavelength)
                else:
                    if name not in ATOMIC_SCATTERING_LEN:raise ValueError("No neutron length for "+name)
                    cache[name]=float(ATOMIC_SCATTERING_LEN[name])
            weight+=occ*cache[name]
        U=site.properties.get(ADP)
        if U is not None:
            u=np.asarray(U,float)
            if u.shape!=(3,3) or np.min(np.linalg.eigvalsh(u)) < -1e-9:raise ValueError("Invalid displacement tensor.")
            weight*=np.exp(-2*np.pi**2*np.sum((g@u)*g,axis=1))
        out+=weight*np.exp(2j*np.pi*(h@site.frac_coords))
    return out*np.exp(-extra_b*t)

def synthesis(lattice,hkl,vals,n,unit="e",patterson=False):
    h=np.asarray(hkl,float)
    z=np.asarray(vals,complex)
    shape=(n,)*3 if np.isscalar(n) else tuple(int(v) for v in n)
    if any(not 3<=v<=601 or v%2==0 for v in shape) or np.prod(shape,dtype=float)>8e6 or h.shape!=(len(z),3) or not len(z):raise ValueError("Need h k l, complex F and odd grid sizes. Reduce the resolution if the grid is too large.")
    n=np.array(shape)
    if not np.isfinite(h).all() or not np.isfinite(z).all() or np.any(np.max(abs(h),axis=0)>n//2) or not np.array_equal(h,h.round()):raise ValueError("Invalid reflection or grid too small for indices.")
    h=h.astype(int)
    keys=np.ravel_multi_index((h%n).T,shape)
    if len(np.unique(keys))!=len(keys):raise ValueError("Remove duplicate reflection indices.")
    cube=np.zeros(shape,dtype=complex)
    cube.flat[keys]=z
    opposite=np.ravel_multi_index((-h%n).T,cube.shape)
    both=np.isin(opposite,keys)
    if not np.allclose(cube.ravel()[opposite[both]],z[both].conj(),atol=1e-7,rtol=1e-7):
        raise ValueError("Friedel pairs must be conjugates for a real map.")
    cube.flat[opposite]=z.conj()
    lattice=np.asarray(lattice,float)
    a=np.fft.fftn(abs(cube)**2 if patterson else cube).real/abs(np.linalg.det(lattice))
    kind="Patterson" if patterson else ("Model electron density" if unit=="e" else "Nuclear scattering-length density")
    return ScalarField(a,np.zeros(3),lattice/n[:,None],True,kind,unit+("²" if patterson else "")+"/Å³")

def grid_patterson(f):
    if not f.periodic:raise ValueError("Use a periodic scalar field.")
    voxel=abs(np.linalg.det(f.steps))
    values=np.fft.irfftn(abs(np.fft.rfftn(f.values))**2,s=f.values.shape,axes=(0,1,2))*voxel
    return ScalarField(values,np.zeros(3),f.steps.copy(),True,"Patterson · "+f.name,"("+f.unit+")² Å³")

def grid_factors(f,h):
    h=np.asarray(h)
    if not f.periodic or np.any(2*np.max(abs(h),axis=0)>=f.values.shape):
        raise ValueError("Use a periodic grid and indices strictly below each Nyquist limit.")
    # Grid indices are measured relative to the first sample.
    return np.fft.ifftn(f.values)[tuple(h.T)]*abs(np.linalg.det(f.span))

def energies(f):
    from .volume import gradient
    if not f.periodic or f.unit!="e/Å³" or np.min(f.values)<=0:
        raise ValueError("This approximation requires strictly positive periodic electron density in e/Å³. Signed or truncated maps can be unsuitable.")
    rho=f.values*BOHR**3
    lap=f.periodic_laplacian().values*BOHR**5
    grad=gradient(f).values*BOHR**4
    g=.3*(3*np.pi**2)**(2/3)*rho**(5/3)+grad**2/(72*rho)+lap/12
    v=lap/4-2*g
    return [f.derived(a,"Approx. "+name+" energy density","Ha/bohr³") for a,name in [(g,"kinetic"),(v,"potential"),(g+v,"total")]]

def electrostatic(s,charges):
    """charges: species name (Fe2+, Fe3+ or Al) or element symbol -> formal charge in e.
    Mixed sites carry their occupancy-weighted mean charge."""
    from pymatgen.analysis.ewald import EwaldSummation
    from pymatgen.core import Structure
    if len(s)>400:raise ValueError("Use a cell with at most 400 sites.")
    def charge(sp):
        for key in (str(sp),getattr(sp,"symbol",str(sp))):
            if key in charges:return float(charges[key])
        raise ValueError("Enter a charge for "+str(sp)+".")
    q=np.array([sum(charge(sp)*occ for sp,occ in a.species.items()) for a in s],float)
    if not np.isfinite(q).all() or np.any(abs(q)<1e-9) or abs(q.sum())>1e-6:
        raise ValueError(f"Every site needs a nonzero charge and the cell must be neutral. The cell now sums to {q.sum():+.4g} e.")
    copy=Structure(s.lattice,["H"]*len(s),s.frac_coords)
    copy.add_oxidation_state_by_site(q.tolist())
    e=EwaldSummation(copy)
    per=np.array([e.get_site_energy(i) for i in range(len(s))])
    return float(e.total_energy),np.column_stack((np.arange(len(s)),q,2*per/q,per))
