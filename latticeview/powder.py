"""Powder patterns from the model: occupancies, displacements, X-rays or neutrons."""
import numpy as np
from .map_tools import factors

# Wavelengths in Å (International Tables C, table 4.2.2.1 region; Kα1, Kα2).
SOURCES = {"Cu Kα1": [(1.54056, 1.)], "Cu Kα1 + Kα2": [(1.54056, 1.), (1.54439, .5)], "Co Kα1 + Kα2": [(1.78897, 1.), (1.79285, .5)],
           "Fe Kα1 + Kα2": [(1.93604, 1.), (1.93998, .5)], "Cr Kα1 + Kα2": [(2.28970, 1.), (2.29361, .5)],
           "Mo Kα1 + Kα2": [(.70930, 1.), (.71359, .5)], "Ag Kα1 + Kα2": [(.55941, 1.), (.56380, .5)], "Custom wavelength": None}

def indices_to(lattice, dmin):
    """All h k l with spacing of at least dmin, without 0 0 0."""
    a = np.asarray(lattice, float)
    if not np.isfinite(dmin) or dmin < .1: raise ValueError("Use a smallest spacing of at least 0.1 Å.")
    limit = np.floor(np.linalg.norm(a, axis=1)/dmin+1e-9).astype(int)
    if np.prod(2.*limit+1) > 4e6: raise ValueError("Too many reflections. Use a larger smallest spacing or a smaller cell.")
    h = np.stack(np.meshgrid(*[np.arange(-n, n+1) for n in limit], indexing="ij"), axis=-1).reshape(-1, 3)
    g = np.linalg.norm(h@np.linalg.inv(a).T, axis=1)
    use = (g > 1e-9) & (g <= 1/dmin+1e-9)
    order = np.argsort(g[use], kind="stable")
    return h[use][order], g[use][order]

def families(h, hexagonal=False):
    """Representative index and multiplicity. Hexagonal indices are compared as h k i l."""
    groups = {}
    for a in np.asarray(h).tolist():
        basal = sorted(abs(v) for v in (a[0], a[1], -a[0]-a[1])) if hexagonal else None
        key = (*basal, abs(a[2])) if hexagonal else tuple(sorted(map(abs, a)))
        groups.setdefault(key, []).append(tuple(a))
    # Prefer indices without minus signs, then the largest first index.
    return [(max(v, key=lambda a: (sum(x >= 0 for x in a), a)), len(v)) for v in groups.values()]

def reflections(s, beam, wavelength, low, high, dispersion=False):
    """Peaks: 2θ, d, intensity (LP corrected), multiplicity, representative index, mean |F|."""
    hexagonal = is_hexagonal(s.lattice)
    if not (0 < low < high < 180) or not wavelength > 0: raise ValueError("Check the wavelength and the 2θ range.")
    h, g = indices_to(s.lattice.matrix, max(wavelength/(2*np.sin(np.radians(high/2))), .1))
    theta = np.arcsin(np.clip(g*wavelength/2, 0, 1))
    use = 2*np.degrees(theta) >= low
    h, g, theta = h[use], g[use], theta[use]
    if not len(h): return []
    f = factors(s, h, beam, 0., wavelength if dispersion and beam == "X-ray" else None)
    lp = 1/(np.sin(theta)**2*np.cos(theta))
    if beam == "X-ray": lp = lp*(1+np.cos(2*theta)**2)
    I = abs(f)**2*lp
    cut = np.flatnonzero(np.diff(2*np.degrees(theta)) > 1e-4)+1
    peaks = []
    for block in np.split(np.arange(len(h)), cut):
        total = I[block].sum()
        # One index per family, strongest first. Families only merge if |F| agrees.
        names = []
        strong = block[I[block] > 1e-6*max(total, 1e-30)]
        strong = strong[np.argsort(-abs(f[strong]), kind="stable")]
        steps = np.flatnonzero(-np.diff(abs(f[strong])) > 1e-4*max(abs(f[strong]).max(initial=1), 1))+1
        for group in np.split(strong, steps):
            if not len(group): continue
            names += families(h[group], hexagonal)
        peaks.append({"two_theta": float(2*np.degrees(theta[block[0]])), "d": float(1/g[block[0]]), "intensity": float(total),
                      "multiplicity": len(strong) if len(strong) else len(block), "hkl": names, "F": float(np.sqrt((abs(f[block])**2).mean()))})
    top = max((p["intensity"] for p in peaks), default=0)
    if top <= 0: return []
    peaks = [p for p in peaks if p["intensity"] > 1e-5*top]
    for p in peaks: p["intensity"] *= 100/top
    return peaks

def profile(sets, low, high, width, eta, zero=0.):
    """Pseudo-Voigt sum. sets is [(peaks, weight), ...] on a common scale."""
    if not .005 <= width <= 10 or not 0 <= eta <= 1: raise ValueError("Check the peak width and shape.")
    x = np.linspace(low, high, min(60000, max(2000, int((high-low)/width*15))))
    y = np.zeros_like(x)
    for peaks, weight in sets:
        for p in peaks:
            z = (x-p["two_theta"]-zero)/width
            y += weight*p["intensity"]*((1-eta)*np.sqrt(4*np.log(2)/np.pi)*np.exp(-4*np.log(2)*z*z)+eta*2/np.pi/(1+4*z*z))
    return x, y*100/y.max() if y.max() > 0 else y

def index_text(hkl, hexagonal=False):
    v = list(hkl)
    if hexagonal: v = [v[0], v[1], -v[0]-v[1], v[2]]
    return "("+" ".join(str(int(n)) for n in v)+")"

def is_hexagonal(lattice):
    a, b, _ = lattice.abc
    return abs(a-b) < 1e-3 and np.allclose(lattice.angles, (90, 90, 120), atol=.02)
