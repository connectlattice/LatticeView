"""Text density grids listed in the VESTA manual, section 17.4.2."""
from pathlib import Path
import re
import numpy as np
from .fields import ScalarField

ED = {".led": ("Laplacian of electron density", "e/Å⁵"), ".ked": ("Kinetic energy density", "Ha/bohr³"),
      ".ped": ("Potential energy density", "Ha/bohr³"), ".ted": ("Electronic energy density", "Ha/bohr³")}
SUFFIXES = {".grd", ".xplor", *ED}

def _matrix(cell):
    from pymatgen.core import Lattice
    return Lattice.from_parameters(*cell).matrix

def _wrapped(a):
    """Drop repeated end planes after checking that they really repeat."""
    size = max(float(np.ptp(a)), 1e-30)
    for k in range(3):
        if np.max(abs(np.take(a, 0, k)-np.take(a, -1, k))) > 1e-3*size:
            raise ValueError("The first and last planes differ, so this grid is not periodic.")
    return a[:-1, :-1, :-1]

def read_grid(path):
    ext = Path(path).suffix.lower()
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if ext == ".xplor": return _xplor(text, Path(path).name)
    head = text.split("\n", 3)
    cell, shape = [float(x) for x in head[1].split()[:6]], [int(x) for x in head[2].split()[:3]]
    values = np.array(re.sub(r"(?<=\d)[dD](?=[+-]?\d)", "e", head[3]).split(), float)
    if len(cell) != 6 or len(shape) != 3 or values.size != np.prod(shape): raise ValueError("Grid size and number of values do not agree.")
    a = values.reshape(shape)
    if ext != ".grd": a = _wrapped(a)
    name, unit = ED.get(ext, (head[0].strip() or Path(path).stem, "unspecified"))
    return ScalarField(a, np.zeros(3), _matrix(cell)/np.array(a.shape)[:, None], True, name, unit)

def _xplor(text, name):
    lines = [l for l in text.splitlines() if l.strip()]
    if "NTITLE" in lines[0].upper(): skip = int(lines[0].split()[0].split("!")[0])
    else: raise ValueError("Missing NTITLE line in this X-PLOR map.")
    lines = lines[1+skip:]
    n = np.array([int(lines[0][i:i+8]) for i in range(0, 72, 8)]).reshape(3, 3)
    width = 12
    cell = [float(lines[1][i:i+width]) for i in range(0, 72, width)]
    if lines[2].strip().upper() != "ZYX": raise ValueError("Only ZYX ordered X-PLOR maps are supported.")
    na, nb, nc = n[:, 0]
    counts = n[:, 2]-n[:, 1]+1
    need = counts[0]*counts[1]
    at, out = 3, np.empty((counts[2], counts[1], counts[0]))
    for k in range(counts[2]):
        at += 1
        row = []
        while len(row) < need:
            l = lines[at].rstrip("\n"); at += 1
            row += [float(l[i:i+width]) for i in range(0, len(l.rstrip()), width)]
        out[k] = np.reshape(row, (counts[1], counts[0]))
    a = out.transpose(2, 1, 0)
    full = np.array([na, nb, nc])
    if np.array_equal(counts, full+1): a = _wrapped(a)
    elif not np.array_equal(counts, full): raise ValueError("The X-PLOR map must cover one whole cell.")
    a = np.roll(a, n[:, 1], axis=(0, 1, 2))
    return ScalarField(a, np.zeros(3), _matrix(cell)/full[:, None], True, name, "unspecified")

def write_grd(f, path):
    if not f.periodic: raise ValueError("The grd format needs a periodic grid.")
    if np.linalg.norm(f.origin) > 1e-6: raise ValueError("The grd format cannot store a shifted origin.")
    from .site_io import lattice_parameters
    rows = f.values.ravel()
    with open(path, "w", encoding="utf-8") as out:
        out.write(f.name.replace("\n", " ")[:80]+"\n"+" ".join(f"{x:.6f}" for x in lattice_parameters(f.span))+"\n"+" ".join(map(str, f.values.shape))+"\n")
        for i in range(0, len(rows), 6): out.write(" ".join(f"{x:.7E}" for x in rows[i:i+6])+"\n")

def cube_atoms(path):
    """Atoms stored in a Gaussian cube file."""
    from pymatgen.core import Molecule, Element
    with open(path, encoding="utf-8") as fh:
        fh.readline(); fh.readline()
        n = abs(int(float(fh.readline().split()[0])))
        k = .529177210903 if int(float(fh.readline().split()[0])) > 0 else 1.
        fh.readline(); fh.readline()
        rows = [fh.readline().split() for _ in range(n)]
    rows = [r for r in rows if int(float(r[0])) > 0]
    return Molecule([Element.from_Z(int(float(r[0]))) for r in rows], [[float(x)*k for x in r[2:5]] for r in rows]) if rows else None
