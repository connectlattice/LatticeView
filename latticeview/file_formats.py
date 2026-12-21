"""Structure files beyond CIF, POSCAR and XYZ, plus VESTA project exchange.

Each reader returns (structure or molecule, notes, extras). A symmetry list is
always expanded; anything that could not be read is named in the notes.
"""
from pathlib import Path
import re
import warnings
import numpy as np
from .site_io import LABEL, ADP, label_for, species_map, number
from .site_science import symbol_weights, cif_u_to_cart, matrix6, covariance_from_entry, BondRule

NATIVE = {".vesta": "VESTA", ".ins": "SHELX", ".res": "SHELX", ".amc": "American Mineralogist", ".cell": "CASTEP cell",
          ".xtl": "XTL", ".cssr": "CSSR", ".mcif": "Magnetic CIF"}
# Read through ASE when it is installed: suffix -> ASE format (None lets ASE decide).
WITH_ASE = {".pdb": "proteindatabank", ".mol": "mol", ".sdf": "sdf", ".struct": "struct", ".in": "aims", ".xsd": "xsd", ".gro": "gromacs",
            ".pwi": "espresso-in", ".pwo": "espresso-out", ".config": "dlp4", ".gen": "gen", ".gjf": "gaussian-in", ".com": "gaussian-in"}
NAMES = {"GEOMETRY.OUT": "elk", "CONFIG": "dlp4", "REVCON": "dlp4"}
SUFFIXES = {".cif", ".vasp", ".poscar", ".xyz", *NATIVE, *WITH_ASE}
PATTERNS = " ".join("*"+s for s in sorted(SUFFIXES))+" POSCAR CONTCAR "+" ".join(NAMES)

def is_structure(path):
    p = Path(path)
    return p.suffix.lower() in SUFFIXES or p.name.upper() in {"POSCAR", "CONTCAR", *NAMES}

def read_any(path):
    p = Path(path)
    ext = p.suffix.lower()
    if p.name.upper() in NAMES: return _ase(p, NAMES[p.name.upper()])
    if ext in WITH_ASE: return _ase(p, WITH_ASE[ext])
    if ext == ".cssr":
        from pymatgen.io.cssr import Cssr
        return Cssr.from_file(str(p)).structure, [], {}
    reader = {".vesta": read_vesta, ".ins": read_shelx, ".res": read_shelx, ".amc": read_amc, ".cell": read_castep, ".xtl": read_xtl, ".mcif": read_mcif}.get(ext)
    if reader is None: raise ValueError("LatticeView does not read this file type.")
    return reader(p)

def _text(path):
    data = Path(path).read_bytes()
    for code in ("utf-8-sig", "gb18030", "latin-1"):
        try: return data.decode(code)
        except UnicodeDecodeError: pass

def _ase(path, kind):
    try: from ase.io import read
    except ImportError: raise ValueError("This format needs the ase package. Install it with: python -m pip install ase")
    from pymatgen.core import Structure, Molecule
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = read(str(path), format=kind)
    symbols = atoms.get_chemical_symbols()
    notes = [f"Read with the {kind} reader in ASE. Positions and cell only."]
    if atoms.cell.rank == 3 and atoms.pbc.any() or kind in ("struct", "elk"):
        return Structure(atoms.cell.array, symbols, atoms.get_positions(), coords_are_cartesian=True), notes, {}
    return Molecule(symbols, atoms.get_positions()), notes, {}

def _expand(lattice, rows, operations, tolerance=.01):
    """rows: (label, {species: occupancy}, xyz, Cartesian U or None). Returns a P1 structure."""
    from pymatgen.core import Structure
    from .site_science import rotate_covariance
    matrix = lattice.matrix
    species, coords, labels, tensors = [], [], [], []
    for label, sp, xyz, u in rows:
        seen = []
        for rot, t in operations:
            x = np.asarray(rot)@np.asarray(xyz, float)+t
            x = np.where(abs(x-np.rint(x)) < 1e-6, np.rint(x), x)%1.
            if any(np.linalg.norm(((x-y)-np.rint(x-y))@matrix) < tolerance for y in seen): continue
            seen.append(x)
            species.append(sp); coords.append(x); labels.append(label)
            tensors.append(None if u is None else rotate_covariance(u, rot, matrix).tolist())
            if len(species) > 10000: raise ValueError("The expanded cell exceeds 10,000 sites.")
    # Different rows on one position form a mixed site.
    keep = []
    if coords:
        from scipy.spatial import cKDTree
        x = np.array(coords)
        x[x >= 1] = 0
        tree = cKDTree(x, boxsize=1.)
        used = np.zeros(len(x), bool)
        for i in range(len(x)):
            if used[i]: continue
            same = [j for j in tree.query_ball_point(x[i], tolerance/min(lattice.abc)) if not used[j]]
            used[same] = True
            total = {}
            for j in same:
                for k, v in species[j].items(): total[k] = total.get(k, 0)+v
            if sum(total.values()) > 1+1e-3: raise ValueError("Two fully occupied atoms share one position. Check the symmetry in the file.")
            keep.append((total, coords[i], "/".join(dict.fromkeys(labels[j] for j in same))[:80], tensors[i]))
    if not keep: raise ValueError("No atoms found in this file.")
    s = Structure(lattice, [k[0] for k in keep], [k[1] for k in keep])
    s.add_site_property(LABEL, [k[2] for k in keep])
    if any(k[3] is not None for k in keep): s.add_site_property(ADP, [k[3] for k in keep])
    return s

CENTERING = {"P": [], "A": [(0,.5,.5)], "B": [(.5,0,.5)], "C": [(.5,.5,0)], "I": [(.5,.5,.5)],
             "F": [(0,.5,.5),(.5,0,.5),(.5,.5,0)], "R": [(2/3,1/3,1/3),(1/3,2/3,2/3)]}

TWO_ORIGINS = {48,50,59,68,70,85,86,88,125,126,129,130,133,134,137,138,141,142,201,203,222,224,227,228}

def _centered(operations, letter):
    return list(operations)+[(r, np.asarray(t)+c) for c in map(np.array, CENTERING.get(letter, [])) for r, t in operations]

def _element(text):
    m = re.match(r"([A-Z][a-z]?)", str(text).strip()[:1].upper()+str(text).strip()[1:].lower())
    from .site_science import ELEMENTS
    name = m.group(1) if m else ""
    if name not in ELEMENTS: name = name[:1]
    if name == "D": name = "H"
    if name not in ELEMENTS: raise ValueError(f"Unknown element '{text}'.")
    return name

# ---- VESTA ----
def _sections(text):
    out, key = [], None
    for line in text.splitlines():
        if re.match(r"^[A-Z][A-Z0-9_]*(\s|$)", line) and not line.startswith(" "):
            key = line.split()[0]
            out.append((key, line.split()[1:], []))
        elif key: out[-1][2].append(line)
    return out

def read_vesta(path):
    from pymatgen.core import Lattice, Molecule
    text = _text(path)
    if "#VESTA_FORMAT_VERSION" not in text: raise ValueError("This is not a VESTA file.")
    notes, extras = [], {}
    blocks = _sections(text)
    first = {}
    phases = 0
    for key, args, lines in blocks:
        if key in ("CRYSTAL", "MOLECULE"): phases += 1
        if phases <= 1: first.setdefault(key, (args, lines))
    if phases > 1: notes.append(f"The file has {phases} phases. Only the first was opened.")
    get = lambda k: first.get(k, ([], []))[1]
    title = " ".join(x.strip() for x in get("TITLE") if x.strip())
    if title: extras["comment"] = title
    if any(k.startswith("IMPORT_") for k in first): notes.append("Linked data files were not opened. Open the density or structure file itself.")
    cell = [float(x) for x in (get("CELLP") or [""])[0].split()]
    molecule = "MOLECULE" in first or len(cell) != 6
    operations = []
    for line in get("SYMOP"):
        v = line.split()
        if len(v) < 12 or float(v[0]) <= -1+1e-9 and not any(float(x) for x in v[3:12]): continue
        operations.append((np.array(v[3:12], float).reshape(3, 3), np.array(v[:3], float)))
    operations = operations or [(np.eye(3), np.zeros(3))]
    group = " ".join(get("GROUP")[:1]).split()
    if len(group) >= 3 and group[2][:1] in CENTERING and not (group[2][:1] == "R" and abs(cell[5]-120) > .01 if cell else False):
        operations = _centered(operations, group[2][:1])
    iso, aniso = {}, {}
    for key, store in (("THERI", iso), ("THERT", None), ("THERM", None)):
        args, lines = first.get(key, ([], []))
        kind = int(args[0]) if args else 0
        for line in lines:
            v = line.split()
            if len(v) == 3 and key == "THERI" and v[0] != "0": iso[int(v[0])] = float(v[2])/(8*np.pi**2 if kind == 0 else 1.) if float(v[2]) > 0 else None
            elif len(v) >= 8 and v[0] != "0" and key != "THERI": aniso[int(v[0])] = [float(x) for x in v[2:8]]
    if aniso and any(any(v) for v in aniso.values()): notes.append("Anisotropic displacements were not imported from the VESTA file. Open the original CIF to get them.")
    rows = []
    for line in get("STRUC"):
        v = line.split()
        if len(v) >= 7 and v[0].isdigit() and v[0] != "0" and re.match(r"[A-Za-z]", v[1]):
            rows.append((int(v[0]), v[1], v[2], float(v[3]), [float(x) for x in v[4:7]]))
    if not rows: raise ValueError("No atoms found in this VESTA file.")
    virtual = [r for r in rows if r[3] <= 0]
    if virtual: notes.append(f"{len(virtual)} virtual sites with zero occupancy were left out.")
    rows = [r for r in rows if r[3] > 0]
    if molecule: s = Molecule([_element(r[1]) for r in rows], [r[4] for r in rows])
    else:
        lat = Lattice.from_parameters(*cell)
        s = _expand(lat, [(r[2], {_element(r[1]): r[3]}, r[4], np.eye(3)*iso[r[0]] if iso.get(r[0]) else None) for r in rows], operations)
    colors = {}
    for line in get("ATOMT"):
        v = line.split()
        if len(v) >= 6 and v[0] != "0": colors[_element(v[1])] = "#%02x%02x%02x" % tuple(int(x) for x in v[3:6])
    if colors: extras["colors"] = colors
    rules = []
    for line in get("SBOND"):
        v = line.split()
        if len(v) < 6 or v[0] == "0": continue
        try:
            pair = ["*" if x in ("XX", "*") else _element(x) for x in v[1:3]]
            rules.append(BondRule(pair[0], pair[1], max(float(v[3]), 0.), float(v[4])))
        except ValueError: notes.append(f"Bond rule {v[1]}–{v[2]} was not imported.")
    if rules: extras["bond_rules"] = rules
    return s, notes, extras

def vesta_text(s, title="LatticeView", colors=None, rules=(), radii=None):
    """Expanded P1 VESTA project: cell, atoms, isotropic displacements, colors, bond search."""
    from .viewer import COLORS
    periodic = hasattr(s, "lattice")
    out = ["#VESTA_FORMAT_VERSION 3.5.4", "", "", "CRYSTAL" if periodic else "MOLECULE", "", "TITLE", str(title).replace("\n", " ") or "LatticeView", ""]
    if periodic:
        out += ["GROUP", "1 1 P 1", "SYMOP", " 0.000000  0.000000  0.000000  1  0  0   0  1  0   0  0  1   1",
                " -1.0 -1.0 -1.0  0 0 0  0 0 0  0 0 0", "TRANM 0", " 0.000000  0.000000  0.000000  1  0  0   0  1  0   0  0  1",
                "LTRANSL", " -1", " 0.000000  0.000000  0.000000  0.000000  0.000000  0.000000", "LORIENT", " -1   0   0   0   0",
                " 1.000000  0.000000  0.000000  1.000000  0.000000  0.000000", " 0.000000  0.000000  1.000000  0.000000  0.000000  1.000000",
                "LMATRIX", " 1.000000  0.000000  0.000000  0.000000", " 0.000000  1.000000  0.000000  0.000000", " 0.000000  0.000000  1.000000  0.000000",
                " 0.000000  0.000000  0.000000  1.000000", " 0.000000  0.000000  0.000000", "CELLP",
                " "+" ".join(f"{x:10.6f}" for x in (*s.lattice.abc, *s.lattice.angles)), "  0.000000   0.000000   0.000000   0.000000   0.000000   0.000000"]
    out.append("STRUC")
    entries, theri, sites, used, k = [], [], [], {}, 0
    colors = colors or {}
    rgb = lambda el: " ".join(str(int((colors.get(el) or COLORS.get(el, "#80b9a0"))[i:i+2], 16)) for i in (1, 3, 5))
    for i, a in enumerate(s):
        xyz = a.frac_coords if periodic else a.coords
        u = a.properties.get(ADP)
        b = 8*np.pi**2*np.trace(np.array(u))/3 if u is not None else 0.
        for el, occ in symbol_weights(species_map(a)).items():
            k += 1
            name = re.sub(r"\s", "", label_for(a, i))[:9] or el
            r = radii(el) if radii else 1.
            used[el] = r
            out += [f"  {k} {el:>2} {name:>10}  {occ:.4f} "+" ".join(f"{x:11.6f}" for x in xyz)+"    1a       1",
                    "                            0.000000   0.000000   0.000000  0.00"]
            theri.append(f"  {k} {name:>10}  {b:.6f}")
            sites.append(f"  {k} {name:>10}  {r:.4f} {rgb(el)} {rgb(el)} 204  0")
    out += ["  0 0 0 0 0 0 0", "THERI 0", *theri, "  0 0 0", "SHAPE", "  0       0       0       0   0.000000  0   192   192   192   192",
            "BOUND", "       0        1         0        1         0        1", "  0   0   0   0  0", "SBOND"]
    for n, r in enumerate(rules, 1):
        a, b = (x if x != "*" else "XX" for x in (r.first, r.second))
        if a.startswith("@") or b.startswith("@"): continue
        out.append(f"  {n} {a:>5} {b:>5}    {r.minimum:.5f}    {r.maximum:.5f}  {1 if 'XX' in (a, b) else 0}  1  1  0  1  0.250  2.000 161  33 246")
    out += ["  0 0 0 0", "SITET", *sites, "  0 0 0 0 0 0", "VECTR", " 0 0 0 0 0", "VECTT", " 0 0 0 0 0", "SPLAN", "  0   0   0   0", "ATOMT"]
    out += [f"  {n} {el:>10}  {r:.4f} {rgb(el)} {rgb(el)} 204" for n, (el, r) in enumerate(used.items(), 1)]
    return "\n".join(out+["  0 0 0 0 0 0", ""])

# ---- Text formats with symmetry ----
def _operation(text):
    from pymatgen.core.operations import SymmOp
    op = SymmOp.from_xyz_str(text.replace(" ", "").lower())
    return op.rotation_matrix, op.translation_vector

def read_shelx(path):
    from pymatgen.core import Lattice
    lines, joined = _text(path).splitlines(), []
    for line in lines:
        line = line.split("!")[0].rstrip()
        if joined and joined[-1].endswith("="): joined[-1] = joined[-1][:-1]+" "+line.strip()
        else: joined.append(line)
    cell, latt, ops, sfac, atoms, notes = None, 1, [(np.eye(3), np.zeros(3))], [], [], []
    free = [1.]
    commands = set("""TITL CELL ZERR LATT SYMM SFAC DISP UNIT LAUE REM MORE TIME OMIT SHEL BASF TWIN EXTI SWAT HOPE MERG SPEC RESI MOVE ANIS AFIX HFIX
        FRAG FEND EXYZ EADP EQIV CONN PART BIND FREE DFIX DANG BUMP SAME SADI CHIV FLAT DELU SIMU DEFS ISOR NCSY SUMP L.S. CGLS BLOC DAMP STIR WGHT FVAR
        BOND CONF MPLA RTAB HTAB LIST ACTA SIZE TEMP WPDB FMAP GRID PLAN MOLE RIGU TWST PRIG WIGL XNPD NEUT ABIN ANSC ANSR RENU TREF PATT END HKLF""".split())
    title = ""
    for line in joined:
        v = line.split()
        if not v: continue
        key = v[0].upper().split("_")[0]
        if key == "TITL": title = " ".join(v[1:])
        elif key == "CELL": cell = [float(x) for x in v[2:8]]
        elif key == "LATT": latt = int(v[1])
        elif key == "SYMM": ops.append(_operation("".join(v[1:])))
        elif key == "SFAC":
            if len(v) > 2 and not re.match(r"^[A-Za-z]+$", v[2]): sfac.append(_element(v[1]))
            else: sfac += [_element(x) for x in v[1:]]
        elif key == "FVAR": free = [float(x) for x in v[1:]] if free == [1.] else free+[float(x) for x in v[1:]]
        elif key in ("END", "HKLF"): break
        elif key in commands or line[:1] == " " : continue
        elif len(v) >= 5 and v[1].isdigit():
            def value(x):
                x = float(x)
                if abs(x) < 5: return x
                n = int(np.floor((abs(x)+5)/10)); p = abs(x)-10*n
                if n == 1: return p*np.sign(x) if x > 0 else -p
                if n > len(free): raise ValueError("Free variable missing in FVAR.")
                return p*free[n-1] if x > 0 else -p*(free[n-1]-1)
            kind = int(v[1])
            if not 1 <= kind <= len(sfac): raise ValueError(f"Atom {v[0]} uses an undefined SFAC number.")
            xyz = [value(x) for x in v[2:5]]
            occ = value(v[5]) if len(v) > 5 else 1.
            atoms.append((v[0], sfac[kind-1], xyz, occ, [float(x) for x in v[6:12]]))
    if cell is None or not atoms: raise ValueError("No CELL line or atoms in this SHELX file.")
    if latt > 0: ops += [(-r, -t) for r, t in ops]
    ops = _centered(ops, {1:"P",2:"I",3:"R",4:"F",5:"A",6:"B",7:"C"}[abs(latt)])
    lat = Lattice.from_parameters(*cell)
    rows = []
    for name, el, xyz, sof, u in atoms:
        if re.match(r"^Q\d+$", name, re.I): continue
        x = np.array(xyz)
        same = sum(np.linalg.norm(((r@x+t-x)-np.rint(r@x+t-x))@lat.matrix) < .01 for r, t in ops)
        tensor = None
        try:
            if len(u) == 6: tensor = cif_u_to_cart(np.array([[u[0],u[5],u[4]],[u[5],u[1],u[3]],[u[4],u[3],u[2]]]), lat.matrix)
            elif len(u) >= 1 and 0 < u[0] < 5: tensor = np.eye(3)*u[0]
        except ValueError: notes.append(f"{name}: displacement tensor not usable.")
        # SHELX lists occupancy divided by the site multiplicity.
        rows.append((name, {el: min(1., sof*same)}, xyz, tensor))
    return _expand(lat, rows, ops), notes, {"comment": title} if title else {}

def _grouped(symbol, lattice):
    """Operations of a named space group in its conventional setting."""
    from pymatgen.symmetry.groups import SpaceGroup
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = SpaceGroup.from_int_number(int(symbol)) if str(symbol).isdigit() else SpaceGroup(symbol)
        if not g.is_compatible(lattice): raise ValueError(f"Space group {symbol} does not fit the cell.")
        return [(op.rotation_matrix, op.translation_vector) for op in g.symmetry_ops]

def read_amc(path):
    from pymatgen.core import Lattice
    lines = _text(path).splitlines()
    at = next((i for i, l in enumerate(lines) if len(l.split()) >= 7 and all(re.match(r"^\d*\.?\d+$", x) for x in l.split()[:6])), None)
    if at is None: raise ValueError("No cell line found in this amc file.")
    v = lines[at].split()
    lat = Lattice.from_parameters(*[float(x) for x in v[:6]])
    symbol = v[6]
    if symbol.startswith("*"): raise ValueError("This amc entry uses a nonstandard origin (*). Download the CIF for this entry instead.")
    # Older cubic symbols leave out the bar: Fm3m is Fm-3m.
    name = re.sub(r"^([PIF][mndabc])3(?!\d)", r"\1-3", symbol)
    try:
        from pymatgen.symmetry.groups import SpaceGroup
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            number_ = SpaceGroup(name).int_number
        if number_ in TWO_ORIGINS: raise ValueError("two origin choices")
        ops = _grouped(name, lat)
    except Exception as exc: raise ValueError(f"Space group '{symbol}' uses a setting LatticeView cannot expand safely. Download the CIF instead.") from exc
    offset = next((i for i, l in enumerate(lines[:at+3]) if l.split()[:1] == ["atom"]), None)
    if offset is None: raise ValueError("No atom table found.")
    head = [h.lower() for h in lines[offset].split()]
    rows, notes = [], []
    for line in lines[offset+1:]:
        v = line.split()
        if len(v) < 4 or not re.match(r"[A-Z]", v[0]): break
        xyz = [number(x) for x in v[1:4]]
        occ = float(v[head.index("occ")]) if "occ" in head and len(v) > head.index("occ") else 1.
        u = None
        if "iso" in " ".join(head) and occ:
            try: u = np.eye(3)*float(v[-1])/(8*np.pi**2) if "b(iso)" in head or "iso" in head else np.eye(3)*float(v[-1]) if "u(iso)" in head else None
            except ValueError: pass
        rows.append((v[0], {_element(v[0]): occ}, xyz, u))
    comment = "\n".join(l.strip() for l in lines[:at] if l.strip())
    return _expand(lat, rows, ops), ["Space group taken in its standard setting. Check the atom count."]+notes, {"comment": comment}

def read_castep(path):
    from pymatgen.core import Structure, Lattice
    text = re.sub(r"[!#;].*", "", _text(path))
    blocks = {m.group(1).lower(): [l.split() for l in m.group(2).splitlines() if l.strip()]
              for m in re.finditer(r"%BLOCK\s+(\w+)\s*\n(.*?)%ENDBLOCK", text, re.S | re.I)}
    def numbers(rows):
        scale = 1.
        if rows and len(rows[0]) == 1 and re.match(r"[a-z]", rows[0][0], re.I):
            scale = {"ang": 1., "bohr": .529177210903, "a0": .529177210903, "nm": 10.}.get(rows[0][0].lower())
            if scale is None: raise ValueError("Unknown length unit in the CASTEP file.")
            rows = rows[1:]
        return rows, scale
    if "lattice_cart" in blocks:
        rows, k = numbers(blocks["lattice_cart"]); lat = Lattice(np.array([r[:3] for r in rows[:3]], float)*k)
    elif "lattice_abc" in blocks:
        rows, k = numbers(blocks["lattice_abc"]); lat = Lattice.from_parameters(*(np.array(rows[0][:3], float)*k), *map(float, rows[1][:3]))
    else: raise ValueError("No lattice block in this CASTEP file.")
    frac = "positions_frac" in blocks
    if not frac and "positions_abs" not in blocks: raise ValueError("No positions block in this CASTEP file.")
    rows, k = numbers(blocks["positions_frac" if frac else "positions_abs"])
    return Structure(lat, [_element(r[0].split(":")[0]) for r in rows], np.array([[number(x) for x in r[1:4]] for r in rows], float)*(1 if frac else k),
                     coords_are_cartesian=not frac), [], {}

def read_xtl(path):
    from pymatgen.core import Lattice
    lines = [l.strip() for l in _text(path).splitlines() if l.strip()]
    cell, group, rows, columns, title = None, "1", [], None, ""
    for i, l in enumerate(lines):
        v = l.split(); key = v[0].upper()
        if key == "TITLE": title = " ".join(v[1:])
        elif key == "CELL": cell = [float(x) for x in lines[i+1].split()[:6]]
        elif key == "SYMMETRY":
            up = [x.upper() for x in v]
            if "QUALIFIER" in up: raise ValueError("This XTL file uses a nonstandard space-group setting. Convert it to CIF first.")
            group = v[up.index("NUMBER")+1] if "NUMBER" in up else " ".join(v[up.index("LABEL")+1:]).split("QUALIFIER")[0].strip()
        elif key == "NAME": columns = [x.upper() for x in v]
        elif key == "EOF": break
        elif columns and len(v) >= 4:
            col = lambda n, d=None: v[columns.index(n)] if n in columns and columns.index(n) < len(v) else d
            rows.append((v[0], {_element(col("SCATTER", v[0])): float(col("OCCUPANCY", 1))}, [float(v[k]) for k in (1, 2, 3)], None))
    if cell is None: raise ValueError("No CELL entry in this XTL file.")
    lat = Lattice.from_parameters(*cell)
    ops = [(np.eye(3), np.zeros(3))] if group in ("1", "P1", "P 1") else _grouped(group.replace(" ", ""), lat)
    return _expand(lat, rows, ops), [], {"comment": title} if title else {}

def read_mcif(path):
    """Magnetic CIF: pymatgen expands the magnetic group; moments become Cartesian vectors in μB."""
    from pymatgen.io.cif import CifParser
    from pymatgen.electronic_structure.core import Magmom
    from .site_io import MOMENT
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CifParser(str(path)).parse_structures(primitive=False)[0]
    raw = s.site_properties.get("magmom")
    if raw:
        # pymatgen returns moments along the crystal axes unit vectors.
        unit = s.lattice.matrix/np.array(s.lattice.abc)[:, None]
        values = []
        for m in raw:
            v = np.asarray(m.get_moment(saxis=(0, 0, 1)) if isinstance(m, Magmom) else m, float)
            values.append(None if v.shape != (3,) or np.linalg.norm(v) < 1e-9 else (np.asarray(m.global_moment) if isinstance(m, Magmom) else v@unit).tolist())
        s.remove_site_property("magmom"); s.add_site_property(MOMENT, values)
    return s, ["Magnetic CIF. Check the moment directions against the source."], {"moments": True}
