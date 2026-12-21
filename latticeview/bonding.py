"""Which atoms and bonds to draw. No GUI code.

Follows the VESTA manual, chapter 8: pair rules, plus three ways to treat
atoms that lie outside the drawn cell.
"""
from dataclasses import dataclass
import numpy as np
from .site_science import BondRule, matches, symbol_weights

# Covalent radii in Å, H to Cm (Cordero et al., Dalton Trans. 2008, 2832).
_COVALENT = [0.31,0.28,1.28,0.96,0.84,0.76,0.71,0.66,0.57,0.58,1.66,1.41,1.21,1.11,1.07,1.05,1.02,1.06,
    2.03,1.76,1.70,1.60,1.53,1.39,1.39,1.32,1.26,1.24,1.32,1.22,1.22,1.20,1.19,1.20,1.20,1.16,2.20,1.95,
    1.90,1.75,1.64,1.54,1.47,1.46,1.42,1.39,1.45,1.44,1.42,1.39,1.39,1.38,1.39,1.40,2.44,2.15,2.07,2.04,
    2.03,2.01,1.99,1.98,1.98,1.96,1.94,1.92,1.92,1.89,1.90,1.87,1.87,1.75,1.70,1.62,1.51,1.44,1.41,1.36,
    1.36,1.32,1.45,1.46,1.48,1.40,1.50,1.50,2.60,2.21,2.15,2.06,2.00,1.96,1.90,1.87,1.80,1.69]
# Jmol element colors, H to Mt.
_JMOL = ("ffffff d9ffff cc80ff c2ff00 ffb5b5 909090 3050f8 ff0d0d 90e050 b3e3f5 ab5cf2 8aff00 bfa6a6 f0c8a0 ff8000 ffff30 1ff01f "
    "80d1e3 8f40d4 3dff00 e6e6e6 bfc2c7 a6a6ab 8a99c7 9c7ac7 e06633 f090a0 50d050 c88033 7d80b0 c28f8f 668f8f bd80e3 ffa100 "
    "a62929 5cb8d1 702eb0 00ff00 94ffff 94e0e0 73c2c9 54b5b5 3b9e9e 248f8f 0a7d8c 006985 c0c0c0 ffd98f a67573 668080 9e63b5 "
    "d47a00 940094 429eb0 57178f 00c900 70d4ff ffffc7 d9ffc7 c7ffc7 a3ffc7 8fffc7 61ffc7 45ffc7 30ffc7 1fffc7 00ff9c 00e675 "
    "00d452 00bf38 00ab24 4dc2ff 4da6ff 2194d6 267dab 266696 175487 d0d0e0 ffd123 b8b8d0 a6544d 575961 9e4fb5 ab5c00 754f45 "
    "428296 420066 007d00 70abfa 00baff 00a1ff 008fff 0080ff 006bff 545cf2 785ce3 8a4fe3 a136d4 b31fd4 b31fba b30da6 bd0d87 "
    "c70066 cc0059 d1004f d90045 e00038 e6002e eb0026").split()
RADII = ["Atomic", "Ionic (average)", "Van der Waals"]
OUTSIDE = ["Only atoms inside the cell", "Complete the coordination", "Keep molecules whole"]
MAX_ATOMS = 20000

def element_colors():
    from pymatgen.core import Element
    return {Element.from_Z(z).symbol: "#"+c for z, c in enumerate(_JMOL, 1)}

def covalent_radius(symbol):
    from pymatgen.core import Element
    z = Element(symbol).Z
    return _COVALENT[z-1] if z <= len(_COVALENT) else 1.6

def display_radius(symbol, kind=0):
    from pymatgen.core import Element
    el = Element(symbol)
    atomic = float(el.atomic_radius or 1.)
    if kind == 1: return float(el.average_ionic_radius or 0) or atomic
    if kind == 2: return float(el.van_der_waals_radius or 0) or atomic
    return atomic

def _negativity(symbol):
    from pymatgen.core import Element
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = float(Element(symbol).X)
    return x if np.isfinite(x) else 0.

def coordination_centers(symbols):
    """Elements bonded to something clearly more electronegative, e.g. Al and Sc in AlScN."""
    from pymatgen.core import Element
    symbols = sorted(set(symbols))
    return {a for a in symbols if any(not Element(b).is_metal and _negativity(b)-_negativity(a) >= .3 for b in symbols)}

def automatic_rules(symbols, color="#aab4c0", radius=.075):
    """One rule per plausible element pair. The coordination center comes first."""
    from pymatgen.core import Element
    symbols = sorted(set(symbols), key=lambda s: (_negativity(s), s))
    metal = {s: Element(s).is_metal for s in symbols}
    mixed = not all(metal.values())
    rules = []
    for i, a in enumerate(symbols):
        for b in symbols[i:]:
            if mixed and metal[a] and metal[b]: continue
            total = covalent_radius(a)+covalent_radius(b)
            rules.append(BondRule(a, b, .1, round(max(1.15*total, total+.25), 3), color=color, radius=radius))
    return rules

def suggested_outside(symbols):
    """Molecular crystals default to whole molecules, everything else to full coordination."""
    from pymatgen.core import Element
    s = set(symbols)
    return 2 if {"C", "H"} <= s and not any(Element(x).is_metal for x in s) else 1

@dataclass
class Scene:
    index: np.ndarray    # site number of each drawn atom
    image: np.ndarray    # its lattice translation
    coords: np.ndarray   # Cartesian position, Å
    inside: np.ndarray   # True inside the closed cell
    bonds: np.ndarray    # rows of (drawn atom, drawn atom, rule)
    links: list = None   # per polyhedron rule: {drawn center: [(site, image), ...]}

    def tag(self, k):
        """'8' in the home cell, '8 (0 0 1)' for a periodic copy."""
        text = str(int(self.index[k]))
        return text if not self.image[k].any() else text+" ("+" ".join(str(int(v)) for v in self.image[k])+")"

def _masks(rule, ids):
    a = np.array([matches(rule.first, *x) for x in ids], bool)
    b = np.array([matches(rule.second, *x) for x in ids], bool)
    return a, b

def assign_rules(neighbors, ids, rules, centers=()):
    """First matching rule per directed neighbor, and whether it completes the coordination of its origin."""
    i, j, _, d = neighbors
    found = np.full(len(i), -1)
    complete = np.zeros(len(i), bool)
    center = np.array([bool(set(symbol_weights(x[1])) & set(centers)) for x in ids], bool)
    for n, rule in enumerate(rules):
        a, b = _masks(rule, ids)
        hit = (found < 0) & (d > 1e-8) & (d >= rule.minimum) & (d <= rule.maximum) & ((a[i] & b[j]) | (b[i] & a[j]))
        found[hit] = n
        if rule.first == rule.second == "*": complete |= hit & center[i]
        elif rule.first != rule.second: complete |= hit & a[i] & b[j]
    hidden = np.array([not r.visible for r in rules]+[False])
    complete &= ~hidden[found]
    found[hidden[found]] = -1
    return found, complete

def _key(index, image):
    k = np.asarray(image, np.int64)+64
    return ((np.asarray(index, np.int64)*128+k[:, 0])*128+k[:, 1])*128+k[:, 2]

class _Graph:
    """Directed neighbor list with fast expansion from any set of drawn atoms."""
    def __init__(self, n, i, j, image, extra):
        order = np.argsort(i, kind="stable")
        self.j, self.image, self.extra = j[order], image[order], extra[order]
        self.start = np.concatenate(([0], np.cumsum(np.bincount(i, minlength=n)))).astype(int)
    def expand(self, index, image):
        count = self.start[index+1]-self.start[index]
        origin = np.repeat(np.arange(len(index)), count)
        offset = np.arange(count.sum())-np.repeat(np.cumsum(count)-count, count)
        row = np.repeat(self.start[index], count)+offset
        return origin, self.j[row], self.image[row]+image[origin], self.extra[row]

def boundary_images(frac, tolerance=1e-4):
    """Copies of sites that sit on a face, edge or corner of the closed cell."""
    index, image = [], []
    low, high = np.abs(frac) < tolerance, np.abs(frac-1) < tolerance
    for i in np.flatnonzero((low | high).any(axis=1)):
        steps = [(0, 1) if low[i, k] else (0, -1) if high[i, k] else (0,) for k in range(3)]
        for a in steps[0]:
            for b in steps[1]:
                for c in steps[2]:
                    if a or b or c: index.append(i); image.append((a, b, c))
    return np.array(index, int), np.array(image, int).reshape(-1, 3)

def build_scene(frac, lattice, ids, neighbors, rules, outside=1, centers=(), visible=None, polyhedra=(), hidden=()):
    """Drawn atoms and bonds. neighbors is (site, neighbor, image, distance), directed."""
    frac, lattice = np.asarray(frac, float), np.asarray(lattice, float)
    n = len(frac)
    keep = np.ones(n, bool) if visible is None else np.asarray(visible, bool)
    i, j, image, _ = neighbors
    i, j, image = np.asarray(i, int), np.asarray(j, int), np.asarray(image, int).reshape(-1, 3)
    rule, complete = assign_rules(neighbors, ids, rules, centers)
    extra_i, extra_image = boundary_images(frac)
    index = np.concatenate((np.arange(n), extra_i))
    shift = np.concatenate((np.zeros((n, 3), int), extra_image))
    use = keep[index]
    index, shift = index[use], shift[use]
    closed = len(index)
    poly_edges = [np.array([p.selects(ids[a], ids[b], float(d)) and d > 1e-8 for a, b, d in zip(i, j, neighbors[3])], bool)
                  if p.visible else np.zeros(len(i), bool) for p in polyhedra]
    if outside:
        follow = (rule >= 0) if outside == 2 else complete
        for edges in poly_edges: follow = follow | edges
        graph = _Graph(n, i[follow], j[follow], image[follow], np.zeros(follow.sum(), int))
        known = set(_key(index, shift).tolist())
        front_i, front_s = index, shift
        while len(front_i):
            _, new_i, new_s, _ = graph.expand(front_i, front_s)
            if outside == 2:
                # A framework never ends, so stop one cell away as VESTA also limits its search.
                near = ((frac[new_i]+new_s > -1) & (frac[new_i]+new_s < 2)).all(axis=1)
                new_i, new_s = new_i[near], new_s[near]
            keys, first = np.unique(_key(new_i, new_s), return_index=True)
            fresh = np.array([k not in known for k in keys.tolist()], bool)
            first = first[fresh]
            known.update(keys[fresh].tolist())
            front_i, front_s = new_i[first], new_s[first]
            index, shift = np.concatenate((index, front_i)), np.concatenate((shift, front_s))
            if len(index) > MAX_ATOMS: raise ValueError(f"More than {MAX_ATOMS:,} atoms to draw. Reduce the repeats or choose 'Only atoms inside the cell'.")
            if outside == 1: break
    inside = np.arange(len(index)) < closed
    if hidden:
        hidden = set(hidden)
        show = np.array([(int(a), *map(int, t)) not in hidden for a, t in zip(index, shift)], bool)
        index, shift, inside = index[show], shift[show], inside[show]
    coords = (frac[index]+shift)@lattice
    # Bonds between drawn atoms, each once.
    good = rule >= 0
    graph = _Graph(n, i[good], j[good], image[good], rule[good])
    origin, end_i, end_s, kind = graph.expand(index, shift)
    own = _key(index, shift)
    order = np.argsort(own)
    ends = _key(end_i, end_s)
    at = np.minimum(np.searchsorted(own[order], ends), max(len(own)-1, 0))
    if len(own): match = (own[order][at] == ends) & (own[origin] < ends)
    else: match = np.zeros(0, bool)
    bonds = np.column_stack((origin[match], order[at][match], kind[match])) if match.any() else np.zeros((0, 3), int)
    links = []
    for edges in poly_edges:
        graph = _Graph(n, i[edges], j[edges], image[edges], np.zeros(edges.sum(), int))
        links.append(_ligands(graph, index, shift, inside))
    return Scene(index, shift, coords, inside, bonds, links)

def _ligands(graph, index, shift, inside):
    chosen = np.flatnonzero(inside)
    origin, a, t, _ = graph.expand(index[chosen], shift[chosen])
    out = {}
    for k, site, image in zip(chosen[origin].tolist(), a.tolist(), t.tolist()): out.setdefault(k, []).append((site, tuple(image)))
    return out

def automatic_polyhedra(scene, neighbors, ids, rules, centers):
    """Ligands from the current bonds around every coordination center inside the cell."""
    rule, _ = assign_rules(neighbors, ids, rules, centers)
    center = np.array([bool(set(symbol_weights(x[1])) & set(centers)) for x in ids], bool)
    i, j, image, _ = neighbors
    use = (rule >= 0) & center[i] & ~center[j]
    graph = _Graph(len(ids), np.asarray(i)[use], np.asarray(j)[use], np.asarray(image).reshape(-1, 3)[use], np.zeros(use.sum(), int))
    return _ligands(graph, scene.index, scene.image, scene.inside)

def broken_line(start, end, dash=.18, gap=.12):
    """Split segments into dashes. Returns point pairs."""
    out = []
    for p, q in zip(np.asarray(start, float), np.asarray(end, float)):
        length = np.linalg.norm(q-p)
        if length < 1e-9: continue
        t = np.arange(0, length, dash+gap)
        u = (q-p)/length
        for a in t: out.extend((p+u*a, p+u*min(a+dash, length)))
    return np.array(out).reshape(-1, 3)
