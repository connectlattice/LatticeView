"""Polyhedron quality numbers (VESTA manual, section 11.4.3). Lengths in Å."""
import numpy as np
from .site_science import convex_coordination

B = .37
# Brown & Altermatt (1985) and Brese & O'Keeffe (1991), for b = 0.37 Å. Suggestions only.
BOND_VALENCE = {("Al","O"):1.651,("Si","O"):1.624,("Ti","O"):1.815,("Zr","O"):1.937,("Hf","O"):1.923,("Mg","O"):1.693,
    ("Ca","O"):1.967,("Sr","O"):2.118,("Ba","O"):2.285,("Sc","O"):1.849,("Ga","O"):1.730,("Zn","O"):1.704,
    ("Al","N"):1.79,("Sc","N"):1.98,("Ga","N"):1.84,("In","N"):2.03,("Si","N"):1.77}
_PHI = (1+5**.5)/2
# ligands: (faces, volume of the regular solid with unit center-vertex distance, ideal angle, edges)
_IDEAL = {4:(4,8*3**.5/27,np.degrees(np.arccos(-1/3)),6), 6:(8,4/3,90.,12), 8:(6,8/(3*3**.5),np.degrees(np.arccos(1/3)),12),
    12:(20,5*(3+5**.5)/12/np.sin(2*np.pi/5)**3,np.degrees(np.arctan(2)),30),
    20:(12,(15+7*5**.5)/4/(3**.5*_PHI/2)**3,np.degrees(np.arccos(5**.5/3)),30)}
NAMES = {4:"tetrahedron",6:"octahedron",8:"cube",12:"icosahedron",20:"dodecahedron"}

def bond_weights(lengths):
    l = np.asarray(lengths, float)
    e = np.exp(1-(l/l.min())**6)
    return np.exp(1-(l/((l*e).sum()/e.sum()))**6)

def _flat_faces(points, triangles):
    normals = []
    for t in triangles:
        a, b, c = points[t]
        n = np.cross(b-a, c-a)
        n = n/np.linalg.norm(n)
        if not any(n@m > .985 for m in normals): normals.append(n)
    return len(normals)

def describe(center, ligands):
    """Average length, volume, distortion index, quadratic elongation, angle variance and ECoN."""
    p = np.asarray(ligands, float)
    v = p-np.asarray(center, float)
    l = np.linalg.norm(v, axis=1)
    if not len(l) or l.min() < 1e-6: raise ValueError("Ligands must be distinct from the center.")
    out = {"n": len(l), "lengths": l, "average": float(l.mean()), "distortion": float(np.abs(l-l.mean()).mean()/l.mean()),
           "econ": float(bond_weights(l).sum()), "volume": None, "elongation": None, "variance": None, "shape": None}
    try: hull, tri, volume = convex_coordination(p)
    except ValueError: return out
    out["volume"] = volume
    ideal = _IDEAL.get(len(l))
    if ideal and _flat_faces(hull, tri) == ideal[0]:
        l0 = (volume/ideal[1])**(1/3)
        u = v/l[:, None]
        angles = np.sort(np.degrees(np.arccos(np.clip((u@u.T)[np.triu_indices(len(u), 1)], -1, 1))))[:ideal[3]]
        out.update(shape=NAMES[len(l)], elongation=float(((l/l0)**2).mean()), variance=float(((angles-ideal[2])**2).sum()/(ideal[3]-1)))
    return out

def valence_sum(lengths, l0): return float(np.exp((l0-np.asarray(lengths, float))/B).sum())
def expected_length(charge, n, l0): return float(l0-B*np.log(abs(charge)/n))

def charge_distribution(n, centers, neighbors, distances, charges, occupancy=None):
    """Charge each site receives through its bonds. centers/neighbors are directed pairs, center first.
    Returns total charge Q per site and the fraction received through each bond."""
    i, j, d = np.asarray(centers, int), np.asarray(neighbors, int), np.asarray(distances, float)
    q = np.asarray(charges, float)
    occ = np.ones(n) if occupancy is None else np.asarray(occupancy, float)
    w = np.zeros(len(d))
    econ = np.zeros(n)
    for c in np.unique(i):
        use = i == c
        w[use] = bond_weights(d[use])
        econ[c] = w[use].sum()
    fraction = w*q[i]/econ[i] if len(d) else w
    Q = np.zeros(n)
    np.add.at(Q, j, -fraction*occ[i]/occ[j])
    ratio = np.divide(q, Q, out=np.zeros(n), where=abs(Q) > 1e-12)
    np.add.at(Q, i, fraction*ratio[j])
    return Q, fraction
