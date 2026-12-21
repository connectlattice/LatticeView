"""Reflection lists for Fourier synthesis: SHELX .fcf, LatticeView CSV and VESTA-style text."""
from pathlib import Path
import numpy as np

KINDS = ["Observed Fo", "Calculated Fc", "Difference Fo − Fc"]

def _numbers(line):
    try: return [float(x) for x in line.replace(",", " ").split()]
    except ValueError: return None

def read_reflections(path):
    """Returns h, |Fo| or None, complex Fc."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    if Path(path).suffix.lower() == ".fcf" or "_refln_index_h" in text:
        names, rows, start = [], [], False
        for line in lines:
            t = line.strip()
            if t.lower().startswith("_refln_"): names.append(t.lower().split()[0]); start = True; continue
            if start:
                v = _numbers(t) if t else None
                # The observed-status flag, if any, is text.
                if v is None and t and not t.startswith(("_", "loop_", "#")):
                    v = [float(x) if x.lower() not in ("o", "<", "x", "h", "l") else 0. for x in t.split()]
                if v is not None and len(v) == len(names): rows.append(v)
                elif rows: break
        table = np.array(rows, float)
        if not len(table): raise ValueError("No reflections found in this fcf file.")
        col = lambda *keys: next((table[:, names.index(k)] for k in keys if k in names), None)
        h = np.column_stack([col("_refln_index_"+a) for a in "hkl"])
        fo = col("_refln_f_meas", "_refln_f_obs", "_refln_f_meas_au")
        if fo is None:
            f2 = col("_refln_f_squared_meas")
            if f2 is not None: fo = np.sqrt(np.maximum(f2, 0))
        a, b = col("_refln_a_calc"), col("_refln_b_calc")
        if a is None:
            f, phase = col("_refln_f_calc"), col("_refln_phase_calc")
            if f is None or phase is None: raise ValueError("The fcf file has no phases. In SHELXL use LIST 3 or LIST 6.")
            a, b = f*np.cos(np.radians(phase)), f*np.sin(np.radians(phase))
        return h, fo, a+1j*b
    rows = [v for v in map(_numbers, lines) if v]
    width = {len(r) for r in rows}
    if not rows or len(width) != 1: raise ValueError("Every reflection row needs the same number of columns.")
    table = np.array(rows, float)
    n = table.shape[1]
    if n == 5: return table[:, :3], None, table[:, 3]+1j*table[:, 4]
    if n in (7, 8): return table[:, :3], table[:, 3], table[:, 5]+1j*table[:, 6]
    raise ValueError("Use columns h k l A B, or h k l |Fo| |Fc| A B sigma.")

def coefficients(fo, fc, kind):
    if kind == 1: return fc
    if fo is None: raise ValueError("This file has no observed amplitudes. Choose Fc.")
    phase = np.where(abs(fc) > 0, fc/np.where(abs(fc) > 0, abs(fc), 1), 1)
    return fo*phase if kind == 0 else (fo-abs(fc))*phase

def expand(h, f, operations):
    """Generate equivalents: F(hR) = F(h) exp(−2πi h·t). Inconsistent phases are rejected."""
    h = np.asarray(h, float)
    if not np.allclose(h, h.round()): raise ValueError("Indices must be integers.")
    out = {}
    size = max(1., float(np.max(abs(f), initial=0)))
    for rot, t in operations:
        hr = np.rint(h@np.asarray(rot)).astype(int)
        value = f*np.exp(-2j*np.pi*(h@np.asarray(t)))
        for key, v in zip(map(tuple, hr.tolist()), value):
            for k, w in ((key, v), (tuple(-x for x in key), np.conj(v))):
                if k in out and abs(out[k]-w) > .02*size:
                    raise ValueError(f"Reflection {k} gets two different phases. Check that the open structure has the same cell, origin and space group.")
                out.setdefault(k, w)
    keys = list(out)
    return np.array(keys, int), np.array([out[k] for k in keys])
