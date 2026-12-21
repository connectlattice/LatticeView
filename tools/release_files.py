"""Used by build_exe.bat.  notices: write THIRD_PARTY_NOTICES.txt.  checksums FILE...: write SHA256SUMS.txt."""
import hashlib, importlib.metadata as metadata, platform, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Needed only to build. PyInstaller's start-up code is described in the header.
BUILD_ONLY = {"pip", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes", "macholib"}
KNOWN = {"pyside6-essentials": "LGPL-3.0-only", "shiboken6": "LGPL-3.0-only"}
HEADER = """THIRD-PARTY NOTICES FOR LATTICEVIEW {version}

LatticeView includes the open source software listed here. Each part stays
under its own license. LatticeView itself is licensed under GPL-3.0 (see
LICENSE). Full texts of the shared licenses are in the "licenses"
folder next to this file. LatticeView is not affiliated with these projects.

QT AND QT FOR PYTHON
This program uses Qt and Qt for Python (PySide6, Shiboken6) {qt} under the
GNU Lesser General Public License version 3. They are unmodified and are
installed as separate library files, which you may replace with compatible
versions. See licenses/LGPL-3.txt and licenses/GPL-3.txt.
Copyright The Qt Company Ltd. and other contributors.
Source code: https://download.qt.io/official_releases/ and
https://code.qt.io/cgit/pyside/pyside-setup.git/

ASE
The Atomic Simulation Environment {ase} is used unmodified under the GNU Lesser
General Public License version 2.1 or later. See licenses/LGPL-2.1.txt.
Source code: https://gitlab.com/ase/ase
The LatticeView source package contains the recipe to rebuild this program
with a changed version (build_exe.bat).

PYTHON
Python {python}, Copyright Python Software Foundation, under the PSF License
Version 2. https://docs.python.org/3/license.html
Its Windows build also contains OpenSSL (Apache-2.0), libffi, zlib, bzip2,
XZ, Expat and SQLite.

PYINSTALLER
The program file starts through the PyInstaller bootloader, distributed under
GPL-2.0-or-later with an exception that allows its use in programs under any
license. https://pyinstaller.org/en/stable/license.html

VTK
VTK contains further libraries, among them FreeType, GL2PS, HDF5, libpng,
libtiff and zlib. Their notices are in the VTK source code:
https://gitlab.kitware.com/vtk/vtk/-/tree/master/ThirdParty

DATA AND METHODS
Element colors follow Jmol. Covalent radii: B. Cordero et al., Dalton Trans.
2008, 2832. Bond valence suggestions: I. D. Brown and D. Altermatt, Acta Cryst.
B41 (1985) 244; N. E. Brese and M. O'Keeffe, Acta Cryst. B47 (1991) 192.
Polyhedron formulas follow the VESTA manual by K. Momma and F. Izumi. VESTA is
a separate program. It is not included, and its authors have not endorsed
LatticeView.
"""

def clean(name): return re.sub(r"[-_.]+", "-", name).lower()

def license_name(d):
    md = d.metadata
    if clean(d.name) in KNOWN: return KNOWN[clean(d.name)]
    if md.get("License-Expression"): return md["License-Expression"]
    names = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License")]
    first = (md.get("License") or "").strip().split("\n")[0]
    return "; ".join(names) or (first if first and len(first) < 60 else "see text below")

def license_files(d):
    out = []
    for f in d.files or []:
        name = str(f).split("/")[-1]
        if re.search(r"licen[sc]e|copying|notice|copyright|authors", name, re.I) and not name.endswith((".py", ".pyc", ".h", ".json")):
            try: out.append((str(f), Path(d.locate_file(f)).read_text(encoding="utf-8", errors="replace").strip()))
            except OSError: pass
    return out

def notices():
    found = {clean(d.name): d for d in metadata.distributions() if d.name}
    version = re.search(r'"(.+)"', (ROOT/"latticeview"/"__init__.py").read_text(encoding="utf-8")).group(1)
    get = lambda n: found[n].version if n in found else ""
    parts = [HEADER.format(version=version, qt=get("pyside6-essentials") or get("pyside6"), ase=get("ase"), python=platform.python_version())]
    packages = [found[k] for k in sorted(found) if k not in BUILD_ONLY]
    parts.append("PYTHON PACKAGES\n"+"\n".join(f"  {d.name} {d.version}   {license_name(d)}" for d in packages)+"\n")
    seen, empty = {}, []
    for d in packages:
        texts = license_files(d)
        if not texts and clean(d.name) not in KNOWN: empty.append(d.name)
        for name, text in texts:
            head = f"{'='*78}\n{d.name} {d.version}   {name}\n{'='*78}\n"
            key = hashlib.sha256(text.encode()).hexdigest()
            parts.append(head+(f"Same text as {seen[key]}.\n" if key in seen else text+"\n"))
            seen.setdefault(key, f"{d.name} above")
    (ROOT/"THIRD_PARTY_NOTICES.txt").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote notices for {len(packages)} packages."+(f" No license text found for: {', '.join(empty)}" if empty else ""))

def checksums(names):
    lines = []
    for name in names:
        p = Path(name)
        if p.is_file():
            with open(p, "rb") as f: lines.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {p.name}")
    Path("SHA256SUMS.txt").write_text("\n".join(lines)+"\n", encoding="ascii")
    print("\n".join(lines))

if __name__ == "__main__":
    if sys.argv[1] == "notices": notices()
    else: checksums(sys.argv[2:])
