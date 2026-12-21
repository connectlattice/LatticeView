<p align="center"><img src="assets/latticeview_logo.png" width="96" alt="LatticeView logo"></p>
<h1 align="center">LatticeView</h1>
<p align="center"><b>Explore the atomic world.</b><br>
View, measure and build crystal structures on Windows.</p>
<p align="center"><a href="https://github.com/connectlattice/LatticeView/releases">Download</a> · <a href="https://connectlattice.net/">Website</a> · <a href="https://github.com/connectlattice/LatticeView/issues">Report a problem</a></p>

![LatticeView showing wurtzite AlN](previews/Main_view.png)

> **Alpha version.** Scientific validation is still in progress. Check important results independently before publishing them.

## What you can do

- **View** structures as balls and sticks, spheres, polyhedra, displacement ellipsoids, sticks or wireframes
- **Inspect** an atom, bond or polyhedron with a right-click: bond lengths, volume, distortion, effective coordination, charge distribution and bond valence
- **Measure** distances, angles and torsions, also between periodic copies
- **Build** supercells, slabs, interfaces, vacancies, mixed sites and random alloys such as AlScN
- **Simulate** X-ray and neutron powder patterns and compare them with your measured data
- **Analyze** electron density, Fourier and Patterson maps, isosurfaces, sections and integrals
- **Export** structures, high-resolution images, vector drawings and 3D meshes

## Install

1. Open the [releases page](https://github.com/connectlattice/LatticeView/releases).
2. Download `LatticeView_1.4.3_alpha_Setup.exe` and follow the wizard. Python is not needed.
3. If you cannot install software, download the portable ZIP, extract all of it and open `LatticeView.exe`.

You need 64-bit Windows 10 or 11 and graphics hardware with OpenGL support. The program is not signed, so Windows may show a warning. To check your download, compare this result with `SHA256SUMS.txt`:

```cmd
certutil -hashfile LatticeView_1.4.3_alpha_Setup.exe SHA256
```

## First steps

LatticeView opens with a wurtzite AlN example. Drag to rotate, scroll to zoom and drag a file onto the window to open it.

| Key | Action |
|---|---|
| **S** | Select and inspect |
| **M** | Measure |
| **Ctrl+K** | Find any tool by name |
| **Ctrl+B** | List bond lengths and angles |
| **F11** | Show or hide the side panel |

**Common files:** CIF, POSCAR, XYZ, SHELX, CASTEP, PDB and magnetic CIF. Densities: CHGCAR, LOCPOT, ELFCAR, cube, XSF, GRD and X-PLOR.

## Run from source

You need 64-bit Python 3.12 or 3.13.

```cmd
git clone https://github.com/connectlattice/LatticeView.git
cd LatticeView
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
run_alpha.bat
```

Run the tests with `run_alpha.bat test`. Build the Windows program with `build_exe.bat`. With [Inno Setup 6](https://jrsoftware.org/isinfo.php) it also makes the installer.

## Contribute

Bug reports are welcome in [Issues](https://github.com/connectlattice/LatticeView/issues). Please include the LatticeView version, the steps you took and a sample file you are allowed to share. For code changes, open a pull request and run the tests first.

## License

LatticeView is free software under the [GNU General Public License, version 3](LICENSE). You may use, study, share and change it. If you distribute a changed version, you must share its source code under the same license.

Copyright (C) 2026 Shahbaz Afzal and the LatticeView contributors

LatticeView includes other open source software under its own licenses. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

Developed by Team [connectlattice.net](https://connectlattice.net/)
