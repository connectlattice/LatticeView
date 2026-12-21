LatticeView 1.4.3 Alpha
Desktop source build for testing • 22 December 2026

GET STARTED ON WINDOWS
Extract the complete ZIP. Open LatticeView_v143_alpha and double-click
Start LatticeView.bat. Keep your earlier folders and projects.

From Command Prompt, if the ZIP is in Downloads and still compressed, run

    cd /d "%USERPROFILE%\Downloads"
    tar -xf LatticeView_v1.4.3_alpha_Source.zip
    cd LatticeView_v143_alpha
    run_alpha.bat

The launcher tries a local .venv, sibling v142, v141, v140, v130 and v120
environments, the parent .venv, then Python on PATH. It installs nothing.
If dependencies are missing, open CMD in LatticeView_v143_alpha and run

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    run_alpha.bat

An older environment starts this version too. Two small packages are new:
ase opens PDB, MOL, WIEN2k, FHI-aims, Elk and similar files, and xraydb
supplies anomalous dispersion. To add them, run this with the same Python:

    python -m pip install ase xraydb

FIRST MINUTE
The initial AlN example has four sites per cell. The 2 × 2 × 1 display
shows 16 sites. Drag to rotate, middle-drag to pan and scroll to zoom.
F fits the model. 0 restores isometric view. 1, 2 and 3 look along a, b and c.
Use Ctrl+O to open a file or drop a CIF on the viewer.
Use the toolbar to change the drawing style. Press F11 for the side panel.
Press Ctrl+K and type a word such as "powder", "density" or "plane".

SELECT, HIDE AND READ DETAILS
Press S or choose Select, then right-click an atom, bond or polyhedron.
The Selected tab shows positions, Wyckoff letter, bond lengths, polyhedron
volume, distortion, effective coordination, charge distribution and bond
valence. Hold Shift to select more. Delete hides the selection. Show
everything brings it back. Hiding never changes the structure.
Ctrl+B lists all drawn bond lengths and angles. Click a row to find it.

BONDS AND ATOMS OUTSIDE THE CELL
Bonds are found per element pair. Properties > Bonds offers one cutoff or
your own pair rules instead. The side panel chooses what to draw beyond the
cell: only atoms inside, the complete coordination, or whole molecules.

THEME
View > Theme switches between Lattice dark and Lattice light. The honeycomb
behind the model never appears in exported images. Turn it off on screen in
Properties > Display.

MEASURE AND INSPECT
Press M, choose the measurement, then right-click two, three or four atoms.
Pick the vertex second for an angle. Press Esc to leave measurement mode.
Nearest image can select positions outside the displayed cell. Use Tools
and explicit image indices for exact control. Site indices start at zero.
Ctrl+D opens the data sheet. It separates the input model and its detected
symmetry from any available original CIF tags. Tags can predate your edits.

CHANGE THE MODEL
Ctrl+Shift+P opens Properties. Try a radius or color, then Cancel to revert.
Use Edit > Bonds and polyhedra for explicit coordination rules. Automatic
polyhedra use a guessed center and the global cutoff. Inspect the neighbors.
Ctrl+I edits input sites. Ctrl+Z and Ctrl+Shift+Z undo and redo structure
edits. Use Edit > Make repeats permanent to change the input cell.
Ctrl+Shift+O orients the input cell. Ctrl+M draws lattice planes.
Miller indices, powder peaks and lattice values always use the input cell,
not the repeated preview.
Ctrl+Shift+B opens drawing boundaries in a separate scene.
Ctrl+Shift+F opens Field Studio. Ctrl+Alt+P opens the Periodic Scene Composer.
Check units, periodicity and the selected channel when loading a grid.

SAVE BEFORE CLOSING
Ctrl+S saves a crystal project. Ctrl+Shift+S saves a separate copy.
Use .lvproj for the input model and supported settings, .lvscene for
multi-phase arrangements, and .lvfields for collections of scalar grids.
Ctrl+Shift+E exports the displayed structure. Ctrl+E saves a PNG.
Choose Wireframe and File > Export SVG for editable nodes, bonds and cell
edges. It omits labels, planes and other overlays. Shaded SVG can contain
raster images. Save a project as well if you need to edit it later.

BUILD THE WINDOWS PROGRAM
Double-click build_exe.bat, or run it in Command Prompt. It needs 64-bit
Python 3.12 or 3.13. It uses its own .buildenv folder, tests the source,
builds dist\LatticeView\LatticeView.exe, tests that program and packs it.
With Inno Setup 6 it also makes the installer. Use build_exe.bat cn to
download packages from the Tsinghua mirror.

TESTING
run_alpha.bat test       Numerical and file tests
run_alpha.bat desktop    Native workspace smoke checks
run_alpha.bat field      Native field checks

LICENSE
LatticeView is free software under the GNU General Public License, version 3.
See the LICENSE file. Copyright (C) 2026 Shahbaz Afzal and the LatticeView
contributors. See CHANGELOG.md for the changes in each version.
