"""File exchange, small structure edits, the View tab and saved defaults."""
import json
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGridLayout, QInputDialog, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QToolButton)
from . import file_formats
from .bonding import display_radius, suggested_outside
from .scene_view import OPTIONS, checked
from .site_io import MOMENT, label_for, read_structure
from .studio import text_report

RELEASES = "https://github.com/connectlattice/LatticeView/releases"
STYLE_KEYS = [k for k in OPTIONS if k not in ("comment", "bond_method", "outside")]

class ModelTools:
    # ---- files ----
    def load_widgets(self, settings):
        """Called just before the first draw of every opened file."""
        if "name" in settings:
            data, typed = settings.get("view143"), self.use_typed_bonds
            self.apply_view_settings(data)
            if data is None and typed: self.bond_method = 2
        else:
            self.planes, self.habit, self.comment = [], None, ""
            self.hidden_atoms = self.hidden_polys = self.hidden_bonds = frozenset()
            self.selected_items, self.formal_charges = (), None
            self.outside = suggested_outside(self.symbols())
        super().load_widgets(settings)

    def load_structure_path(self, path):
        from pymatgen.io.xyz import XYZ
        try:
            extras = {}
            if path.lower().endswith(".xyz"): obj, notes = XYZ.from_file(path).molecule, []
            elif Path(path).suffix.lower() in file_formats.NATIVE or Path(path).suffix.lower() in file_formats.WITH_ASE or Path(path).name.upper() in file_formats.NAMES:
                obj, notes, extras = file_formats.read_any(path)
            else: obj, notes = read_structure(path)
            if not 1 <= len(obj) <= 10000: raise ValueError("A structure needs 1 to 10,000 sites.")
            self.assign_labels(obj)
            self.stop_select()
            self.base, self.periodic, self.name = obj, hasattr(obj, "lattice"), Path(path).name
            self.undo_stack.clear(); self.plane = self.selected = None
            self.reset_rules()
            state = {"reps": [1, 1, 1], "mode": 0 if self.mode.currentIndex() in (2, 3) else self.mode.currentIndex(), "radius": self.radius.value(),
                     "cutoff": self.cutoff.value(), "cell": True, "bonds": True}
            self.load_widgets(state)
            self.colors.update(extras.get("colors", {}))
            self.comment = extras.get("comment", "")
            if extras.get("bond_rules"): self.bond_rules, self.bond_method = extras["bond_rules"], 2
            if extras.get("moments"): self.show_moments = True
            self.draw(); self.home()
            self.loaded_document(path, notes)
        except Exception as exc: QMessageBox.critical(self, "Could not open this file", str(exc))

    def write_vesta(self, path, obj):
        rules = [r for r in self.active_rules(obj) if r.visible]
        Path(path).write_text(file_formats.vesta_text(obj, self.name, self.colors, rules, lambda el: display_radius(el, self.radii_kind)), encoding="utf-8")
    def write_pdb(self, path, obj):
        try:
            from ase import Atoms
            from ase.io import write
        except ImportError: raise ValueError("PDB export needs the ase package. Install it with: python -m pip install ase")
        atoms = Atoms([a.specie.symbol for a in obj], positions=obj.cart_coords, cell=obj.lattice.matrix if hasattr(obj, "lattice") else None, pbc=hasattr(obj, "lattice"))
        write(path, atoms, format="proteindatabank")

    # ---- structure edits ----
    def remove_duplicates(self):
        t, ok = QInputDialog.getDouble(self, "Remove duplicate atoms", "Merge atoms of the same kind closer than (Å)", .1, .001, 1.5, 3)
        if not ok: return
        i, j, _, _ = self.base.get_neighbor_list(t)
        drop = set()
        for a, b in sorted(zip(i.tolist(), j.tolist())):
            if a < b and a not in drop and self.base[a].species == self.base[b].species: drop.add(b)
        if not drop: self.statusBar().showMessage("No duplicate atoms found.", 6000); return
        if QMessageBox.question(self, "Remove duplicate atoms", f"Remove {len(drop)} of {len(self.base)} atoms? You can undo this.") != QMessageBox.StandardButton.Yes: return
        s = self.base.copy(); s.remove_sites(sorted(drop)); self.commit(s, keep_repeats=True)

    def shift_origin(self):
        d = QDialog(self); d.setWindowTitle("Move the cell origin")
        f = QFormLayout(d); f.addRow(QLabel("The point entered here becomes 0 0 0."))
        spins = []
        for axis in "xyz":
            w = QDoubleSpinBox(); w.setDecimals(6); w.setRange(-1, 1); w.setSingleStep(.05); f.addRow(axis, w); spins.append(w)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(d.accept); box.rejected.connect(d.reject); f.addRow(box)
        if d.exec(): self.move_origin([w.value() for w in spins])
        d.deleteLater()
    def move_origin(self, p):
        s = self.base.copy()
        s.translate_sites(list(range(len(s))), -np.asarray(p, float), frac_coords=True, to_unit_cell=True)
        self.commit(s, keep_repeats=True)

    def standard_report(self):
        """Standard setting with the parameters printed, as in VESTA's standardization."""
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        self.require_geometry_change("Standardization")
        a = SpacegroupAnalyzer(self.base, symprec=.01)
        s = a.get_refined_structure()
        t = SpacegroupAnalyzer(s, symprec=.01).get_symmetrized_structure()
        lines = [f"Space group {a.get_space_group_symbol()} ({a.get_space_group_number()})",
                 "a b c   "+"  ".join(f"{x:.5f}" for x in s.lattice.abc), "α β γ   "+"  ".join(f"{x:.4f}" for x in s.lattice.angles), "", "Independent atoms"]
        gamma = 0.
        for w, group in zip(t.wyckoff_symbols, t.equivalent_sites):
            lines.append(f"  {group[0].species_string:<10} {w:<5} "+"  ".join(f"{x%1:.5f}" for x in group[0].frac_coords))
            gamma += float(np.sqrt((group[0].frac_coords%1)@(group[0].frac_coords%1)))
        lines += ["", f"Standardization parameter Γ for these atoms   {gamma:.4f}", "Origin and axes follow spglib. STRUCTURE TIDY can pick another equivalent origin."]
        text_report(self, "Standardized crystal data", "\n".join(lines))
        if QMessageBox.question(self, "Standardized crystal data", "Use this cell as the new model? You can undo it.") == QMessageBox.StandardButton.Yes: self.commit(s)

    def magnetic_symmetry(self):
        """Magnetic space group of the stored moments, from spglib."""
        import spglib
        moments = [a.properties.get(MOMENT) for a in self.base]
        if not any(m is not None and np.linalg.norm(m) > 1e-6 for m in moments):
            raise ValueError("This model has no magnetic moments. Add them in Edit → Structure parameters or Edit → Vectors and moments, or open an mcif file.")
        if not self.base.is_ordered: raise ValueError("Magnetic symmetry needs an ordered structure.")
        text_report(self, "Magnetic symmetry", self.magnetic_report([m if m is not None else [0, 0, 0] for m in moments]))
    def magnetic_report(self, moments):
        import spglib
        cell = (self.base.lattice.matrix, self.base.frac_coords, [a.specie.Z for a in self.base], np.asarray(moments, float))
        data = spglib.get_magnetic_symmetry_dataset(cell, symprec=.01, mag_symprec=.01)
        if data is None: raise ValueError("No magnetic space group found.")
        kind = spglib.get_magnetic_spacegroup_type(data.uni_number)
        lines = [f"BNS number   {kind.bns_number}", f"OG number   {kind.og_number}", f"UNI number   {data.uni_number} of 1651", f"Type   {'I II III IV'.split()[data.msg_type-1]}",
                 f"Parent space group number   {kind.number}", "", f"{data.n_operations} operations in the input cell (+1 or −1 is time reversal)"]
        from pymatgen.core.operations import SymmOp
        for r, t, back in zip(data.rotations, data.translations, data.time_reversals):
            lines.append("  "+SymmOp.from_rotation_and_translation(r, t).as_xyz_str()+(", −1" if back else ", +1"))
        return "\n".join(lines+["", "Tolerance 0.01 Å and 0.01 μB. Moments are axial vectors."])

    def check_updates(self): QDesktopServices.openUrl(QUrl(RELEASES))

    # ---- View tab ----
    def view_page(self, col, label, rule, button):
        label(col, "Look along", "heading")
        grid = QGridLayout(); grid.setSpacing(6); col.addLayout(grid)
        self.axis_buttons = []
        def small(text, tip, fn, r, c, periodic=False):
            b = QToolButton(); b.setText(text); b.setToolTip(tip); b.setAccessibleName(tip); b.setMinimumSize(74, 32); b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _=False: self.execute(fn)); grid.addWidget(b, r, c)
            if periodic: self.axis_buttons.append(b)
            return b
        for n, a in enumerate("abc"):
            small(a, f"Look along {a}", lambda i=n: self.view_axis(i), 0, n, True)
            small(a+"*", f"Look along {a}*, normal to the plane", lambda i=n: self.reciprocal_axis(i), 1, n, True)
        button(col, "Other direction…", self.orientation)
        rule(col)
        label(col, "Rotate and move", "heading")
        grid = QGridLayout(); grid.setSpacing(6); col.addLayout(grid)
        small("Turn left", "Rotate the model to the left", lambda: self.turn("y", -1), 0, 0)
        small("Tilt up", "Rotate the model upward", lambda: self.turn("x", -1), 0, 1)
        small("Turn right", "Rotate the model to the right", lambda: self.turn("y", 1), 0, 2)
        small("Roll left", "Rotate counterclockwise in the screen", lambda: self.turn("z", 1), 1, 0)
        small("Tilt down", "Rotate the model downward", lambda: self.turn("x", 1), 1, 1)
        small("Roll right", "Rotate clockwise in the screen", lambda: self.turn("z", -1), 1, 2)
        small("Left", "Move the model left", lambda: self.pan((1, 0)), 2, 0)
        small("Up", "Move the model up", lambda: self.pan((0, -1)), 2, 1)
        small("Right", "Move the model right", lambda: self.pan((-1, 0)), 2, 2)
        small("Zoom in", "Zoom in", lambda: self.zoom(1.2), 3, 0)
        small("Down", "Move the model down", lambda: self.pan((0, 1)), 3, 1)
        small("Zoom out", "Zoom out", lambda: self.zoom(1/1.2), 3, 2)
        self.turn_step = QSpinBox(); self.turn_step.setRange(1, 180); self.turn_step.setValue(15); self.turn_step.setSuffix("°")
        self.turn_step.setPrefix("Rotation step  "); self.turn_step.setAccessibleName("Rotation step"); col.addWidget(self.turn_step)
        button(col, "Fit to window", self.fit, "fit"); button(col, "Isometric view", self.home)
        rule(col)
        button(col, "Drawing boundaries…", self.boundaries)
        button(col, "Appearance and depth…", self.render_settings)
        col.addStretch()

    def turn(self, axis, sign):
        c, step = self.plot.camera, self.turn_step.value()*sign
        if axis == "y": c.Azimuth(-step)
        elif axis == "x": c.Elevation(-step); c.OrthogonalizeViewUp()
        else: c.Roll(step)
        self.plot.renderer.ResetCameraClippingRange(); self.plot.render()

    def rotation_matrix(self):
        """Rows are the screen right, up and toward-viewer directions in Cartesian axes."""
        c = self.plot.camera
        toward = -np.array(c.GetDirectionOfProjection()); up = np.array(c.GetViewUp()); up = up-(up@toward)*toward; up /= np.linalg.norm(up)
        return np.array([np.cross(up, toward), up, toward])

    # ---- defaults ----
    def save_defaults(self):
        self.pref.setValue("style143", json.dumps({k: getattr(self, k) for k in STYLE_KEYS}))
        self.statusBar().showMessage("These styles are now used for new files.", 6000)
    def restore_defaults(self):
        try: data = json.loads(self.pref.value("style143", "{}"))
        except (TypeError, ValueError): return
        for k in STYLE_KEYS:
            if k in data:
                try: setattr(self, k, checked(k, data[k]))
                except (ValueError, TypeError): pass
