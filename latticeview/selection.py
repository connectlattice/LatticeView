"""Select atoms, bonds and polyhedra: details, hide and show. Also the bond table."""
import csv
import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QLabel,
                               QPushButton, QHBoxLayout, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout)
from . import coordination as co
from .site_io import ADP, STYLE, label_for, species_map
from .site_science import symbol_weights
from .workspace_style import icon

class Selection:
    selecting = False
    selected_items = ()
    formal_charges = None

    # ---- mode ----
    def toggle_select(self):
        if self.selecting: self.stop_select(); return
        self.cancel_tool()
        self.selecting = True
        self.tools["select"].setChecked(True); self.select_button.setChecked(True); self.select_button.setIcon(icon("cursor", "#ffffff"))
        self.selectbar.show()
        self.select_message.setText("Right-click an atom, bond or polyhedron. Hold Shift to add more.")
        self.plot.disable_picking()
        self.plot.enable_surface_point_picking(callback=self.select_hit, show_point=False, show_message=False, left_clicking=False)

    def stop_select(self):
        if not self.selecting: return
        self.selecting = False
        self.tools["select"].setChecked(False); self.select_button.setChecked(False); self.select_button.setIcon(icon("cursor"))
        self.selectbar.hide()
        self.plot.disable_picking()
        self.selected_items = ()
        self.draw_selection(); self.plot.render()

    def find_item(self, point):
        """What was clicked: ('atom', key), ('bond', key) or ('poly', center key)."""
        p, sc = np.asarray(point, float), self.scene
        if sc is None or not len(sc.coords): return None
        mode = self.mode.currentIndex()
        k = int(np.argmin(np.linalg.norm(sc.coords-p, axis=1)))
        poly_only = mode == 3 and self.poly_style == 3
        if not poly_only and np.linalg.norm(sc.coords[k]-p) <= self.pick_radius(k): return "atom", self.atom_key(k)
        best = None
        if len(sc.bonds) and self.bonds.isChecked() and mode != 1 and not (mode == 3 and self.poly_style):
            a, b = sc.coords[sc.bonds[:, 0]], sc.coords[sc.bonds[:, 1]]
            u = b-a
            t = np.clip(((p-a)*u).sum(axis=1)/(u*u).sum(axis=1), 0, 1)
            d = np.linalg.norm(a+t[:, None]*u-p, axis=1)
            n = int(np.argmin(d))
            if d[n] <= max(.2, 1.6*self.bond_radius): best = "bond", self.bond_key(*sc.bonds[n, :2])
        if best is None:
            near = []
            for item in self.poly_items:
                v = item["hull"][item["triangles"]]
                normal = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
                normal = normal/np.linalg.norm(normal, axis=1)[:, None]
                near.append(abs(((p-v[:, 0])*normal).sum(axis=1).max()))
            if near and min(near) < .05: best = "poly", self.atom_key(self.poly_items[int(np.argmin(near))]["center"])
        return best or (None if poly_only else ("atom", self.atom_key(k)))

    def pick_radius(self, k):
        from .bonding import display_radius
        s = self.displayed()[int(self.scene.index[k])]
        r = max(display_radius(el, self.radii_kind) for el in symbol_weights(species_map(s)))
        mode = self.mode.currentIndex()
        if mode == 5: return self.stick_radius()*1.1
        if mode == 4: return .2
        style = (s.properties.get(STYLE) or {}).get("radius")
        return 1.08*(style or r*self.radius.value()*(.9 if mode == 1 else .30 if mode != 3 else .24)*(1.1 if mode == 1 and self.radii_kind else 1))

    def select_hit(self, point):
        if not self.selecting or point is None: return
        item = self.find_item(point)
        if item is None: return
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            items = list(self.selected_items)
            if item in items: items.remove(item)
            else: items.append(item)
            self.selected_items = tuple(items)
        else: self.selected_items = (item,)
        self.show_details()

    def show_details(self):
        text = "\n\n".join(self.item_text(i) for i in self.selected_items[-6:])
        self.details_text.setPlainText(text)
        poly = len(self.selected_items) == 1 and self.selected_items[0][0] == "poly"
        self.valence_box.setVisible(poly)
        if text:
            self.set_panel(True); self.tabs.setCurrentIndex(3)
            self.select_message.setText(text.splitlines()[0])
            self.log_event(text)
        self.draw_selection(); self.plot.render()

    def positions(self):
        return {self.atom_key(k): k for k in range(len(self.scene.index))}

    def draw_selection(self):
        for name in ("selected_atoms", "selected_lines"): self.plot.remove_actor(name, reset_camera=False, render=False)
        if not self.selected_items or self.scene is None: return
        where, atoms, lines = self.positions(), [], []
        for kind, key in self.selected_items:
            if kind == "atom" and key in where: atoms.append(where[key])
            elif kind == "bond" and all(k in where for k in key): lines.append(self.scene.coords[[where[k] for k in key]])
            elif kind == "poly":
                item = next((i for i in self.poly_items if self.atom_key(i["center"]) == key), None)
                if item:
                    t = item["triangles"]
                    for a, b in {tuple(sorted(e)) for tri in t.tolist() for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}:
                        lines.append(item["hull"][[a, b]])
        if atoms:
            meshes = [pv.Sphere(radius=self.pick_radius(k)*1.12, center=self.scene.coords[k], theta_resolution=20, phi_resolution=12) for k in atoms]
            self.plot.add_mesh(pv.merge(meshes) if len(meshes) > 1 else meshes[0], style="wireframe", color="#fa489e", line_width=1.5, lighting=False,
                               name="selected_atoms", pickable=False, reset_camera=False)
        if lines:
            self.plot.add_mesh(pv.line_segments_from_points(np.concatenate(lines)).tube(radius=max(self.bond_radius, .05)+.03), color="#fa489e", lighting=False,
                               name="selected_lines", pickable=False, reset_camera=False)

    # ---- hide and show ----
    def hide_selected(self):
        if not self.selected_items: return
        atoms, polys, bonds = set(self.hidden_atoms), set(self.hidden_polys), set(self.hidden_bonds)
        for kind, key in self.selected_items: {"atom": atoms, "poly": polys, "bond": bonds}[kind].add(key)
        self.hidden_atoms, self.hidden_polys, self.hidden_bonds = frozenset(atoms), frozenset(polys), frozenset(bonds)
        self.selected_items = ()
        self.draw()
        self.statusBar().showMessage("Hidden from view. The structure itself is unchanged.", 5000)

    def show_hidden(self):
        self.hidden_atoms = self.hidden_polys = self.hidden_bonds = frozenset()
        self.draw()

    # ---- details ----
    def site_symmetry(self):
        """Wyckoff letter, multiplicity and site symmetry per input site."""
        if not self.periodic: return None
        cached = getattr(self, "_site_symmetry", None)
        if cached and cached[0] is self.base: return cached[1]
        try:
            import spglib
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            data = SpacegroupAnalyzer(self.base, symprec=.01).get_symmetry_dataset()
            orbit = np.asarray(data.crystallographic_orbits)
            scale = abs(np.linalg.det(data.transformation_matrix))
            out = [(f"{int(round((orbit == orbit[i]).sum()/scale))}{data.wyckoffs[i]}", data.site_symmetry_symbols[i]) for i in range(len(self.base))]
        except Exception: out = None
        self._site_symmetry = (self.base, out)
        return out

    def atom_line(self, s, key):
        i, image = key[0], np.array(key[1:])
        reps = np.array([w.value() for w in self.reps]) if self.periodic else np.ones(3)
        a = s[i]
        xyz = (a.frac_coords+image)*reps if self.periodic else a.coords
        tag = str(i)+("" if not image.any() else " ("+" ".join(map(str, key[1:]))+")")
        return f"{label_for(a, i)}  {a.species_string}  site {tag}   "+"  ".join(f"{v:.5f}" for v in xyz)

    def item_text(self, item):
        s, (kind, key) = self.displayed(), item
        place = lambda k: s[k[0]].coords+(np.array(k[1:])@s.lattice.matrix if self.periodic else 0)
        unit = "x y z in the input cell" if self.periodic else "x y z in Å"
        if kind == "bond":
            d = np.linalg.norm(place(key[0])-place(key[1]))
            return f"Bond {label_for(s[key[0][0]], key[0][0])}–{label_for(s[key[1][0]], key[1][0])} = {d:.5f} Å\n{self.atom_line(s, key[0])}\n{self.atom_line(s, key[1])}\n({unit})"
        if kind == "poly": return self.polyhedron_text(s, key)
        a = s[key[0]]
        out = ["Atom "+self.atom_line(s, key), f"({unit})", f"Occupancy {sum(a.species.values()):.4g}"]
        sym = self.site_symmetry()
        if sym:
            n = key[0]//int(np.prod([w.value() for w in self.reps]))
            if n < len(sym): out.append(f"Wyckoff position {sym[n][0]}, site symmetry {sym[n][1]}")
        u = a.properties.get(ADP)
        if u is not None:
            out.append(f"Ueq {np.trace(np.array(u))/3:.5f} Å²")
            values, axes = np.linalg.eigh(np.array(u, float))
            out += ["Principal mean-square displacements (Å²) and Cartesian directions"]+[f"  {v:.6f}   "+" ".join(f"{x:.4f}" for x in axes[:, n]) for n, v in enumerate(values)]
        near = self.first_shell(s, key)
        if near: out += [f"{len(near)} bonds"]+[f"  {name}  {d:.5f} Å" for d, name in near[:24]]
        return "\n".join(out)

    def first_shell(self, s, key):
        """All bonds of a site from the current rules, also those not drawn."""
        from .bonding import assign_rules
        i, j, _, d = self._raw
        rule, _ = assign_rules(self._raw, self._ids, self._rules, self.centers)
        use = (np.asarray(i) == key[0]) & (rule >= 0)
        return sorted((float(x), f"{label_for(s[int(b)], int(b))} (site {int(b)})") for b, x in zip(np.asarray(j)[use], np.asarray(d)[use]))

    def charges_for(self, s):
        """Formal charge per element: entered, from oxidation states, or a common-charge guess."""
        if self.formal_charges and self.symbols() <= set(self.formal_charges): return dict(self.formal_charges), "entered"
        found = {}
        for a in s:
            for sp in a.species:
                q = getattr(sp, "oxi_state", None)
                if q: found.setdefault(sp.symbol, set()).add(float(q))
        if self.symbols() <= set(found) and all(len(v) == 1 for v in found.values()): return {k: v.pop() for k, v in found.items()}, "from the file"
        from pymatgen.core import Element
        guess = {}
        try:
            options = self.base.composition.element_composition.oxi_state_guesses() if self.base.is_ordered and len(self.base) <= 60 else ()
            if options: guess = {str(k): float(v) for k, v in options[0].items()}
        except Exception: pass
        if not guess:
            for el in self.symbols():
                common = Element(el).common_oxidation_states or (0,)
                guess[el] = float(max(common) if el in self.centers or Element(el).is_metal else min(common))
        return guess, "guessed, edit with Formal charges…"

    def ask_charges(self, title="Formal charges"):
        """Returns {element or species: charge} or None."""
        guess, _ = self.charges_for(self.base)
        names = {}
        for a in self.base:
            for sp in a.species: names.setdefault(str(sp), getattr(sp, "symbol", str(sp)))
        d = QDialog(self); d.setWindowTitle(title)
        form = QFormLayout(d)
        form.addRow(QLabel("Charge per atom in e. The structure is not changed."))
        spins, total = {}, QLabel()
        for name, el in sorted(names.items()):
            w = QDoubleSpinBox(); w.setRange(-12, 12); w.setDecimals(4)
            q = next((float(sp.oxi_state) for a in self.base for sp in a.species if str(sp) == name and getattr(sp, "oxi_state", None)), guess.get(el, 0))
            w.setValue(q); form.addRow(name, w); spins[name] = w
        def update(*_):
            q = sum(spins[str(sp)].value()*occ for a in self.base for sp, occ in a.species.items())
            total.setText("Cell is neutral" if abs(q) < 1e-6 else f"Cell charge {q:+.4g} e")
        for w in spins.values(): w.valueChanged.connect(update)
        update(); form.addRow(total)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(d.accept); box.rejected.connect(d.reject); form.addRow(box)
        ok = d.exec()
        values = {k: w.value() for k, w in spins.items()}
        d.deleteLater()
        if not ok: return None
        by_element = {}
        for name, q in values.items(): by_element.setdefault(names[name], []).append(q)
        self.formal_charges = {k: float(np.mean(v)) for k, v in by_element.items()}
        return values

    def edit_charges(self):
        if self.ask_charges() is not None and self.selected_items: self.show_details()

    def polyhedron_text(self, s, key):
        item = next((i for i in self.poly_items if self.atom_key(i["center"]) == key), None)
        if item is None: return "Polyhedron"
        center = self.scene.coords[item["center"]]
        r = co.describe(center, item["points"])
        name = label_for(s[key[0]], key[0])
        out = [f"Polyhedron {name}, {r['n']} ligands"+(f", {r['shape']}" if r["shape"] else ""), self.atom_line(s, key)]
        out += [f"  {label_for(s[j], j)} (site {j})  {l:.5f} Å" for (j, _), l in zip(item["ligands"], r["lengths"])]
        out += [f"Average bond length   {r['average']:.5f} Å", f"Volume   {r['volume']:.5f} Å³" if r["volume"] else "", f"Distortion index   {r['distortion']:.5f}"]
        if r["elongation"] is not None: out += [f"Quadratic elongation   {r['elongation']:.4f}", f"Bond angle variance   {r['variance']:.4f} deg²"]
        out.append(f"Effective coordination number   {r['econ']:.4f}")
        charges, origin = self.charges_for(s)
        result = self.charge_table(s, charges)
        if result is not None:
            Q, q = result
            out.append(f"Charge distribution (charges {origin})")
            seen = dict.fromkeys([key[0]]+[j for j, _ in item["ligands"]])
            out += [f"  {label_for(s[j], j)} (site {j})   Q {Q[j]:+.3f}   formal {q[j]:+.3f}" for j in seen]
        el = max(symbol_weights(species_map(s[key[0]])), key=symbol_weights(species_map(s[key[0]])).get)
        others = {max(symbol_weights(species_map(s[j])), key=symbol_weights(species_map(s[j])).get) for j, _ in item["ligands"]}
        pair = (el, next(iter(others))) if len(others) == 1 else None
        if pair != getattr(self, "_valence_pair", None):
            self._valence_pair = pair
            self.l0.blockSignals(True); self.l0.setValue(co.BOND_VALENCE.get(pair, 0)); self.l0.blockSignals(False)
        if pair and self.l0.value() > 0:
            out.append(f"Bond valence sum   {co.valence_sum(r['lengths'], self.l0.value()):.4f}   (l0 = {self.l0.value():.4f} Å, b = 0.37 Å)")
            if charges.get(el): out.append(f"Expected bond length   {co.expected_length(charges[el], r['n'], self.l0.value()):.4f} Å for charge {charges[el]:+g}")
        return "\n".join(x for x in out if x)

    def charge_table(self, s, charges):
        """ECoN charge distribution using every bond around the coordination centers."""
        if not charges or not self.centers: return None
        from .bonding import assign_rules
        i, j, _, d = (np.asarray(x) for x in self._raw)
        rule, _ = assign_rules(self._raw, self._ids, self._rules, self.centers)
        maps = [symbol_weights(species_map(a)) for a in s]
        center = np.array([bool(set(m) & self.centers) for m in maps])
        use = (rule >= 0) & center[i] & ~center[j]
        if not use.any(): return None
        q = np.array([sum(charges.get(el, 0)*w for el, w in m.items())/sum(m.values()) for m in maps])
        occ = np.array([sum(m.values()) for m in maps])
        Q, _ = co.charge_distribution(len(s), i[use], j[use], d[use], q, occ)
        return Q, q

    # ---- table of bonds and angles ----
    def bond_table(self):
        s, sc = self.displayed(), self.scene
        if sc is None or not len(sc.bonds): raise ValueError("No bonds are drawn. Turn on bonds or widen the search in Properties → Bonds.")
        name = lambda k: label_for(s[int(sc.index[k])], int(sc.index[k]))
        bonds = sorted((float(np.linalg.norm(sc.coords[a]-sc.coords[b])), int(a), int(b)) for a, b, _ in sc.bonds)[:5000]
        near = {}
        for _, a, b in bonds: near.setdefault(a, []).append(b); near.setdefault(b, []).append(a)
        angles = []
        for v, ends in near.items():
            for n, a in enumerate(ends):
                for b in ends[n+1:]:
                    p, q = sc.coords[a]-sc.coords[v], sc.coords[b]-sc.coords[v]
                    angles.append((float(np.degrees(np.arccos(np.clip(p@q/np.linalg.norm(p)/np.linalg.norm(q), -1, 1)))), a, v, b))
            if len(angles) > 5000: break
        angles = sorted(angles)[:5000]
        d = QDialog(self); d.setObjectName("sheet"); d.setWindowTitle("Bond lengths and angles"); d.resize(560, 560)
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(d)
        layout.addWidget(QLabel("Bonds drawn in the model. Click a row to highlight it."))
        tabs = QTabWidget(); layout.addWidget(tabs)
        rows = [([f"{name(a)}–{name(b)}", sc.tag(a), sc.tag(b), f"{x:.5f}"], (a, b)) for x, a, b in bonds]
        turns = [([f"{name(a)}–{name(v)}–{name(b)}", sc.tag(a), sc.tag(v), sc.tag(b), f"{x:.4f}"], (a, v, b)) for x, a, v, b in angles]
        keys = [self.atom_key(k) for k in range(len(sc.index))]
        def fill(title, head, data):
            t = QTableWidget(len(data), len(head)); t.setHorizontalHeaderLabels(head)
            t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            t.verticalHeader().hide(); t.setAlternatingRowColors(True)
            for r, (cells, _) in enumerate(data):
                for c, v in enumerate(cells): t.setItem(r, c, QTableWidgetItem(v))
            t.horizontalHeader().setStretchLastSection(True); t.resizeColumnsToContents()
            def choose():
                r = t.currentRow()
                if r < 0: return
                atoms = data[r][1]
                self.selected_items = tuple(("atom", keys[k]) for k in atoms)+tuple(("bond", tuple(sorted((keys[a], keys[b])))) for a, b in zip(atoms, atoms[1:]))
                self.draw_selection(); self.plot.render()
            t.itemSelectionChanged.connect(choose)
            tabs.addTab(t, f"{title} ({len(data)})")
        fill("Bonds", ["Bond", "Site 1", "Site 2", "Length (Å)"], rows)
        fill("Angles", ["Angle", "Site 1", "Vertex", "Site 3", "Angle (°)"], turns)
        def save():
            path, _ = QFileDialog.getSaveFileName(d, "Save table", "bonds.csv", "CSV (*.csv)")
            if path:
                with open(path, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f); n = tabs.currentIndex()
                    w.writerow(["Bond", "Site 1", "Site 2", "Length (Å)"] if n == 0 else ["Angle", "Site 1", "Vertex", "Site 3", "Angle (°)"])
                    w.writerows([c for c, _ in (rows, turns)[n]])
        row = QHBoxLayout(); layout.addLayout(row)
        for text, fn in (("Save as CSV…", save), ("Close", d.close)):
            b = QPushButton(text); b.setAutoDefault(False); b.clicked.connect(lambda _=False, f=fn: f()); row.addWidget(b)
        def done(*_):
            if not self.selecting: self.selected_items = (); self.draw_selection(); self.plot.render()
        d.finished.connect(done); d.destroyed.connect(lambda: None)
        d.show()
        self.table_window = d
