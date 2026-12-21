"""One compact dialog for how the model is drawn. Every change can be cancelled."""
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QWidget, QTabWidget, QPushButton, QCheckBox, QDoubleSpinBox,
                               QDialogButtonBox, QLabel, QColorDialog, QComboBox)
from PySide6.QtCore import QTimer, QSignalBlocker
from PySide6.QtGui import QColor
from .workspace_style import icon
from .bonding import OUTSIDE, RADII
from .scene_view import BOND_STYLES, CELL_LINES, LABELS, METHODS, POLY_STYLES

def read(w):
    if isinstance(w, QCheckBox): return w.isChecked()
    if isinstance(w, QComboBox): return w.currentIndex()
    return w.value()

def show_properties(w):
    d = QDialog(w); d.setWindowTitle("Properties"); d.setMinimumWidth(470)
    layout = QVBoxLayout(d); tabs = QTabWidget(); layout.addWidget(tabs)
    def tab(title):
        page = QWidget(); tabs.addTab(page, title); form = QFormLayout(page); form.setSpacing(11); return form
    view, atoms, bonds, poly, grids = (tab(t) for t in ("Display", "Atoms", "Bonds", "Polyhedra", "Fields"))
    timer = QTimer(d); timer.setSingleShot(True)
    changes = []
    def queue(*_): timer.start(180)
    def current(key):
        value = getattr(w, key)
        return (read(value), True) if isinstance(value, QWidget) else (value, False)
    def track(form, title, key, c, signal, value, widget):
        form.addRow(c) if title is None else form.addRow(title, c)
        signal.connect(queue); changes.append((key, c, value, widget)); return c
    def field(form, title, key, low=None, high=None, step=.05):
        value, widget = current(key)
        if low is None:
            c = QCheckBox(title); c.setChecked(value)
            return track(form, None, key, c, c.toggled, value, widget)
        c = QDoubleSpinBox(); c.setDecimals(3 if key == 'bond_radius' else 2); c.setRange(low, high); c.setSingleStep(step); c.setKeyboardTracking(False); c.setValue(value)
        return track(form, title, key, c, c.valueChanged, value, widget)
    def choice(form, title, key, options):
        value, widget = current(key)
        c = QComboBox(); c.addItems(options); c.setCurrentIndex(value)
        return track(form, title, key, c, c.currentIndexChanged, value, widget)
    colors = {k: getattr(w, k) for k in ("bg", "cell_color", "bond_color")}
    original = dict(colors)
    def pick(form, title, key):
        b = QPushButton(title); b.setIcon(icon("color", colors[key]))
        def choose():
            value = QColorDialog.getColor(QColor(colors[key]), d, title)
            if value.isValid(): colors[key] = value.name(); b.setIcon(icon("color", value.name())); queue()
        b.clicked.connect(choose); form.addRow(b); return b
    follow = []
    def link(form, text, fn, enabled=True):
        b = QPushButton(text); b.setEnabled(enabled); b.clicked.connect(lambda _=False: (follow.append(fn), d.accept())); form.addRow(b)

    # Display
    for title, key in (("Unit cell", "cell"), ("Lines around every cell", "all_cells")): field(view, title, key).setEnabled(w.periodic)
    choice(view, "Cell line style", "cell_style", CELL_LINES); field(view, "Cell line width", "cell_width", .5, 10, .5)
    field(view, "Axis arrows", "compass"); field(view, "Parallel projection", "parallel")
    field(view, "Atom labels", "labels"); choice(view, "Label text", "label_kind", LABELS)
    field(view, "Element legend", "legend"); field(view, "Lattice pattern behind the model", "backdrop"); field(view, "Background gradient", "gradient")
    pick(view, "Canvas color", "bg"); pick(view, "Cell line and text color", "cell_color")
    link(view, "Lighting and depth…", w.render_settings)
    # Atoms
    field(atoms, "Size", "radius", .1, 2, .1); choice(atoms, "Radii", "radii_kind", RADII); field(atoms, "Opacity", "atom_opacity", .05, 1)
    field(atoms, "Outline ellipsoid axes", "ellipse_lines")
    palette, source = dict(w.colors), dict(w.colors)
    element = QComboBox(); element.addItems([w.tree.topLevelItem(i).text(0) for i in range(w.tree.topLevelItemCount())]); atoms.addRow("Element", element)
    color = QPushButton("Change color…")
    def refresh(*_): color.setIcon(icon("color", palette.get(element.currentText(), "#80b9a0")))
    def choose():
        sym = element.currentText(); c = QColorDialog.getColor(QColor(palette.get(sym, "#80b9a0")), d, sym)
        if c.isValid(): palette[sym] = c.name(); refresh(); queue()
    element.currentTextChanged.connect(refresh); refresh(); color.clicked.connect(choose); atoms.addRow(color)
    link(atoms, "Edit sites and displacements…", w.edit_sites, w.periodic)
    # Bonds
    field(bonds, "Show bonds", "bonds").setEnabled(w.mode.currentIndex() != 1)
    method = choice(bonds, "Find bonds", "bond_method", METHODS)
    cutoff = field(bonds, "Longest bond (Å)", "cutoff", .5, 5, .1)
    note = QLabel(); note.setWordWrap(True); bonds.addRow(note)
    def explain(*_):
        i = method.currentIndex(); cutoff.setEnabled(i == 1)
        if i == 0: note.setText("Longest bonds: "+", ".join(f"{r.first}–{r.second} {r.maximum:.2f} Å" for r in __import__("latticeview.bonding", fromlist=["x"]).automatic_rules(w.symbols())[:6]))
        elif i == 1: note.setText("Every pair closer than this distance is bonded.")
        else: note.setText(f"{len(w.bond_rules)} rules defined." if w.bond_rules else "No rules yet. Use Edit pair rules below.")
    method.currentIndexChanged.connect(explain); explain()
    choice(bonds, "Outside the cell", "outside", OUTSIDE).setEnabled(w.periodic)
    choice(bonds, "Style", "bond_style", BOND_STYLES); field(bonds, "Radius (Å)", "bond_radius", .01, .5, .01); pick(bonds, "Bond color", "bond_color")
    link(bonds, "Edit pair rules…", w.edit_bond_rules, w.periodic)
    # Polyhedra
    choice(poly, "Show", "poly_style", POLY_STYLES); field(poly, "Opacity", "poly_opacity", .05, 1); field(poly, "Edges", "poly_edges")
    text = QLabel("Polyhedra follow the bonds and take the color of their center."); text.setWordWrap(True); poly.addRow(text)
    link(poly, "Use the polyhedral style", lambda: w.apply_style(3), w.periodic); link(poly, "Edit centers and distances…", w.edit_poly_rules, w.periodic)
    # Fields
    link(grids, "Load a grid for isosurfaces…", lambda: w.fields(tab=1, action="render_scene")); link(grids, "Open a contour section…", lambda: w.fields(action="section_plot"))

    live = QCheckBox("Live preview"); live.setChecked(True); live.toggled.connect(queue); layout.addWidget(live)
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    keep = box.addButton("Use for new files", QDialogButtonBox.ButtonRole.ActionRole)
    box.accepted.connect(d.accept); box.rejected.connect(d.reject); layout.addWidget(box)
    def apply(revert):
        for key, c, value, widget in changes:
            new = value if revert else read(c)
            if widget:
                target = getattr(w, key)
                with QSignalBlocker(target): target.setChecked(new) if isinstance(target, QCheckBox) else target.setValue(new)
            else: setattr(w, key, new)
        w.colors = dict(source if revert else palette)
        for key, val in (original if revert else colors).items(): setattr(w, key, val)
        w.draw()
    keep.clicked.connect(lambda: (apply(False), w.save_defaults()))
    timer.timeout.connect(lambda: apply(not live.isChecked()))
    result = d.exec()
    timer.stop(); apply(not result); d.deleteLater()
    if result and follow: w.execute(follow[0])
