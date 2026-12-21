"""Small reversible dialogs for visual controls."""
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QHBoxLayout,QCheckBox,QSpinBox,
    QDoubleSpinBox,QDialogButtonBox,QLabel,QTabWidget,QWidget,QPushButton)

def plane_dialog(w):
    """Preview one plane. Keep it to add more; all indices refer to the input cell."""
    from PySide6.QtWidgets import QColorDialog
    from PySide6.QtGui import QColor
    from .workspace_style import icon
    d=QDialog(w)
    d.setWindowTitle("Lattice planes")
    box=QVBoxLayout(d)
    box.addWidget(QLabel("Miller indices of the input cell"))
    row=QHBoxLayout()
    box.addLayout(row)
    old,old_planes=w.plane,[dict(p) for p in w.planes]
    hkl,offset=old if old is not None else ((0,0,1),w.reps[2].value()/2)
    spins=[]
    for axis,number in zip("hkl",hkl):
        row.addWidget(QLabel(axis))
        spin=QSpinBox()
        spin.setRange(-999,999)
        spin.setValue(int(number))
        spin.setAccessibleName(axis)
        row.addWidget(spin)
        spins.append(spin)
    form=QFormLayout()
    box.addLayout(form)
    plane=QDoubleSpinBox()
    plane.setDecimals(5)
    plane.setSingleStep(.05)
    plane.setRange(-3000,3000)
    plane.setValue(offset)
    form.addRow("Position, in plane spacings",plane)
    note=QLabel("")
    box.addWidget(note)
    look={"color":"#f2ad48","opacity":.45}
    line=QHBoxLayout()
    box.addLayout(line)
    color=QPushButton("Color")
    color.setIcon(icon("color",look["color"]))
    keep=QPushButton("Keep and add another")
    clear=QPushButton("Remove all")
    for b in (color,keep,clear):line.addWidget(b)
    count=QLabel("")
    box.addWidget(count)
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    remove=buttons.addButton("Hide plane",QDialogButtonBox.ButtonRole.ActionRole)
    remove.clicked.connect(lambda:d.done(2))
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    box.addWidget(buttons)
    timer=QTimer(d)
    timer.setSingleShot(True)
    def params():
        return np.array([s.value() for s in spins]),plane.value()
    def render():
        indices,val=params()
        if np.any(indices):
            w.plane=(indices,val)
            w.draw()
    timer.timeout.connect(render)
    def tell():count.setText(f"{len(w.planes)} more planes kept" if w.planes else "")
    def update(center):
        h,_=params()
        top=h*np.array([r.value() for r in w.reps])
        lo,hi=np.minimum(top,0).sum(),np.maximum(top,0).sum()
        plane.blockSignals(True)
        plane.setRange(float(lo),float(hi))
        if center:plane.setValue(float(lo+hi)/2)
        plane.blockSignals(False)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(np.any(h)))
        keep.setEnabled(bool(np.any(h)))
        if np.any(h):
            spacing=w.base.lattice.d_hkl(h)
            note.setText(f"Plane spacing   {spacing:.6f} Å     Distance from origin   {spacing*plane.value():.5f} Å")
            timer.start(200)
        else:
            note.setText("At least one index must be nonzero.")
            timer.stop()
    def recolor():
        c=QColorDialog.getColor(QColor(look["color"]),d,"Color for the kept plane")
        if c.isValid():
            look["color"]=c.name()
            color.setIcon(icon("color",c.name()))
    def store():
        h,val=params()
        w.planes=list(w.planes)+[{"hkl":[int(x) for x in h],"offset":float(val),**look}]
        tell()
        w.draw()
    def empty():
        w.planes=[]
        tell()
        w.draw()
    color.clicked.connect(recolor)
    keep.clicked.connect(store)
    clear.clicked.connect(empty)
    for spin in spins:spin.valueChanged.connect(lambda _:update(True))
    plane.valueChanged.connect(lambda _:update(False))
    tell()
    update(False)
    result=d.exec()
    timer.stop()
    w.plane=params() if result==1 else None if result==2 else old
    if result==0:w.planes=old_planes
    w.draw()
    d.deleteLater()

def appearance(w):
    d=QDialog(w)
    d.setWindowTitle("Appearance")
    d.setMinimumWidth(385)
    box=QVBoxLayout(d)
    tabs=QTabWidget()
    box.addWidget(tabs)
    def page(name):
        pane=QWidget()
        tabs.addTab(pane,name)
        layout=QFormLayout(pane)
        layout.setSpacing(12)
        return layout
    model=page("Model")
    lighting=page("Lighting")
    depth=page("Depth")
    extras=page("Labels and key")
    fields={}
    for group,key,title,lo,hi,step in (
        (model,"atom_opacity","Atom opacity",.05,1,.05),
        (model,"bond_radius","Global bond radius (Å)",.01,.5,.01),
        (model,"sphere_resolution","Sphere resolution",12,48,2),
        (lighting,"ambient","Ambient light",0.,1.,.05),
        (lighting,"specular","Highlights",0.,1.,.05),
        (depth,"fog_start","Fade begins",-2.,2.,.1),
        (depth,"fog_end","Fade ends",-2.,3.,.1)):
        spin=QSpinBox() if key=="sphere_resolution" else QDoubleSpinBox()
        if key=="bond_radius":spin.setDecimals(3)
        spin.setRange(lo,hi)
        spin.setSingleStep(step)
        spin.setValue(getattr(w,key))
        spin.setKeyboardTracking(False)
        fields[key]=spin
        group.addRow(title,spin)
    hint=QLabel("0 is the center of the model, −1 its front and 1 its back.\nNot available with a gradient background.")
    depth.addRow(hint)
    fields["bond_radius"].setEnabled(not w.use_typed_bonds)
    if w.use_typed_bonds:model.addRow(QLabel("Bond radii are set in the individual pair rules."))
    for group,key,title in ((lighting,"lighting","Shaded lighting"),(depth,"fog","Fade distant atoms into the background"),(lighting,"gradient","Gradient background"),(lighting,"ao","Ambient occlusion (requires GPU support)"),
                            (extras,"labels","Site labels"),(extras,"legend","Element color key")):
        c=QCheckBox(title)
        c.setChecked(getattr(w,key))
        group.addRow(c)
        fields[key]=c
    old={k:getattr(w,k) for k in fields}
    live=QCheckBox("Preview changes")
    live.setChecked(True)
    box.addWidget(live)
    timer=QTimer(d)
    timer.setSingleShot(True)
    def update(revert=False):
        for k,c in fields.items():
            val=c.isChecked() if isinstance(c,QCheckBox) else c.value()
            setattr(w,k,old[k] if revert else val)
        w.draw()
    timer.timeout.connect(lambda:update(not live.isChecked()))
    for c in [*fields.values(),live]:
        signal=c.toggled if isinstance(c,QCheckBox) else c.valueChanged
        signal.connect(lambda _:timer.start(180))
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    box.addWidget(buttons)
    accepted=d.exec()
    timer.stop()
    update(not accepted)
    d.deleteLater()
