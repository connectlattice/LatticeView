"""Independent multi-phase composition workspace; no coherent-strain assumptions."""
from dataclasses import dataclass,field
from pathlib import Path
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import QDialog,QHBoxLayout,QVBoxLayout,QFormLayout,QWidget,QLabel,QListWidget,QPushButton,QDoubleSpinBox,QCheckBox,QFileDialog,QMessageBox
from pymatgen.core import Structure,Element
from .viewer import COLORS
from .scenes import place_points

@dataclass
class Phase:
    name:str
    structure:object
    angles:np.ndarray=field(default_factory=lambda:np.zeros(3))
    shift:np.ndarray=field(default_factory=lambda:np.zeros(3))
    opacity:float=1.
    visible:bool=True

class PhaseStudio(QDialog):
    def __init__(self,parent):
        super().__init__(parent); self.setWindowTitle("LatticeView · Phase composition"); self.resize(1150,720)
        self.phases=[]
        layout=QHBoxLayout(self); pane=QWidget(); pane.setMaximumWidth(330); col=QVBoxLayout(pane); layout.addWidget(pane)
        col.addWidget(QLabel("<h2>Crystal layers</h2>"))
        self.list=QListWidget(); col.addWidget(self.list)
        self.addbutton(col,"Add current crystal",self.add_current)
        self.addbutton(col,"Import crystal layer",self.add_file)
        self.addbutton(col,"Remove selected layer",self.remove)
        f=QFormLayout(); col.addLayout(f); self.controls=[]
        for name in ("Rotate x (°)","Rotate y (°)","Rotate z (°)","Shift x (Å)","Shift y (Å)","Shift z (Å)"):
            w=QDoubleSpinBox(); w.setRange(-10000,10000); w.setDecimals(4); w.setSingleStep(1.); self.controls.append(w); f.addRow(name,w)
        self.opacity=QDoubleSpinBox(); self.opacity.setRange(.05,1); self.opacity.setSingleStep(.05); self.opacity.setValue(1.); f.addRow("Opacity",self.opacity)
        self.visible=QCheckBox("Layer visible"); self.visible.setChecked(True); f.addRow(self.visible)
        self.addbutton(col,"Apply placement",self.apply)
        self.addbutton(col,"Fit scene to view",lambda:self.plot.reset_camera())
        self.addbutton(col,"Export composition PNG",self.export)
        note=QLabel("Each layer retains its own lattice. Rotations are extrinsic Cartesian x, y, z, followed by translation. This is a visual overlay, not a relaxed interface model."); note.setWordWrap(True); col.addWidget(note)
        col.addStretch()
        self.plot=QtInteractor(self); layout.addWidget(self.plot.interactor,1)
        self.plot.set_background("#0a212a")
        self.list.currentRowChanged.connect(self.select)
        self.add_current()

    def addbutton(self,col,title,fn):
        b=QPushButton(title); col.addWidget(b); b.clicked.connect(lambda checked=False,f=fn:self.safe(f))

    def safe(self,fn):
        try:fn()
        except Exception as exc:QMessageBox.warning(self,"Phase composition",str(exc))

    def add(self,s,name):
        if not s.is_ordered: raise ValueError("Only ordered crystal layers are supported in this alpha.")
        if len(self.phases)>=12 or sum(len(p.structure) for p in self.phases)+len(s)>10000:
            raise ValueError("Combined scene is limited to 12 layers and 10,000 sites.")
        self.phases.append(Phase(name,s.copy()))
        self.list.addItem(f"{len(self.phases)} · {name}"); self.list.setCurrentRow(len(self.phases)-1)
        self.render(reset=True)

    def add_current(self):
        p=self.parentWidget()
        self.add(p.displayed(),p.name)

    def add_file(self):
        path,_=QFileDialog.getOpenFileName(self,"Import layer","","Structures (*.cif *.vasp *.poscar POSCAR CONTCAR);;All files (*)")
        if path:self.add(Structure.from_file(path),Path(path).name)

    def remove(self):
        i=self.list.currentRow()
        if i<0:return
        del self.phases[i]; self.list.takeItem(i); self.render(reset=True)

    def select(self,i):
        if 0<=i<len(self.phases):
            p=self.phases[i]
            for w,v in zip(self.controls,np.r_[p.angles,p.shift]):w.setValue(v)
            self.visible.setChecked(p.visible); self.opacity.setValue(p.opacity)

    def apply(self):
        i=self.list.currentRow()
        if not 0<=i<len(self.phases):return
        p=self.phases[i]; v=np.array([w.value() for w in self.controls])
        p.angles=v[:3]; p.shift=v[3:]; p.visible=self.visible.isChecked(); p.opacity=self.opacity.value(); self.render()

    def render(self,reset=False):
        camera=self.plot.camera_position if self.plot.renderer.actors and not reset else None
        self.plot.clear(); self.plot.set_background("#0a212a")
        layer_colors=["#a6bfdd","#f6b76d","#7dd3b5","#cb98d7","#e78d8a"]
        for i,p in enumerate(self.phases):
            if not p.visible:continue
            s=p.structure; coords=place_points(s.cart_coords,p.angles,p.shift)
            symbols=np.array([a.specie.symbol for a in s])
            for sym in sorted(set(symbols)):
                cloud=pv.PolyData(coords[symbols==sym])
                r=.28*float(Element(sym).atomic_radius or 1.)
                mesh=cloud.glyph(orient=False,scale=False,geom=pv.Sphere(radius=r,theta_resolution=14,phi_resolution=14))
                self.plot.add_mesh(mesh,color=COLORS.get(sym,"#80b9a0"),opacity=p.opacity,smooth_shading=True)
            a,b,c=s.lattice.matrix; segments=[]
            for u in (0,1):
                for v in (0,1):segments.extend([u*b+v*c,a+u*b+v*c,u*a+v*c,b+u*a+v*c,u*a+v*b,c+u*a+v*b])
            self.plot.add_mesh(pv.line_segments_from_points(place_points(segments,p.angles,p.shift)),
                               color=layer_colors[i%len(layer_colors)],line_width=2)
        self.plot.add_axes(color="white"); self.plot.reset_camera()
        if camera is not None:self.plot.camera_position=camera
        self.plot.render()

    def export(self):
        path,_=QFileDialog.getSaveFileName(self,"Export phase composition","composition.png","PNG (*.png)")
        if path:self.plot.screenshot(path,scale=3)

