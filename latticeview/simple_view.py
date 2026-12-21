"""Shortcuts to the existing editors and to the compact default viewport."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pyvista as pv
from PySide6.QtWidgets import (QApplication,QDialog,QVBoxLayout,QHBoxLayout,QLabel,QSpinBox,
    QDoubleSpinBox,QComboBox,QPushButton,QFormLayout,QFileDialog,QMessageBox,QPlainTextEdit,
    QDialogButtonBox,QTabWidget,QWidget,QCheckBox,QToolButton,QMenu,QInputDialog)
from PySide6.QtCore import Qt,QTimer,QSignalBlocker
from PySide6.QtGui import QActionGroup
from .site_science import PolyRule
from .site_io import STYLE
from . import project,map_actions
from .inspect_tools import summary
from .file_formats import is_structure

STYLES=["Ball and stick","Space filling","Displacement ellipsoids","Polyhedra","Wireframe","Sticks"]
GRID_TYPES={".lvfields",".xsf",".cube",".cub",".npz",".grd",".xplor",".led",".ked",".ped",".ted"}
VASP={"CHGCAR","ELFCAR","LOCPOT","PARCHG","CHG"}

class SimpleView:
    def init_simple(self):
        self.project_path=None
        self.redo_stack=[]
        self.events=[]
        self.children_open=[]
        self.model_visible=True
        self.dots=False
        self.aa=False
        self.spin_timer=QTimer(self)
        self.spin_timer.timeout.connect(lambda:self.rotate(float(self.pref.value("spin_step",1))))
        self.mode.addItems(STYLES[3:])
    def simple_menus(self,cmd,group,file,build,view,spaces,analyze,help_):
        cmd(file,"New window",self.new_window,"Ctrl+Shift+N")
        cmd(file,"Save project",self.quick_save,"Ctrl+S",terms="lvproj",key="save")
        cmd(file,"Save project as…",self.save_project,"Ctrl+Shift+S")
        cmd(file,"Export SVG…",self.vector_export,terms="vector drawing wireframe")
        cmd(file,"Save output text…",self.save_output)

        self.style_menu=spaces.addMenu("Drawing style")
        self.styles=[]
        exclusive=QActionGroup(self)
        for i,name in enumerate(STYLES):
            a=cmd(self.style_menu,name,lambda j=i:self.apply_style(j),periodic=i in (2,3),terms="representation style structural model")
            a.setCheckable(True)
            exclusive.addAction(a)
            self.styles.append(a)
        cmd(spaces,"Show structure",lambda:self.flag("model_visible"),key="show").setCheckable(True)
        cmd(spaces,"Dot surfaces",lambda:self.flag("dots"),key="dots").setCheckable(True)
        cmd(spaces,"Properties…",self.model_properties,"Ctrl+Shift+P",terms="atoms bonds polyhedra settings general sections",key="props")
        cmd(spaces,"Drawing boundaries…",self.boundaries,"Ctrl+Shift+B",True,"fractional range clipping cutoff planes")
        cmd(spaces,"Orientation…",self.orientation,"Ctrl+Shift+O",True,"view direction uvw hkl")
        spaces.addSeparator()
        cmd(build,"Undo structure edit",self.undo,"Ctrl+Z",key="undo")
        cmd(build,"Redo structure edit",self.redo,"Ctrl+Shift+Z",key="redo")
        group(build,"Edit data",[("Phases…",self.phase_studio),("Unit cell…",self.edit_lattice),("Structure parameters…",self.edit_sites),("Crystal shape…",self.crystal_habit)])
        self.tools["edit"]=next(a for path,a,terms in self.commands if a.text()=="Structure parameters…")
        self.tools["edit"].setShortcut("Ctrl+I")
        cmd(build,"Volumetric data…",self.open_studio)
        cmd(build,"Lattice planes…",self.miller,"Ctrl+M",True,"Miller plane d-spacing",key="plane")
        cmd(build,"Hide plane",self.hide_plane,periodic=True)
        cmd(build,"Preferences…",self.preferences)
        cmd(view,"Zoom in",lambda:self.zoom(1.2),"Ctrl++")
        cmd(view,"Zoom out",lambda:self.zoom(1/1.2),"Ctrl+-")
        cmd(view,"Smooth edges",lambda:self.flag("aa"),terms="antialiasing",key="aa").setCheckable(True)
        cmd(view,"Parallel projection",lambda:self.project_as(True),"P",terms="orthographic",key="projection").setCheckable(True)
        cmd(view,"Perspective",lambda:self.project_as(False),key="perspective").setCheckable(True)
        cmd(view,"Auto rotate",self.spin,key="spin").setCheckable(True)
        group(view,"Adjust camera",[(t,lambda j=i:self.rotate(j)) for t,i in (("Left 15°",-15),("Right 15°",15))]+
              [(t,lambda j=i:self.pan(j)) for t,i in (("Pan left",(-1,0)),("Pan right",(1,0)),("Pan up",(0,1)),("Pan down",(0,-1)))],False)
        group(view,"Reciprocal axes",[(a+"*",lambda j=i:self.reciprocal_axis(j)) for i,a in enumerate("abc")])
        cmd(view,"Output and summary…",self.output_text,terms="log report")
        cmd(view,"Clear output",lambda:self.events.clear())
        analyze=analyze.addMenu("Crystal and density calculations")
        cmd(analyze,"Site potentials and Madelung energy…",lambda:map_actions.madelung(self),periodic=True,terms="electrostatics ewald")
        cmd(analyze,"Structure factors…",lambda:map_actions.model(self,"Structure factors"),periodic=True)
        cmd(analyze,"Fourier synthesis from CSV…",lambda:map_actions.fourier(self),periodic=True)
        group(analyze,"Model densities",[(title,lambda b=beam:map_actions.model(self,"Model density",b)) for title,beam in [("Electron density…","X-ray"),("Nuclear density…","Neutron")]])
        sub=analyze.addMenu("Patterson maps")
        for name,beam in [("Model electrons…","X-ray"),("Model nuclei…","Neutron")]:
            cmd(sub,name,lambda b=beam:map_actions.model(self,"Patterson",b),periodic=True)
        cmd(sub,"From a grid…",lambda:self.fields(action="patterson"))
        sub=analyze.addMenu("Volume tools")
        for text,fn in [("2D section","section_plot"),("Line profile","profile"),("Peak search","find_peaks"),("Voronoi integration","integrate_sites"),("Cell integral","summary"),("Density conversion","energies"),("Laplacian","laplacian"),("Grid structure factors","factors")]:
            cmd(sub,text+"…",lambda key=fn:self.fields(action=key))
        cmd(help_,"User manual",self.manual,terms="documentation shortcuts")
    def manual(self):
        self.text_window("LatticeView guide",(Path(__file__).resolve().parents[1]/"README.txt").read_text(encoding="utf-8"))
    def apply_style(self,i):
        self.model_visible=True
        if self.mode.currentIndex()==i:self.draw()
        else:self.mode.setCurrentIndex(i)
    def lookup(self):
        from PySide6.QtWidgets import QListWidget,QLineEdit
        folder=QFileDialog.getExistingDirectory(self,"Choose a folder with structures")
        if not folder:return
        files=sorted([p for p in Path(folder).iterdir() if p.is_file() and (p.suffix.lower()==".lvproj" or is_structure(p))],key=lambda p:p.name.lower())
        if not files:
            QMessageBox.information(self,"Find structures","No supported structure files in this folder.")
            return
        d=QDialog(self)
        d.setWindowTitle("Local structures")
        d.resize(500,425)
        layout=QVBoxLayout(d)
        query=QLineEdit()
        query.setPlaceholderText("Filter by file name…")
        layout.addWidget(query)
        results=QListWidget()
        layout.addWidget(results)
        def update(text):
            results.clear()
            results.addItems([p.name for p in files if text.lower() in p.name.lower()])
            results.setCurrentRow(0)
        query.textChanged.connect(update)
        results.itemActivated.connect(d.accept)
        query.returnPressed.connect(d.accept)
        b=QPushButton("Open")
        b.clicked.connect(d.accept)
        layout.addWidget(b)
        update("")
        if d.exec() and results.currentItem():self.open_path(Path(folder)/results.currentItem().text())
        d.deleteLater()
    def flag(self,key):
        setattr(self,key,not getattr(self,key))
        self.draw()
    def sync_simple(self):
        for key,state in (("show",self.model_visible),("dots",self.dots),("perspective",not self.parallel),("aa",self.aa)):
            self.tools[key].setChecked(state)
        self.styles[self.mode.currentIndex()].setChecked(True)
        self.tools["measure"].setEnabled(self.model_visible)
        self.tools["redo"].setEnabled(bool(self.redo_stack))
        self.style_btn.setText(self.mode.currentText() if self.model_visible else "Hidden")
        for i in (2,3):self.mode.model().item(i).setEnabled(self.periodic)
    def new_window(self):
        w=type(self)()
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.children_open.append(w)
        w.destroyed.connect(lambda:self.children_open.remove(w) if w in self.children_open else None)
        w.show()
    def checkpoint(self):
        super().checkpoint()
        self.redo_stack.clear()
    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.base.copy())
            self.selected=None
            super().undo()
    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.base.copy())
            self.base=self.redo_stack.pop()
            self.selected=None
            self.draw()
    def quick_save(self):
        if self.project_path is None:return self.save_project()
        project.save(self.project_path,self.base,self.settings())
        self.statusBar().showMessage("Saved "+self.project_path.name,4500)
    def save_project(self):
        path,_=QFileDialog.getSaveFileName(self,"Save project",str(self.project_path or "crystal.lvproj"),"LatticeView (*.lvproj)")
        if not path:return
        target=Path(path if path.lower().endswith(".lvproj") else path+".lvproj")
        if str(target)!=path and target.exists() and QMessageBox.question(self,"Replace file",f"Replace {target.name}?")!=QMessageBox.StandardButton.Yes:return
        project.save(target,self.base,self.settings())
        self.project_path=target
        self.statusBar().showMessage("Saved "+target.name,4500)
    def vector_export(self):
        wire=self.mode.currentIndex()==4
        title="Vector SVG · nodes, bonds and cell" if wire else "SVG with raster shading · choose Wireframe for editable lines"
        path,_=QFileDialog.getSaveFileName(self,title,"structure.svg","SVG (*.svg)")
        if not path:return
        dest=Path(path if path.lower().endswith(".svg") else path+".svg")
        if str(dest)!=path and dest.exists() and QMessageBox.question(self,"Replace file",f"Replace {dest.name}?")!=QMessageBox.StandardButton.Yes:return
        if wire:
            from .wire_svg import drawing
            dest.write_bytes(drawing(self.plot,self.bg))
            return
        from vtkmodules.vtkIOExportGL2PS import vtkGL2PSExporter
        with TemporaryDirectory() as tmp:
            export=vtkGL2PSExporter()
            export.SetRenderWindow(self.plot.render_window)
            export.SetFilePrefix(str(Path(tmp)/"model"))
            export.SetFileFormatToSVG()
            export.CompressOff()
            export.Write3DPropsAsRasterImageOff()
            export.SetSortToSimple()
            with self.plain_canvas():
                self.plot.render()
                export.Write()
            svg=(Path(tmp)/"model.svg").read_bytes()
            if b"<svg" not in svg or len(svg)<500:raise ValueError("Renderer did not produce an SVG. Use PNG export.")
            dest.write_bytes(svg)
    def log_event(self,text):
        self.events.append(text)
        self.events=self.events[-1000:]
    def log_text(self):
        return self.name+"\n"+"\n".join(k+"   "+v for k,v in summary(self.base,self.group))+"\n\n"+"\n".join(self.events)
    def text_window(self,title,text):
        d=QDialog(self)
        d.setWindowTitle(title)
        d.resize(720,560)
        layout=QVBoxLayout(d)
        body=QPlainTextEdit(text)
        body.setReadOnly(True)
        layout.addWidget(body)
        d.exec()
        d.deleteLater()
    def output_text(self):self.text_window("Output and summary",self.log_text())
    def save_output(self):
        path,_=QFileDialog.getSaveFileName(self,"Save output","summary.txt","Text (*.txt)")
        if path:Path(path).write_text(self.log_text(),encoding="utf-8")
    def zoom(self,n):
        self.plot.camera.zoom(n)
        self.plot.render()
    def pan(self,delta):
        c=self.plot.camera
        up=np.array(c.up)
        right=np.cross(c.direction,up)
        offset=(delta[0]*right+delta[1]*up)*c.distance*.04
        c.position=tuple(np.asarray(c.position)+offset)
        c.focal_point=tuple(np.asarray(c.focal_point)+offset)
        self.plot.render()
    def rotate(self,amount):
        self.plot.camera.Azimuth(amount)
        self.plot.render()
    def spin(self):
        if self.spin_timer.isActive():self.spin_timer.stop()
        else:self.spin_timer.start(int(self.pref.value("spin_ms",40)))
        self.tools["spin"].setChecked(self.spin_timer.isActive())
    def project_as(self,state):
        self.parallel=state
        self.draw()
    def point_view(self,q,recip,upward=None):
        A=self.base.lattice.matrix
        v=np.array(q)@(np.linalg.inv(A).T if recip else A)
        if np.linalg.norm(v)<1e-12:raise ValueError("Choose a nonzero direction.")
        v/=np.linalg.norm(v)
        up=next(a for a in A[::-1] if np.linalg.norm(np.cross(a/np.linalg.norm(a),v))>.0001)
        if upward is not None and any(upward):
            wanted=np.array(upward)@(A if recip else np.linalg.inv(A).T)
            if np.linalg.norm(np.cross(wanted/np.linalg.norm(wanted),v))<1e-4:raise ValueError("The upward direction must differ from the viewing direction.")
            up=wanted
        self.plot.view_vector(v,viewup=up-(up@v)*v)
        self.plot.render()
    def reciprocal_axis(self,i):self.point_view(np.eye(3)[i],True)
    def orientation(self):
        d=QDialog(self)
        d.setWindowTitle("Orientation · input cell")
        f=QFormLayout(d)
        which=QComboBox()
        which.addItems(["Direction [u v w]","Plane normal (h k l)"])
        f.addRow("Look along",which)
        row=QHBoxLayout()
        vals=[]
        for n in [0,0,1]:
            spin=QSpinBox()
            spin.setRange(-999,999)
            spin.setValue(n)
            vals.append(spin)
            row.addWidget(spin)
        f.addRow("Indices",row)
        row=QHBoxLayout()
        ups=[]
        for n in range(3):
            spin=QSpinBox()
            spin.setRange(-999,999)
            ups.append(spin)
            row.addWidget(spin)
        name=QLabel("Up (h k l), 0 0 0 for automatic")
        which.currentIndexChanged.connect(lambda i:name.setText("Up [u v w], 0 0 0 for automatic" if i else "Up (h k l), 0 0 0 for automatic"))
        f.addRow(name,row)
        f.addRow("Current orientation matrix",QLabel("\n".join("   ".join(f"{x:8.5f}" for x in r) for r in self.rotation_matrix())))
        if accept(d,f):self.point_view([s.value() for s in vals],which.currentIndex(),[s.value() for s in ups])
    def boundaries(self):
        from .scene_composer import SceneComposer
        d=SceneComposer(self)
        d.setWindowTitle("Drawing boundaries · save as a scene to keep changes")
        d.bound_controls[0][0].setFocus()
        try:d.exec()
        finally:d.plot.close();d.deleteLater()
    def fields(self,action=None,grid=None,tab=0,structure=None,path=None):
        from .field_lab import FieldLab
        from .studio import load_dialog
        d=FieldLab(self)
        try:
            if grid is not None:d.select(grid,structure)
            elif action or path:
                if path and str(path).lower().endswith(".lvfields"):
                    from .volume import load_collection
                    items,i=load_collection(path)
                    d.add([(f,None) for f in items])
                    d.primary.setCurrentIndex(i)
                else:
                    f,s=load_dialog(d,path)
                    if f is None:return
                    d.select(f,s)
            d.tabs.setCurrentIndex(tab if tab else (2 if action else 0))
            if action:QTimer.singleShot(0,d,lambda:d.safe(lambda:map_actions.field_action(d,action)))
            d.exec()
        finally:d.plot.close();d.deleteLater()
    def preferences(self):
        d=QDialog(self)
        d.setWindowTitle("Preferences")
        form=QFormLayout(d)
        side=QCheckBox("Show the display panel")
        side.setChecked(not self.panel.isHidden())
        form.addRow(side)
        recent=QCheckBox("Remember recently opened files")
        recent.setChecked(self.pref.value("keep_recent",True,type=bool))
        form.addRow(recent)
        parallel=QCheckBox("Start in parallel projection")
        parallel.setChecked(self.pref.value("parallel",False,type=bool))
        form.addRow(parallel)
        step=QDoubleSpinBox()
        step.setRange(.1,45)
        step.setValue(float(self.pref.value("spin_step",1)))
        form.addRow("Auto rotate step (°)",step)
        pause=QSpinBox()
        pause.setRange(10,2000)
        pause.setValue(int(self.pref.value("spin_ms",40)))
        form.addRow("Auto rotate interval (ms)",pause)
        if accept(d,form):
            self.pref.setValue("spin_step",step.value())
            self.pref.setValue("spin_ms",pause.value())
            self.set_panel(side.isChecked())
            self.pref.setValue("keep_recent",recent.isChecked())
            self.pref.setValue("parallel",parallel.isChecked())
            if not recent.isChecked():self.pref.remove("recent")
    def model_properties(self):
        from .property_dialog import show_properties
        return show_properties(self)
    def open_display(self):
        self.set_panel(True)
        self.tabs.setCurrentIndex(0)
        if self.details.isHidden():self.toggle_more()

def accept(d,form):
    box=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    box.accepted.connect(d.accept)
    box.rejected.connect(d.reject)
    form.addRow(box)
    return d.exec()
