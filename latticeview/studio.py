"""LatticeView's independent Field Studio and crystal-form tools."""
from pathlib import Path
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QVBoxLayout, QFormLayout, QWidget, QLabel, QPushButton,
    QComboBox, QDoubleSpinBox, QCheckBox, QFileDialog, QInputDialog, QMessageBox,
    QPlainTextEdit, QDialogButtonBox, QScrollArea
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .fields import load_npz,read_cube,read_vasp,example_field,make_isosurface
from .morphology import habit,plane_fit,face_angle,plane_normal
from .viewer import COLORS
from .stability import StableWindow

def text_report(parent, title, content, rows=None, header=None):
    d=QDialog(parent); d.setWindowTitle(title); d.resize(720,450)
    layout=QVBoxLayout(d)
    t=QPlainTextEdit(content); t.setReadOnly(True); layout.addWidget(t)
    if rows is not None:
        def save():
            path,_=QFileDialog.getSaveFileName(d,"Export data","data.csv","CSV (*.csv)")
            if path: np.savetxt(path,rows,delimiter=",",header=header or "",comments="")
        b=QPushButton("Export CSV"); b.clicked.connect(save); layout.addWidget(b)
    d.exec()

def crystal_mesh(plot, structure):
    if structure is None: return
    if not structure.is_ordered: raise ValueError("Crystal overlay currently requires fully occupied ordered sites.")
    from pymatgen.core import Element
    coords=np.array(structure.cart_coords)
    symbols=[s.specie.symbol for s in structure]
    for sym in sorted(set(symbols)):
        cloud=pv.PolyData(coords[np.array(symbols)==sym])
        r=.28*float(Element(sym).atomic_radius or 1.0)
        mesh=cloud.glyph(orient=False,scale=False,geom=pv.Sphere(radius=r,theta_resolution=18,phi_resolution=18))
        plot.add_mesh(mesh,color=COLORS.get(sym,"#80b9a0"),smooth_shading=True)

def load_dialog(parent,path=None):
    if not path:path,_=QFileDialog.getOpenFileName(parent,"Open scalar field","","Field datasets (*.npz *.xsf *.cube *.cub *.grd *.xplor *.led *.ked *.ped *.ted CHGCAR CHG LOCPOT ELFCAR PARCHG);;All files (*)")
    if not path: return None,None
    ext=Path(path).suffix.lower()
    if ext==".xsf":
        from .volume import read_xsf
        mode,ok=QInputDialog.getItem(parent,"XSF geometry","Grid boundaries",["Finite, retain endpoints","Periodic, verify and drop repeated endpoints"],0,False)
        if not ok:return None,None
        return read_xsf(path,mode.startswith("Periodic")),None
    if ext==".npz": return load_npz(path),None
    if ext in (".cube",".cub"):
        from .grid_formats import cube_atoms
        return read_cube(path),cube_atoms(path)
    if ext in (".grd",".xplor",".led",".ked",".ped",".ted"):
        from .grid_formats import read_grid
        return read_grid(path),None
    kind,ok=QInputDialog.getItem(parent,"VASP data","Select actual physical quantity (not inferred from filename)",
                                ["charge","potential","ELF"],0,False)
    if not ok:return None,None
    channel,ok=QInputDialog.getText(parent,"VASP channel","Parser channel (e.g. total, diff)",text="total")
    if not ok:return None,None
    return read_vasp(path,kind,channel.strip())

class FieldStudio(QDialog):
    def __init__(self,parent):
        super().__init__(parent)
        self.setWindowTitle("LatticeView · Field Studio"); self.resize(1220,780)
        self.field=None; self.secondary=None; self.structure=None
        layout=QHBoxLayout(self); inspector=QWidget()
        scroll=QScrollArea(); scroll.setMaximumWidth(344); scroll.setWidgetResizable(True); scroll.setWidget(inspector); layout.addWidget(scroll)
        col=QVBoxLayout(inspector)
        title=QLabel("<h2>Scalar fields</h2>"); col.addWidget(title)
        for label,fn in [
            ("Load dataset",self.load),("Open synthetic example",self.example),
            ("Load aligned secondary field",self.load_secondary),("Combine fields",self.combine),
            ("Scale values / declare unit",self.scale),("Periodic Laplacian",self.laplacian),
            ("Save field dataset",self.save)]:
            self.button(col,label,fn)
        self.info=QLabel("Open a scalar dataset to begin."); self.info.setWordWrap(True); col.addWidget(self.info)
        self.second_info=QLabel("Secondary: none"); self.second_info.setWordWrap(True); col.addWidget(self.second_info)
        form=QFormLayout(); col.addLayout(form)
        self.iso=QDoubleSpinBox(); self.iso.setDecimals(8); self.iso.setRange(-1e12,1e12); self.iso.setValue(.5)
        form.addRow("Isovalue",self.iso)
        self.signed=QCheckBox("Both ± levels"); form.addRow(self.signed); self.signed.setChecked(True)
        self.opacity=QDoubleSpinBox(); self.opacity.setRange(.05,1); self.opacity.setValue(.55); self.opacity.setSingleStep(.05); form.addRow("Opacity",self.opacity)
        self.color_field=QCheckBox("Color surface by secondary field"); form.addRow(self.color_field)
        self.show_atoms=QCheckBox("Show linked VASP crystal"); self.show_atoms.setChecked(True); form.addRow(self.show_atoms)
        self.button(col,"Render isosurfaces",self.render_scene)
        self.button(col,"Line profile",self.profile)
        self.button(col,"Planar map / CSV",self.slice_map)
        self.button(col,"Local grid maxima",self.peaks)
        self.button(col,"Export current image",self.export_image)
        col.addStretch()
        self.plot=QtInteractor(self); layout.addWidget(self.plot.interactor,1)
        self.plot.set_background("#0a212a")

    def button(self,layout,label,fn):
        b=QPushButton(label); b.clicked.connect(lambda checked=False,f=fn:self.safe(f)); layout.addWidget(b)
        return b

    def safe(self,fn):
        try:fn()
        except Exception as exc:QMessageBox.warning(self,"Field Studio",str(exc))

    def require(self):
        if self.field is None: raise ValueError("Load a field first.")
        return self.field

    def select(self,f,structure=None,reset_secondary=True):
        self.field=f; self.structure=structure
        if reset_secondary:
            self.secondary=None; self.second_info.setText("Secondary: none"); self.color_field.setChecked(False)
        self.refresh()
        signed = bool(f.values.min()<0<f.values.max())
        self.iso.setValue(float(min(abs(f.values.min()),abs(f.values.max()))*.35 if signed else (f.values.min()+f.values.max())/2))
        self.signed.setChecked(signed)
        self.render_scene(reset=True)

    def refresh(self):
        f=self.require()
        self.info.setText(f"{f.name}\n{f.values.shape[0]} × {f.values.shape[1]} × {f.values.shape[2]} samples\n"
                          f"{'Periodic' if f.periodic else 'Finite'} grid · {f.unit}\n"
                          f"Range: {f.values.min():.6g} to {f.values.max():.6g}")

    def load(self):
        field,structure=load_dialog(self)
        if field is not None:self.select(field,structure)

    def example(self): self.select(example_field())

    def load_secondary(self):
        f=self.require(); secondary,_=load_dialog(self)
        if secondary is None:return
        if not f.compatible(secondary):raise ValueError("Secondary grid must exactly match the primary grid geometry.")
        self.secondary=secondary
        self.second_info.setText(f"Secondary: {secondary.name} [{secondary.unit}]")

    def combine(self):
        f=self.require()
        if self.secondary is None:raise ValueError("Load an aligned secondary field first.")
        op,ok=QInputDialog.getItem(self,"Field arithmetic","Primary operation secondary",["add","subtract","multiply","divide"],0,False)
        if ok:self.select(f.combine(self.secondary,op),self.structure,False)

    def scale(self):
        f=self.require()
        scale,ok=QInputDialog.getDouble(self,"Unit / scale","Multiply all values by",1.0,-1e12,1e12,8)
        if not ok:return
        unit,ok=QInputDialog.getText(self,"Declare resulting units","Unit (check the physical quantity and scale)",text=f.unit)
        if ok:self.select(f.derived(f.values*scale,f.name+" (scaled)",unit.strip() or "unspecified"),self.structure,False)

    def laplacian(self):
        f=self.require(); self.select(f.periodic_laplacian(),self.structure,False)

    def save(self):
        f=self.require(); path,_=QFileDialog.getSaveFileName(self,"Save field","field.npz","LatticeView scalar grid (*.npz)")
        if path:f.save(path if path.lower().endswith(".npz") else path+".npz")

    def render_scene(self,reset=False):
        f=self.require(); self.refresh()
        if self.color_field.isChecked() and self.secondary is None:raise ValueError("Load a secondary field first.")
        camera=self.plot.camera_position if self.plot.renderer.actors and not reset else None
        self.plot.clear(); self.plot.set_background("#0a212a")
        candidates=[abs(self.iso.value()),-abs(self.iso.value())] if self.signed.isChecked() else [self.iso.value()]
        count=0
        for level in dict.fromkeys(candidates):
            if not f.values.min()<level<f.values.max():continue
            mesh=pv.wrap(make_isosurface(f,level))
            if not mesh.n_points:continue
            if self.color_field.isChecked():
                mesh["Secondary"]=self.secondary.sample_xyz(mesh.points)
                lo,hi=float(self.secondary.values.min()),float(self.secondary.values.max())
                if lo==hi:lo,hi=lo-1e-9,hi+1e-9
                self.plot.add_mesh(mesh,scalars="Secondary",cmap="viridis",clim=(lo,hi),
                                   scalar_bar_args={"title":self.secondary.unit},opacity=self.opacity.value())
            else:
                self.plot.add_mesh(mesh,color="#ee9a3e" if level>=0 else "#5f9ee9",opacity=self.opacity.value(),smooth_shading=True)
            count+=1
        if self.show_atoms.isChecked(): crystal_mesh(self.plot,self.structure)
        corners=np.array([f.xyz(v) for v in ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1))])
        pairs=[(i,j) for i in range(8) for j in range(i+1,8) if np.count_nonzero(np.abs((corners[i]-corners[j])@np.linalg.inv(f.span))>1e-8)==1]
        self.plot.add_mesh(pv.line_segments_from_points(np.array([corners[k] for p in pairs for k in p])),color="#acbac9",line_width=1)
        self.plot.add_axes(color="white"); self.plot.reset_camera()
        if camera is not None:self.plot.camera_position=camera
        self.plot.render()
        if not count:self.info.setText(self.info.text()+"\nNo surface at selected level; choose an interior value.")

    def profile(self):
        f=self.require()
        t,ok=QInputDialog.getText(self,"Line profile","Fractional endpoints and point count: ax ay az bx by bz N",text="0 0 0 1 1 1 201")
        if not ok:return
        parts=t.split()
        if len(parts)!=7: raise ValueError("Enter six coordinates and an integer sample count.")
        vals=list(map(float,parts[:6])); x,y=f.profile(vals[:3],vals[3:],int(parts[6]))
        self.graph("Field line profile",lambda ax:ax.plot(x,y,color="#247a91"),
                   np.column_stack((x,y)),f"distance_A,value [{f.unit}]",("Distance (Å)",f.unit))

    def graph(self,title,draw,rows,header,labels):
        d=QDialog(self); d.setWindowTitle(title); d.resize(830,620)
        layout=QVBoxLayout(d); fig=Figure(tight_layout=True); ax=fig.add_subplot(111)
        draw(ax); ax.set(xlabel=labels[0],ylabel=labels[1]); layout.addWidget(FigureCanvasQTAgg(fig))
        def save():
            path,_=QFileDialog.getSaveFileName(d,"Export numeric data","field.csv","CSV (*.csv)")
            if path:np.savetxt(path,rows,delimiter=",",header=header,comments="")
        b=QPushButton("Export CSV"); b.clicked.connect(save); layout.addWidget(b)
        def image():
            path,_=QFileDialog.getSaveFileName(d,"Export map / plot","field.png","PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
            if path:fig.savefig(path,dpi=600,bbox_inches="tight")
        b=QPushButton("Export figure"); b.clicked.connect(image); layout.addWidget(b); d.exec()

    def slice_map(self):
        f=self.require()
        t,ok=QInputDialog.getText(self,"Planar map","Fractional origin; displacement u; displacement v; resolution",text="0 0 0.5; 1 0 0; 0 1 0; 201")
        if not ok:return
        groups=t.split(";")
        if len(groups)!=4:raise ValueError("Use origin; u; v; resolution.")
        o,u,v=[list(map(float,p.split())) for p in groups[:3]]
        xyz,data=f.slice(o,u,v,int(groups[3]))
        ur=np.asarray(u)@f.span; vr=np.asarray(v)@f.span; e1=ur/np.linalg.norm(ur); e2=vr-(vr@e1)*e1; e2/=np.linalg.norm(e2)
        points=xyz-xyz[0,0]; x=points@e1; y=points@e2
        def draw(ax):
            image=ax.pcolormesh(x,y,data,shading="auto",cmap="viridis"); ax.set_aspect("equal")
            ax.figure.colorbar(image,ax=ax,label=f.unit)
        self.graph("Planar scalar map",draw,np.column_stack((xyz.reshape(-1,3),data.ravel())),f"x_A,y_A,z_A,value [{f.unit}]",("In-plane x (Å)","In-plane y (Å)"))

    def peaks(self):
        f=self.require(); n,ok=QInputDialog.getInt(self,"Local maxima","Number of grid nodes",50,1,1000)
        if not ok:return
        rows=f.peaks(n)
        content="Sampled local maxima, not refined critical points. Flat plateaus may yield multiple nodes.\n\n"+"x (Å) | y (Å) | z (Å) | "+f.unit+"\n"
        content+="\n".join(" | ".join(f"{v:.7g}" for v in row) for row in rows)
        text_report(self,"Grid maxima",content,rows,"x_A,y_A,z_A,value")

    def export_image(self):
        path,_=QFileDialog.getSaveFileName(self,"Export visible field","field.png","PNG (*.png)")
        if path:self.plot.screenshot(path,scale=3)

class StudioWindow(StableWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LatticeView 1.1.0 alpha — Crystallography Studio")
        from PySide6.QtGui import QAction
        menu=self.menuBar().addMenu("Field Studio")
        a=QAction("Open field workspace",self); a.triggered.connect(self.open_studio); menu.addAction(a)
        menu=self.menuBar().addMenu("Crystal geometry")
        for label,fn in [
            ("Crystal habit from indexed faces",self.crystal_habit),
            ("Crystal habit from symmetry families",self.family_habit),
            ("Best-fit plane",self.best_plane),
            ("Interfacial angle",self.interfacial_angle),
            ("View along plane normal",self.normal_view),
            ("Niggli-reduced cell",self.niggli),
            ("Site vector overlay",self.site_vector),
            ("Create crystal from sites",self.create_crystal),
            ("Edit lattice parameters",self.edit_lattice),
            ("Append atomic site",self.add_site),
            ("Equivalent symmetry operations",self.symmetry_operations),
            ("Compose independent phases",self.phase_studio)]:
            a=QAction(label,self); a.triggered.connect(lambda checked=False,f=fn:self.safe(f)); menu.addAction(a)

    def open_studio(self):
        # Modal window retains the original structure workspace unchanged.
        from .field_lab import FieldLab
        d=FieldLab(self)
        try:d.exec()
        finally:d.plot.close(); d.deleteLater()

    def family_habit(self):
        from .morphology import expand_faces
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        if not self.periodic: raise ValueError("Open a periodic crystal first.")
        t,ok=QInputDialog.getMultiLineText(self,"Face families","One seed per family, h k l distance (Å). Symmetry of the input cell, tolerance 0.001 Å. Include both polar ends if inequivalent.","1 0 0 2\n0 0 1 3\n0 0 -1 3")
        if not ok:return
        s=self.base
        seeds=[list(map(float,r.split())) for r in t.splitlines() if r.strip()]
        rotations=[op.rotation_matrix for op in SpacegroupAnalyzer(s,symprec=.001).get_point_group_operations(cartesian=False)]
        faces=expand_faces(s.lattice.matrix,seeds,rotations)
        t,ok=QInputDialog.getMultiLineText(self,"Review the expanded input-cell faces","Edit signed planes and distances before rendering.","\n".join(" ".join(map(str,r)) for r in faces))
        if ok:self.show_habit(s,[list(map(float,r.split())) for r in t.splitlines() if r.strip()])

    def crystal_habit(self):
        t,ok=QInputDialog.getMultiLineText(self,"Crystal habit","Each signed face: h k l perpendicular distance (Å). Opposite faces must be specified explicitly.",
                                         "1 0 0 2\n-1 0 0 2\n0 1 0 2\n0 -1 0 2\n0 0 1 2\n0 0 -1 2")
        if not ok:return
        faces=[list(map(float,row.split())) for row in t.splitlines() if row.strip()]
        self.show_habit(self.base,faces)

    def show_habit(self,s,faces):
        v,tri,volume,area=habit(s.lattice.matrix,faces)
        d=QDialog(self); d.setWindowTitle("Crystal habit"); d.resize(850,680)
        layout=QVBoxLayout(d); plot=QtInteractor(d); layout.addWidget(plot.interactor)
        mesh=pv.PolyData(v,np.column_stack((np.full(len(tri),3),tri)).ravel())
        plot.set_background("#0a212a")
        plot.add_mesh(mesh,color="#66c2b4",opacity=.66,show_edges=False)
        plot.add_axes(color="white"); plot.reset_camera()
        label=QLabel(f"Volume: {volume:.6g} Å³   ·   Surface area: {area:.6g} Å²   ·   Explicit face offsets, no equilibrium energies assumed.")
        label.setWordWrap(True); layout.addWidget(label)
        def save():
            p,_=QFileDialog.getSaveFileName(d,"Export habit","habit.stl","STL (*.stl);;OBJ (*.obj)")
            if p:mesh.save(p)
        b=QPushButton("Export shape as a mesh"); b.clicked.connect(save); layout.addWidget(b)
        b=QPushButton("Show around the model"); layout.addWidget(b)
        def keep():
            self.habit=[list(map(float,r)) for r in faces]
            self.draw(); d.accept()
        b.clicked.connect(keep)
        try:d.exec()
        finally:plot.close()

    def best_plane(self):
        t=self.ask("Best-fit plane","Displayed zero-based site indices (as shown, no minimum-image unwrapping)","0 1 2")
        if t is None:return
        s=self.displayed(); indices=list(map(int,t.split()))
        if any(i<0 or i>=len(s) for i in indices):raise ValueError("Site index out of range.")
        p=s.cart_coords[indices]; center,n,rms=plane_fit(p)
        r=max(np.linalg.norm(p-center,axis=1)) * 2
        self.plot.remove_actor("fit_plane")
        self.plot.add_mesh(pv.Plane(center=center,direction=n,i_size=r,j_size=r),color="#61c1b8",opacity=.35,name="fit_plane")
        self.plot.render()
        QMessageBox.information(self,"Least-squares plane",f"Cartesian normal: {n}\nRMS perpendicular distance: {rms:.6g} Å\nOverlay is temporary until the next scene redraw.")

    def interfacial_angle(self):
        t=self.ask("Interfacial angle","Two signed sets of plane indices: h k l; h k l","1 0 0; 0 0 1")
        if t is None:return
        a,b=[list(map(int,x.split())) for x in t.split(";")]
        result=face_angle(self.base.lattice.matrix,a,b)
        QMessageBox.information(self,"Angle between outward normals",f"{result:.6f}°")

    def normal_view(self):
        t=self.ask("View normal","Plane indices h k l (input cell)","0 0 1")
        if t is None:return
        n=plane_normal(self.base.lattice.matrix,list(map(int,t.split())))
        up=np.eye(3)[np.argmin(abs(n))]
        self.plot.view_vector(n,viewup=up); self.plot.render()

    def niggli(self):
        s=self.base.get_reduced_structure(reduction_algo="niggli")
        self.commit(s)

    def site_vector(self):
        t=self.ask("Vector overlay","Displayed site index and Cartesian components vx vy vz (visual length in Å)","0 0 0 1")
        if t is None:return
        i,*v=t.split(); i=int(i); v=np.array(list(map(float,v)))
        s=self.displayed()
        if i<0 or i>=len(s) or v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)==0:
            raise ValueError("Enter a valid site index and nonzero finite vector.")
        self.plot.remove_actor("site_vector")
        self.plot.add_mesh(pv.Arrow(start=s[i].coords,direction=v,scale=np.linalg.norm(v)),
                           color="#f9c66e",name="site_vector")
        self.plot.render(); self.statusBar().showMessage("Temporary Cartesian vector; no symmetry or magnetic transformation applied.")

    def phase_studio(self):
        from .phase_studio import PhaseStudio
        d=PhaseStudio(self)
        try:d.exec()
        finally:d.plot.close(); d.deleteLater()

    def create_crystal(self):
        from pymatgen.core import Lattice,Structure,Element
        t,ok=QInputDialog.getMultiLineText(self,"Create crystal","First line: a b c alpha beta gamma. Second line: space group symbol or number (P1 for explicit coordinates). Remaining rows: element fractional x y z.",
                                         "3.112 3.112 4.982 90 90 120\nP 1\nAl 0.333333333 0.666666667 0\nAl 0.666666667 0.333333333 0.5\nN 0.333333333 0.666666667 0.382\nN 0.666666667 0.333333333 0.882")
        if not ok:return
        rows=[r.strip() for r in t.splitlines() if r.strip()]
        if len(rows)<3:raise ValueError("Enter lattice, space group, and at least one site.")
        a,b,c,al,be,ga=map(float,rows[0].split())
        if not all(np.isfinite([a,b,c,al,be,ga])) or min(a,b,c)<=0 or not all(0<x<180 for x in (al,be,ga)):
            raise ValueError("Invalid lattice parameters.")
        lat=Lattice.from_parameters(a,b,c,al,be,ga)
        if not np.isfinite(lat.matrix).all() or lat.volume<1e-8:raise ValueError("Degenerate lattice.")
        species=[]; coordinates=[]
        for row in rows[2:]:
            sym,x,y,z=row.split(); species.append(Element(sym)); coordinates.append([float(x),float(y),float(z)])
        if len(species)>1000 or not np.isfinite(coordinates).all():raise ValueError("Require finite coordinates and at most 1000 input sites.")
        sg=rows[1]
        if sg.replace(" ","").upper() in ("P1","1"):
            structure=Structure(lat,species,coordinates,to_unit_cell=True)
        else:
            sg=int(sg) if sg.isdecimal() else sg
            structure=Structure.from_spacegroup(sg,lat,species,coordinates)
        # Reject overlapping sites rather than silently changing stoichiometry.
        if len(structure)>10000:raise ValueError("Expanded cell exceeds 10,000 sites.")
        if len(structure)>1:
            _,_,_,dist=structure.get_neighbor_list(.01)
            if len(dist):raise ValueError("Expanded sites overlap; reduce the asymmetric unit or check coordinates.")
        self.commit(structure); self.name="Created crystal"; self.draw()

    def edit_lattice(self):
        from pymatgen.core import Lattice,Structure
        s=self.base
        t=self.ask("Edit lattice","a b c (Å), alpha beta gamma (°); fractional coordinates are preserved"," ".join(str(x) for x in (*s.lattice.abc,*s.lattice.angles)))
        if t is None:return
        a,b,c,al,be,ga=map(float,t.split())
        if not all(np.isfinite([a,b,c,al,be,ga])) or min(a,b,c)<=0 or not all(0<x<180 for x in (al,be,ga)):raise ValueError("Invalid lattice parameters.")
        lat=Lattice.from_parameters(a,b,c,al,be,ga)
        if not np.isfinite(lat.matrix).all() or lat.volume<1e-8:raise ValueError("Degenerate lattice.")
        self.commit(Structure(lat,s.species,s.frac_coords,site_properties=s.site_properties))

    def add_site(self):
        from pymatgen.core import Element
        t=self.ask("Append site","Element and three fractional coordinates in the input cell","N 0 0 0")
        if t is None:return
        sym,*coord=t.split(); values=np.array(list(map(float,coord)))
        if values.shape!=(3,) or not np.isfinite(values).all():raise ValueError("Three finite fractional coordinates required.")
        s=self.base.copy()
        s.append(Element(sym),values%1,validate_proximity=True); self.commit(s)

    def symmetry_operations(self):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        analyzer=SpacegroupAnalyzer(self.base,symprec=.01)
        ops=analyzer.get_symmetry_operations(cartesian=False)
        text_report(self,"Equivalent positions and operations",f"Space group {analyzer.get_space_group_symbol()} ({analyzer.get_space_group_number()})\nFractional operations; tolerance 0.01 Å\n\n"+"\n".join(f"{i+1}: {op.as_xyz_str()}" for i,op in enumerate(ops)))
