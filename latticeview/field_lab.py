"""Field Studio 1.4. The field collection is separate from crystal documents."""
from pathlib import Path
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QLabel,QWidget,QHBoxLayout,QVBoxLayout,QFormLayout,
    QComboBox,QCheckBox,QDoubleSpinBox,QLineEdit,QSpinBox,QTabWidget,QScrollArea,
    QFileDialog,QInputDialog,QMessageBox)
from .studio import FieldStudio, text_report, crystal_mesh
from .fields import make_isosurface
from . import volume as vol

def color_limits(z,palette):
    low,high=float(np.nanmin(z)),float(np.nanmax(z))
    if palette in ("RdBu_r","coolwarm") and low<0<high:
        extent=max(-low,high)
        return -extent,extent
    if low==high:
        eps=max(abs(low)*.01,1e-9)
        return low-eps,high+eps
    return low,high

def polyhedron_integrals(f,s,w):
    from .bonding import automatic_polyhedra,automatic_rules,build_scene,coordination_centers
    from .site_io import site_identity,species_map
    from .site_science import convex_coordination,symbol_weights
    symbols={el for a in s for el in symbol_weights(species_map(a))}
    rules=w.active_rules(s) if hasattr(w,"active_rules") else automatic_rules(symbols)
    ids=[site_identity(a,i) for i,a in enumerate(s)]
    centers=coordination_centers(symbols)
    raw=s.get_neighbor_list(max(r.maximum for r in rules))
    scene=build_scene(s.frac_coords,s.lattice.matrix,ids,raw,rules,0,centers)
    voxel=abs(np.linalg.det(f.steps))
    shape=np.array(f.values.shape)
    rows=[]
    for k,links in automatic_polyhedra(scene,raw,ids,rules,centers).items():
        if scene.image[k].any():continue
        frac=np.array([s.frac_coords[j]+np.array(t) for j,t in links])
        try:p,tri,volume=convex_coordination(frac@s.lattice.matrix)
        except ValueError:continue
        origin=(f.origin@np.linalg.inv(s.lattice.matrix))
        lo=np.floor((frac.min(axis=0)-origin)*shape).astype(int)
        hi=np.ceil((frac.max(axis=0)-origin)*shape).astype(int)
        grid=np.stack(np.meshgrid(*[np.arange(a,b+1) for a,b in zip(lo,hi)],indexing="ij"),-1).reshape(-1,3)
        xyz=f.origin+grid@f.steps
        a,b,c=p[tri[:,0]],p[tri[:,1]],p[tri[:,2]]
        n=np.cross(b-a,c-a)
        n/=np.linalg.norm(n,axis=1)[:,None]
        inside=((xyz@n.T)<=(n*a).sum(axis=1)+1e-9).all(axis=1)
        value=f.values[tuple((grid[inside]%shape).T)].sum()*voxel
        rows.append((int(scene.index[k]),volume,inside.sum()*voxel,value))
    return np.array(rows)

class FieldLab(FieldStudio):
    def __init__(self,parent):
        QDialog.__init__(self,parent)
        self.setWindowTitle("LatticeView · Field Studio")
        self.resize(1220,790)
        self.items=[]
        self.field=self.secondary=self.structure=None
        body=QHBoxLayout(self)
        panel=QWidget()
        panel.setFixedWidth(355)
        body.addWidget(panel)
        left=QVBoxLayout(panel)
        form=QFormLayout()
        left.addLayout(form)
        self.primary=QComboBox()
        self.reference=QComboBox()
        for name,w in [("Active",self.primary),("Compare",self.reference)]:
            w.setMinimumWidth(185)
            w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            form.addRow(name,w)
        self.info=QLabel("Import a grid or open the synthetic example.")
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        left.addWidget(self.info)
        tabs=QTabWidget()
        self.tabs=tabs
        left.addWidget(tabs,1)
        def tab(title):
            area=QScrollArea()
            area.setWidgetResizable(True)
            content=QWidget()
            area.setWidget(content)
            tabs.addTab(area,title)
            return QVBoxLayout(content)
        def buttons(box,pairs):
            for label,fn in pairs: self.button(box,label,fn)
        files=tab("Fields")
        buttons(files,[("Import grid",self.load),("Synthetic density pair",self.example),
                       ("Rename active field",self.rename),("Remove active field",self.remove),
                       ("Scale values / declare units",self.scale),("Register comparison to active grid",self.register),
                       ("Combine active and comparison",self.combine),("Save active grid as NPZ",self.save),
                       ("Export active grid (XSF, GRD)",self.export_xsf),("Save grid collection",self.save_all),
                       ("Open grid collection",self.open_all)])
        files.addStretch()
        view=tab("Display")
        opts=QFormLayout()
        view.addLayout(opts)
        def check(text,default=False):
            w=QCheckBox(text)
            w.setChecked(default)
            opts.addRow(w)
            return w
        self.surface=check("Isosurfaces",True)
        self.iso=QDoubleSpinBox()
        self.iso.setDecimals(9)
        self.iso.setRange(-1e12,1e12)
        self.iso.setSingleStep(.01)
        opts.addRow("Level",self.iso)
        self.surface_style=QComboBox()
        self.surface_style.addItems(["Smooth","Wireframe","Dots"])
        opts.addRow("Surface style",self.surface_style)
        self.signed=check("Both ± levels")
        self.opacity=QDoubleSpinBox()
        self.opacity.setRange(.05,1)
        self.opacity.setSingleStep(.05)
        self.opacity.setValue(.52)
        opts.addRow("Opacity",self.opacity)
        self.color_field=check("Color by comparison grid")
        self.show_atoms=check("Linked VASP atoms",True)
        self.show_cut=check("Show section in 3D",True)
        self.hkl=QLineEdit("0 0 1")
        self.offset=QDoubleSpinBox()
        self.offset.setDecimals(6)
        self.offset.setRange(-1e5,1e5)
        self.offset.setSingleStep(.05)
        self.offset.setValue(.35)
        self.res=QSpinBox()
        self.res.setRange(5,601)
        self.res.setValue(181)
        self.levels=QLineEdit()
        self.levels.setPlaceholderText("Auto or list of values")
        self.palette=QComboBox()
        self.palette.addItems(["viridis","RdBu_r","magma","cividis","coolwarm"])
        for label,w in [("Indices h k l",self.hkl),("hx + ky + lz",self.offset),("Samples / side",self.res),
                        ("Palette",self.palette),("Isolines",self.levels)]: opts.addRow(label,w)
        self.lines=check("Draw isolines",True)
        self.grid=check("2D coordinate grid")
        buttons(view,[("Update 3D view",self.render_scene),("Open 2D section",self.section_plot),
                      ("Export 3D image",self.export_image)])
        view.addStretch()
        analysis=tab("Analysis")
        buttons(analysis,[("Statistics and cell integral",self.summary),("Integrate by nearest site",self.integrate_sites),("Integrate inside polyhedra",self.integrate_polyhedra),
            ("Local maxima and minima",self.find_peaks),("Gradient magnitude",self.grad),
            ("Periodic Laplacian",self.laplacian),("Line profile",self.profile),
            ("Arbitrary parallelogram map",self.slice_map),("Projected field integral",self.project)])
        from .map_actions import field_action
        for name,key in [("Grid structure factors","factors"),("Patterson from grid","patterson"),("Approximate energy densities","energies")]:
            self.button(analysis,name,lambda k=key:field_action(self,k))
        analysis.addStretch()
        self.plot=QtInteractor(self)
        body.addWidget(self.plot.interactor,1)
        self.plot.set_background("#0a212a")
        self.primary.currentIndexChanged.connect(lambda _:self.safe(self.change))
        self.reference.currentIndexChanged.connect(lambda _:self.safe(self.compare))

    def rebuild(self,i,j=-1):
        for combo,extra in ((self.primary,False),(self.reference,True)):
            combo.blockSignals(True)
            combo.clear()
            if extra: combo.addItem("None")
            combo.addItems([f"{k+1} · {f.name}" for k,(f,_) in enumerate(self.items)])
            combo.setCurrentIndex(j+1 if extra else i)
            combo.blockSignals(False)
        self.change()

    def compare(self):
        j=self.reference.currentIndex()-1
        self.secondary=self.items[j][0] if j>=0 else None
        self.color_field.setChecked(False)
        if self.field is not None: self.render_scene()

    def change(self):
        i=self.primary.currentIndex()
        if i<0:
            self.field=self.secondary=self.structure=None
            self.plot.clear()
            self.info.setText("Import a grid or open the synthetic example.")
            return
        self.field,self.structure=self.items[i]
        j=self.reference.currentIndex()-1
        self.secondary=self.items[j][0] if j>=0 else None
        f=self.field
        self.color_field.setChecked(False)
        self.levels.clear()
        low,high=float(f.values.min()),float(f.values.max())
        bipolar=low<0<high
        # VESTA's starting level: mean of |value| plus twice its spread (manual, section 16.7).
        bipolar=bipolar and min(abs(low),high)>.2*max(abs(low),high)
        size=abs(f.values)
        level=float(size.mean()+2*size.std())
        self.iso.setValue(min(level,.9*min(abs(low),high)) if bipolar else level if low<level<high else (low+high)/2)
        self.signed.setChecked(bipolar)
        self.palette.setCurrentText("RdBu_r" if bipolar else "viridis")
        self.hkl.setText("0 0 1")
        self.offset.setValue(.35)
        self.render_scene(True)

    def select(self,f,structure=None,reset_secondary=True):
        self.add([(f,structure)],-1 if reset_secondary else self.reference.currentIndex()-1)

    def add(self,pairs,j=-1):
        if len(self.items)+len(pairs)>32 or sum(f.values.size for f,_ in self.items+pairs)>32000000:
            raise ValueError("Collection limit is 32 grids and 32 million samples. Save a collection and remove unused fields.")
        self.items.extend(pairs)
        self.rebuild(len(self.items)-1,j)

    def example(self):
        a,b=vol.demo()
        self.add([(a,None),(b,None),(b.combine(a,"subtract"),None)],len(self.items))
    def rename(self):
        f=self.require()
        s,ok=QInputDialog.getText(self,"Rename field","Name",text=f.name)
        if ok and s.strip():
            f.name=s.strip()
            self.rebuild(self.primary.currentIndex(),self.reference.currentIndex()-1)
    def remove(self):
        self.require()
        i=self.primary.currentIndex()
        if QMessageBox.question(self,"Remove field","Remove this grid from memory? Unsaved changes will be lost.")==QMessageBox.StandardButton.Yes:
            self.items.pop(i)
            self.rebuild(min(i,len(self.items)-1))
    def save_all(self):
        self.require()
        path,_=QFileDialog.getSaveFileName(self,"Save numeric grids only (excludes atoms and view)","fields.lvfields","Grid collection (*.lvfields)")
        if path: vol.save_collection(path if path.lower().endswith(".lvfields") else path+".lvfields",[f for f,_ in self.items],self.primary.currentIndex())
    def open_all(self):
        path,_=QFileDialog.getOpenFileName(self,"Append grid collection","","Grid collection (*.lvfields)")
        if not path:return
        fields,i=vol.load_collection(path)
        start=len(self.items)
        self.add([(f,None) for f in fields])
        if start+i!=self.primary.currentIndex(): self.primary.setCurrentIndex(start+i)
    def export_xsf(self):
        f=self.require()
        path,_=QFileDialog.getSaveFileName(self,"Grid only · set the units again after import","grid.xsf","XSF (*.xsf);;Periodic grid (*.grd)")
        if path and path.lower().endswith(".grd"):
            from .grid_formats import write_grd
            write_grd(f,path)
        elif path: vol.write_xsf(f,path if path.lower().endswith(".xsf") else path+".xsf")
    def register(self):
        f=self.require()
        g=self.secondary
        if g is None: raise ValueError("Choose a comparison field first.")
        params,ok=QInputDialog.getText(self,"Comparison placement","Translation x y z (Å), then extrinsic x y z angles (degrees) around its origin",text="0 0 0 0 0 0")
        if not ok:return
        p=list(map(float,params.split()))
        if len(p)!=6: raise ValueError("Enter six numbers.")
        mode,ok=QInputDialog.getItem(self,"Resample comparison","Interpolation",["linear","fourier"],0,False)
        if not ok:return
        result=vol.registered(g,f,p[:3],p[3:],mode)
        i=self.primary.currentIndex()
        if len(self.items)>=32 or sum(item.values.size for item,_ in self.items)+result.values.size>32000000:
            raise ValueError("Collection limit reached. Save and remove unused grids.")
        self.items.append((result,self.structure))
        self.rebuild(i,len(self.items)-1)
        QMessageBox.information(self,"Registered comparison",f"Original integral   {vol.integral(g):.9g}\nResult integral     {vol.integral(result):.9g}\nUnits   ({g.unit})·Å³\nCompare totals only for equal physical domains. No automatic renormalization.")
    def cut(self):
        return vol.section(self.require(),list(map(int,self.hkl.text().split())),self.offset.value(),self.res.value())
    def levels_for(self,z):
        return vol.contour_levels(self.levels.text(),z) if self.lines.isChecked() else np.array([])
    def render_scene(self,reset=False):
        from .periodic_scene import box_edges
        f=self.require()
        self.refresh()
        g=self.secondary if self.color_field.isChecked() and self.surface.isChecked() else None
        if self.color_field.isChecked() and self.surface.isChecked() and (g is None or not f.compatible(g)):
            raise ValueError("Choose a compatible comparison grid or register it first.")
        if self.show_cut.isChecked():
            _,_,xyz,z=self.cut()
            levels=self.levels_for(z)
            mesh=pv.wrap(vol.section_mesh(xyz,z))
        camera=self.plot.camera_position if self.plot.renderer.actors and not reset else None
        self.plot.clear()
        self.plot.enable_lightkit()
        self.plot.set_background("#0a212a")
        corners=np.array([f.xyz(p) for pair in box_edges([(0,1)]*3) for p in pair])
        self.plot.add_mesh(pv.line_segments_from_points(corners),color="#acbac9",line_width=1)
        bar=dict(color="#eef5ff",fmt="%.3g",title_font_size=16,label_font_size=14,
                 width=.56,height=.083,position_x=.22,position_y=.025)
        if self.show_cut.isChecked():
            self.plot.add_mesh(mesh,scalars="Section",cmap=self.palette.currentText(),clim=color_limits(z,self.palette.currentText()),lighting=False,
                               scalar_bar_args=dict(bar,title="Section / "+f.unit))
            if len(levels):
                lines=mesh.contour(isosurfaces=levels.tolist(),scalars="Section")
                if lines.n_points:
                    self.plot.add_mesh(lines,color="#17202b",line_width=2,render_lines_as_tubes=True)
        if self.surface.isChecked():
            level=self.iso.value()
            count=0
            legend=[]
            for value in dict.fromkeys([abs(level),-abs(level)] if self.signed.isChecked() else [level]):
                if not f.values.min()<value<f.values.max(): continue
                surface=pv.wrap(make_isosurface(f,value))
                if not surface.n_points:continue
                style=["surface","wireframe","points"][self.surface_style.currentIndex()]
                if g is None:
                    legend.append(["  "+format(value,"+.4g")+" "+f.unit,"#ffac55" if value>=0 else "#5baaff"])
                    self.plot.add_mesh(surface,style=style,color="#ffac55" if value>=0 else "#5baaff",opacity=self.opacity.value(),smooth_shading=style=="surface")
                else:
                    surface["Comparison"]=g.sample_xyz(surface.points)
                    self.plot.add_mesh(surface,style=style,scalars="Comparison",cmap="viridis",clim=color_limits(g.values,"viridis"),
                        opacity=self.opacity.value(),scalar_bar_args=dict(bar,title="Comparison / "+g.unit,position_y=.89))
                count+=1
            if legend:
                self.plot.add_legend(legend,face="rectangle",bcolor="#273643",size=(.20,.047*len(legend)),loc="upper left")
            if not count: self.info.setText(self.info.text()+"\nNo surface at this level.")
        if self.show_atoms.isChecked() and self.structure is not None: crystal_mesh(self.plot,self.structure)
        self.plot.add_axes(color="white")
        if camera is None: self.plot.reset_camera()
        else: self.plot.camera_position=camera
        self.plot.render()

    def section_plot(self):
        x,y,p,z=self.cut()
        levels=self.levels_for(z)
        self.show_map("Indexed section · "+self.hkl.text()+" at "+str(self.offset.value()),x,y,z,self.field.unit,levels,p)
    def project(self):
        f=self.require()
        name,ok=QInputDialog.getItem(self,"Projection","Integrate along cell vector",["a","b","c"],2,False)
        if not ok:return
        x,y,z=vol.projection(f,"abc".index(name))
        self.show_map("Projection along "+name,x,y,z,"("+f.unit+")·Å",vol.contour_levels("",z))
    def show_map(self,title,x,y,z,unit,levels,xyz=None):
        def draw(ax):
            lo,hi=color_limits(z,self.palette.currentText())
            image=ax.pcolormesh(x,y,np.ma.masked_invalid(z),shading="gouraud",cmap=self.palette.currentText(),vmin=lo,vmax=hi)
            ax.set_aspect("equal")
            ax.figure.colorbar(image,ax=ax,label=unit)
            if len(levels):
                c=ax.contour(x,y,z,levels=levels,colors="#192332",linewidths=.65)
                ax.clabel(c,fontsize=8)
            if self.grid.isChecked(): ax.grid(alpha=.25)
            ax.set_title(title)
        rows=[x.ravel(),y.ravel()]
        header="u_A,v_A,"
        if xyz is not None:
            rows.extend(xyz.reshape(-1,3).T)
            header+="x_A,y_A,z_A,"
        self.graph(title,draw,np.column_stack([*rows,z.ravel()]),header+"value ["+unit+"]",("u (Å)","v (Å)"))
    def grad(self):
        self.select(vol.gradient(self.require()),self.structure,False)
    def summary(self):
        f=self.require()
        s=vol.stats(f)
        content=f"{f.name}  [{f.unit}]\nGrid mean and standard deviation use equal node weights.\n"
        content+="\n".join(f"{k}   {v:.11g}" for k,v in s.items())
        content+=f"\nVolume in Å³. Integral in ({f.unit})·Å³.\n"
        content+="Periodic cell quadrature" if f.periodic else "Finite box, tensor trapezoid rule"
        text_report(self,"Field statistics",content,[list(s.values())],",".join(s))
    def find_peaks(self):
        f=self.require()
        n,ok=QInputDialog.getInt(self,"Grid extrema","Maximum number of each kind",30,1,1000)
        if not ok:return
        rows=np.vstack([np.column_stack((np.full(len(r),sign),r)) for sign in (1,-1) for r in [vol.extrema(f,sign,n)]])
        text_report(self,"Grid extrema","1 = maximum, −1 = minimum. One node per plateau.\nSign, x y z (Å), value ["+f.unit+"], node count\n"+
                    "\n".join("  ".join(f"{v:.7g}" for v in row) for row in rows),rows,"kind,x_A,y_A,z_A,value,plateau_nodes")
    def integrate_polyhedra(self):
        """Sum grid samples inside each coordination polyhedron of the main model."""
        f=self.require()
        w=self.parentWidget()
        if not f.periodic:raise ValueError("Use a periodic grid.")
        s=self.structure if self.structure is not None else w.base
        if not np.allclose(s.lattice.matrix,f.span,atol=1e-3):raise ValueError("The grid and the open structure must have the same cell.")
        rows=polyhedron_integrals(f,s,w)
        if not len(rows):raise ValueError("No coordination polyhedra. Check the bonds of the main model.")
        text_report(self,"Polyhedron integrals","Samples inside each hull, input-cell centers. Shared faces are counted for both.\nSite   volume of hull (Å³)   volume of samples (Å³)   integral ("+f.unit+")·Å³\n"+
                    "\n".join(f"{int(r[0])}   {r[1]:.5f}   {r[2]:.5f}   {r[3]:.6g}" for r in rows),rows,"site,hull_volume_A3,sample_volume_A3,integral")
    def integrate_sites(self):
        f=self.require()
        if not f.periodic: raise ValueError("Nearest-site integration requires a periodic field.")
        initial="0 0 0\n0.5 0.5 0.5"
        if self.structure is not None: initial="\n".join(" ".join(map(str,r)) for r in self.structure.frac_coords)
        t,ok=QInputDialog.getMultiLineText(self,"Periodic Voronoi integration","Check fractional sites in the field cell, one x y z per row. Unlinked fields start with example positions.",initial)
        if not ok:return
        sites=np.array([list(map(float,r.split())) for r in t.splitlines() if r.strip()])
        data=vol.voronoi(f,sites)
        rows=np.column_stack((np.arange(1,len(sites)+1),sites,data))
        msg=f"Nearest-site grid estimate. Equal-distance samples are split.\nTotal volume {data[:,0].sum():.9g} Å³\nTotal integral {data[:,1].sum():.9g} ({f.unit})·Å³\nResidual {data[:,1].sum()-vol.integral(f):.3g}\nSite  a b c   volume   integral\n"
        text_report(self,"Site integrals",msg+"\n".join("  ".join(f"{v:.8g}" for v in row) for row in rows),rows,"site,a,b,c,volume_A3,integral")
