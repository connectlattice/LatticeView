import os
os.environ['QT_API']='pyside6'
import sys
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QHBoxLayout,QVBoxLayout,QLabel,QPushButton,QFileDialog,QComboBox,QCheckBox,QSpinBox,QMessageBox,QFormLayout,QDockWidget,QTreeWidget,QTreeWidgetItem,QColorDialog,QDoubleSpinBox,QInputDialog,QTableWidget,QTableWidgetItem)
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from pymatgen.core import Structure,Lattice,Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.io.xyz import XYZ

COLORS={'Al':'#b5bcc8','N':'#447bd5','Sc':'#e4a64c','O':'#df4545','C':'#555555','H':'#eeeeee','Ti':'#8198aa'}
class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('LatticeView 0.3.0 — advanced crystallography'); self.resize(1250,800)
        self.base=Structure(Lattice.hexagonal(3.112,4.982),['Al','Al','N','N'],[[1/3,2/3,0],[2/3,1/3,.5],[1/3,2/3,.382],[2/3,1/3,.882]])
        self.plane=None; self.colors=dict(COLORS); self.undo_stack=[]; self.periodic=True; self.name='AlN example'; root=QWidget(); self.setCentralWidget(root); layout=QHBoxLayout(root)
        panel=QWidget(); panel.setMaximumWidth(310); controls=QVBoxLayout(panel); layout.addWidget(panel)
        controls.addWidget(QLabel('<h2>LatticeView</h2>'))
        for label,fn in [('Open structure',self.open_file),('Export PNG',self.export),('Reset camera',lambda:self.plot.reset_camera())]:
            b=QPushButton(label); b.clicked.connect(fn); controls.addWidget(b)
        self.info=QLabel(); self.info.setWordWrap(True); controls.addWidget(self.info)
        self.mode=QComboBox(); self.mode.addItems(['Ball and stick','Space filling']); controls.addWidget(self.mode)
        self.cell=QCheckBox('Show unit cell'); self.cell.setChecked(True); controls.addWidget(self.cell)
        self.bonds=QCheckBox('Show bonds'); self.bonds.setChecked(True); controls.addWidget(self.bonds)
        form=QFormLayout(); self.reps=[]
        for axis in 'abc':
            spin=QSpinBox(); spin.setRange(1,8); self.reps.append(spin); form.addRow('Repeat '+axis,spin)
        controls.addLayout(form); b=QPushButton('Apply supercell'); b.clicked.connect(self.apply_supercell); controls.addWidget(b); controls.addStretch()
        self.tree=QTreeWidget(); self.tree.setHeaderLabels(['Element','Sites']); dock=QDockWidget('Structure explorer',self); dock.setWidget(self.tree); self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,dock)
        self.tree.itemDoubleClicked.connect(self.change_color)
        self.radius=QDoubleSpinBox(); self.radius.setRange(.1,2); self.radius.setSingleStep(.1); self.radius.setValue(1); form.addRow('Atom scale',self.radius); self.radius.valueChanged.connect(self.draw)
        self.cutoff=QDoubleSpinBox(); self.cutoff.setRange(.5,5); self.cutoff.setValue(2.2); self.cutoff.setSingleStep(.1); form.addRow('Bond cutoff (Å)',self.cutoff); self.cutoff.valueChanged.connect(self.draw)
        for menu, actions in [('File',[('Open',self.open_file),('Save structure',self.save_structure),('Export PNG',self.export)]),('Structure',[('Edit atomic sites',self.edit_sites),('Commit supercell',self.commit_supercell),('Undo edit',self.undo)]),('View',[('Reset camera',lambda:self.plot.reset_camera()),('View along a',lambda:self.view_axis(0)),('View along b',lambda:self.view_axis(1)),('View along c',lambda:self.view_axis(2))])]:
            m=self.menuBar().addMenu(menu)
            for label,fn in actions:
                act=QAction(label,self); act.triggered.connect(fn); m.addAction(act)
        tools=self.menuBar().addMenu('Crystallography')
        for label,fn in [('Atomic coordinates',self.coordinates),('Measure bond length / angle',self.measure),('Miller plane and d-spacing',self.miller),('Hide Miller plane',self.hide_plane),('Random alloy substitution',self.alloy),('Lattice strain',self.strain),('Simulate powder XRD',self.xrd)]:
            act=QAction(label,self); act.triggered.connect(fn); tools.addAction(act)
        self.plot=QtInteractor(root); layout.addWidget(self.plot.interactor,1)
        self.mode.currentIndexChanged.connect(self.draw); self.cell.toggled.connect(self.draw); self.bonds.toggled.connect(self.draw); self.draw()
    def open_file(self):
        path,_=QFileDialog.getOpenFileName(self,'Open structure','','Structures (*.cif *.vasp *.poscar *.xyz POSCAR CONTCAR);;All files (*)')
        if not path:return
        try:
            periodic=not path.lower().endswith('.xyz'); obj=Structure.from_file(path) if periodic else XYZ.from_file(path).molecule
            if not obj.is_ordered: raise ValueError('Disordered sites are not supported in this prototype.')
            self.undo_stack.clear(); self.plane=None; self.base=obj; self.periodic=periodic; self.name=os.path.basename(path)
            for spin in self.reps: spin.setValue(1); spin.setEnabled(periodic)
            self.draw(); self.plot.reset_camera()
        except Exception as e: QMessageBox.critical(self,'Import error',str(e))
    def draw(self,*args):
        s=self.base.copy()
        if self.periodic:
            reps=[x.value() for x in self.reps]
            if len(s)*int(np.prod(reps))>10000: raise ValueError("Displayed supercell exceeds 10,000 sites.")
            s.make_supercell(reps)
        camera=self.plot.camera_position if self.plot.renderer.actors else None; self.plot.clear(); self.plot.enable_lightkit(); self.plot.set_background('#17202b')
        self.render_atoms(s)
        self.render_bonds(s)
        info=f'{self.name}\nFormula: {s.composition.reduced_formula}\nSites: {len(s)}'
        if self.periodic:
            a,b,c=s.lattice.matrix
            if self.cell.isChecked():
                segments=[]
                for i in (0,1):
                    for j in (0,1):segments.extend([i*b+j*c,a+i*b+j*c,i*a+j*c,b+i*a+j*c,i*a+j*b,c+i*a+j*b])
                self.plot.add_mesh(pv.line_segments_from_points(np.array(segments)),color=getattr(self,'cell_color','white'),line_width=2,name='unit_cell')
            info+='\n\nInput lattice (Å): '+', '.join(f'{v:.4f}' for v in self.base.lattice.abc)
            try:
                analyzer=SpacegroupAnalyzer(self.base,symprec=.01); info+=f'\nSpace group: {analyzer.get_space_group_symbol()} ({analyzer.get_space_group_number()})'
            except Exception:info+='\nSymmetry unavailable'
        if self.periodic and self.plane is not None:
            hkl,level=self.plane
            # Intersect the plane h*x+k*y+l*z=level with the displayed cell edges.
            from itertools import product
            vertices=np.array(list(product([0.,1.],repeat=3))); pts=[]
            for i,v in enumerate(vertices):
                for w in vertices[i+1:]:
                    if np.count_nonzero(v-w)!=1: continue
                    f=float(v@hkl-level); g=float(w@hkl-level)
                    if abs(f)<1e-9: pts.append(v)
                    if abs(g)<1e-9: pts.append(w)
                    if f*g<0: pts.append(v+(w-v)*f/(f-g))
            if pts:
                pts=np.unique(np.round(pts,10),axis=0)@s.lattice.matrix
                if len(pts)>=3:
                    center=pts.mean(axis=0); _,_,vh=np.linalg.svd(pts-center); xy=(pts-center)@vh[:2].T
                    pts=pts[np.argsort(np.arctan2(xy[:,1],xy[:,0]))]
                    self.plot.add_mesh(pv.PolyData(pts,np.r_[len(pts),np.arange(len(pts))]),color='#f2ad48',opacity=.45,show_edges=True)
        self.render_additions(s)
        self.info.setText(info); self.plot.add_axes(color=getattr(self,"cell_color","white")); self.plot.reset_camera();
        if camera is not None: self.plot.camera_position=camera
        self.plot.render()
    def render_atoms(self,s):
        coords=np.asarray(s.cart_coords); symbols=[site.specie.symbol for site in s]
        radius_map={x:float(Element(x).atomic_radius or 1.0) for x in set(symbols)}; radii=np.array([radius_map[x] for x in symbols]); scale=(.30 if self.mode.currentIndex()==0 else .85)*self.radius.value(); self.tree.clear()
        for sym in sorted(set(symbols)): self.tree.addTopLevelItem(QTreeWidgetItem([sym,str(symbols.count(sym))]))
        for sym in sorted(set(symbols)):
            mask=np.array([x==sym for x in symbols]); cloud=pv.PolyData(coords[mask]); cloud['radius']=radii[mask]*scale
            self.add_atomic_mesh(cloud,sym)
    def render_bonds(self,s):
        coords=np.asarray(s.cart_coords)
        if self.bonds.isChecked() and self.mode.currentIndex() in (0,4,5):
            segments=[]
            if self.periodic:
                centers, neighbors, offsets, distances=s.get_neighbor_list(self.cutoff.value())
                for i,j,offset,d in zip(centers,neighbors,offsets,distances):
                    if d<=.2: continue
                    if not np.any(offset) and i>=j: continue
                    end=coords[j]+offset@s.lattice.matrix
                    # Boundary-crossing bonds end at the cell face.
                    if np.any(offset):
                        f0=s[i].frac_coords; f1=s[j].frac_coords+offset; delta=f1-f0
                        ts=[1.0]
                        for k in range(3):
                            if delta[k]>0 and f1[k]>1: ts.append((1-f0[k])/delta[k])
                            elif delta[k]<0 and f1[k]<0: ts.append(-f0[k]/delta[k])
                        end=coords[i]+max(0,min(ts))*(end-coords[i])
                    if np.linalg.norm(end-coords[i])>1e-6: segments.extend([coords[i],end])
            else:
                from scipy.spatial import cKDTree
                for i,j in cKDTree(coords).query_pairs(self.cutoff.value()):
                    if np.linalg.norm(coords[i]-coords[j])>.2: segments.extend([coords[i],coords[j]])
            if segments:
                mesh=pv.line_segments_from_points(np.array(segments))
                self.plot.add_mesh(mesh if self.mode.currentIndex()==4 else mesh.tube(radius=getattr(self,'bond_radius',.075)),line_width=2,color='#aab4c0',name='bonds')

    def render_additions(self,s):
        pass
    def add_atomic_mesh(self,cloud,sym):
        res=getattr(self,'sphere_resolution',20)
        sphere=pv.Sphere(radius=1,theta_resolution=res,phi_resolution=res)
        style=dict(color=self.colors.get(sym,'#80b9a0'),opacity=getattr(self,'atom_opacity',1.),ambient=getattr(self,'ambient',.2),diffuse=.8,specular=getattr(self,'specular',.2),specular_power=25)
        if getattr(self,'instanced',False):
            from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper,vtkActor
            mapper=vtkGlyph3DMapper(); mapper.SetInputData(cloud); mapper.SetSourceData(sphere); mapper.SetScaleArray('radius'); mapper.SetScaleModeToScaleByMagnitude(); mapper.OrientOff(); mapper.ScalarVisibilityOff()
            actor=vtkActor(); actor.SetMapper(mapper); prop=actor.GetProperty(); prop.SetColor(pv.Color(style['color']).float_rgb); prop.SetOpacity(style['opacity']); prop.SetAmbient(style['ambient']); prop.SetDiffuse(style['diffuse']); prop.SetSpecular(style['specular']); prop.SetSpecularPower(25)
            self.plot.add_actor(actor,name='atoms_'+sym)
        else:
            mesh=cloud.glyph(orient=False,scale='radius',geom=sphere)
            self.plot.add_mesh(mesh,smooth_shading=True,name='atoms_'+sym,**style)
    def apply_supercell(self):
        self.draw(); self.plot.reset_camera(); self.plot.render()
    def change_color(self,item,column):
        sym=item.text(0); color=QColorDialog.getColor(parent=self)
        if color.isValid(): self.colors[sym]=color.name(); self.draw()
    def checkpoint(self):
        self.undo_stack.append(self.base.copy())
    def undo(self):
        if self.undo_stack: self.base=self.undo_stack.pop(); self.draw()
    def commit_supercell(self):
        if not self.periodic:return
        self.checkpoint(); self.base.make_supercell([x.value() for x in self.reps])
        for spin in self.reps: spin.setValue(1)
        self.draw(); self.plot.reset_camera()
    def edit_sites(self):
        if not self.periodic: return
        labels=[f'{i}: {site.species_string} | '+', '.join(f'{x:.4f}' for x in site.frac_coords) for i,site in enumerate(self.base)]
        choice,ok=QInputDialog.getItem(self,'Atomic sites','Select site (fractional coordinates)',labels,0,False)
        if not ok:return
        i=int(choice.split(':')[0]); action,ok=QInputDialog.getItem(self,'Edit site','Operation',['Substitute element','Remove site','Move site'],0,False)
        if not ok:return
        try:
            new=self.base.copy()
            if action=='Remove site':
                if len(new)<=1:raise ValueError('Cannot remove the final site.')
                new.remove_sites([i])
            elif action=='Substitute element':
                sym,ok=QInputDialog.getText(self,'Substitution','Element symbol')
                if not ok:return
                new.replace(i,Element(sym.strip()))
            else:
                xyz,ok=QInputDialog.getText(self,'Move site','Fractional coordinates x y z',text=' '.join(map(str,new[i].frac_coords)))
                if not ok:return
                values=[float(x) for x in xyz.split()]
                if len(values)!=3 or not np.all(np.isfinite(values)):raise ValueError('Enter three finite numbers.')
                new.replace(i,new[i].species,coords=values,coords_are_cartesian=False)
            self.checkpoint(); self.base=new; self.draw()
        except Exception as e: QMessageBox.critical(self,'Edit error',str(e))
    def save_structure(self):
        path,_=QFileDialog.getSaveFileName(self,'Save structure','structure.cif' if self.periodic else 'molecule.xyz','CIF (*.cif);;POSCAR (*.vasp);;XYZ (*.xyz)' if self.periodic else 'XYZ (*.xyz);;VESTA (*.vesta);;PDB (*.pdb)')
        if not path:return
        try:
            obj=self.base.copy()
            if self.periodic:obj.make_supercell([x.value() for x in self.reps])
            if path.lower().endswith('.vesta'): self.write_vesta(path,obj)
            elif path.lower().endswith('.pdb'): self.write_pdb(path,obj)
            elif path.lower().endswith('.xyz'): XYZ(obj).write_file(path)
            else:obj.to(filename=path)
        except Exception as e: QMessageBox.critical(self,'Save error',str(e))
    def view_axis(self,i):
        if not self.periodic:return
        direction=self.base.lattice.matrix[i]; direction=direction/np.linalg.norm(direction)
        up=self.base.lattice.matrix[(i+1)%3]; up=up-np.dot(up,direction)*direction
        self.plot.view_vector(direction,viewup=up); self.plot.render()
    def export(self):
        path,_=QFileDialog.getSaveFileName(self,'Export image','LatticeView.png','PNG (*.png)')
        if path:
            try:
                with self.plain_canvas():self.plot.screenshot(path if path.lower().endswith('.png') else path+'.png',scale=3)
            except Exception as e:QMessageBox.critical(self,'Export error',str(e))
    def displayed(self):
        s=self.base.copy()
        if self.periodic:
            reps=[x.value() for x in self.reps]
            if len(s)*int(np.prod(reps))>10000: raise ValueError("Displayed supercell exceeds 10,000 sites.")
            s.make_supercell(reps)
        return s
    def coordinates(self):
        s=self.displayed(); table=QTableWidget(len(s),8 if self.periodic else 5,self)
        table.setWindowFlags(Qt.WindowType.Window); table.setWindowTitle('Displayed atomic coordinates')
        table.setHorizontalHeaderLabels(['Index','Element','x (Å)','y (Å)','z (Å)']+(['f_a','f_b','f_c'] if self.periodic else []))
        for i,site in enumerate(s):
            vals=[str(i),site.species_string]+[f'{v:.6f}' for v in site.coords]+([f'{v:.6f}' for v in site.frac_coords] if self.periodic else [])
            for j,v in enumerate(vals):table.setItem(i,j,QTableWidgetItem(v))
        from PySide6.QtWidgets import QAbstractItemView
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); table.resize(850,450); table.show(); self.coordinate_table=table
    def measure(self):
        s=self.displayed(); text,ok=QInputDialog.getText(self,'Measure','Enter 2 or 3 site indices (zero-based; middle site is angle vertex)')
        if not ok:return
        try:
            ids=list(map(int,text.split())); assert len(ids) in (2,3) and all(0<=i<len(s) for i in ids)
            if len(ids)==2: value=s.get_distance(*ids); result=f'Distance: {value:.6f} Å'
            else:
                i,j,k=ids
                if self.periodic:
                    vec=[]
                    for q in (i,k):
                        _,image=s.lattice.get_distance_and_image(s[j].frac_coords,s[q].frac_coords)
                        vec.append((s[q].frac_coords+image-s[j].frac_coords)@s.lattice.matrix)
                    u,v=vec
                else:u=s[i].coords-s[j].coords; v=s[k].coords-s[j].coords
                den=np.linalg.norm(u)*np.linalg.norm(v)
                if den<1e-12:raise ValueError('Angle requires nonzero bond vectors.')
                result=f'Angle: {np.degrees(np.arccos(np.clip(u@v/den,-1,1))):.4f}°'
            QMessageBox.information(self,'Measurement',result+('\nMinimum-image convention.' if self.periodic else ''))
        except Exception as e:QMessageBox.warning(self,'Measurement error',str(e) or 'Invalid indices.')
    def miller(self):
        if not self.periodic:return
        text,ok=QInputDialog.getText(self,'Miller plane','h k l (displayed cell)',text='0 0 1')
        if not ok:return
        try:
            h=np.array(list(map(int,text.split()))); assert len(h)==3 and np.any(h)
            lo=float(np.minimum(h,0).sum()); hi=float(np.maximum(h,0).sum())
            level,ok=QInputDialog.getDouble(self,'Plane position','Fractional plane constant h*x+k*y+l*z', (lo+hi)/2,lo,hi,3)
            if not ok:return
            self.plane=(h,level); self.draw(); QMessageBox.information(self,'Interplanar spacing',f'd = {self.displayed().lattice.d_hkl(h):.6f} Å (displayed cell)')
        except Exception as e:QMessageBox.warning(self,'Miller index error',str(e) or 'Enter three integers, not all zero.')
    def hide_plane(self):self.plane=None; self.draw()
    def alloy(self):
        if not self.periodic:return
        text,ok=QInputDialog.getText(self,'Random substitution','Host, dopant, fraction (0–1), random seed',text='Al Sc 0.25 42')
        if not ok:return
        try:
            host,dopant,fraction,seed=text.split(); host=Element(host); dopant=Element(dopant); fraction=float(fraction)
            if not 0<=fraction<=1:raise ValueError('Fraction must be between zero and one.')
            s=self.displayed(); ids=[i for i,site in enumerate(s) if site.specie.symbol==host.symbol]
            if not ids:raise ValueError('Host element absent.')
            count=int(np.floor(len(ids)*fraction+.5)); chosen=np.random.default_rng(int(seed)).choice(ids,count,replace=False)
            for i in chosen:s.replace(int(i),dopant)
            self.checkpoint(); self.base=s; self.plane=None
            for spin in self.reps:spin.setValue(1)
            self.draw(); self.plot.reset_camera(); QMessageBox.information(self,'Alloy',f'Replaced {count}/{len(ids)} host sites ({100*count/len(ids):.3f}%). No relaxation performed.')
        except Exception as e:QMessageBox.warning(self,'Alloy error',str(e))
    def strain(self):
        if not self.periodic:return
        text,ok=QInputDialog.getText(self,'Lattice strain','Normal strains along Cartesian x y z (%)',text='0 0 0')
        if not ok:return
        try:
            e=np.array(list(map(float,text.split())))/100
            if len(e)!=3 or not np.all(np.isfinite(e)) or np.any(e<=-1):raise ValueError('Invalid strain.')
            s=self.base.copy(); s.apply_strain(e); self.checkpoint(); self.base=s; self.draw()
        except Exception as e:QMessageBox.warning(self,'Strain error',str(e))
    def xrd(self):
        if not self.periodic:return
        try:
            from pymatgen.analysis.diffraction.xrd import XRDCalculator
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
            pattern=XRDCalculator(wavelength='CuKa').get_pattern(self.displayed(),two_theta_range=(10,90))
            win=QMainWindow(self); win.setWindowTitle('Ideal powder XRD — Cu Kα'); root=QWidget(); layout=QVBoxLayout(root); fig=Figure(); canvas=FigureCanvasQTAgg(fig); layout.addWidget(NavigationToolbar2QT(canvas,win)); layout.addWidget(canvas); ax=fig.add_subplot(111); ax.vlines(pattern.x,0,pattern.y); ax.set(xlabel='2θ (degrees)',ylabel='Relative intensity (%)',xlim=(10,90),ylim=(0,105)); fig.tight_layout(); win.setCentralWidget(root); win.resize(800,500); win.show(); self.xrd_window=win
        except Exception as e:QMessageBox.warning(self,'XRD error',str(e))
    def closeEvent(self,event):
        self.plot.close(); super().closeEvent(event)
if __name__=='__main__':
    app=QApplication(sys.argv); w=Window(); w.show(); sys.exit(app.exec())
