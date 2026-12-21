import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QFileDialog,QInputDialog,QMessageBox,QColorDialog,QToolBar
from PySide6.QtGui import QAction
from .viewer import Window
from . import project

class ProWindow(Window):
    def __init__(self):
        self.bg='#17202b'; self.parallel=False; self.poly=None; self.selected=None
        super().__init__()
        self.setWindowTitle('LatticeView 0.4.0 — Professional viewer')
        self.setStyleSheet('QMainWindow,QWidget{background-color:#252c36;color:#e4e9ef;} QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{background:#364252;padding:5px;border:1px solid #526174;border-radius:3px;} QTreeWidget,QTableWidget{background:#1d242d;} QMenu::item:selected{background:#45658a;}')
        bar=QToolBar('Main tools',self); self.addToolBar(bar)
        menus={name:self.menuBar().addMenu(name) for name in ['Project','Rendering','Selection']}
        for group,label,fn,toolbar in [('Project','Open project',self.open_project,True),('Project','Save project',self.save_project,True),('Rendering','Background color',self.background,False),('Rendering','Toggle orthographic',self.projection,True),('Rendering','Export 4K / 8K',self.export_hd,True),('Selection','Pick nearest atomic site',self.pick,True),('Selection','Stop picking',self.stop_pick,False),('Selection','Coordination polyhedron',self.polyhedron,True),('Selection','Clear overlays',self.clear_overlays,False)]:
            a=QAction(label,self); a.triggered.connect(fn); menus[group].addAction(a)
            if toolbar:bar.addAction(a)
    def draw(self,*args):
        super().draw(*args)
        self.plot.set_background(self.bg)
        if self.parallel:self.plot.enable_parallel_projection()
        else:self.plot.disable_parallel_projection()
        self.plot.render()
    def background(self):
        c=QColorDialog.getColor(parent=self)
        if c.isValid():self.bg=c.name(); self.draw()
    def projection(self):
        self.parallel=not self.parallel; self.draw()
    def export_hd(self):
        size,ok=QInputDialog.getItem(self,'Export','Resolution',['3840 × 2160','7680 × 4320'],0,False)
        if not ok:return
        path,_=QFileDialog.getSaveFileName(self,'Export PNG','LatticeView.png','PNG (*.png)')
        if not path:return
        transparent=QMessageBox.question(self,'Background','Use transparent background?')==QMessageBox.StandardButton.Yes
        try:
            with self.plain_canvas():self.plot.screenshot(path if path.lower().endswith('.png') else path+'.png',window_size=(3840,2160) if size.startswith('3840') else (7680,4320),transparent_background=transparent)
        except Exception as e:QMessageBox.warning(self,'Export error',str(e))
    def save_project(self):
        path,_=QFileDialog.getSaveFileName(self,'Save project','structure.lvproj','LatticeView (*.lvproj)')
        if not path:return
        try:project.save(path if path.endswith('.lvproj') else path+'.lvproj',self.base,{'name':self.name,'colors':self.colors,'reps':[x.value() for x in self.reps],'mode':self.mode.currentIndex(),'radius':self.radius.value(),'cutoff':self.cutoff.value(),'cell':self.cell.isChecked(),'bonds':self.bonds.isChecked(),'background':self.bg,'parallel':self.parallel})
        except Exception as e:QMessageBox.warning(self,'Save error',str(e))
    def open_project(self):
        path,_=QFileDialog.getOpenFileName(self,'Open project','','LatticeView (*.lvproj)')
        if not path:return
        try:
            obj,s=project.load(path); self.base=obj; self.periodic=hasattr(obj,'lattice'); self.name=s['name']; self.colors=s['colors']; self.bg=s['background']; self.parallel=s['parallel']; self.plane=None; self.undo_stack.clear(); self.selected=None
            for spin,v in zip(self.reps,s['reps']):spin.setValue(v); spin.setEnabled(self.periodic)
            self.mode.setCurrentIndex(s['mode']); self.radius.setValue(s['radius']); self.cutoff.setValue(s['cutoff']); self.cell.setChecked(s['cell']); self.bonds.setChecked(s['bonds']); self.draw(); self.plot.reset_camera()
        except Exception as e:QMessageBox.warning(self,'Open error',str(e))
    def pick(self):
        self.plot.disable_picking()
        self.plot.enable_surface_point_picking(callback=self.picked,show_point=False,show_message=False)
        self.statusBar().showMessage('Right-click an atom to select the nearest site.')
    def picked(self,point):
        s=self.displayed(); coords=np.asarray(s.cart_coords); i=int(np.argmin(np.linalg.norm(coords-np.asarray(point),axis=1))); self.selected=i
        self.plot.remove_actor('selection'); self.plot.add_mesh(pv.Sphere(radius=.6,center=coords[i]),style='wireframe',color='yellow',name='selection'); self.statusBar().showMessage(f'Site {i}: {s[i].species_string} | {coords[i]} Å')
    def stop_pick(self):self.plot.disable_picking(); self.statusBar().clearMessage()
    def clear_overlays(self):
        self.plot.remove_actor('selection'); self.plot.remove_actor('polyhedron'); self.selected=None
    def polyhedron(self):
        from scipy.spatial import ConvexHull
        s=self.displayed()
        if not self.periodic:return
        i,ok=QInputDialog.getInt(self,'Coordination','Central site index',min(self.selected or 0,len(s)-1),0,len(s)-1)
        if not ok:return
        r,ok=QInputDialog.getDouble(self,'Coordination','Neighbor cutoff (Å)',2.2,.1,10,3)
        if not ok:return
        try:
            pts=np.unique(np.round([n.coords for n in s.get_neighbors(s[i],r)],8),axis=0)
            if len(pts)<4:raise ValueError('At least four noncoplanar neighbors required.')
            hull=ConvexHull(pts); faces=np.column_stack([np.full(len(hull.simplices),3),hull.simplices]).ravel(); self.plot.add_mesh(pv.PolyData(pts,faces),color='#e6ac54',opacity=.35,show_edges=True,name='polyhedron'); self.statusBar().showMessage(f'Coordination: {len(pts)} neighbors within {r} Å')
        except Exception as e:QMessageBox.warning(self,'Polyhedron error',str(e))
