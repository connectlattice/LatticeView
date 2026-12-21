"""Publication rendering controls for the existing Qt viewer."""
from pathlib import Path
import numpy as np
import pyvista as pv
from PIL import Image
from PySide6.QtWidgets import (QDialog,QFormLayout,QComboBox,QDoubleSpinBox,QSpinBox,QCheckBox,QDialogButtonBox,QFileDialog,QMessageBox,QInputDialog)
from PySide6.QtGui import QAction
from . import theme
from .reciprocal import DiffractionWindow
from .site_io import label_for,STYLE
from .site_science import symbol_weights
from .site_io import species_map

class PublicationWindow(DiffractionWindow):
    def __init__(self):
        self.atom_opacity=1.; self.ambient=.2; self.specular=.2; self.bond_radius=.075
        self.sphere_resolution=20; self.cell_color='white'; self.gradient=False
        self.labels=False; self.legend=False; self.ao=False
        super().__init__()
        self.setWindowTitle('LatticeView 0.8.0 — Publication rendering')
        menu=self.menuBar().addMenu('Publication')
        for label,fn in [('Rendering settings',self.render_settings),('White publication preset',self.white_preset),('Dark presentation preset',self.dark_preset),('Export PNG / TIFF',self.export_publication),('Export atom and bond geometry',self.export_geometry),('Save camera preset',self.save_camera),('Load camera preset',self.load_camera)]:
            action=QAction(label,self); action.triggered.connect(lambda checked=False,f=fn:self.safe(f)); menu.addAction(action)
    def draw(self,*args):
        super().draw(*args)
        self.plot.set_background(self.bg,top='#718096' if self.gradient else None)
        if self.labels:
            s=self.displayed(); ids=[i for i,a in enumerate(s) if (a.properties.get(STYLE) or {}).get('visible',True)]
            if ids:self.plot.add_point_labels(np.asarray(s.cart_coords)[ids],[f'{label_for(s[i],i)}: {s[i].species_string}' for i in ids],font_size=12,show_points=False,always_visible=False,text_color=self.cell_color,name='site_labels')
        if self.legend:
            symbols=sorted({sym for a in self.displayed() for sym in symbol_weights(species_map(a))})
            self.plot.add_legend([(x,self.colors.get(x,'#80b9a0')) for x in symbols],bcolor=self.bg,face='circle')
        if self.ao: self.plot.enable_ssao()
        else: self.plot.disable_ssao()
        self.plot.render()
    def render_settings(self):
        d=QDialog(self); d.setWindowTitle('Publication rendering'); f=QFormLayout(d); fields={}
        for key,label,lo,hi,step in [('atom_opacity','Atom opacity',.05,1,.05),('ambient','Ambient lighting',0,1,.05),('specular','Specular reflection',0,1,.05),('bond_radius','Bond radius (Å)',.01,.5,.01)]:
            w=QDoubleSpinBox(); w.setRange(lo,hi); w.setSingleStep(step); w.setValue(getattr(self,key)); f.addRow(label,w); fields[key]=w
        res=QSpinBox(); res.setRange(12,48); res.setValue(self.sphere_resolution); f.addRow('Sphere resolution',res)
        checks={}
        for key,label in [('gradient','Gradient background'),('labels','Atomic site labels'),('legend','Element legend'),('ao','Ambient occlusion (GPU dependent)')]:
            w=QCheckBox(); w.setChecked(getattr(self,key)); f.addRow(label,w); checks[key]=w
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel); buttons.accepted.connect(d.accept); buttons.rejected.connect(d.reject); f.addRow(buttons)
        if d.exec():
            for k,w in fields.items():setattr(self,k,w.value())
            for k,w in checks.items():setattr(self,k,w.isChecked())
            self.sphere_resolution=res.value(); self.draw()
    def white_preset(self):
        self.bg='#ffffff'; self.cell_color='#222222'; self.gradient=False; self.parallel=True; self.atom_opacity=1.; self.draw()
    def dark_preset(self):
        self.bg=theme.CANVAS; self.cell_color=theme.CANVAS_LINE; self.gradient=False; self.backdrop=True; self.draw()
    def export_publication(self):
        t,ok=QInputDialog.getText(self,'Image export','Width, height, DPI (pixels, pixels, dots/inch)','3840 2160 600')
        if not ok:return
        w,h,dpi=map(int,t.split())
        if not (64<=w<=8192 and 64<=h<=8192 and 72<=dpi<=2400):raise ValueError('Invalid dimensions or DPI.')
        path,_=QFileDialog.getSaveFileName(self,'Export image','LatticeView.png','PNG (*.png);;TIFF (*.tif *.tiff)')
        if not path:return
        if Path(path).suffix.lower() not in ('.png','.tif','.tiff'):path+='.png'
        transparent=QMessageBox.question(self,'Export','Transparent background?')==QMessageBox.StandardButton.Yes
        with self.plain_canvas():image=self.plot.screenshot(window_size=(w,h),transparent_background=transparent,return_img=True)
        Image.fromarray(image).save(path,dpi=(dpi,dpi))
    def export_geometry(self):
        path,_=QFileDialog.getSaveFileName(self,'Export geometry','structure.stl','STL (*.stl);;OBJ (*.obj)')
        if not path:return
        if Path(path).suffix.lower() not in ('.stl','.obj'):path+='.stl'
        meshes=[]
        for name,actor in self.plot.renderer.actors.items():
            if name.startswith(('atoms_','bonds_','poly_rule_')) or name=='bonds':meshes.append(actor.mapper.dataset.extract_surface().triangulate())
        if not meshes:raise ValueError('No atomic geometry available.')
        pv.merge(meshes,merge_points=False).save(path)
    def save_camera(self):
        import json
        path,_=QFileDialog.getSaveFileName(self,'Save camera','camera.json','JSON (*.json)')
        if path:Path(path).write_text(json.dumps({'position':[list(x) for x in self.plot.camera_position],'parallel':self.parallel,'scale':self.plot.camera.parallel_scale}),encoding='utf-8')
    def load_camera(self):
        import json
        path,_=QFileDialog.getOpenFileName(self,'Load camera','','JSON (*.json)')
        if not path:return
        data=json.loads(Path(path).read_text(encoding='utf-8')); p=np.asarray(data['position'],float); scale=float(data['scale'])
        if p.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(scale) or scale<=0:raise ValueError('Invalid camera preset.')
        self.parallel=bool(data['parallel']); self.draw(); self.plot.camera_position=p.tolist(); self.plot.camera.parallel_scale=scale; self.plot.render()
