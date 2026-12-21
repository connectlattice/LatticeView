import numpy as np
from PySide6.QtWidgets import QInputDialog,QMessageBox,QFileDialog,QDialog,QVBoxLayout,QPlainTextEdit
from PySide6.QtGui import QAction
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from .pro import ProWindow
from .construction import transform,surfaces,stack,multi_alloy

class AdvancedWindow(ProWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('LatticeView 0.5.0 — Crystal construction')
        menu=self.menuBar().addMenu('Construction')
        for label,fn in [('Transformation matrix',self.matrix),('Primitive cell',lambda:self.standard(True)),('Conventional cell',lambda:self.standard(False)),('Surface / slab',self.slab),('Stack aligned slabs',self.interface),('Symmetry report',self.symmetry),('Multi-element alloy',self.multialloy)]:
            action=QAction(label,self); action.triggered.connect(lambda checked=False,f=fn:self.safe(f)); menu.addAction(action)
    def safe(self,fn):
        try:
            if not self.periodic: raise ValueError('Open a periodic crystal first.')
            fn()
        except Exception as e: QMessageBox.warning(self,'Construction error',str(e))
    def ask(self,title,prompt,default):
        t,ok=QInputDialog.getText(self,title,prompt,text=default); return t if ok else None
    def commit(self,s):
        if len(s)>10000 or not s.is_ordered: raise ValueError('Require ordered structures with at most 10000 sites.')
        self.checkpoint(); self.base=s; self.plane=None; self.selected=None
        for spin in self.reps: spin.setValue(1)
        self.draw(); self.plot.reset_camera()
    def matrix(self):
        t=self.ask('Supercell','Nine integers, row-major','2 0 0 0 2 0 0 0 1')
        if t is not None:self.commit(transform(self.base,np.array(list(map(int,t.split()))).reshape(3,3)))
    def standard(self,primitive):
        a=SpacegroupAnalyzer(self.base,symprec=.01)
        self.commit(a.get_primitive_standard_structure() if primitive else a.get_conventional_standard_structure())
    def slab(self):
        t=self.ask('Slab','h k l, minimum slab thickness (Å), minimum vacuum (Å)','0 0 1 15 15')
        if t is None:return
        h,k,l,d,v=t.split(); options=surfaces(self.base,(int(h),int(k),int(l)),float(d),float(v))
        if not options:raise ValueError('No slab terminations found.')
        labels=[f'{i}: {s.composition.reduced_formula}, {len(s)} sites, shift {s.shift:.4f}' for i,s in enumerate(options)]
        label,ok=QInputDialog.getItem(self,'Termination','Choose termination',labels,0,False)
        if ok:self.commit(options[labels.index(label)])
    def interface(self):
        path,_=QFileDialog.getOpenFileName(self,'Open aligned upper slab','','Structures (*.cif *.vasp *.poscar);;All files (*)')
        if not path:return
        t=self.ask('Stack slabs','Gap (Å), vacuum (Å), vector mismatch tolerance (%)','2 15 2')
        if t is None:return
        g,v,tol=map(float,t.split()); s,m=stack(self.displayed(),Structure.from_file(path),g,v,tol/100)
        if QMessageBox.question(self,'Confirm coherent stack',f'Upper slab will be strained in plane. Vector mismatches: {m[0]*100:.3f}%, {m[1]*100:.3f}%. Continue?')==QMessageBox.StandardButton.Yes:self.commit(s)
    def symmetry(self):
        t=self.ask('Symmetry','Distance tolerance (Å)','0.01')
        if t is None:return
        a=SpacegroupAnalyzer(self.base,symprec=float(t)); s=a.get_symmetrized_structure()
        lines=[f'{a.get_space_group_symbol()} ({a.get_space_group_number()})',f'Crystal system: {a.get_crystal_system()}',f'Point group: {a.get_point_group_symbol()}','', 'Wyckoff | Species | Equivalent site indices']
        for w,ids in zip(s.wyckoff_symbols,s.equivalent_indices):lines.append(f'{w} | {s[ids[0]].species_string} | {ids}')
        d=QDialog(self); d.setWindowTitle('Symmetry report'); d.resize(650,500); layout=QVBoxLayout(d); text=QPlainTextEdit('\n'.join(lines)); text.setReadOnly(True); layout.addWidget(text); d.exec()
    def multialloy(self):
        t=self.ask('Alloy','Host seed dopant:fraction ...','Al 42 Sc:0.25 Ga:0.125')
        if t is None:return
        host,seed,*parts=t.split(); s,counts=multi_alloy(self.displayed(),host,[p.split(':') for p in parts],int(seed)); self.commit(s); QMessageBox.information(self,'Site counts',str(counts)+'\nUnrelaxed geometry.')
