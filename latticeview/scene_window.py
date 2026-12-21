"""v1.3 additions to the successfully launchable Crystal Workbench."""
import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QInputDialog,QMessageBox
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from .crystal_window import CrystalWindow
from .site_io import MOMENT,STYLE,species_map,label_for
from .vector_symmetry import POLAR,AXIAL,propagate_orbit
from .scene_composer import SceneComposer

class SceneWindow(CrystalWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LatticeView 1.4.0 alpha — Field Studio")
        m=self.menuBar().addMenu("Periodic scene")
        self.action(m,"Open multi-phase scene composer",self.phase_studio)
        self.action(m,"Symmetry-propagated vector or moment",self.propagate_vector)
        self.action(m,"Clear polar and axial vectors",self.clear_polar_vectors)
        self.action(m,"Legacy phase composition (ordered cells)",self.legacy_phase_studio)
    def phase_studio(self):
        if not self.periodic:raise ValueError("Open a periodic crystal first.")
        d=SceneComposer(self)
        try:d.exec()
        finally:d.plot.close();d.deleteLater()
    def legacy_phase_studio(self):super().phase_studio()
    def propagate_vector(self):
        if not self.periodic:raise ValueError("Open a periodic crystal first.")
        s=self.base
        labels=[f"#{i}: {label_for(a,i)} | {a.species_string}" for i,a in enumerate(s)]
        source,ok=QInputDialog.getItem(self,"Vector source","Input-cell site (not displayed supercell image)",labels,0,False)
        if not ok:return
        index=labels.index(source)
        kind,ok=QInputDialog.getItem(self,"Vector type","Select physical transformation law",["magnetic","polar","axial"],0,False)
        if not ok:return
        key={"magnetic":MOMENT,"polar":POLAR,"axial":AXIAL}[kind]
        existing=s[index].properties.get(key)
        v,ok=QInputDialog.getText(self,"Cartesian vector","x y z (μB for magnetic; declared vector units otherwise)",text=" ".join(map(str,existing)) if existing is not None else "0 0 1")
        if not ok:return
        vector=list(map(float,v.split()))
        mode,ok=QInputDialog.getItem(self,"Operation model","Select symmetry operations (spatial symmetry is not a magnetic space group)",["Explicit user operations, with time reversal","Detected structural symmetry (+1 time)"],0,False)
        if not ok:return
        ops=[]
        if mode.startswith("Detected"):
            if QMessageBox.question(self,"Structural operations","Use every detected nonmagnetic spatial operation with time sign +1? This imposes the structural symmetry on the vector model, not a magnetic space-group determination.")!=QMessageBox.StandardButton.Yes:return
            a=SpacegroupAnalyzer(s,symprec=.001)
            ops=[(op.rotation_matrix,op.translation_vector,1) for op in a.get_symmetry_operations(cartesian=False)]
        else:
            t,ok=QInputDialog.getMultiLineText(self,"Explicit operation list","Each row: fractional x,y,z operation ; time sign +1 or -1. Example: x,y,z; +1. The supplied list is applied, not closed into a full group.","x,y,z; +1")
            if not ok:return
            for row in t.splitlines():
                if not row.strip():continue
                operation,ts=row.rsplit(";",1);op=SymmOp.from_xyz_str(operation.strip())
                ops.append((op.rotation_matrix,op.translation_vector,int(ts.strip())))
        tolerance,ok=QInputDialog.getDouble(self,"Site matching","Fractional matching tolerance",.0005,.000001,.01,6)
        if not ok:return
        result=propagate_orbit(s.frac_coords,s.lattice.matrix,[species_map(a) for a in s],index,vector,ops,kind,tolerance)
        values=list(s.site_properties.get(key,[None]*len(s)))
        conflicting=[j for j,x in result.items() if values[j] is not None and not np.allclose(values[j],x,atol=1e-7)]
        if conflicting and QMessageBox.question(self,"Replace existing vectors",f"Replace {len(conflicting)} previously assigned vectors in this orbit? Undo restores them.")!=QMessageBox.StandardButton.Yes:return
        self.checkpoint();s=s.copy()
        for j,x in result.items():values[j]=x.tolist()
        s.add_site_property(key,values);self.base=s;self.show_moments=True;self.draw()
        QMessageBox.information(self,"Vector orbit",f"Assigned {len(result)} occupation-matched sites. No incompatible special-position vectors were averaged.")
    def clear_polar_vectors(self):
        if not self.periodic:return
        if QMessageBox.question(self,"Clear vectors","Remove all polar and time-even axial vectors from the input cell? Undo restores them.")!=QMessageBox.StandardButton.Yes:return
        self.checkpoint()
        for key in (POLAR,AXIAL):
            if key in self.base.site_properties:self.base.remove_site_property(key)
        self.draw()
    def render_additions(self,s):
        super().render_additions(s)
        if not self.periodic or not self.show_moments:return
        count=0
        for i,a in enumerate(s):
            if not (a.properties.get(STYLE) or {}).get("visible",True):continue
            for key,color in ((POLAR,"#72d1be"),(AXIAL,"#c19af2")):
                v=a.properties.get(key)
                if v is None:continue
                v=np.asarray(v,float)
                if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-9:continue
                count+=1
                if count>2500:raise ValueError("Vector display limit: 2,500 polar/axial vectors.")
                self.plot.add_mesh(pv.Arrow(start=a.coords,direction=v,scale=np.linalg.norm(v)*self.moment_scale),color=color,name=f"{key}_{i}")
