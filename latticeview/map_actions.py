"""Small front ends for model calculations and periodic field tools."""
import numpy as np
from PySide6.QtWidgets import (QDialog,QFormLayout,QComboBox,QSpinBox,QDialogButtonBox,
    QDoubleSpinBox,QFileDialog,QInputDialog,QLabel,QCheckBox)
from .studio import text_report
from . import map_tools as mt

def table(w,h,z,unit):
    data=np.column_stack((h,z.real,z.imag,abs(z),abs(z)**2))
    lines=["h   k   l     Re F     Im F     |F|     |F|²    ·    F in "+unit]
    lines+=["  ".join(f"{a:.8g}" for a in r) for r in data[:400]]
    if len(data)>400:lines.append(f"First 400 shown. Export all {len(data)} rows as CSV.")
    text_report(w,"Structure factors","\n".join(lines),data,"h,k,l,real,imag,abs_F,abs_F_squared")

def model(w,mode,beam="X-ray"):
    d=QDialog(w)
    d.setWindowTitle(mode)
    form=QFormLayout(d)
    kind=QComboBox()
    kind.addItems(["X-ray","Neutron"])
    kind.setCurrentText(beam)
    form.addRow("Scattering",kind)
    dmin=QDoubleSpinBox()
    dmin.setRange(.1,10)
    dmin.setDecimals(3)
    dmin.setSingleStep(.05)
    dmin.setValue(.8 if mode=="Structure factors" else .35)
    form.addRow("Smallest spacing d (Å)" if mode=="Structure factors" else "Resolution (Å)",dmin)
    wave=QDoubleSpinBox()
    wave.setRange(0,5)
    wave.setDecimals(5)
    wave.setSpecialValueText("Ignore")
    wave.setSingleStep(.1)
    if mode=="Structure factors":
        form.addRow("Anomalous dispersion at λ (Å)",wave)
        wave.setToolTip("Cu Kα1 is 1.54056 Å. Leave at Ignore for neutral-atom factors only.")
    b=QDoubleSpinBox()
    b.setRange(0,100)
    b.setSingleStep(.1)
    form.addRow("Extra isotropic B (Å²)",b)
    form.addRow(QLabel("Input cell with site occupancies and available ADPs.\nNeutral-atom X-rays or natural-isotope neutrons.\nA finite resolution can introduce Fourier ripples."))
    btn=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    btn.accepted.connect(d.accept)
    btn.rejected.connect(d.reject)
    form.addRow(btn)
    if not d.exec():return
    from .powder import indices_to
    h,_=indices_to(w.base.lattice.matrix,dmin.value())
    h=np.vstack(([[0,0,0]],h))
    unit="e" if kind.currentIndex()==0 else "fm"
    z=mt.factors(w.base,h,kind.currentText(),b.value(),wave.value() if wave.value()>0 and kind.currentIndex()==0 else None)
    if mode=="Structure factors":return table(w,h,z,unit)
    p=mode=="Patterson"
    f=mt.synthesis(w.base.lattice.matrix,h,z,4*np.max(abs(h),axis=0)+1,unit,p)
    w.fields(grid=f,structure=None if p or not w.base.is_ordered else w.base,tab=1)

def fourier(w):
    """Import reflections and show the observed, calculated or difference map."""
    from .reflections import KINDS,read_reflections,coefficients,expand
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    path,_=QFileDialog.getOpenFileName(w,"Open reflections for the current cell","","Reflections (*.fcf *.csv *.txt *.hkl);;All files (*)")
    if not path:return
    h,fo,fc=read_reflections(path)
    d=QDialog(w)
    d.setWindowTitle("Fourier synthesis")
    form=QFormLayout(d)
    form.addRow(QLabel(f"{len(h)} reflections, "+("Fo and Fc" if fo is not None else "Fc only")))
    kind=QComboBox()
    kind.addItems(KINDS)
    kind.setCurrentIndex(2 if fo is not None else 1)
    kind.setEnabled(fo is not None)
    form.addRow("Map",kind)
    unit=QComboBox()
    unit.addItems(["e","fm"])
    form.addRow("Amplitudes in",unit)
    sym=QCheckBox("Generate symmetry equivalents")
    sym.setChecked(True)
    sym.setToolTip("Uses the space group detected for the open structure.")
    form.addRow(sym)
    f000=QDoubleSpinBox()
    f000.setRange(-1e6,1e6)
    f000.setDecimals(3)
    form.addRow("F(000), 0 leaves the mean at zero",f000)
    btn=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    btn.accepted.connect(d.accept)
    btn.rejected.connect(d.reject)
    form.addRow(btn)
    if not d.exec():return
    z=coefficients(fo,fc,kind.currentIndex())
    ops=[(o.rotation_matrix,o.translation_vector) for o in SpacegroupAnalyzer(w.base,symprec=.01).get_symmetry_operations()] if sym.isChecked() else [(np.eye(3),np.zeros(3))]
    h,z=expand(h,z,ops)
    if f000.value():
        zero=(h==0).all(axis=1)
        h=np.vstack((h[~zero],[[0,0,0]]))
        z=np.append(z[~zero],f000.value())
    n=np.maximum(4*np.max(abs(h),axis=0)+1,31)
    f=mt.synthesis(w.base.lattice.matrix,h,z,n,unit.currentText())
    f.name=KINDS[kind.currentIndex()]
    w.fields(grid=f,structure=w.base if w.base.is_ordered else None,tab=1)

def madelung(w):
    s=w.base
    if len(s)>400:raise ValueError("Choose an input cell of up to 400 sites.")
    charges=w.ask_charges("Site potentials and Madelung energy")
    if charges is None:return
    energy,data=mt.electrostatic(s,charges)
    w.log_event(f"Point-charge energy  {energy:.9g} eV per input cell")
    units=max(1,s.composition.get_reduced_composition_and_factor()[1])
    lines=[f"Energy   {energy:.9g} eV per input cell",f"Energy   {energy/units:.9g} eV per formula unit   ({energy/units*.0964853321:.6g} MJ/mol)","",
           "Index   charge (e)   potential (V)   contribution (eV)"]
    lines+=["  ".join(f"{a:.8g}" for a in r) for r in data]
    text_report(w,"Site potentials and Madelung energy","\n".join(lines),data,"index,charge_e,potential_V,energy_eV")

def field_action(d,action):
    f=d.require()
    if action=="patterson":d.select(mt.grid_patterson(f))
    elif action=="energies":d.add([(v,d.structure) for v in mt.energies(f)])
    elif action=="factors":
        hi=min(20,(min(f.values.shape)-1)//2)
        if hi<1:raise ValueError("Grid requires at least 3 samples per axis.")
        n,ok=QInputDialog.getInt(d,"Grid structure factors","Index limit relative to grid origin",min(hi,5),1,hi)
        if ok:
            h=mt.indices(n)
            table(d,h,mt.grid_factors(f,h),f.unit+" Å³")
    else:getattr(d,action)()
