"""Original tabular site and typed-object rule editors for LatticeView."""
import copy
import numpy as np
from scipy.spatial import cKDTree
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QTableWidget,
    QTableWidgetItem,QMessageBox,QDialogButtonBox,QHeaderView,QAbstractItemView)
from .site_science import (parse_species,format_species,covariance_from_entry,validate_label,
    validate_style,optional_float,finite_vector,BondRule,PolyRule,validate_covariance,six)
from .site_io import LABEL,ADP,STYLE,MOMENT,COMPONENT_LABELS,label_for,species_map

def truth(text):
    t=str(text).strip().lower()
    if t in ("yes","true","1","on"):return True
    if t in ("no","false","0","off"):return False
    raise ValueError("Use yes or no for visibility/edges.")

def display_number(x):
    return "" if x is None else f"{x:.10g}"

def vec_text(x):
    return "" if x is None else " ".join(f"{v:.10g}" for v in x)

def populate(table,rows):
    table.setRowCount(len(rows))
    for i,row in enumerate(rows):
        for j,v in enumerate(row):table.setItem(i,j,QTableWidgetItem(str(v)))

def values(table,i):
    return [table.item(i,j).text().strip() if table.item(i,j) is not None else "" for j in range(table.columnCount())]

def table_setup(table,headers):
    table.setColumnCount(len(headers)); table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.verticalHeader().setDefaultSectionSize(28)
    table.setAlternatingRowColors(True)

def remove_rows(table):
    ids=sorted({item.row() for item in table.selectedItems()},reverse=True)
    for i in ids:table.removeRow(i)

def button(row,title,func):
    b=QPushButton(title); b.clicked.connect(func); row.addWidget(b); return b

class SiteEditor(QDialog):
    HEADERS=["Label","Species : occupancy","fₐ","fᵦ","f𝚌","ADP type","ADP value(s) (Å²)","Color override","Radius (Å)","Opacity","Visible","Moment (µB, Cartesian)"]
    def __init__(self,parent,structure):
        super().__init__(parent); self.setWindowTitle("LatticeView · Site workbench"); self.resize(1400,640)
        self.structure=structure; self.result_structure=None
        layout=QVBoxLayout(self)
        note=QLabel("One row per crystallographic site in the input cell. A mixed site uses e.g. Al:0.67, Sc:0.33. The total must be ≤ 1; unused occupancy is a vacancy. Species can include oxidation states (Fe2+, O2-).")
        note.setWordWrap(True); layout.addWidget(note)
        note=QLabel("ADP: none, Uiso, Biso, Ucart, Ucif or Bcif. Enter one isotropic value or six tensor entries (11 22 33 12 13 23). Ucart is Cartesian; Ucif/Bcif use crystallographic axes. Leave style fields and moment blank to use defaults.")
        note.setWordWrap(True); layout.addWidget(note)
        self.table=QTableWidget(); table_setup(self.table,self.HEADERS); layout.addWidget(self.table)
        for j,w in enumerate((130,200,90,90,90,90,220,110,95,85,70,170)):self.table.setColumnWidth(j,w)
        rows=[]
        for i,s in enumerate(structure):
            p=s.properties; style=p.get(STYLE) or {}; u=p.get(ADP)
            rows.append([label_for(s,i),format_species(species_map(s)),*(display_number(v) for v in s.frac_coords),
                "Ucart" if u is not None else "none",vec_text(six(u)) if u is not None else "",
                style.get("color",""),display_number(style.get("radius")),display_number(style.get("opacity")),
                "yes" if style.get("visible",True) else "no",vec_text(p.get(MOMENT))])
        populate(self.table,rows)
        for i in range(len(rows)):self.table.item(i,0).setData(Qt.ItemDataRole.UserRole,i)
        actions=QHBoxLayout(); layout.addLayout(actions)
        button(actions,"Add site",self.add_site);button(actions,"Duplicate selected",self.duplicate);button(actions,"Remove selected",lambda:remove_rows(self.table))
        button(actions,"Validate",self.validate_only); actions.addStretch()
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).setText("Apply to crystal")
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.apply)
        buttons.rejected.connect(self.reject);layout.addWidget(buttons)

    def append(self,row,index=None):
        i=self.table.rowCount();self.table.insertRow(i)
        for j,v in enumerate(row):self.table.setItem(i,j,QTableWidgetItem(str(v)))
        if index is not None:self.table.item(i,0).setData(Qt.ItemDataRole.UserRole,index)
        self.table.scrollToItem(self.table.item(i,0))

    def add_site(self):
        self.append([f"Site{self.table.rowCount()+1}","N:1","0","0","0","none","","","","","yes",""])

    def duplicate(self):
        for i in sorted({a.row() for a in self.table.selectedItems()}):
            row=values(self.table,i);row[0]+="_copy"
            self.append(row,self.table.item(i,0).data(Qt.ItemDataRole.UserRole))

    def build(self):
        from pymatgen.core import Structure
        n=self.table.rowCount()
        if not 1<=n<=10000:raise ValueError("The input cell must contain 1–10,000 sites.")
        species=[]; coords=[]; properties=[]
        for i in range(n):
            try:
                label,sp,x,y,z,kind,adp,color,radius,opacity,visible,moment=values(self.table,i)
                label=validate_label(label); occ=parse_species(sp)
                xyz=finite_vector([float(x),float(y),float(z)],3)%1
                u=covariance_from_entry(kind,adp,self.structure.lattice.matrix)
                style=validate_style(color,optional_float(radius),optional_float(opacity),truth(visible))
                mom=finite_vector([float(v) for v in moment.replace(","," ").split()],3).tolist() if moment else None
                old=self.table.item(i,0).data(Qt.ItemDataRole.UserRole)
                p=copy.deepcopy(self.structure[old].properties) if isinstance(old,int) and 0<=old<len(self.structure) else {}
                if old is None or label!=label_for(self.structure[old],old) or occ!=species_map(self.structure[old]):
                    p.pop(COMPONENT_LABELS,None)
                p.update({LABEL:label,ADP:None if u is None else u.tolist(),STYLE:style,MOMENT:mom})
                species.append(occ);coords.append(xyz);properties.append(p)
            except Exception as exc:raise ValueError(f"Row {i+1}: {exc}") from exc
        # Detect exact/nearly coincident periodic centers; components should be
        # in a single mixed-site row instead of occupying duplicate centers.
        coords=np.array(coords); coords[coords>=1.]=0.; lat=self.structure.lattice.matrix
        smin=np.linalg.svd(lat,compute_uv=False)[-1]
        near=cKDTree(coords,boxsize=1.).query_pairs(min(.001/max(smin,1e-12),.5))
        for i,j in near:
            delta=coords[i]-coords[j];delta-=np.rint(delta)
            if np.linalg.norm(delta@lat)<.001:raise ValueError(f"Rows {i+1} and {j+1} coincide. Combine their occupations into one site or change coordinates.")
        keys=set().union(*(p.keys() for p in properties)); props={k:[p.get(k) for p in properties] for k in keys}
        return Structure(self.structure.lattice,species,coords,site_properties=props,to_unit_cell=True)

    def validate_only(self):
        try:st=self.build(); QMessageBox.information(self,"Site validation",f"{len(st)} unique site rows; composition: {st.composition.formula}. All entered occupancies and ADPs are valid.")
        except Exception as exc:QMessageBox.warning(self,"Site validation",str(exc))

    def apply(self):
        try:self.result_structure=self.build();self.accept()
        except Exception as exc:QMessageBox.warning(self,"Site validation",str(exc))

class RuleEditor(QDialog):
    """Ordered rules; first matching pair wins for bonds. Polyhedra are directed center→neighbor."""
    def __init__(self,parent,rules,poly=False):
        super().__init__(parent);self.poly=poly;self.result_rules=None
        self.setWindowTitle("LatticeView · "+("Coordination styles" if poly else "Bond rules"))
        self.resize(1050,500); layout=QVBoxLayout(self)
        label=QLabel("Selectors: element symbol (Al), explicit site label (@Al1), or wildcard (*). Distances are Å. "+
            ("Each enabled rule constructs convex hulls from its periodic neighbor sites." if poly else
             "Rules are evaluated top to bottom; the first match wins, even if hidden. Unmatched pairs are omitted. Mixed sites yield possible site-center connections, not an instantaneous alloy."))
        label.setWordWrap(True);layout.addWidget(label)
        self.table=QTableWidget(); headers=["Center","Neighbor","Min (Å)","Max (Å)","Color","Opacity","Edges","Visible"] if poly else ["Endpoint A","Endpoint B","Min (Å)","Max (Å)","Color","Tube radius (Å)","Opacity","Visible"]
        table_setup(self.table,headers);layout.addWidget(self.table)
        rows=[]
        for r in rules:
            if poly:rows.append([r.center,r.neighbor,r.minimum,r.maximum,r.color,r.opacity,"yes" if r.edges else "no","yes" if r.visible else "no"])
            else:rows.append([r.first,r.second,r.minimum,r.maximum,r.color,r.radius,r.opacity,"yes" if r.visible else "no"])
        populate(self.table,rows)
        controls=QHBoxLayout();layout.addLayout(controls)
        button(controls,"Add rule",self.add);button(controls,"Remove selected",lambda:remove_rows(self.table));button(controls,"Move up",lambda:self.move(-1));button(controls,"Move down",lambda:self.move(1));controls.addStretch()
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons)
        buttons.accepted.connect(self.apply);buttons.rejected.connect(self.reject)

    def add(self):
        i=self.table.rowCount();self.table.insertRow(i)
        row=["Al","N","1.5","2.3","#e6ac54",".35","yes","yes"] if self.poly else ["Al","N","1.5","2.3","#aab4c0",".075","1","yes"]
        for j,v in enumerate(row):self.table.setItem(i,j,QTableWidgetItem(v))

    def move(self,delta):
        i=self.table.currentRow();j=i+delta
        if 0<=i<self.table.rowCount() and 0<=j<self.table.rowCount():
            a,b=values(self.table,i),values(self.table,j)
            for row,vals in ((i,b),(j,a)):
                for k,v in enumerate(vals):self.table.setItem(row,k,QTableWidgetItem(v))
            self.table.selectRow(j)

    def apply(self):
        try:
            if self.table.rowCount()>100:raise ValueError("At most 100 rules.")
            rules=[]
            for i in range(self.table.rowCount()):
                a,b,lo,hi,color,x,y,v=values(self.table,i)
                try:
                    if self.poly:r=PolyRule(a,b,float(lo),float(hi),color,float(x),truth(y),truth(v))
                    else:r=BondRule(a,b,float(lo),float(hi),color,float(x),float(y),truth(v))
                    rules.append(r)
                except Exception as exc:raise ValueError(f"Rule {i+1}: {exc}") from exc
            self.result_rules=rules;self.accept()
        except Exception as exc:QMessageBox.warning(self,"Invalid rule",str(exc))
