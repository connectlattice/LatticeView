"""Read-only model details, quick measurements and the command finder."""
import csv
import io
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QEvent, QAbstractTableModel, QModelIndex
from PySide6.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QTableView, QPushButton, QHeaderView, QTextBrowser, QFileDialog, QMessageBox)
from html import escape
from .site_io import label_for

def input_metadata(path):
    if not path or Path(path).suffix.lower()!=".cif":return {}
    from pymatgen.io.cif import CifFile
    blocks=[{k.lower():v for k,v in block.data.items()} for block in CifFile.from_file(str(path)).data.values()]
    blocks=[b for b in blocks if "_atom_site_fract_x" in b]
    if len(blocks)!=1:return {}
    b=blocks[0]
    out={}
    for title,keys in [
        ("Database ID",["_cod_database_code","_database_code_icsd","_database_code_cod"]),
        ("Compound",["_chemical_name_common","_chemical_name_mineral","_chemical_name_systematic"]),
        ("Reported formula",["_chemical_formula_sum"]),
        ("Reported group",["_space_group_name_h-m_alt","_symmetry_space_group_name_h-m"]),
        ("Authors",["_publ_author_name","_citation_author_name"]),
        ("Article",["_publ_section_title","_citation_title"]),
        ("Journal",["_journal_name_full","_journal_name_abbrev","_citation_journal_full"]),
        ("Year",["_journal_year","_citation_year"]),
        ("DOI",["_journal_paper_doi","_citation_doi"])]:
        for key in keys:
            value=b.get(key)
            if isinstance(value,(list,tuple)):value=", ".join(map(str,value))
            if value and value not in ("?","." ):
                out[title]=" ".join(str(value).split())
                break
    return out

def summary(s,group):
    rows=[("Formula",s.composition.reduced_formula),("Input sites",str(len(s)))]
    if hasattr(s,"lattice"):
        rows.extend([("Detected symmetry",group),
                     ("a, b, c (Å)","   ".join(f"{v:.5f}" for v in s.lattice.abc)),
                     ("α, β, γ (°)","   ".join(f"{v:.3f}" for v in s.lattice.angles)),
                     ("Volume",f"{s.volume:.5f} Å³"),("Density",f"{float(s.density):.5f} g/cm³")])
    return rows

class Sites(QAbstractTableModel):
    def __init__(self,s,parent):
        super().__init__(parent)
        self.s=s
        self.periodic=hasattr(s,"lattice")
        self.head=["Index","Label","Species","Occupancy"]+(["x / a","y / b","z / c"] if self.periodic else ["x (Å)","y (Å)","z (Å)"])
    def rowCount(self,parent=QModelIndex()):return 0 if parent.isValid() else len(self.s)
    def columnCount(self,parent=QModelIndex()):return len(self.head)
    def headerData(self,i,orient,role=Qt.ItemDataRole.DisplayRole):
        if role==Qt.ItemDataRole.DisplayRole and orient==Qt.Orientation.Horizontal:return self.head[i]
    def row(self,i):
        site=self.s[i]
        coords=site.frac_coords if self.periodic else site.coords
        return [str(i),label_for(site,i),site.species_string,f"{sum(site.species.values()):.6g}",*[f"{x:.8f}" for x in coords]]
    def data(self,index,role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role==Qt.ItemDataRole.DisplayRole:return self.row(index.row())[index.column()]

def sheet(w):
    d=QDialog(w)
    d.setObjectName("sheet")
    d.resize(840,630)
    d.setWindowTitle("Structure data · "+w.name)
    box=QVBoxLayout(d)
    text=QTextBrowser()
    groups=[("Current model",dict(summary(w.base,w.group)))]
    if w.metadata:groups.append(("Original CIF record",w.metadata))
    if w.notes:groups.append(("Import notes",{"Details":"\n".join(w.notes)}))
    html=""
    for name,fields in groups:
        html+="<h3>"+escape(name)+"</h3><table cellspacing='4'>"
        for label,value in fields.items():
            html+="<tr><td width='145'><b>"+escape(label)+"</b></td><td>"+escape(value).replace("\n","<br>")+"</td></tr>"
        html+="</table>"
    text.setHtml(html)
    box.addWidget(text,3)
    box.addWidget(QLabel("Input sites  ·  fractional coordinates" if w.periodic else "Molecule  ·  Cartesian coordinates"))
    table=QTableView()
    model=Sites(w.base,table)
    table.setModel(model)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    box.addWidget(table,2)
    row=QHBoxLayout()
    box.addLayout(row)
    def csv_data(delim):
        buf=io.StringIO()
        writer=csv.writer(buf,delimiter=delim)
        writer.writerow(model.head)
        for i in range(len(w.base)):writer.writerow(model.row(i))
        return buf.getvalue()
    def save():
        path,_=QFileDialog.getSaveFileName(d,"Export input sites","sites.csv","CSV (*.csv)")
        if path:
            try:Path(path).write_text(csv_data(","),encoding="utf-8-sig",newline="")
            except OSError as e:QMessageBox.warning(d,"Export sites",str(e))
    for label,fn in [("Copy sites",lambda:QApplication.clipboard().setText(csv_data("\t"))),("Save sites as CSV…",save),("Close",d.accept)]:
        btn=QPushButton(label)
        btn.clicked.connect(fn)
        row.addWidget(btn)
    d.exec()

def measure_points(s,ids,nearest):
    if len(ids) not in (2,3,4) or len(set(ids))!=len(ids):raise ValueError("Choose distinct sites.")
    points=np.array([s[i].coords for i in ids],float)
    if nearest and hasattr(s,"lattice"):
        for j in range(len(ids)):
            if j==1:continue
            origin=2 if j==3 else 1
            a,b=s[ids[origin]],s[ids[j]]
            _,image=s.lattice.get_distance_and_image(a.frac_coords,b.frac_coords)
            points[j]+=image@s.lattice.matrix+points[origin]-a.coords
    if len(ids)==4:
        from .periodic_scene import value_measure
        return value_measure(points)[1],points
    u=points[0]-points[1]
    if len(ids)==2:return float(np.linalg.norm(u)),points
    v=points[2]-points[1]
    den=np.linalg.norm(u)*np.linalg.norm(v)
    if den<1e-12:raise ValueError("Choose three sites with nonzero bond lengths.")
    return float(np.degrees(np.arccos(np.clip(u@v/den,-1,1)))),points

class Finder(QDialog):
    def __init__(self,w):
        super().__init__(w)
        self.setWindowTitle("Find a tool")
        self.resize(555,435)
        box=QVBoxLayout(self)
        self.q=QLineEdit()
        self.q.setObjectName("query")
        self.q.setClearButtonEnabled(True)
        self.q.setPlaceholderText("Search tools, e.g. bonds, XRD, density…")
        box.addWidget(self.q)
        self.list=QListWidget()
        self.list.setObjectName("matches")
        box.addWidget(self.list)
        self.empty=QLabel("No matching tools. Try a shorter term.")
        box.addWidget(self.empty)
        self.commands=w.commands
        self.q.installEventFilter(self)
        self.q.textChanged.connect(self.filter)
        self.q.returnPressed.connect(self.run)
        self.list.itemClicked.connect(self.run)
        self.list.itemActivated.connect(self.run)
        self.choice=None
        self.filter("")
        self.q.setFocus()
    def filter(self,query):
        tokens=query.lower().split()
        self.results=[]
        self.list.clear()
        for path,a,keywords in self.commands:
            title=a.text().replace("&","")
            hay=" ".join([path,title,keywords]).lower()
            if a.isEnabled() and all(t in hay for t in tokens):
                self.results.append(a)
                k=a.shortcut().toString()
                self.list.addItem(title+"     ·     "+path+("     "+k if k else ""))
        self.empty.setVisible(not self.results)
        if self.results:self.list.setCurrentRow(0)
    def run(self,*args):
        if self.list.currentRow()>=0:
            self.choice=self.results[self.list.currentRow()]
            self.accept()
    def eventFilter(self,obj,e):
        if e.type()==QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Up,Qt.Key.Key_Down):
            delta=1 if e.key()==Qt.Key.Key_Down else -1
            self.list.setCurrentRow(max(0,min(len(self.results)-1,self.list.currentRow()+delta)))
            return True
        return super().eventFilter(obj,e)
