"""Original LatticeView Scene Composer: periodic phase layers and persistent
measurements. Source crystal documents are never mutated by this workspace."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation
from pyvistaqt import QtInteractor
from pymatgen.core import Element
from PySide6.QtWidgets import (QDialog,QHBoxLayout,QVBoxLayout,QFormLayout,QWidget,QLabel,
    QPushButton,QListWidget,QDoubleSpinBox,QCheckBox,QFileDialog,QMessageBox,QScrollArea,
    QTabWidget,QInputDialog,QComboBox)
from .scenes import place_points
from .scene_document import SceneDocument,PhaseData,SiteRef,Measurement,phase_from_structure
from .periodic_scene import (ClipPlane,periodic_edges,bond_segments,box_edges,plane_polygon,
    repeat_segment,adjacency)
from .site_science import (symbol_weights,occupancy_sectors,ellipsoid_vertices,
    ellipsoid_axes,convex_coordination,choose_rule)
from .connectivity import periodic_components,hydrogen_bonds
from .editor_dialogs import RuleEditor
from .site_io import read_structure
from .studio import text_report
from .viewer import COLORS

LAYER_COLORS=["#83bfd9","#edbd7a","#84cbb0","#bd9bd8","#df8989"]

def whole_bonds(points,atoms):
    """Keep segments whose two ends are drawn atoms, so no bond ends in empty space."""
    if not len(points) or not len(atoms):return np.empty((0,3))
    from scipy.spatial import cKDTree
    d,_=cKDTree(np.asarray(atoms,float)).query(points)
    keep=(d.reshape(-1,2)<1e-4).all(axis=1)
    return points.reshape(-1,2,3)[keep].reshape(-1,3)

class SceneComposer(QDialog):
    def __init__(self,parent,document=None):
        super().__init__(parent);self.setWindowTitle("LatticeView · Periodic Scene Composer");self.resize(1280,790)
        self.doc=SceneDocument(colors=dict(parent.colors)); self.pending=[];self.visible_atoms={}
        self.hbond_cache={};self.highlight=None;self.refreshing=False
        root=QHBoxLayout(self);side=QWidget();side.setMaximumWidth(365);col=QVBoxLayout(side);root.addWidget(side)
        top=QHBoxLayout();col.addLayout(top)
        self.btn(top,"Open scene",self.open_scene);self.btn(top,"Save scene",self.save_scene)
        self.tabs=QTabWidget();col.addWidget(self.tabs,1)
        self.layer_page=QWidget();tab=QVBoxLayout(self.layer_page);self.tabs.addTab(self.layer_page,"Layers")
        self.layers=QListWidget();self.layers.setMaximumHeight(135);tab.addWidget(self.layers)
        grid=QHBoxLayout();tab.addLayout(grid)
        self.btn(grid,"Add current",self.add_current);self.btn(grid,"Import phase",self.add_import)
        grid=QHBoxLayout();tab.addLayout(grid)
        self.btn(grid,"Rename",self.rename);self.btn(grid,"Remove",self.remove_layer)
        scroll=QScrollArea();scroll.setWidgetResizable(True);tab.addWidget(scroll,1);pane=QWidget();scroll.setWidget(pane);form=QFormLayout(pane)
        self.bound_controls=[]
        for axis in "abc":
            row=QHBoxLayout();lo=self.spin(-100,100,0,3,.25);hi=self.spin(-100,100,1,3,.25)
            self.bound_controls.append((lo,hi));row.addWidget(lo);row.addWidget(QLabel("to"));row.addWidget(hi);form.addRow(f"Fractional {axis}",row)
        self.transforms=[]
        for label in ("Rot X (°)","Rot Y (°)","Rot Z (°)","Shift X (Å)","Shift Y (Å)","Shift Z (Å)"):
            w=self.spin(-10000,10000,0,3,1);self.transforms.append(w);form.addRow(label,w)
        self.opacity=self.spin(.05,1,1,2,.05);form.addRow("Layer opacity",self.opacity)
        self.prob=self.spin(1,99,50,1,5);form.addRow("Ellipsoid probability (%)",self.prob)
        self.vscale=self.spin(.001,10,.3,3,.05);form.addRow("Vector scale (Å / unit)",self.vscale)
        self.flags={}
        for key,label in (("visible","Visible"),("inclusive","Atoms on the upper faces"),("labels","Show site labels"),
                          ("ellipsoids","Displacement ellipsoids"),("show_moments","Show vectors"),("show_bonds","Show bonds"),("show_hbonds","Show H-bond candidates")):
            c=QCheckBox(label);self.flags[key]=c;form.addRow(c)
        self.btn(form,"Apply layer parameters",self.apply_layer)
        self.btn(form,"Indexed clipping planes",self.edit_planes)
        self.btn(form,"Bond rules",self.edit_bonds)
        self.btn(form,"Polyhedron rules",self.edit_poly)
        note=QLabel("Bounds and plane offsets are fractional in this layer's input cell. Crop acts on atom centers and line segments; convex hulls stay complete.");note.setWordWrap(True);form.addRow(note)
        self.geometry_page=QWidget();g=QVBoxLayout(self.geometry_page);self.tabs.addTab(self.geometry_page,"Measure")
        note=QLabel("Select 2, 3 or 4 distinct explicit atomic images, in order. Measurements use world coordinates, including phase translations and rotations.");note.setWordWrap(True);g.addWidget(note)
        self.btn(g,"Enable pick (right-click nearest atom)",self.enable_pick)
        self.btn(g,"Select exact visible atom",self.choose_atom)
        self.picks=QListWidget();self.picks.setMaximumHeight(128);g.addWidget(self.picks)
        row=QHBoxLayout();g.addLayout(row);self.btn(row,"Undo pick",self.pop_pick);self.btn(row,"Clear",self.clear_picks)
        self.btn(g,"Store measurement",self.store_measure)
        self.measures=QListWidget();g.addWidget(self.measures,1)
        self.btn(g,"Remove selected measurement",self.remove_measure);self.btn(g,"Export measurement CSV",self.export_measurements)
        net=QWidget();n=QVBoxLayout(net);self.tabs.addTab(net,"Networks")
        note=QLabel("Analyze the selected phase's periodic graph using its typed distance rules. Winding rank 0 = finite cluster; ranks 1–3 = periodic network dimension.");note.setWordWrap(True);n.addWidget(note)
        self.btn(n,"Connected components / CN networks",self.network_report)
        self.btn(n,"Highlight connected component",self.highlight_component)
        self.btn(n,"Clear highlight",self.clear_highlight)
        self.btn(n,"Configure geometric H-bonds",self.configure_hbonds)
        self.btn(n,"H-bond geometry report",self.hbond_report)
        self.btn(n,"Polyhedron volume report",self.poly_report)
        n.addStretch()
        row=QHBoxLayout();col.addLayout(row);self.btn(row,"Fit view",lambda:self.plot.reset_camera());self.btn(row,"Projection",self.toggle_projection);self.btn(row,"Export PNG",self.export_image)
        self.summary=QLabel(" ");self.summary.setWordWrap(True);col.addWidget(self.summary)
        self.plot=QtInteractor(self);root.addWidget(self.plot.interactor,1);self.plot.set_background("#0a212a")
        self.layers.currentRowChanged.connect(self.populate_layer)
        if document is None:self.add_current()
        else:
            self.doc=document
            self.set_layers(0)
            self.render(reset=True)
            if self.doc.camera:
                self.plot.camera_position=self.doc.camera["position"]
                self.plot.camera.parallel_scale=self.doc.camera["parallel_scale"]
                self.plot.render()

    def btn(self,layout,label,fn):
        b=QPushButton(label);b.clicked.connect(lambda checked=False,f=fn:self.safe(f))
        if isinstance(layout,QFormLayout):layout.addRow(b)
        else:layout.addWidget(b)
        return b
    def spin(self,lo,hi,value,decimals,step):
        w=QDoubleSpinBox();w.setRange(lo,hi);w.setDecimals(decimals);w.setValue(value);w.setSingleStep(step);return w
    def safe(self,fn):
        try:fn()
        except Exception as exc:QMessageBox.warning(self,"Scene Composer",str(exc))
    def phase(self):
        i=self.layers.currentRow()
        if not 0<=i<len(self.doc.phases):raise ValueError("Select a phase first.")
        return self.doc.phases[i]
    def set_layers(self,index=None):
        self.layers.blockSignals(True);self.layers.clear()
        for i,p in enumerate(self.doc.phases):self.layers.addItem(f"{i+1} · {p.name}")
        if self.doc.phases:self.layers.setCurrentRow(min(len(self.doc.phases)-1,max(0,index if index is not None else len(self.doc.phases)-1)))
        self.layers.blockSignals(False);self.populate_layer(self.layers.currentRow())
    def populate_layer(self,index):
        if not 0<=index<len(self.doc.phases):return
        p=self.doc.phases[index]
        for controls,vs in zip(self.bound_controls,p.bounds):
            for w,v in zip(controls,vs):w.setValue(v)
        for w,v in zip(self.transforms,p.angles+p.shift):w.setValue(v)
        self.opacity.setValue(p.opacity);self.prob.setValue(p.probability*100);self.vscale.setValue(p.vector_scale)
        for k,w in self.flags.items():w.setChecked(getattr(p,k))
    def add_phase(self,p):
        if len(self.doc.phases)>=12 or sum(len(x.sites) for x in self.doc.phases)+len(p.sites)>10000:raise ValueError("Scene limit: 12 phases and 10,000 source sites.")
        self.doc.phases.append(p)
        try:self.render(reset=True)
        except Exception:
            self.doc.phases.pop();self.render(reset=True);raise
        self.set_layers(len(self.doc.phases)-1)
    def add_current(self):
        w=self.parentWidget()
        if not w.periodic:raise ValueError("Open a periodic crystal in the main viewer first.")
        if hasattr(w,"active_rules"):rules=w.active_rules(w.base)
        else:
            from .bonding import automatic_rules
            rules=automatic_rules({el for a in w.base for el in symbol_weights({str(k):float(v) for k,v in a.species.items()})})
        p=phase_from_structure(w.base,w.name, bounds=[[0,v.value()] for v in w.reps],
            bond_rules=list(rules),inclusive=True,poly_rules=list(w.poly_rules),show_bonds=w.bonds.isChecked(),
            labels=w.labels,ellipsoids=w.mode.currentIndex()==2,probability=w.adp_probability,
            show_moments=w.show_moments,vector_scale=w.moment_scale)
        self.add_phase(p)
    def add_import(self):
        path,_=QFileDialog.getOpenFileName(self,"Import independent crystal phase","","Structures (*.cif *.vasp *.poscar POSCAR CONTCAR);;All files (*)")
        if path:
            s,notes=read_structure(path)
            from .bonding import automatic_rules
            self.add_phase(phase_from_structure(s,Path(path).name,inclusive=True,bond_rules=automatic_rules({el for a in s for el in symbol_weights({str(k):float(v) for k,v in a.species.items()})})))
            if notes:text_report(self,"CIF metadata import notes","\n".join(notes[:100]))
    def replace_phase(self,p):
        i=self.layers.currentRow();old=self.doc.phases[i];self.doc.phases[i]=p
        try:self.render()
        except Exception:self.doc.phases[i]=old;self.render();raise
        self.populate_layer(i)
    def rename(self):
        p=self.phase();t,ok=QInputDialog.getText(self,"Phase name","Name",text=p.name)
        if ok:
            data=asdict(p);data["name"]=t;self.replace_phase(PhaseData(**data));self.set_layers(self.layers.currentRow())
    def remove_layer(self):
        p=self.phase()
        if QMessageBox.question(self,"Remove phase","Remove the phase and all measurements that reference it?")==QMessageBox.StandardButton.Yes:
            self.doc.remove_phase(p.id);self.pending=[r for r in self.pending if r.phase!=p.id];self.highlight=None
            self.set_layers();self.render(reset=True)
    def apply_layer(self):
        p=self.phase();d=asdict(p)
        d.update(bounds=[[lo.value(),hi.value()] for lo,hi in self.bound_controls],
                 angles=[w.value() for w in self.transforms[:3]],shift=[w.value() for w in self.transforms[3:]],
                 opacity=self.opacity.value(),probability=self.prob.value()/100,vector_scale=self.vscale.value(),
                 **{k:w.isChecked() for k,w in self.flags.items()})
        self.replace_phase(PhaseData(**d))
    def edit_planes(self):
        p=self.phase()
        old="\n".join(" ".join(map(str,(*r.hkl,r.offset)))+" "+("below" if r.keep_below else "above")+" "+("clip" if r.enabled else "guide")+" "+("show" if r.show else "hide") for r in p.planes)
        t,ok=QInputDialog.getMultiLineText(self,"Indexed planes","Each row: h k l offset below|above clip|guide show|hide. Example: 0 0 1 0.5 below clip show. Empty removes planes.",old)
        if not ok:return
        planes=[]
        for row in t.splitlines():
            if not row.strip():continue
            h,k,l,off,side,enabled,show=row.split()
            if side not in ("below","above") or enabled not in ("clip","guide") or show not in ("show","hide"):raise ValueError("Invalid plane flags.")
            planes.append(ClipPlane((float(h),float(k),float(l)),float(off),side=="below",enabled=="clip",show=="show"))
        d=asdict(p);d["planes"]=planes;self.replace_phase(PhaseData(**d))
    def edit_bonds(self):
        p=self.phase();d=RuleEditor(self,p.bond_rules)
        if d.exec():
            data=asdict(p);data["bond_rules"]=d.result_rules;data["show_bonds"]=True;self.replace_phase(PhaseData(**data))
    def edit_poly(self):
        p=self.phase();d=RuleEditor(self,p.poly_rules,poly=True)
        if d.exec():
            data=asdict(p);data["poly_rules"]=d.result_rules;self.replace_phase(PhaseData(**data))
    def configure_hbonds(self):
        p=self.phase();o=p.hbond_options
        old=f"{','.join(o['donors'])}; {','.join(o['acceptors'])}; {o['dh_max']} {o['ha_max']} {o['da_max']} {o['angle_min']}"
        t,ok=QInputDialog.getText(self,"Hydrogen-bond criteria","Donor selectors; acceptor selectors; D–H max, H···A max, D···A max (Å), D–H···A min (°)",text=old)
        if not ok:return
        a,b,c=t.split(";");dh,ha,da,angle=map(float,c.split())
        opt=dict(donors=[x.strip() for x in a.split(",")],acceptors=[x.strip() for x in b.split(",")],dh_max=dh,ha_max=ha,da_max=da,angle_min=angle)
        d=asdict(p);d.update(hbond_options=opt,show_hbonds=True);self.replace_phase(PhaseData(**d))
    def graph_edges(self,p):
        if not p.bond_rules:return []
        candidates=periodic_edges(p.frac,p.lattice,max(r.maximum for r in p.bond_rules));ids=p.identities
        selected=[]
        for e in candidates:
            r=choose_rule(p.bond_rules,ids[e.i],ids[e.j],e.distance)
            if r is not None and p.bond_rules[r].visible:selected.append(e)
        return selected
    def network_report(self):
        p=self.phase();components=periodic_components(len(p.sites),self.graph_edges(p))
        lines=["Geometric periodic graph: active typed rules; hidden site appearance does not change topology. Mixed-site edges are possible, not occupation-weighted."];rows=[]
        for i,c in enumerate(components):
            lines.append(f"Component {i+1}: {len(c.sites)} source sites | rank {c.dimension} | winding vectors {c.winding_vectors}")
            for j in c.sites:
                lines.append(f"  {j}: {p.sites[j].label}, representative image {c.images[j]}");rows.append([i+1,j,c.dimension,*c.images[j]])
        text_report(self,"Periodic connectivity","\n".join(lines),np.array(rows), "component,site_index,periodic_dimension,image_a,image_b,image_c")
    def highlight_component(self):
        p=self.phase();c=periodic_components(len(p.sites),self.graph_edges(p))
        n,ok=QInputDialog.getInt(self,"Highlight component","Component number (see connectivity report)",1,1,len(c))
        if ok:self.highlight=(p.id,set(c[n-1].sites));self.render()
    def clear_highlight(self):self.highlight=None;self.render()
    def calculate_hbonds(self,p):
        o=p.hbond_options;raw=periodic_edges(p.frac,p.lattice,max(o["dh_max"],o["ha_max"]))
        return hydrogen_bonds(p.frac,p.lattice,p.identities,raw,**o)
    def hbond_report(self):
        p=self.phase();rows=self.calculate_hbonds(p)
        lines=["Geometric candidates only. H is the reference-cell image; donor and acceptor use the explicit images below."]
        data=[]
        for r in rows:
            lines.append(f"{p.sites[r.donor].label}{r.donor_image}–{p.sites[r.hydrogen].label}···{p.sites[r.acceptor].label}{r.acceptor_image}: D–H {r.dh:.4f} Å, H···A {r.ha:.4f} Å, D···A {r.da:.4f} Å, angle {r.angle:.3f}°")
            data.append([r.donor,r.hydrogen,r.acceptor,*r.donor_image,*r.acceptor_image,r.dh,r.ha,r.da,r.angle])
        if not rows:lines.append("No candidates satisfy the specified criteria.")
        text_report(self,"Hydrogen-bond candidates","\n".join(lines),np.asarray(data).reshape(-1,13) if data else None,"donor,H,acceptor,D_ia,D_ib,D_ic,A_ia,A_ib,A_ic,D_H_Angstrom,H_A_Angstrom,D_A_Angstrom,angle_deg")
    def poly_report(self):
        data=getattr(self,"poly_stats",[])
        if not data:QMessageBox.information(self,"Coordination","No rule-generated visible hulls.");return
        lines=["Full hulls around displayed centers, not geometrically truncated by clipping planes."];rows=[]
        for phase_id,i,image,rule,cn,v in data:
            p=self.doc.phase(phase_id);idx=self.doc.phases.index(p)
            lines.append(f"{p.name} / {p.sites[i].label}{image}: rule {rule+1}, CN {cn}, volume {v:.6g} Å³");rows.append([idx,i,*image,rule+1,cn,v])
        text_report(self,"Scene coordination polyhedra","\n".join(lines),np.array(rows),"phase_index,site_index,image_a,image_b,image_c,rule,CN,volume_A3")
    def render(self,reset=False):
        # Preflight instance and detailed actor bounds before mutating the plot.
        plans=[];total=0;detailed=0
        for p in self.doc.phases:
            if not p.visible:continue
            ids,images,xyz=p.instances(10000-total);total+=len(ids)
            for i in ids:
                s=p.sites[i]
                if p.ellipsoids or len(symbol_weights(s.species))>1 or sum(s.species.values())<1-1e-8:detailed+=1
            plans.append((p,ids,images,xyz))
        if detailed>2500:raise ValueError("Detailed mixed-site/ellipsoid scene limit: 2,500 positions.")
        camera=self.plot.camera_position if self.plot.renderer.actors and not reset else None
        self.plot.clear();self.plot.enable_lightkit();self.plot.set_background("#0a212a");self.visible_atoms={};self.poly_stats=[];self.hbond_cache={}
        missing=0;total_segments=0;hcount=0
        for p,ids,images,xyz in plans:
            rot=Rotation.from_euler("xyz",p.angles,degrees=True)
            color=LAYER_COLORS[self.doc.phases.index(p)%len(LAYER_COLORS)]
            grouped={};detail=[];names=[]
            for i,img,pt in zip(ids,images,xyz):
                i=int(i);s=p.sites[i];st=s.style;weights=symbol_weights(s.species)
                radius=st["radius"] if st["radius"] is not None else .28*sum(float(Element(k).atomic_radius or 1)*v for k,v in weights.items())/sum(weights.values())
                opacity=p.opacity*(st["opacity"] if st["opacity"] is not None else 1.)
                ref=SiteRef(p.id,i,tuple(map(int,img)))
                pick_radius=float(radius)
                if p.ellipsoids:
                    try:pick_radius=float(max(ellipsoid_axes(s.adp,p.probability)[0])) if s.adp is not None else .15
                    except ValueError:pick_radius=.15
                    pick_radius=max(.05,pick_radius)
                self.visible_atoms[ref]=(pt,pick_radius);names.append(f"{s.label}{tuple(img)}")
                if not p.ellipsoids and len(weights)==1 and abs(sum(weights.values())-1)<1e-8:
                    el=next(iter(weights));c=st["color"] or self.doc.colors.get(el,COLORS.get(el,"#80b9a0"))
                    grouped.setdefault((c,radius,opacity),[]).append(pt)
                else:detail.append((i,img,pt,s,radius,opacity))
            for (c,radius,opacity),pts in grouped.items():
                cloud=pv.PolyData(np.asarray(pts,float));mesh=cloud.glyph(orient=False,scale=False,geom=pv.Sphere(radius=radius,theta_resolution=16,phi_resolution=16))
                self.plot.add_mesh(mesh,color=c,opacity=opacity,smooth_shading=True)
            for i,img,pt,s,radius,opacity in detail:
                valid=False
                if p.ellipsoids and s.adp is not None:
                    try:valid=min(ellipsoid_axes(s.adp,p.probability)[0])>1e-8
                    except ValueError:pass
                if p.ellipsoids and not valid:
                    missing+=1;self.plot.add_mesh(pv.Sphere(radius=min(radius,.15),center=pt,theta_resolution=12,phi_resolution=12),style="wireframe",color="#91a0b0")
                    continue
                for el,lo,hi in occupancy_sectors(s.species):
                    if hi-lo<1e-6:continue
                    mesh=pv.Sphere(radius=1.,theta_resolution=max(4,int(24*(hi-lo)/360)),phi_resolution=20,start_theta=lo,end_theta=hi)
                    points=ellipsoid_vertices(mesh.points,[0,0,0],s.adp,p.probability) if p.ellipsoids else np.asarray(mesh.points)*radius
                    mesh.points=rot.apply(points)+pt
                    c=self.doc.colors.get("Vacancy","#657487") if el=="Vacancy" else s.style["color"] or self.doc.colors.get(el,COLORS.get(el,"#80b9a0"))
                    self.plot.add_mesh(mesh,color=c,opacity=min(.25,opacity) if el=="Vacancy" else opacity,smooth_shading=True)
            if p.labels and len(xyz):self.plot.add_point_labels(xyz,names,font_size=10,show_points=False,name=f"labels_{p.id}")
            # Full box outlines remain as a reference frame behind cut planes.
            frame=np.asarray(box_edges(p.bounds)).reshape(-1,3)
            self.plot.add_mesh(pv.line_segments_from_points(p.world(frame)),color=color,line_width=2)
            for j,plane in enumerate(p.planes):
                if plane.show:
                    poly=plane_polygon(plane,p.bounds,[other for k,other in enumerate(p.planes) if k!=j])
                    if len(poly)>=3:self.plot.add_mesh(pv.PolyData(p.world(poly),np.r_[len(poly),np.arange(len(poly))]),color="#67b8cf",opacity=.25,show_edges=True)
            if p.show_bonds and p.bond_rules:
                edges=periodic_edges(p.frac,p.lattice,max(r.maximum for r in p.bond_rules))
                groups=bond_segments(p.frac,p.lattice,p.identities,edges,p.bond_rules,p.bounds,p.planes,[s.style["visible"] for s in p.sites])
                for i,pts in groups.items():
                    pts=whole_bonds(place_points(pts,p.angles,p.shift),xyz)
                    if not len(pts):continue
                    total_segments+=len(pts)//2
                    if total_segments>100000:raise ValueError("Scene segment limit 100,000.")
                    r=p.bond_rules[i];world=pts
                    self.plot.add_mesh(pv.line_segments_from_points(world).tube(radius=r.radius),color=r.color,opacity=r.opacity*p.opacity)
            if p.poly_rules and any(r.visible for r in p.poly_rules):
                edges=periodic_edges(p.frac,p.lattice,max(r.maximum for r in p.poly_rules if r.visible))
                adj=adjacency(len(p.sites),edges);f=p.frac;identities=p.identities;lattice=np.asarray(p.lattice)
                for ri,r in enumerate(p.poly_rules):
                    if not r.visible:continue
                    for i,img in zip(ids,images):
                        i=int(i)
                        coords=[(f[j]+t+img)@lattice for j,t,d in adj[i] if r.selects(identities[i],identities[j],d)]
                        try:points,faces,volume=convex_coordination(coords)
                        except (ValueError,RuntimeError):continue
                        if len(self.poly_stats)>=1000:raise ValueError("Scene polyhedron limit: 1,000 hulls.")
                        self.poly_stats.append((p.id,i,tuple(map(int,img)),ri,len(points),volume))
                        mesh=pv.PolyData(place_points(points,p.angles,p.shift),np.column_stack((np.full(len(faces),3),faces)).ravel())
                        self.plot.add_mesh(mesh,color=r.color,opacity=r.opacity*p.opacity)
                        if r.edges:
                            e=mesh.extract_feature_edges(feature_angle=1.,boundary_edges=True,non_manifold_edges=False,feature_edges=True,manifold_edges=False)
                            if e.n_points:self.plot.add_mesh(e,color=r.color,line_width=2)
            if p.show_hbonds:
                rows=self.calculate_hbonds(p);self.hbond_cache[p.id]=rows;f=p.frac;segments=[]
                for r in rows:
                    if not p.sites[r.hydrogen].style["visible"] or not p.sites[r.acceptor].style["visible"]:continue
                    segments.extend(repeat_segment(f[r.hydrogen],f[r.acceptor]+r.acceptor_image,p.bounds,p.planes,100000-len(segments)))
                hcount+=len(rows);total_segments+=len(segments)
                if total_segments>100000:raise ValueError("Scene segment limit exceeded.")
                if segments:self.plot.add_mesh(pv.line_segments_from_points(p.world(np.asarray(segments).reshape(-1,3))),color="#3bcfe1",line_width=3,opacity=.8*p.opacity)
            if p.show_moments:
                vector_count=0
                for i,pt in zip(ids,xyz):
                    s=p.sites[i]
                    for vector,c in ((s.moment,"#ecb45c"),(s.polar,"#72d1be"),(s.axial,"#c19af2")):
                        if vector is None:continue
                        v=rot.apply(vector);n=np.linalg.norm(v)
                        if n<1e-9:continue
                        vector_count+=1
                        if vector_count>2500:raise ValueError("Vector display limit 2,500 per phase.")
                        self.plot.add_mesh(pv.Arrow(start=pt,direction=v,scale=n*p.vector_scale),color=c)
        if self.highlight:
            ph,site_indices=self.highlight
            picked=[(pt,r) for ref,(pt,r) in self.visible_atoms.items() if ref.phase==ph and ref.site in site_indices]
            if picked:
                cloud=pv.PolyData(np.asarray([pt for pt,r in picked]));cloud["highlight_radius"]=np.array([max(.08,r*1.2) for pt,r in picked])
                mesh=cloud.glyph(orient=False,scale="highlight_radius",geom=pv.Sphere(radius=1.,theta_resolution=12,phi_resolution=12))
                self.plot.add_mesh(mesh,color="#f9c96b",style="wireframe",opacity=.65)
        self.draw_measurements()
        self.draw_pending();self.plot.add_axes(color="white");self.plot.reset_camera()
        if camera is not None:self.plot.camera_position=camera
        self.plot.render()
        self.summary.setText(f"{len(plans)} visible phases · {total:,} positions · {total_segments:,} segments · {len(self.poly_stats)} hulls · {hcount} H-bond candidates"+(f" · {missing} ADP markers" if missing else ""))

    def ref_label(self,ref):
        p=self.doc.phase(ref.phase);return f"{p.name} / {p.sites[ref.site].label} [#{ref.site}, image {ref.image}]"
    def draw_measurements(self):
        self.measures.clear()
        for i,m in enumerate(self.doc.measurements):
            try:kind,value,unit=self.doc.measure(m);self.measures.addItem(f"{i+1} · {kind}: {value:.5g} {unit}")
            except ValueError:self.measures.addItem(f"{i+1} · Undefined geometry");continue
            if m.visible and all(r in self.visible_atoms for r in m.refs):
                pts=np.array([self.doc.position(r) for r in m.refs])
                self.plot.add_mesh(pv.lines_from_points(pts),color="#f3c875",line_width=3,name=f"measure_{m.id}")
                self.plot.add_point_labels(np.array([pts.mean(axis=0)]),[f"{value:.4g} {unit}"],show_points=False,font_size=12,name=f"measurement_label_{m.id}")
    def draw_pending(self):
        self.picks.clear()
        for i,r in enumerate(self.pending):
            self.picks.addItem(self.ref_label(r))
            if r in self.visible_atoms:
                pt,radius=self.visible_atoms[r];self.plot.add_mesh(pv.Sphere(radius=radius*1.25,center=pt,theta_resolution=15,phi_resolution=15),style="wireframe",color="#ffd76c",name=f"pending_pick_{i}")
    def add_pick(self,r):
        if r in self.pending:return
        if len(self.pending)>=4:raise ValueError("Store or clear current 4-point selection first.")
        self.pending.append(r);self.draw_pending();self.plot.render()
    def enable_pick(self):
        self.plot.disable_picking()
        self.plot.enable_surface_point_picking(callback=self.picked,show_point=False,show_message=False)
        self.summary.setText("Right-click an atomic surface; selection is the nearest visible center. Use exact selection for ambiguous points.")
    def picked(self,point):
        try:
            if not self.visible_atoms:return
            refs=list(self.visible_atoms);coords=np.array([self.visible_atoms[r][0] for r in refs])
            d=np.linalg.norm(coords-np.asarray(point),axis=1)
            i=int(np.argmin(d));r=refs[i]
            if d[i]>max(.3,1.5*self.visible_atoms[r][1]):raise ValueError("Pick closer to a visible site or use exact atom selection.")
            self.add_pick(r)
        except Exception as exc:QMessageBox.warning(self,"Atom picking",str(exc))
    def choose_atom(self):
        refs=list(self.visible_atoms)
        if not refs:raise ValueError("No visible atoms.")
        text=[self.ref_label(r) for r in refs]
        v,ok=QInputDialog.getItem(self,"Exact site/image","Choose a visible atomic position",text,0,False)
        if ok:self.add_pick(refs[text.index(v)])
    def pop_pick(self):
        if self.pending:self.pending.pop();self.render()
    def clear_picks(self):self.pending=[];self.render()
    def store_measure(self):
        m=Measurement(list(self.pending));self.doc.measure(m)
        if len(self.doc.measurements)>=500:raise ValueError("Measurement limit 500.")
        self.doc.measurements.append(m);self.pending=[];self.render()
    def remove_measure(self):
        i=self.measures.currentRow()
        if i>=0:self.doc.measurements.pop(i);self.render()
    def export_measurements(self):
        import csv
        path,_=QFileDialog.getSaveFileName(self,"Measurements","measurements.csv","CSV (*.csv)")
        if not path:return
        with open(path,"w",newline="",encoding="utf-8-sig") as fh:
            w=csv.writer(fh);w.writerow(["measurement","type","value","unit","ordered explicit site references"])
            for i,m in enumerate(self.doc.measurements):
                try:k,v,u=self.doc.measure(m)
                except ValueError:k,v,u="Undefined","",""
                w.writerow([i+1,k,v,u," | ".join(self.ref_label(r) for r in m.refs)])
    def save_scene(self):
        path,_=QFileDialog.getSaveFileName(self,"Save portable scene","crystal_scene.lvscene","LatticeView Scene (*.lvscene)")
        if not path:return
        self.doc.camera=dict(position=[list(x) for x in self.plot.camera_position],parallel_scale=float(self.plot.camera.parallel_scale),parallel=bool(self.plot.camera.GetParallelProjection()))
        self.doc.save(path if path.lower().endswith(".lvscene") else path+".lvscene")
    def open_scene(self):
        path,_=QFileDialog.getOpenFileName(self,"Open portable scene","","LatticeView Scene (*.lvscene)")
        if not path:return
        new=SceneDocument.load(path);old=self.doc;self.doc=new;self.pending=[];self.highlight=None
        try:self.set_layers(0);self.render(reset=True)
        except Exception:self.doc=old;self.set_layers(0);self.render(reset=True);raise
        if new.camera:
            self.plot.camera_position=new.camera["position"];self.plot.camera.parallel_scale=new.camera["parallel_scale"]
            if new.camera["parallel"]:self.plot.enable_parallel_projection()
            else:self.plot.disable_parallel_projection()
            self.plot.render()
    def toggle_projection(self):
        if self.plot.camera.GetParallelProjection():self.plot.disable_parallel_projection()
        else:self.plot.enable_parallel_projection()
        self.plot.render()
    def export_image(self):
        path,_=QFileDialog.getSaveFileName(self,"Export scene image","scene.png","PNG (*.png)")
        if path:self.plot.screenshot(path,scale=3)
