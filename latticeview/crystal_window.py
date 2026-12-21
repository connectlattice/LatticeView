"""Integrates site workbench, average-site rendering and persistent typed rules
into the branded LatticeView main viewer (no separate incompatible document)."""
from pathlib import Path
from dataclasses import asdict
import os
import numpy as np
import pyvista as pv
from PySide6.QtWidgets import (QFileDialog,QMessageBox,QTreeWidgetItem,QInputDialog,
                               QDialog,QVBoxLayout,QPlainTextEdit,QPushButton)
from PySide6.QtGui import QAction
from pymatgen.core import Structure,Element,Lattice
from pymatgen.io.xyz import XYZ
from .studio import StudioWindow,text_report
from .editor_dialogs import SiteEditor,RuleEditor
from .site_io import (LABEL,ADP,STYLE,MOMENT,COMPONENT_LABELS,label_for,site_identity,species_map,
                      meaningful_metadata,read_structure,export_cif)
from .site_science import (BondRule,PolyRule,occupancy_sectors,symbol_weights,ellipsoid_vertices,
    ellipsoid_axes,validate_covariance,typed_bond_segments,convex_coordination)
from . import project,theme

class CrystalWindow(StudioWindow):
    def __init__(self):
        self.bond_rules=[];self.poly_rules=[]
        self.use_typed_bonds=False;self.adp_probability=.5
        self.show_moments=False;self.moment_scale=.3
        self.poly_stats=[];self.adp_missing=0
        super().__init__()
        self.setWindowTitle("LatticeView 1.2.0 alpha — Crystal Workbench")
        self.mode.addItem("Displacement ellipsoids")
        self.assign_labels(self.base)
        # Keep native menus; group new features by scientific task.
        m=self.menuBar().addMenu("Site workbench")
        self.action(m,"Edit sites, occupations and ADPs",self.edit_sites)
        self.action(m,"Ellipsoid probability",self.ellipsoid_probability)
        self.action(m,"Show / hide magnetic moment arrows",self.toggle_moments)
        self.action(m,"Moment arrow scale",self.set_moment_scale)
        self.action(m,"Clear ADP / Cartesian moments (undoable)",self.clear_adp_moments)
        m=self.menuBar().addMenu("Connections")
        self.action(m,"Edit pair-specific bond rules",self.edit_bond_rules)
        self.action(m,"Switch typed / global cutoff",self.toggle_bonds)
        self.action(m,"Edit coordination polyhedron rules",self.edit_poly_rules)
        self.action(m,"Coordination volumes and counts",self.poly_report)
        self.action(m,"Clear typed bond and polyhedron rules",self.clear_rules)
        self.draw()

    def action(self,menu,title,fn):
        a=QAction(title,self)
        a.triggered.connect(lambda checked=False,f=fn:self.workbench_safe(f))
        menu.addAction(a)

    def workbench_safe(self,fn):
        try:fn()
        except Exception as exc:QMessageBox.warning(self,"Crystal Workbench",str(exc))

    @staticmethod
    def assign_labels(s):
        if not hasattr(s,"lattice"):return
        labels=[]
        for i,a in enumerate(s):
            original=a.properties.get(LABEL)
            candidate=getattr(a,"label",None)
            if not original:
                original=candidate if candidate and str(candidate)!=a.species_string else f"{next(iter(symbol_weights(species_map(a))))}{i+1}"
            labels.append(str(original))
        s.add_site_property(LABEL,labels)

    def reset_rules(self):
        self.bond_rules=[];self.poly_rules=[];self.use_typed_bonds=False;self.poly_stats=[]

    def load_widgets(self,settings):
        widgets=self.reps+[self.mode,self.radius,self.cutoff,self.cell,self.bonds]
        previous=[w.blockSignals(True) for w in widgets]
        try:
            for w,v in zip(self.reps,settings["reps"]):w.setValue(v);w.setEnabled(self.periodic)
            self.mode.setCurrentIndex(settings["mode"]);self.radius.setValue(settings["radius"]);self.cutoff.setValue(settings["cutoff"])
            self.cell.setChecked(settings["cell"]);self.bonds.setChecked(settings["bonds"])
            model=self.mode.model()
            if hasattr(model,"item") and model.item(2) is not None:model.item(2).setEnabled(self.periodic)
        finally:
            for w,old in zip(widgets,previous):w.blockSignals(old)

    def open_file(self):
        path,_=QFileDialog.getOpenFileName(self,"Open structure","","Structures (*.cif *.vasp *.poscar *.xyz POSCAR CONTCAR);;All files (*)")
        if path:self.load_structure_path(path)

    def load_structure_path(self,path):
        try:
            periodic=not path.lower().endswith(".xyz")
            obj,notes=read_structure(path) if periodic else (XYZ.from_file(path).molecule,[])
            if not 1<=len(obj)<=10000:raise ValueError("Input structure must contain 1–10,000 sites.")
            self.assign_labels(obj);self.base=obj;self.periodic=periodic;self.name=Path(path).name
            self.undo_stack.clear();self.plane=None;self.selected=None;self.reset_rules()
            state={"reps":[1,1,1],"mode":0,"radius":self.radius.value(),"cutoff":self.cutoff.value(),"cell":self.cell.isChecked(),"bonds":self.bonds.isChecked()}
            self.load_widgets(state);self.draw();self.plot.reset_camera()
            self.loaded_document(path,notes)
        except Exception as exc:QMessageBox.critical(self,"Import error",str(exc))

    def loaded_document(self,path,notes,settings=None):
        if notes:text_report(self,"CIF metadata import notes","\n".join(notes[:120]))

    def settings(self):
        return {"name":self.name,"colors":dict(self.colors),"reps":[v.value() for v in self.reps],
                "mode":self.mode.currentIndex(),"radius":self.radius.value(),"cutoff":self.cutoff.value(),
                "cell":self.cell.isChecked(),"bonds":self.bonds.isChecked(),"background":self.bg,"parallel":self.parallel,
                "crystal_scene":{"bond_rules":self.bond_rules,"poly_rules":self.poly_rules,
                   "use_typed_bonds":self.use_typed_bonds,"probability":self.adp_probability,
                   "show_moments":self.show_moments,"moment_scale":self.moment_scale},
                "publication":{"atom_opacity":self.atom_opacity,"ambient":self.ambient,"specular":self.specular,
                   "bond_radius":self.bond_radius,"sphere_resolution":self.sphere_resolution,"cell_color":self.cell_color,
                   "gradient":self.gradient,"labels":self.labels,"legend":self.legend,"ao":self.ao},
                "camera":{"position":[list(x) for x in self.plot.camera_position],"parallel_scale":float(self.plot.camera.parallel_scale)}}

    def save_project(self):
        path,_=QFileDialog.getSaveFileName(self,"Save native project","crystal.lvproj","LatticeView project (*.lvproj)")
        if not path:return
        try:project.save(path if path.lower().endswith(".lvproj") else path+".lvproj",self.base,self.settings())
        except Exception as exc:QMessageBox.warning(self,"Project save",str(exc))

    def open_project(self):
        path,_=QFileDialog.getOpenFileName(self,"Open native project","","LatticeView project (*.lvproj)")
        if path:self.load_project_path(path)

    def load_project_path(self,path):
        try:
            obj,s=project.load(path); period=hasattr(obj,"lattice")
            if len(obj)*int(np.prod(s["reps"]))>10000:raise ValueError("Displayed structure exceeds 10,000 sites.")
            if not period:s["reps"]=[1,1,1];s["mode"]=0 if s["mode"] in (2,3) else s["mode"]
            self.assign_labels(obj)
            self.base=obj;self.periodic=period;self.name=s["name"];self.colors=dict(s["colors"]);self.bg=theme.CANVAS if s["background"].lower() in theme.OLD_CANVAS and not (s.get("publication") or {}).get("gradient") else s["background"];self.parallel=bool(s["parallel"])
            self.undo_stack.clear();self.plane=None;self.selected=None
            scene=s["crystal_scene"]
            self.bond_rules=scene["bond_rules"];self.poly_rules=scene["poly_rules"];self.use_typed_bonds=scene["use_typed_bonds"]
            self.adp_probability=scene["probability"];self.show_moments=scene["show_moments"];self.moment_scale=scene["moment_scale"]
            pub=s.get("publication") or {}
            for k in ("atom_opacity","ambient","specular","bond_radius","sphere_resolution","cell_color","gradient","labels","legend","ao"):
                if k in pub:setattr(self,k,pub[k])
            self.load_widgets(s);self.draw();self.plot.reset_camera()
            camera=s.get("camera") or {}
            pos=np.asarray(camera.get("position",[]),float); scale=float(camera.get("parallel_scale",1.))
            if pos.shape==(3,3) and np.isfinite(pos).all() and np.isfinite(scale) and scale>0:
                self.plot.camera_position=pos.tolist();self.plot.camera.parallel_scale=scale;self.plot.render()
            self.loaded_document(path,[],s)
        except Exception as exc:QMessageBox.warning(self,"Project open",str(exc))

    def save_structure(self):
        if not self.periodic:return super().save_structure()
        filters="CIF expanded P1 (*.cif);;VESTA (*.vesta)"
        if self.base.is_ordered:filters+=";;POSCAR (*.vasp);;XYZ (*.xyz);;PDB (*.pdb)"
        path,selected=QFileDialog.getSaveFileName(self,"Export displayed structure","structure.cif",filters)
        if not path:return
        try:
            obj=self.displayed();ext=Path(path).suffix.lower()
            if not ext:
                ext=next((e for k,e in (("POSCAR",".vasp"),("XYZ",".xyz"),("VESTA",".vesta"),("PDB",".pdb")) if selected.startswith(k)),".cif");path+=ext
            if ext==".cif":
                if any(any(a.properties.get(k) is not None for k in (MOMENT,"lv_polar_vector_cart","lv_axial_vector_cart")) for a in obj):
                    if QMessageBox.question(self,"Expanded P1 CIF","This export does not contain the user-assigned Cartesian vectors. Save native project for those data. Export positions, occupancies and ADPs to P1 CIF?")!=QMessageBox.StandardButton.Yes:return
                export_cif(path,obj)
            elif ext==".vesta":self.write_vesta(path,obj)
            elif not obj.is_ordered:raise ValueError("Disordered sites must be exported to CIF or the native project; POSCAR/XYZ lack fractional occupancies.")
            elif ext in (".vasp",".xyz",".pdb"):
                if meaningful_metadata(obj) and QMessageBox.question(self,"Metadata loss","POSCAR/XYZ do not preserve these ADPs or Cartesian vectors. Export positions only?")!=QMessageBox.StandardButton.Yes:return
                if ext==".xyz":XYZ(obj).write_file(path)
                elif ext==".pdb":self.write_pdb(path,obj)
                else:obj.to(filename=path)
            else:raise ValueError("Use .cif, .vesta, .vasp, .xyz or .pdb.")
        except Exception as exc:QMessageBox.critical(self,"Export error",str(exc))

    def commit(self,s,keep_repeats=False):
        if not 1<=len(s)<=10000:raise ValueError("Require 1–10,000 sites.")
        self.assign_labels(s);self.checkpoint();self.base=s;self.plane=None;self.selected=None
        previous=[w.blockSignals(True) for w in self.reps]
        try:
            if not keep_repeats:
                for w in self.reps:w.setValue(1)
        finally:
            for w,old in zip(self.reps,previous):w.blockSignals(old)
        self.draw();self.plot.reset_camera()

    def commit_supercell(self):
        if self.periodic:
            try:self.commit(self.displayed())
            except Exception as exc:QMessageBox.warning(self,"Supercell",str(exc))

    def edit_sites(self):
        if not self.periodic:QMessageBox.information(self,"Site workbench","Open a periodic crystal first.");return
        if len(self.base)>10000:raise ValueError("Site editor limit exceeded.")
        d=SiteEditor(self,self.base)
        if d.exec() and d.result_structure is not None:
            if len(d.result_structure)*int(np.prod([w.value() for w in self.reps]))>10000:
                QMessageBox.warning(self,"Site workbench","Displayed supercell would exceed 10,000 sites; reduce repetitions.");return
            self.checkpoint();self.base=d.result_structure;self.selected=None;self.draw()

    def add_site(self):self.edit_sites()

    def create_crystal(self):
        old=self.base
        super().create_crystal()
        if self.base is not old:self.reset_rules();self.draw()

    def ellipsoid_probability(self):
        p,ok=QInputDialog.getDouble(self,"Displacement ellipsoids","3D Gaussian probability (%)",self.adp_probability*100,1,99,1)
        if ok:self.adp_probability=p/100;self.mode.setCurrentIndex(2);self.draw()

    def toggle_moments(self):
        self.show_moments=not self.show_moments;self.draw()

    def set_moment_scale(self):
        v,ok=QInputDialog.getDouble(self,"Moment arrows","Visual scale (Å per μB; not a displacement)",self.moment_scale,.001,10,3)
        if ok:self.moment_scale=v;self.show_moments=True;self.draw()

    def clear_adp_moments(self):
        if not self.periodic:return
        if QMessageBox.question(self,"Clear site tensors","Remove all stored displacement tensors and Cartesian moments? Undo restores the original structure.")==QMessageBox.StandardButton.Yes:
            self.checkpoint()
            for key in (ADP,MOMENT):
                if key in self.base.site_properties:self.base.remove_site_property(key)
            self.draw()

    def edit_bond_rules(self):
        if not self.periodic:raise ValueError("Open a periodic crystal first.")
        d=RuleEditor(self,self.bond_rules)
        if d.exec():self.bond_rules=d.result_rules;self.use_typed_bonds=True;self.bonds.setChecked(True);self.draw()

    def toggle_bonds(self):
        self.use_typed_bonds=not self.use_typed_bonds
        self.draw();self.statusBar().showMessage("Typed rules active (unmatched pairs omitted)" if self.use_typed_bonds else "Global cutoff active")

    def edit_poly_rules(self):
        if not self.periodic:raise ValueError("Open a periodic crystal first.")
        d=RuleEditor(self,self.poly_rules,poly=True)
        if d.exec():self.poly_rules=d.result_rules;self.draw()

    def clear_rules(self):
        if QMessageBox.question(self,"Connections","Remove current typed bond and polyhedron rules?")==QMessageBox.StandardButton.Yes:self.reset_rules();self.draw()

    def poly_report(self):
        if not self.poly_stats:QMessageBox.information(self,"Coordination","No valid rule-generated polyhedra in the current view.");return
        rows=np.array([[i,rule,cn,v] for i,rule,label,cn,v in self.poly_stats])
        lines=["Displayed site, rule (one-based), label, number of distinct periodic neighbor positions, convex-hull volume (Å³)"]
        lines.extend(f"{i}, {rule}, {label}, {cn}, {v:.8g}" for i,rule,label,cn,v in self.poly_stats)
        text_report(self,"Coordination polyhedra","\n".join(lines),rows,"site_index,rule_number,coordination,convex_volume_A3")

    def render_atoms(self,s):
        if not self.periodic and s.is_ordered:return super().render_atoms(s)
        coords=np.asarray(s.cart_coords); mode=self.mode.currentIndex()
        self.tree.clear(); self.tree.setHeaderLabels(["Element","Occupied population"])
        pop={}; grouped={}; detailed=[]
        self.adp_missing=0
        for i,site in enumerate(s):
            sp=species_map(site); weights=symbol_weights(sp);style=site.properties.get(STYLE) or {}
            for el,w in weights.items():pop[el]=pop.get(el,0.)+w
            vacancy=max(0.,1-sum(weights.values()))
            if vacancy>1e-8:pop["Vacancy"]=pop.get("Vacancy",0.)+vacancy
            if not style.get("visible",True):continue
            # Default circles remain efficient grouped VTK actors for ordered sites.
            scale=(.30 if mode==0 else .24 if mode==3 else .85)*self.radius.value()
            r=sum(float(Element(el).atomic_radius or 1.)*w for el,w in weights.items())/sum(weights.values())*scale
            radius=float(style["radius"]) if style.get("radius") is not None else r
            simple=site.is_ordered and mode!=2 and not style.get("color") and style.get("radius") is None and style.get("opacity") is None
            if simple:grouped.setdefault(next(iter(weights)),[]).append((coords[i],radius))
            else:detailed.append((i,site,sp,style,radius))
        for el,count in sorted(pop.items()):self.tree.addTopLevelItem(QTreeWidgetItem([el,f"{count:.5g}"]))
        for el,rows in grouped.items():
            cloud=pv.PolyData(np.array([r[0] for r in rows]));cloud["radius"]=np.array([r[1] for r in rows]);self.add_atomic_mesh(cloud,el)
        if len(detailed)>2500:raise ValueError("Detailed mixed-site, styled and ellipsoid rendering is limited to 2,500 visible detailed sites. Reduce preview repeats.")
        for i,site,sp,style,radius in detailed:
            u=site.properties.get(ADP); thermal=mode==2; valid=False
            if thermal and u is not None:
                try:valid=min(ellipsoid_axes(u,self.adp_probability)[0])>1e-8
                except ValueError:valid=False
            if thermal and not valid:
                self.adp_missing+=1
                mesh=pv.Sphere(radius=min(radius,.15),center=coords[i],theta_resolution=12,phi_resolution=12)
                self.plot.add_mesh(mesh,style="wireframe",color="#91a0b0",opacity=.7,name=f"atoms_missing_{i}")
                continue
            opacity=style.get("opacity") if style.get("opacity") is not None else self.atom_opacity
            for j,(el,start,end) in enumerate(occupancy_sectors(sp)):
                if end-start<=1e-6:continue
                mesh=pv.Sphere(radius=1.,theta_resolution=max(4,int(self.sphere_resolution*(end-start)/360)),
                               phi_resolution=self.sphere_resolution,start_theta=start,end_theta=end)
                mesh.points=ellipsoid_vertices(mesh.points,coords[i],u,self.adp_probability) if thermal else np.asarray(mesh.points,float)*radius+coords[i]
                # An override colors occupied sectors only; vacancy stays distinct.
                color=self.colors.get("Vacancy","#657487") if el=="Vacancy" else style.get("color") or self.colors.get(el,"#80b9a0")
                self.plot.add_mesh(mesh,color=color,opacity=min(opacity,.25) if el=="Vacancy" else opacity,
                                   smooth_shading=True,ambient=self.ambient,specular=self.specular,name=f"atoms_site_{i}_{j}")

    def neighbors_for(self,s,cutoff):
        # Guard the largest high-density search; never generate an unlimited list silently.
        density=len(s)/s.volume
        estimate=len(s)*density*4*np.pi*cutoff**3/3
        if estimate>2_000_000:raise ValueError("Neighbor search too large. Reduce cutoff or displayed supercell.")
        raw=s.get_neighbor_list(float(cutoff))
        if len(raw[0])>2_000_000:raise ValueError("Neighbor list exceeds 2 million directed entries.")
        visible=np.array([(a.properties.get(STYLE) or {}).get("visible",True) for a in s])
        keep=visible[raw[0]]&visible[raw[1]]
        return tuple(np.asarray(x)[keep] for x in raw)

    def render_bonds(self,s):
        if not self.periodic:return super().render_bonds(s)
        if not self.bonds.isChecked() or self.mode.currentIndex()==1:return
        rules=self.bond_rules if self.use_typed_bonds else [BondRule("*","*",.2,self.cutoff.value(),color="#aab4c0",radius=self.bond_radius)]
        if not rules:return
        raw=self.neighbors_for(s,max(r.maximum for r in rules))
        by_rule=typed_bond_segments(s.frac_coords,s.lattice.matrix,[site_identity(a,i) for i,a in enumerate(s)],raw,rules)
        for i,pts in by_rule.items():
            r=rules[i];segments=pv.line_segments_from_points(pts)
            self.plot.add_mesh(segments if self.mode.currentIndex()==4 else segments.tube(radius=r.radius),line_width=2,
                color=r.color,opacity=r.opacity,name=f"bonds_rule_{i}")

    def render_additions(self,s):
        self.poly_stats=[]
        if not self.periodic:return
        ids=[site_identity(a,i) for i,a in enumerate(s)]
        coords=np.array(s.cart_coords); a=s.lattice.matrix
        if any(r.visible for r in self.poly_rules):
            raw=self.neighbors_for(s,max(r.maximum for r in self.poly_rules if r.visible))
            centers,neighbors,images,distances=raw
            count=0
            for rid,rule in enumerate(self.poly_rules):
                if not rule.visible:continue
                groups={}
                for i,j,img,d in zip(centers,neighbors,images,distances):
                    if d>1e-8 and rule.selects(ids[i],ids[j],float(d)):
                        groups.setdefault(int(i),[]).append(coords[j]+img@a)
                for i,pts in groups.items():
                    try:p,t,vol=convex_coordination(pts)
                    except (ValueError,RuntimeError):continue
                    count+=1
                    if count>1000:raise ValueError("Polyhedron rendering limit: 1,000 valid hulls.")
                    self.poly_stats.append((i,rid+1,ids[i][0],len(p),vol))
                    mesh=pv.PolyData(p,np.column_stack((np.full(len(t),3),t)).ravel())
                    self.plot.add_mesh(mesh,color=rule.color,opacity=rule.opacity,show_edges=False,name=f"poly_rule_{rid}_{i}")
                    if rule.edges:
                        edges=mesh.extract_feature_edges(feature_angle=1.,boundary_edges=True,non_manifold_edges=False,feature_edges=True,manifold_edges=False)
                        if edges.n_points:self.plot.add_mesh(edges,color=rule.color,line_width=2,opacity=rule.opacity,name=f"edge_poly_{rid}_{i}")
        if self.show_moments:
            for i,site in enumerate(s):
                m=site.properties.get(MOMENT)
                if m is None or not (site.properties.get(STYLE) or {}).get("visible",True):continue
                v=np.asarray(m,float)
                if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-9:continue
                self.plot.add_mesh(pv.Arrow(start=coords[i],direction=v,scale=np.linalg.norm(v)*self.moment_scale),
                                   color="#ecb45c",name=f"moment_{i}")
        if self.mode.currentIndex()==2:
            self.statusBar().showMessage(f"{self.adp_probability*100:.1f}% displacement ellipsoids; {self.adp_missing} visible sites lack a usable full-rank tensor (wire marker).")

    # Existing geometry calculations must not silently reinterpret occupancy,
    # rotate a Cartesian tensor incorrectly, or discard per-site metadata.
    def require_geometry_change(self,operation):
        if meaningful_metadata(self.base):
            raise ValueError(f"{operation} may change the Cartesian frame or site identities. Save a project and clear ADPs/moments/polar-axial vectors explicitly before using this legacy operation.")
    def standard(self,primitive):
        self.require_geometry_change("Cell standardization")
        if any(a.properties.get(STYLE) for a in self.base):
            if QMessageBox.question(self,"Cell standardization","Site-specific labels/styles may not map to the standardized cell. Proceed with a new cell (undo available)?")!=QMessageBox.StandardButton.Yes:return
        super().standard(primitive)
    def niggli(self):
        self.require_geometry_change("Niggli reduction");super().niggli()
    def slab(self):
        self.require_geometry_change("Slab generation");super().slab()
    def interface(self):
        self.require_geometry_change("Interface construction")
        if not self.base.is_ordered:raise ValueError("Legacy slab stacking requires ordered input crystals.")
        super().interface()
    def edit_lattice(self):
        self.require_geometry_change("Lattice parameter edit")
        s=self.base
        t=self.ask("Edit lattice","a b c (Å), alpha beta gamma (°); fractional coordinates preserved"," ".join(str(x) for x in (*s.lattice.abc,*s.lattice.angles)))
        if t is None:return
        a,b,c,al,be,ga=map(float,t.split())
        if not np.isfinite([a,b,c,al,be,ga]).all() or min(a,b,c)<=0 or not all(0<x<180 for x in (al,be,ga)):raise ValueError("Invalid lattice parameters.")
        lat=Lattice.from_parameters(a,b,c,al,be,ga)
        if not np.isfinite(lat.matrix).all() or lat.volume<1e-8:raise ValueError("Degenerate lattice.")
        self.commit(Structure(lat,[species_map(x) for x in s],s.frac_coords,site_properties=s.site_properties),keep_repeats=True)
    def strain(self):
        try:self.require_geometry_change("Strain")
        except ValueError as exc:QMessageBox.warning(self,"Strain",str(exc));return
        super().strain()
    def alloy(self):
        try:
            self.require_geometry_change("Random substitution")
            if not self.base.is_ordered:raise ValueError("Random alloy substitution requires an explicit ordered starting model, not an average mixed site.")
        except ValueError as exc:QMessageBox.warning(self,"Alloy",str(exc));return
        super().alloy()
    def multialloy(self):
        self.require_geometry_change("Random substitution")
        if not self.base.is_ordered:raise ValueError("Use an ordered model for random substitution.")
        super().multialloy()
    def confirm_ideal_diffraction(self):
        if any(a.properties.get(ADP) is not None for a in self.base):
            return QMessageBox.question(self,"Ideal XRD","This legacy ideal powder calculation does not use the edited displacement tensors. Continue with an ADP-free reference pattern?")==QMessageBox.StandardButton.Yes
        return True
    def xrd(self):
        if self.confirm_ideal_diffraction():super().xrd()
    def powder(self):
        if self.confirm_ideal_diffraction():super().powder()
    def confirm_geometric(self):
        if not self.base.is_ordered:
            return QMessageBox.question(self,"Average crystallographic sites","This legacy analysis counts geometric site centers, not occupation-weighted neighbors or instantaneous local configurations. Continue?")==QMessageBox.StandardButton.Yes
        return True
    def radial(self):
        if self.confirm_geometric():super().radial()
    def coord(self):
        if self.confirm_geometric():super().coord()
    def distances(self):
        if self.confirm_geometric():super().distances()
    def angles(self):
        if self.confirm_geometric():super().angles()
