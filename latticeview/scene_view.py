"""Draws the model: atoms, bonds, polyhedra, planes, crystal shape and depth cueing.

Everything visible is described by self.scene (see bonding.py), so picking,
hiding and measuring use exactly the atoms on screen.
"""
from contextlib import contextmanager
import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QTreeWidgetItem
from .bonding import (Scene, automatic_polyhedra, automatic_rules, broken_line, build_scene, coordination_centers,
                      display_radius, OUTSIDE, RADII)
from .site_io import ADP, MOMENT, STYLE, label_for, site_identity, species_map
from .site_science import BondRule, convex_coordination, ellipsoid_axes, ellipsoid_vertices, occupancy_sectors, symbol_weights
from .vector_symmetry import AXIAL, POLAR
from . import theme

BOND_STYLES = ["One color", "Two colors", "Line", "Gradient line", "Dotted line", "Dashed line"]
POLY_STYLES = ["Atoms, bonds and polyhedra", "Atoms and polyhedra", "Centers and polyhedra", "Polyhedra only"]
CELL_LINES = ["Solid", "Dashed", "Dotted"]
LABELS = ["Site names", "Elements"]
METHODS = ["Automatic, by element pair", "One cutoff for all atoms", "My own pair rules"]
GRAY = "#aab4c0"

# name: (default for new models, value for projects saved before 1.4.3, allowed values)
OPTIONS = {
    "bond_method": (0, 1, range(3)), "outside": (1, 0, range(3)), "bond_style": (1, 0, range(6)), "bond_color": (GRAY, GRAY, str),
    "radii_kind": (0, 0, range(3)), "ellipse_lines": (True, False, bool), "poly_style": (0, 0, range(4)), "poly_opacity": (.45, .45, (.05, 1.)),
    "poly_edges": (True, True, bool), "cell_style": (0, 0, range(3)), "cell_width": (2., 2., (.5, 10.)), "all_cells": (False, False, bool),
    "compass": (True, True, bool), "label_kind": (0, 0, range(2)), "fog": (False, False, bool), "fog_start": (-.5, -.5, (-2., 2.)),
    "fog_end": (1.2, 1.2, (-2., 3.)), "lighting": (True, True, bool), "backdrop": (True, True, bool), "comment": ("", "", str)}

def checked(name, value):
    allowed = OPTIONS[name][2]
    if allowed is bool:
        if not isinstance(value, bool): raise ValueError(f"Invalid {name} setting.")
        return value
    if allowed is str:
        if not isinstance(value, str) or len(value) > 20000: raise ValueError(f"Invalid {name} setting.")
        return value
    if isinstance(allowed, range):
        if type(value) is not int or value not in allowed: raise ValueError(f"Invalid {name} setting.")
        return value
    value = float(value)
    if not allowed[0] <= value <= allowed[1]: raise ValueError(f"Invalid {name} setting.")
    return value

class ModelView:
    scene = None
    poly_items = ()
    planes = ()
    habit = None
    hidden_atoms = frozenset()
    hidden_polys = frozenset()
    hidden_bonds = frozenset()
    _signature = None
    for _name, _value in OPTIONS.items(): locals()[_name] = _value[0]
    del _name, _value

    # ---- settings ----
    def view_settings(self):
        out = {k: getattr(self, k) for k in OPTIONS}
        out["planes"] = [dict(p) for p in self.planes]
        out["habit"] = self.habit
        out["hidden_atoms"] = sorted([i, *t] for i, t in ((a[0], a[1:]) for a in self.hidden_atoms))
        return out

    def apply_view_settings(self, data):
        """data None means a project from an older version."""
        old = data is None
        data = data or {}
        values = {k: checked(k, data.get(k, d[1] if old else d[0])) for k, d in OPTIONS.items()}
        planes = []
        for p in data.get("planes", [])[:20]:
            h = [int(x) for x in p["hkl"]]
            if len(h) != 3 or not any(h) or not np.isfinite(float(p["offset"])): raise ValueError("Invalid lattice plane.")
            planes.append({"hkl": h, "offset": float(p["offset"]), "color": str(p.get("color", "#f2ad48"))[:32], "opacity": min(1., max(.05, float(p.get("opacity", .45))))})
        for k, v in values.items(): setattr(self, k, v)
        self.planes = planes
        self.habit = data.get("habit") or None
        self.hidden_atoms = frozenset((int(a), int(b), int(c), int(d)) for a, b, c, d in data.get("hidden_atoms", []))
        self.hidden_polys = self.hidden_bonds = frozenset()
        self._signature = self.signature()

    @property
    def use_typed_bonds(self): return self.bond_method == 2
    @use_typed_bonds.setter
    def use_typed_bonds(self, state):
        if state: self.bond_method = 2
        elif self.bond_method == 2: self.bond_method = 0

    # ---- one complete redraw ----
    def draw(self, *args):
        if not self.ready: return
        from PySide6.QtWidgets import QMessageBox
        import logging
        plot = self.plot
        camera = (plot.camera_position, plot.camera.parallel_scale) if plot.renderer.actors else None
        plot.suppress_rendering = True
        try:
            s = self.displayed()
            plot.clear()
            plot.enable_lightkit()
            plot.set_background(self.bg, top="#718096" if self.gradient else None)
            self.paint_backdrop()
            self.render_atoms(s)
            self.render_bonds(s)
            if self.periodic and self.cell.isChecked(): self.render_cell()
            self.render_additions(s)
            self.render_labels(s)
            self.render_compass()
            if self.legend:
                plot.add_legend([(x, self.colors.get(x, "#80b9a0")) for x in sorted(self.symbols(s))], bcolor=None, face="circle", size=(.12, .05*len(self.symbols(s))), loc="upper right")
            if self.parallel: plot.enable_parallel_projection()
            else: plot.disable_parallel_projection()
            if self.ao: plot.enable_ssao()
            else: plot.disable_ssao()
            self.apply_fog()
            self.draw_selection()
        except Exception as exc:
            logging.exception("Drawing failed")
            QMessageBox.warning(self, "Drawing", str(exc))
        finally:
            if camera is None: plot.reset_camera()
            else:
                plot.camera_position = camera[0]
                plot.camera.parallel_scale = camera[1]
                plot.renderer.ResetCameraClippingRange()
            plot.suppress_rendering = False
        plot.render()

    # ---- canvas ----
    def paint_backdrop(self, plain=False):
        """Lattice honeycomb behind the model. Only with the Lattice canvas color, never in exports."""
        renderer = self.plot.renderer
        on = self.backdrop and not plain and not self.gradient and self.bg.lower() == theme.CANVAS
        if on:
            size = tuple(max(64, int(v)) for v in self.plot.render_window.GetSize())
            if getattr(self, "_backdrop", (None,))[0] != size: self._backdrop = size, theme.as_texture(theme.backdrop(*size))
            renderer.SetBackgroundTexture(self._backdrop[1])
        renderer.SetTexturedBackground(bool(on))

    @contextmanager
    def plain_canvas(self):
        self.paint_backdrop(plain=True)
        try: yield
        finally: self.paint_backdrop(); self.plot.render()

    # ---- which atoms ----
    def symbols(self, s=None):
        return {el for a in (s or self.base) for el in symbol_weights(species_map(a))}

    def active_rules(self, s=None):
        if self.bond_method == 2: return list(self.bond_rules)
        if self.bond_method == 0: return automatic_rules(self.symbols(s), self.bond_color, self.bond_radius)
        return [BondRule("*", "*", .2, self.cutoff.value(), color=self.bond_color, radius=self.bond_radius)]

    def signature(self):
        return (len(self.base), tuple(w.value() for w in self.reps), str(self.base.composition))

    def prepare(self, s):
        """Fill self.scene for the displayed structure."""
        if self._signature != self.signature():
            self.hidden_atoms = self.hidden_polys = self.hidden_bonds = frozenset()
            self._signature = self.signature()
        rules = self.active_rules(s)
        ids = [site_identity(a, i) for i, a in enumerate(s)]
        visible = np.array([(a.properties.get(STYLE) or {}).get("visible", True) for a in s])
        poly = [r for r in self.poly_rules if r.visible] if self.periodic else []
        reach = max([r.maximum for r in rules if r.visible]+[r.maximum for r in poly]+[.5])
        self.centers = coordination_centers(self.symbols(s))
        if self.periodic:
            raw = self.neighbors_for(s, reach)
            frac, lattice = s.frac_coords, s.lattice.matrix
        else:
            from scipy.spatial import cKDTree
            xyz = np.asarray(s.cart_coords)
            pairs = cKDTree(xyz).query_pairs(reach, output_type="ndarray").reshape(-1, 2)
            if len(pairs) > 1_000_000: raise ValueError("Too many neighbors. Reduce the bond cutoff.")
            i, j = np.concatenate((pairs[:, 0], pairs[:, 1])), np.concatenate((pairs[:, 1], pairs[:, 0]))
            raw = (i, j, np.zeros((len(i), 3), int), np.linalg.norm(xyz[i]-xyz[j], axis=1))
            keep = visible[i] & visible[j]
            raw = tuple(x[keep] for x in raw)
            # A box around the molecule, away from its faces, so no copies appear.
            low = xyz.min(axis=0)-1
            lattice = np.diag(np.ptp(xyz, axis=0)+2)
            frac = (xyz-low)@np.linalg.inv(lattice)
        self.scene = build_scene(frac, lattice, ids, raw, rules, self.outside if self.periodic else 0, self.centers, visible, poly, self.hidden_atoms)
        if not self.periodic: self.scene.coords = np.asarray(s.cart_coords)[self.scene.index]
        self._rules, self._raw, self._ids = rules, raw, ids
        if self.hidden_bonds and len(self.scene.bonds):
            sc = self.scene
            keep = [self.bond_key(a, b) not in self.hidden_bonds for a, b, _ in sc.bonds]
            sc.bonds = sc.bonds[np.array(keep, bool)]

    def atom_key(self, k): return (int(self.scene.index[k]), *(int(v) for v in self.scene.image[k]))
    def bond_key(self, a, b): return tuple(sorted((self.atom_key(a), self.atom_key(b))))

    # ---- materials ----
    def finish(self):
        """Shared surface look for every mesh."""
        if not self.lighting: return dict(lighting=False)
        return dict(ambient=self.ambient, diffuse=.8, specular=self.specular, specular_power=25)

    def quality(self, n):
        return self.sphere_resolution if n <= 600 else min(self.sphere_resolution, 24 if n <= 2500 else 16)

    # ---- atoms ----
    def render_atoms(self, s):
        self.prepare(s)
        scene, mode = self.scene, self.mode.currentIndex()
        self.tree.clear()
        self.tree.setHeaderLabels(["Element", "Occupied population"])
        population, radius_of = {}, {}
        self.adp_missing = 0
        maps = [species_map(a) for a in s]
        for sp in maps:
            weights = symbol_weights(sp)
            for el, w in weights.items(): population[el] = population.get(el, 0.)+w
            gap = 1-sum(weights.values())
            if gap > 1e-8: population["Vacancy"] = population.get("Vacancy", 0.)+gap
        for el, count in sorted(population.items()): self.tree.addTopLevelItem(QTreeWidgetItem([el, f"{count:.5g}"]))
        if not self.model_visible or not len(scene.index): return
        show = np.ones(len(scene.index), bool)
        if mode == 3 and self.poly_style >= 2:
            center = np.array([bool(set(symbol_weights(m)) & self.poly_center_symbols()) for m in maps])
            show = center[scene.index] & scene.inside if self.poly_style == 2 else np.zeros(len(show), bool)
        if mode == 4:
            if show.any():
                self.plot.add_mesh(pv.PolyData(scene.coords[show]), style="points", point_size=5, render_points_as_spheres=True,
                                   color="#8ed7d2", name="atoms_nodes")
            return
        scale = {0: .30, 1: .85 if self.radii_kind == 0 else 1., 2: .30, 3: .24, 5: 0.}[mode]*self.radius.value()
        grouped, detailed = {}, []
        for k in np.flatnonzero(show):
            i = scene.index[k]
            style, weights = s[i].properties.get(STYLE) or {}, symbol_weights(maps[i])
            for el in weights:
                if el not in radius_of: radius_of[el] = display_radius(el, self.radii_kind)
            r = sum(radius_of[el]*w for el, w in weights.items())/sum(weights.values())*scale
            if mode == 5: r = self.stick_radius()
            elif style.get("radius") is not None: r = float(style["radius"])
            if len(weights) == 1 and abs(sum(weights.values())-1) < 1e-8 and mode != 2 and not style.get("color") and style.get("opacity") is None:
                grouped.setdefault(next(iter(weights)), []).append((k, r))
            else: detailed.append((k, i, style, r))
        if len(detailed) > 2500: raise ValueError("Mixed sites, styled atoms and ellipsoids are limited to 2,500 drawn atoms. Reduce the repeats.")
        self._res = self.quality(len(scene.index))
        for el, rows in grouped.items():
            cloud = pv.PolyData(scene.coords[[k for k, _ in rows]])
            cloud["radius"] = np.array([r for _, r in rows])
            self.add_atomic_mesh(cloud, el)
        rings = []
        parts = {}
        for k, i, style, r in detailed:
            center, u, thermal = scene.coords[k], s[i].properties.get(ADP), mode == 2
            if thermal:
                try: lengths, axes = ellipsoid_axes(u, self.adp_probability) if u is not None else (None, None)
                except ValueError: lengths = None
                if lengths is None or min(lengths) <= 1e-8:
                    if scene.inside[k] and not scene.image[k].any(): self.adp_missing += 1
                    parts.setdefault(("missing", "#91a0b0", .7), []).append(pv.Sphere(radius=min(r, .15), center=center, theta_resolution=12, phi_resolution=12))
                    continue
                if self.ellipse_lines:
                    t = np.linspace(0, 2*np.pi, 49)
                    for a, b in ((0, 1), (0, 2), (1, 2)):
                        ring = np.zeros((49, 3)); ring[:, a], ring[:, b] = np.cos(t), np.sin(t)
                        rings.append((ring*(lengths*1.012+.002))@axes.T+center)
            opacity = style.get("opacity") if style.get("opacity") is not None else self.atom_opacity
            for el, start, end in occupancy_sectors(maps[i]):
                if end-start <= 1e-6: continue
                mesh = pv.Sphere(radius=1., theta_resolution=max(4, int(self._res*(end-start)/360)), phi_resolution=self._res, start_theta=start, end_theta=end)
                mesh.points = ellipsoid_vertices(mesh.points, center, u, self.adp_probability) if thermal else np.asarray(mesh.points, float)*r+center
                color = self.colors.get("Vacancy", "#657487") if el == "Vacancy" else style.get("color") or self.colors.get(el, "#80b9a0")
                parts.setdefault(("site", color, min(opacity, .25) if el == "Vacancy" else opacity), []).append(mesh)
        for n, ((kind, color, opacity), meshes) in enumerate(parts.items()):
            mesh = meshes[0] if len(meshes) == 1 else pv.merge(meshes, merge_points=False)
            if kind == "missing": self.plot.add_mesh(mesh, style="wireframe", color=color, opacity=opacity, name=f"atoms_missing_{n}")
            else: self.plot.add_mesh(mesh, color=color, opacity=opacity, smooth_shading=True, name=f"atoms_site_{n}", **self.finish())
        if rings:
            points = np.concatenate(rings)
            lines = np.concatenate([np.r_[49, np.arange(49)+49*n] for n in range(len(rings))])
            self.plot.add_mesh(pv.PolyData(points, lines=lines), color="#1c2836", line_width=1.6, lighting=False, pickable=False, name="ellipse_lines")
        if self.dots:
            for name, actor in self.plot.renderer.actors.items():
                if name.startswith("atoms_"):
                    actor.GetProperty().SetRepresentationToPoints()
                    actor.GetProperty().SetPointSize(3)

    def add_atomic_mesh(self, cloud, sym):
        res = getattr(self, "_res", self.sphere_resolution)
        sphere = pv.Sphere(radius=1, theta_resolution=res, phi_resolution=res)
        style = dict(color=self.colors.get(sym, "#80b9a0"), opacity=self.atom_opacity, **self.finish())
        if self.instanced:
            from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper, vtkActor
            mapper = vtkGlyph3DMapper()
            mapper.SetInputData(cloud); mapper.SetSourceData(sphere); mapper.SetScaleArray("radius")
            mapper.SetScaleModeToScaleByMagnitude(); mapper.OrientOff(); mapper.ScalarVisibilityOff()
            actor = vtkActor(); actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(pv.Color(style["color"]).float_rgb); prop.SetOpacity(self.atom_opacity)
            if self.lighting: prop.SetAmbient(self.ambient); prop.SetDiffuse(.8); prop.SetSpecular(self.specular); prop.SetSpecularPower(25)
            else: prop.LightingOff()
            self.plot.add_actor(actor, name="atoms_"+sym)
        else: self.plot.add_mesh(cloud.glyph(orient=False, scale="radius", geom=sphere), smooth_shading=True, name="atoms_"+sym, **style)

    def stick_radius(self): return max(.13, self.bond_radius)

    # ---- bonds ----
    def end_colors(self, s):
        """Color at each drawn atom, for two-color bonds."""
        site = []
        for a in s:
            weights = symbol_weights(species_map(a))
            site.append((a.properties.get(STYLE) or {}).get("color") or self.colors.get(max(weights, key=weights.get), "#80b9a0"))
        return np.array(site)[self.scene.index]

    def render_bonds(self, s):
        mode, scene = self.mode.currentIndex(), self.scene
        if not self.model_visible or not self.bonds.isChecked() or mode == 1 or not len(scene.bonds): return
        if mode == 3 and self.poly_style: return
        style = 2 if mode == 4 and self.bond_style == 0 else 3 if mode == 4 and self.bond_style == 1 else self.bond_style
        colors = self.end_colors(s)
        n = 0
        for r, rule in enumerate(self._rules):
            rows = scene.bonds[scene.bonds[:, 2] == r]
            if not len(rows): continue
            p, q = scene.coords[rows[:, 0]], scene.coords[rows[:, 1]]
            radius = self.stick_radius() if mode == 5 else rule.radius
            own = rule.color if rule.color != GRAY else self.bond_color
            groups = []
            if style in (1, 3):
                mid = (p+q)/2
                ends = np.concatenate((colors[rows[:, 0]], colors[rows[:, 1]]))
                a, b = np.concatenate((p, q)), np.concatenate((mid, mid))
                for c in np.unique(ends): groups.append((str(c), a[ends == c], b[ends == c]))
            else: groups.append((own, p, q))
            if style == 3 and mode != 4:
                points = np.empty((2*len(p), 3)); points[::2], points[1::2] = p, q
                rgb = np.array([pv.Color(str(c)).int_rgb for c in np.column_stack((colors[rows[:, 0]], colors[rows[:, 1]])).ravel()], np.uint8)
                mesh = pv.line_segments_from_points(points)
                mesh["rgb"] = rgb
                self.plot.add_mesh(mesh, scalars="rgb", rgb=True, line_width=max(2, radius*40), lighting=False, opacity=rule.opacity, name=f"bonds_rule_{n}"); n += 1
                continue
            for color, a, b in groups:
                if style in (4, 5): points = broken_line(a, b, *((.05, .1) if style == 4 else (.2, .12)))
                else: points = np.empty((2*len(a), 3)); points[::2], points[1::2] = a, b
                if not len(points): continue
                mesh = pv.line_segments_from_points(points)
                if style in (0, 1) and mode != 4:
                    self.plot.add_mesh(mesh.tube(radius=radius, n_sides=18 if len(points) < 6000 else 10), color=color, opacity=rule.opacity, smooth_shading=True, name=f"bonds_rule_{n}", **self.finish())
                else: self.plot.add_mesh(mesh, color=color, line_width=2 if mode == 4 else max(2, radius*40), lighting=False, opacity=rule.opacity, name=f"bonds_rule_{n}")
                n += 1

    # ---- polyhedra, vectors, planes ----
    def poly_center_symbols(self):
        rules = [r for r in self.poly_rules if r.visible]
        if rules: return {r.center for r in rules if not r.center.startswith("@")} if all(r.center != "*" for r in rules) else self.symbols()
        return set(self.centers)

    def render_additions(self, s):
        self.poly_stats, self.poly_items = [], []
        if self.periodic and self.model_visible: self.render_polyhedra(s)
        if self.periodic:
            self.render_planes(s)
            self.render_habit(s)
        if self.show_moments and self.periodic and self.model_visible: self.render_vectors(s)

    def render_polyhedra(self, s):
        rules = [(n, r) for n, r in enumerate(self.poly_rules) if r.visible]
        automatic = self.mode.currentIndex() == 3 and not self.poly_rules
        if automatic: sets = [(0, None, automatic_polyhedra(self.scene, self._raw, self._ids, self._rules, self.centers))]
        else: sets = [(n, r, links) for (n, r), links in zip(rules, self.scene.links or [])]
        groups = {}
        frac, lattice, scene = s.frac_coords, s.lattice.matrix, self.scene
        colors = self.end_colors(s) if automatic else None
        for n, rule, links in sets:
            for k, ligands in links.items():
                if self.atom_key(k) in self.hidden_polys: continue
                points = np.array([(frac[j]+np.array(t))@lattice for j, t in ligands])
                try: p, tri, volume = convex_coordination(points)
                except (ValueError, RuntimeError): continue
                if len(self.poly_items) >= 5000: raise ValueError("More than 5,000 polyhedra to draw. Reduce the repeats.")
                self.poly_items.append({"center": k, "ligands": ligands, "points": points, "hull": p, "triangles": tri, "volume": volume})
                if not scene.image[k].any(): self.poly_stats.append((int(scene.index[k]), n+1, self._ids[scene.index[k]][0], len(p), volume))
                look = (str(colors[k]), self.poly_opacity, self.poly_edges) if automatic else (rule.color, rule.opacity, rule.edges)
                groups.setdefault(look, []).append((p, tri))
        for g, ((color, opacity, edges), hulls) in enumerate(groups.items()):
            shift = np.cumsum([0]+[len(p) for p, _ in hulls[:-1]])
            points = np.concatenate([p for p, _ in hulls])
            tri = np.concatenate([t+o for (_, t), o in zip(hulls, shift)])
            mesh = pv.PolyData(points, np.column_stack((np.full(len(tri), 3), tri)).ravel())
            self.plot.add_mesh(mesh, color=color, opacity=opacity, show_edges=False, name=f"poly_rule_{g}", **self.finish())
            if edges:
                line = mesh.extract_feature_edges(feature_angle=1., boundary_edges=False, non_manifold_edges=False, feature_edges=True, manifold_edges=False)
                if line.n_points: self.plot.add_mesh(line, color=pv.Color(color).hex_rgb, line_width=2, lighting=False, name=f"edge_poly_{g}")
        if automatic:
            if not self.poly_stats: self.statusBar().showMessage("No coordination polyhedra found with the current bonds. See Properties → Bonds.", 9000)
            else: self.statusBar().showMessage(f"{len(self.poly_stats)} polyhedra around {', '.join(sorted(self.centers))}", 6000)

    def render_vectors(self, s):
        scene, count = self.scene, 0
        for k, i in enumerate(scene.index):
            if not scene.inside[k]: continue
            for key, color, name in ((MOMENT, "#ecb45c", "moment"), (POLAR, "#72d1be", POLAR), (AXIAL, "#c19af2", AXIAL)):
                v = s[i].properties.get(key)
                if v is None: continue
                v = np.asarray(v, float)
                if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9: continue
                count += 1
                if count > 2500: raise ValueError("At most 2,500 arrows can be drawn. Reduce the repeats.")
                length = np.linalg.norm(v)*self.moment_scale
                self.plot.add_mesh(pv.Arrow(start=scene.coords[k], direction=v, scale=length), color=color, name=f"{name}_{k}")

    def plane_polygon(self, hkl, offset):
        """Corners of h x + k y + l z = offset inside the drawn cells, input-cell indices."""
        from itertools import product
        top = np.array([w.value() for w in self.reps], float)
        corners = np.array(list(product((0., 1.), repeat=3)))
        out = []
        for i, a in enumerate(corners):
            for b in corners[i+1:]:
                if np.count_nonzero(a-b) != 1: continue
                p, q = a*top, b*top
                f, g = float(p@hkl-offset), float(q@hkl-offset)
                if abs(f) < 1e-9: out.append(p)
                if abs(g) < 1e-9: out.append(q)
                if f*g < -1e-18: out.append(p+(q-p)*f/(f-g))
        if len(out) < 3: return None
        pts = np.unique(np.round(out, 9), axis=0)@self.base.lattice.matrix
        if len(pts) < 3: return None
        middle = pts.mean(axis=0)
        _, _, axes = np.linalg.svd(pts-middle)
        xy = (pts-middle)@axes[:2].T
        return pts[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]

    def render_planes(self, s):
        current = [{"hkl": self.plane[0], "offset": self.plane[1], "color": "#f2ad48", "opacity": .45}] if self.plane is not None else []
        for n, p in enumerate(current+list(self.planes)):
            pts = self.plane_polygon(np.asarray(p["hkl"]), p["offset"])
            if pts is not None:
                self.plot.add_mesh(pv.PolyData(pts, np.r_[len(pts), np.arange(len(pts))]), color=p["color"], opacity=p["opacity"], show_edges=True, lighting=False, name=f"plane_{n}")

    def render_habit(self, s):
        if not self.habit: return
        from .morphology import habit
        try: v, tri, _, _ = habit(self.base.lattice.matrix, self.habit)
        except ValueError: return
        shift = np.asarray(s.cart_coords).mean(axis=0)
        mesh = pv.PolyData(np.asarray(v)+shift, np.column_stack((np.full(len(tri), 3), tri)).ravel())
        self.plot.add_mesh(mesh, color="#66c2b4", opacity=.28, name="habit_faces", pickable=False)
        edges = mesh.extract_feature_edges(feature_angle=1., boundary_edges=False, non_manifold_edges=False, manifold_edges=False)
        if edges.n_points: self.plot.add_mesh(edges, color="#66c2b4", line_width=2, lighting=False, name="habit_edges", pickable=False)

    # ---- cell, compass, labels, fog ----
    def render_cell(self):
        a = self.base.lattice.matrix
        n = [w.value() for w in self.reps]
        pairs = []
        for k in range(3):
            u, v = (k+1) % 3, (k+2) % 3
            steps = lambda m: range(n[m]+1) if self.all_cells else (0, n[m])
            for i in steps(u):
                for j in steps(v):
                    base = i*a[u]+j*a[v]
                    pairs.append((base, base+n[k]*a[k]))
        p, q = np.array([x for x, _ in pairs]), np.array([x for _, x in pairs])
        if self.cell_style: points = broken_line(p, q, *((.3, .2) if self.cell_style == 1 else (.06, .16)))
        else: points = np.empty((2*len(p), 3)); points[::2], points[1::2] = p, q
        self.plot.add_mesh(pv.line_segments_from_points(points), color=self.cell_color, line_width=self.cell_width, lighting=False, name="unit_cell")

    def render_compass(self):
        if not self.compass:
            self.plot.hide_axes()
            return
        from vtkmodules.vtkCommonMath import vtkMatrix4x4
        from vtkmodules.vtkCommonTransforms import vtkTransform
        names = "abc" if self.periodic else "xyz"
        actor = self.plot.add_axes(xlabel=names[0], ylabel=names[1], zlabel=names[2], color=self.cell_color, line_width=3)
        if self.periodic:
            unit = self.base.lattice.matrix/np.array(self.base.lattice.abc)[:, None]
            m = vtkMatrix4x4()
            for i in range(3):
                for j in range(3): m.SetElement(i, j, float(unit[j, i]))
            t = vtkTransform(); t.SetMatrix(m)
            actor.SetUserTransform(t)

    def render_labels(self, s):
        if not self.labels or not self.model_visible: return
        scene = self.scene
        if len(scene.index) > 3000: raise ValueError("Labels are limited to 3,000 atoms. Reduce the repeats.")
        text = [s[i].species_string if self.label_kind else label_for(s[i], i) for i in scene.index]
        if len(text): self.plot.add_point_labels(scene.coords, text, font_size=14, show_points=False, always_visible=True, shape=None, bold=True,
                                                 text_color=self.cell_color, pickable=False, name="site_labels")

    def apply_fog(self):
        """Blend toward the background with depth. 0 is the model center, 1 its bounding radius."""
        renderer = self.plot.renderer
        old = getattr(self, "_fog_observer", None)
        if old is not None: renderer.RemoveObserver(old); self._fog_observer = None
        if not self.fog or self.gradient: return
        props = []
        r, g, b = pv.Color(self.bg).float_rgb
        # gl_FragCoord also works for unlit lines, which have no view-space position.
        code = ("//VTK::Light::Impl\n  float lvZ = lvPar > 0.5 ? lvNear+gl_FragCoord.z*(lvFar-lvNear)"
                " : 2.0*lvNear*lvFar/(lvFar+lvNear-(2.0*gl_FragCoord.z-1.0)*(lvFar-lvNear));\n"
                "  float lvF = clamp((lvEnd-lvZ)/max(lvEnd-lvStart,1e-4),0.0,1.0);\n"
                f"  fragOutput0.rgb = mix(vec3({r:.5f},{g:.5f},{b:.5f}),fragOutput0.rgb,lvF);\n")
        for name, actor in renderer.actors.items():
            if not name.startswith(("atoms_", "bonds", "poly_rule", "edge_poly", "unit_cell", "ellipse", "plane_", "habit", "moment_", "lv_")): continue
            if not hasattr(actor, "GetShaderProperty"): continue
            shader = actor.GetShaderProperty()
            shader.ClearAllFragmentShaderReplacements()
            shader.AddFragmentShaderReplacement("//VTK::Light::Impl", True, code, False)
            props.append(shader.GetFragmentCustomUniforms())
        coords = self.scene.coords if self.scene is not None and len(self.scene.coords) else np.zeros((1, 3))
        center = (coords.max(axis=0)+coords.min(axis=0))/2
        size = max(float(np.linalg.norm(coords-center, axis=1).max()), 1.)
        def update(*_):
            c = renderer.GetActiveCamera()
            depth = float((center-np.array(c.GetPosition()))@np.array(c.GetDirectionOfProjection()))
            for u in props:
                near, far = c.GetClippingRange()
                u.SetUniformf("lvNear", near); u.SetUniformf("lvFar", far); u.SetUniformf("lvPar", float(c.GetParallelProjection()))
                u.SetUniformf("lvStart", depth+self.fog_start*size)
                u.SetUniformf("lvEnd", depth+max(self.fog_end, self.fog_start+.05)*size)
        self._fog_observer = renderer.AddObserver("StartEvent", update)
