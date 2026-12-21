"""Qt workflow checks. No saved preferences or user files are modified.
Run with --headless for control and actor tests without an embedded display.
"""
import os,sys,unittest,tempfile
from pathlib import Path
headless="--headless" in sys.argv
if headless:
    sys.argv.remove("--headless")
    os.environ["QT_QPA_PLATFORM"]="offscreen"
os.environ["QT_API"]="pyside6"
from unittest.mock import patch
from PySide6.QtCore import QSettings,QTimer,Qt
from PySide6.QtWidgets import QApplication,QMessageBox,QSpinBox,QDoubleSpinBox
from latticeview.workspace_style import configure_app
from latticeview.workspace import Workspace
from latticeview.inspect_tools import Finder,Sites,measure_points
from latticeview import project
import numpy as np
ROOT=Path(__file__).resolve().parent
APP=QApplication.instance() or QApplication([])
configure_app(APP,"dark")
class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.folder=Path(cls.temp.name)
        cls.prefs=QSettings(str(cls.folder/"ui.ini"),QSettings.Format.IniFormat)
        cls.window=Workspace(cls.prefs)
        if not headless:
            cls.window.show()
            APP.processEvents()
        project.save(cls.folder/"demo.lvproj",cls.window.base,cls.window.settings())
    @classmethod
    def tearDownClass(cls):
        cls.window.close()
        cls.temp.cleanup()
    def setUp(self):
        self.w=self.window
        self.messages=[]
        for method in ["warning","critical"]:
            ctx=patch.object(QMessageBox,method,side_effect=lambda w,t,m:self.messages.append(str(m)))
            ctx.start()
            self.addCleanup(ctx.stop)
        self.w.open_path(self.folder/"demo.lvproj")
        APP.processEvents()
    def tearDown(self):
        self.w.cancel_tool()
        self.assertEqual(self.messages,[])
    def test_controls(self):
        w=self.w
        self.assertEqual(len(w.menuBar().actions()),6)
        self.assertGreater(len(w.commands),70)
        self.assertEqual(len(w.displayed()),16)
        self.assertEqual(len(w.base),4)
        self.assertTrue(w.details.isHidden())
        w.switches["cell"].click()
        self.assertFalse(w.cell.isChecked())
        self.assertNotIn("unit_cell",w.plot.renderer.actors)
        w.mode.setCurrentIndex(1)
        self.assertFalse(w.switches["bonds"].isEnabled())
        w.tabs.setCurrentIndex(1)
        self.assertEqual(w.pages.currentIndex(),1)
        w.tabs.setCurrentIndex(0)
        self.assertTrue(len(w.plot.renderer.lights)>0)
    def test_panel(self):
        w=self.w
        w.set_panel(False)
        self.assertTrue(w.panel.isHidden())
        w.panel_action.trigger()
        self.assertFalse(w.panel.isHidden())
        w.more.click()
        self.assertFalse(w.details.isHidden())
        w.more.click()
        w.compact(True)
        self.assertEqual(w.buttons["props"].toolButtonStyle(),Qt.ToolButtonStyle.ToolButtonIconOnly)
        w.compact(False)
    def test_finder(self):
        f=Finder(self.w)
        for key in ["bonds","XRD","density","image","ADP","boundary","matrix","supercell","contour","CIF","camera"]:
            f.filter(key)
            self.assertTrue(f.results,key)
        f.filter("qxxxyy")
        self.assertFalse(f.results)
        f.filter("isometric")
        f.run()
        self.assertIs(f.choice,self.w.tools["iso"])
        f.deleteLater()
    def test_repeats(self):
        w=self.w
        w.reset_reps()
        self.assertFalse(w.tools["commit"].isEnabled())
        w.reps[2].setValue(3)
        self.assertEqual(len(w.displayed()),12)
        self.assertEqual(len(w.base),4)
        w.commit_supercell()
        self.assertEqual(len(w.base),12)
        w.tools["undo"].trigger()
        self.assertEqual(len(w.base),4)
    def test_picks(self):
        w=self.w
        w.kind.setCurrentIndex(0)
        w.ruler.click()
        self.assertTrue(w.measuring)
        self.assertFalse(w.plot.renderer.actors["unit_cell"].GetPickable())
        s=w.displayed()
        for i in [0,8]:w.measure_hit(s[i].coords)
        self.assertIn("1.90312",w.message.text())
        self.assertIn("ruler_line",w.plot.renderer.actors)
        w.kind.setCurrentIndex(1)
        for i in [0,8,1]:w.measure_hit(s[i].coords)
        self.assertIn("°",w.message.text())
        w.cancel_tool()
        self.assertFalse(any(k.startswith("ruler") for k in w.plot.renderer.actors))
        self.assertTrue(w.plot.renderer.actors["unit_cell"].GetPickable())
    def test_nearest(self):
        s=self.w.displayed()
        for ids in [(0,1),(1,3),(1,5),(0,12)]:
            self.assertAlmostEqual(measure_points(s,ids,True)[0],s.get_distance(*ids))
        with self.assertRaises(ValueError):measure_points(s,[0,0],False)
    def test_cif_and_project(self):
        w=self.w
        w.open_path(ROOT/"samples/AlScN_mixed_ADP_synthetic.cif")
        self.assertEqual(w.last_reps,[1,1,1])
        self.assertEqual(w.metadata["Reported group"],"P 1")
        self.assertEqual(w.tree.topLevelItemCount(),3)
        model=Sites(w.base,w)
        self.assertEqual(model.rowCount(),4)
        self.assertIn("Sc",model.row(0)[2])
        path=self.folder/"mixed.lvproj"
        project.save(path,w.base,w.settings())
        w.open_path(path)
        self.assertEqual(w.metadata["Reported group"],"P 1")
        w.populate_recent()
        self.assertEqual(w.recent.actions()[0].text(),str(path))
        QTimer.singleShot(100,lambda:APP.activeModalWidget().accept())
        w.tools["sheet"].trigger()
    def test_molecule(self):
        w=self.w
        p=self.folder/"test.xyz"
        p.write_text("2\nH2\nH 0 0 0\nH 0 0 .74\n")
        w.open_path(p)
        self.assertFalse(w.periodic)
        self.assertFalse(w.tools["plane"].isEnabled())
        self.assertFalse(w.switches["cell"].isEnabled())
        self.assertEqual(Sites(w.base,w).head[-1],"z (Å)")
        self.assertAlmostEqual(measure_points(w.base,[0,1],False)[0],.74)
    def test_plane(self):
        w=self.w
        QTimer.singleShot(100,lambda:APP.activeModalWidget().accept())
        w.miller()
        np.testing.assert_array_equal(w.plane[0],[0,0,1])
        QTimer.singleShot(100,lambda:APP.activeModalWidget().reject())
        w.miller()
        self.assertEqual(w.plane[1],.5)
        w.hide_plane()
        self.assertIsNone(w.plane)
    def test_preview_cancel(self):
        w=self.w
        old=w.atom_opacity
        def change():
            APP.activeModalWidget().findChild(QDoubleSpinBox).setValue(.35)
        QTimer.singleShot(50,change)
        QTimer.singleShot(400,lambda:APP.activeModalWidget().reject())
        w.render_settings()
        self.assertEqual(w.atom_opacity,old)
    def test_styles(self):
        w=self.w
        for i in (0,1,2,3,4,5):
            w.styles[i].trigger()
            self.assertEqual(w.mode.currentIndex(),i)
            if i==3:self.assertGreater(len(w.poly_stats),0)
            if i==4:self.assertTrue("atoms_nodes" in w.plot.renderer.actors)
        w.tools["show"].trigger()
        self.assertFalse(w.model_visible)
        w.styles[0].trigger()
        self.assertTrue(w.model_visible)
    def test_simple_controls(self):
        w=self.w
        for name in ("aa","dots","spin"):
            w.tools[name].trigger()
            w.tools[name].trigger()
        for i in range(3):w.reciprocal_axis(i)
        w.pan((0,1))
        w.rotate(-15)
        w.zoom(1.2)
        w.fit()
        self.assertFalse(w.spin_timer.isActive())
    def test_menus(self):
        w=self.w
        keys=[a.shortcut().toString() for _,a,_ in w.commands if a.shortcut().toString()]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertGreater(len(w.commands),110)
        self.assertEqual([a.text() for a in w.menuBar().actions()],["File","Edit","View","Model","Tools","Help"])
    def test_dihedral(self):
        w=self.w
        w.kind.setCurrentIndex(2)
        w.toggle_measure()
        s=w.displayed()
        for i in [0,8,1,5]:w.measure_hit(s[i].coords)
        self.assertIn("Dihedral",w.log_text())
        self.assertIn("°",w.message.text())
        w.cancel_tool()
        w.kind.setCurrentIndex(0)
    def test_redo(self):
        w=self.w
        w.commit_supercell()
        w.undo()
        w.redo()
        self.assertEqual(len(w.base),16)
        w.undo()
        w.commit_supercell()
        self.assertFalse(w.redo_stack)
    def test_new_save(self):
        w=self.w
        w.apply_style(3)
        w.flag("dots")
        p=self.folder/"stash.lvproj"
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName",return_value=(str(p),"")):
            w.save_project()
        w.quick_save()
        w.open_path(self.folder/"demo.lvproj")
        self.assertEqual(w.mode.currentIndex(),0)
        w.open_path(p)
        self.assertEqual(w.mode.currentIndex(),3)
        self.assertTrue(w.dots)
    def test_properties(self):
        w=self.w
        initial=w.radius.value()
        def change():
            modal=APP.activeModalWidget()
            modal.findChild(QDoubleSpinBox).setValue(.75)
        QTimer.singleShot(20,change)
        QTimer.singleShot(390,lambda:APP.activeModalWidget().reject())
        w.model_properties()
        self.assertEqual(initial,w.radius.value())
    def test_field_actions(self):
        w=self.w
        from latticeview.field_lab import FieldLab
        from latticeview.volume import demo
        from latticeview.map_actions import field_action
        d=FieldLab(w)
        try:
            d.select(demo(10)[0])
            for sty in range(3):
                d.surface_style.setCurrentIndex(sty)
                d.render_scene()
            field_action(d,"patterson")
            self.assertIn("Patterson",d.field.name)
            d.primary.setCurrentIndex(0)
            field_action(d,"energies")
            self.assertEqual(len(d.items),5)
        finally:
            d.plot.close()
            d.close()
    def test_import_launchers(self):
        w=self.w
        QTimer.singleShot(380,lambda:APP.activeModalWidget().reject())
        w.fields(path=str(ROOT/"samples"/"Synthetic_density.lvfields"))
        QTimer.singleShot(380,lambda:APP.activeModalWidget().reject())
        w.open_scene_file(str(ROOT/"samples"/"Synthetic_AlScN_AlN_scene.lvscene"))
    def test_prefs(self):
        w=self.w
        for dialog in (w.preferences,w.orientation):
            QTimer.singleShot(50,lambda:APP.activeModalWidget().accept())
            dialog()
    def test_old_project(self):
        w=self.w
        w.open_path(ROOT/"tests"/"project_v142.lvproj")
        self.assertEqual((w.bond_method,w.outside,w.cutoff.value()),(1,0,2.4))
        self.assertEqual(len(w.scene.index),20)
    def test_select(self):
        w=self.w
        w.apply_style(3)
        w.toggle_select()
        item=next(i for i in w.poly_items if not w.scene.image[i["center"]].any())
        key=w.atom_key(item["center"])
        w.select_hit(item["hull"][item["triangles"][0]].mean(axis=0))
        self.assertEqual(w.selected_items,(("poly",key),))
        for text in ("Volume","Distortion index","Effective coordination","Charge distribution","Bond valence sum"):self.assertIn(text,w.details_text.toPlainText())
        n=len(w.poly_items)
        w.hide_selected()
        self.assertEqual(len(w.poly_items),n-1)
        w.show_hidden()
        self.assertEqual(len(w.poly_items),n)
        w.select_hit(w.scene.coords[0])
        self.assertIn("Wyckoff position 2b, site symmetry 3m",w.details_text.toPlainText())
        atoms=len(w.scene.index)
        w.hide_selected()
        self.assertEqual(len(w.scene.index),atoms-1)
        w.show_hidden()
        w.apply_style(0)
        a,b,_=w.scene.bonds[0]
        w.select_hit((w.scene.coords[a]+w.scene.coords[b])/2)
        self.assertEqual(w.selected_items[0][0],"bond")
        w.cancel_tool()
        self.assertFalse(w.selecting)
    def test_measure_copies(self):
        w=self.w
        w.toggle_measure()
        a,b=next((a,b) for a,b,_ in w.scene.bonds if w.scene.image[b].any() or w.scene.image[a].any())
        for k in (a,b):w.measure_hit(w.scene.coords[k])
        self.assertRegex(w.message.text(),r"1\.(89044|90312)")
        self.assertIn("(",w.message.text())
    def test_input_cell_indices(self):
        w=self.w
        from latticeview.powder_dialog import PowderDialog
        d=PowderDialog(w)
        self.assertEqual(d.table.item(0,0).text(),"(1 0 -1 0)")
        d.beam.setCurrentIndex(1)
        d.calculate()
        p=self.folder/"xrd.tif"
        d.write_figure(p)
        from PIL import Image
        with Image.open(p) as im:
            self.assertEqual(im.size,(1889,1417))
            self.assertEqual(round(im.info["dpi"][0]),600)
        d.close()
        shown=[]
        with patch.object(QMessageBox,"information",side_effect=lambda *a:shown.append(a[2])),patch.object(type(w),"ask",side_effect=lambda t,m,v:v):
            w.mismatch()
        self.assertIn("0.0000, 0.0000, 0.0000",shown[0])
        with patch.object(type(w),"ask",side_effect=lambda t,m,v:v):w.edit_lattice()
        self.assertEqual((len(w.base),w.last_reps),(4,[2,2,1]))
        self.assertAlmostEqual(w.base.lattice.a,3.112)
    def test_view_options(self):
        w=self.w
        w.planes=[{"hkl":[1,1,0],"offset":1.,"color":"#ff0000","opacity":.4}]
        w.habit=[[1,0,0,4],[-1,0,0,4],[0,1,0,4],[0,-1,0,4],[0,0,1,4],[0,0,-1,4]]
        w.fog=True
        w.all_cells=True
        w.comment="film 3"
        for i in range(6):
            w.bond_style=i
            w.draw()
        for i in range(3):
            w.cell_style=w.radii_kind=w.outside=i
            w.draw()
        for i in range(4):
            w.poly_style=i
            w.apply_style(3)
        self.assertIn("plane_0",w.plot.renderer.actors)
        self.assertIn("habit_faces",w.plot.renderer.actors)
        keep=w.view_settings()
        path=self.folder/"view.lvproj"
        project.save(path,w.base,w.settings())
        w.open_path(self.folder/"demo.lvproj")
        self.assertFalse(w.fog)
        w.open_path(path)
        self.assertEqual(w.view_settings(),keep)
    def test_zoom_survives_redraw(self):
        w=self.w
        w.project_as(True)
        w.zoom(2)
        before=w.plot.camera.parallel_scale
        w.draw()
        self.assertAlmostEqual(w.plot.camera.parallel_scale,before)
        w.project_as(False)
    def test_bond_table(self):
        w=self.w
        w.bond_table()
        from PySide6.QtWidgets import QTableWidget
        tables=w.table_window.findChildren(QTableWidget)
        self.assertEqual(sorted(t.rowCount() for t in tables)[0],len(w.scene.bonds))
        next(t for t in tables if t.columnCount()==4).selectRow(0)
        self.assertEqual(len(w.selected_items),3)
        w.table_window.close()
    def test_edits(self):
        w=self.w
        base=w.base.copy()
        w.move_origin([0,0,.5])
        self.assertLess(abs(w.base.distance_matrix-base.distance_matrix).max(),1e-6)
        s=w.base.copy()
        s.append("Al",s[0].frac_coords+[0,0,.005])
        w.commit(s)
        with patch("PySide6.QtWidgets.QInputDialog.getDouble",return_value=(.1,True)),patch.object(QMessageBox,"question",return_value=QMessageBox.StandardButton.Yes):
            w.remove_duplicates()
        self.assertEqual(len(w.base),4)
    def test_magnetic(self):
        w=self.w
        from pymatgen.core import Structure,Lattice
        from latticeview.site_io import MOMENT
        w.commit(Structure(Lattice.cubic(2.87),["Fe","Fe"],[[0,0,0],[.5,.5,.5]],site_properties={MOMENT:[[0,0,2.2]]*2}))
        self.assertIn("139.537",w.magnetic_report([[0,0,2.2]]*2))
    def test_exports(self):
        w=self.w
        for ext in ("vesta","pdb","cif","vasp"):
            p=self.folder/("out."+ext)
            with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName",return_value=(str(p),"")):w.save_structure()
            w.open_path(p)
            self.assertEqual(len(w.base),16,ext)
            w.open_path(self.folder/"demo.lvproj")
    def test_polyhedron_integral(self):
        w=self.w
        from latticeview.field_lab import polyhedron_integrals
        from latticeview.fields import ScalarField
        n=np.array([60,60,96])
        f=ScalarField(np.ones(n),np.zeros(3),w.base.lattice.matrix/n[:,None],True,"one","e/Å³")
        rows=polyhedron_integrals(f,w.base,w)
        self.assertEqual(len(rows),2)
        np.testing.assert_allclose(rows[:,3],rows[:,1],rtol=.03)
    def test_theme(self):
        w=self.w
        from latticeview import theme
        self.assertEqual(w.bg,theme.CANVAS)
        self.assertTrue(w.plot.renderer.GetTexturedBackground())
        before=APP.styleSheet()
        w.set_theme("light")
        self.assertNotEqual(APP.styleSheet(),before)
        w.set_theme("dark")
        self.assertEqual(APP.styleSheet(),before)
        p=self.folder/"plain.png"
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName",return_value=(str(p),"")):w.export()
        from PIL import Image
        with Image.open(p) as im:
            x=np.asarray(im.convert("RGB"))
            self.assertEqual(len(np.unique(x[:40].reshape(-1,3),axis=0)),1)
        self.assertTrue(w.plot.renderer.GetTexturedBackground())
        w.white_preset()
        self.assertFalse(w.plot.renderer.GetTexturedBackground())
        w.dark_preset()
        self.assertTrue(w.plot.renderer.GetTexturedBackground())
    def test_new_dialogs(self):
        w=self.w
        for fn in (w.miller,w.model_properties,w.render_settings,w.orientation,w.powder,w.edit_charges):
            QTimer.singleShot(400,lambda:APP.activeModalWidget().reject())
            fn()
    def test_desktop_preview(self):
        if not headless:
            APP.processEvents()
            image=self.w.plot.screenshot(return_img=True)
            self.assertGreater(float(np.std(image)),10)
        self.assertTrue(any(k.startswith("atoms_") for k in self.w.plot.renderer.actors))
if __name__=="__main__":unittest.main(verbosity=2)
