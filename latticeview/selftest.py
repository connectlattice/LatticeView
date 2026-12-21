"""Checks a built program: LatticeView.exe --selftest report.txt. Uses only temporary files."""
from pathlib import Path
import sys, tempfile, traceback

def run(report):
    lines, failed = [], 0
    root = Path(__file__).resolve().parents[1]
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance()
    problems = []
    for name in ("warning", "critical"): setattr(QMessageBox, name, staticmethod(lambda *a: problems.append(str(a[-1]))))
    folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmp, state = Path(folder.name), {}
    def window():
        from .workspace import Workspace
        w = state["w"] = Workspace(QSettings(str(tmp/"ui.ini"), QSettings.Format.IniFormat))
        w.show(); app.processEvents()
        image = w.plot.screenshot(return_img=True)
        assert image.std() > 5, "The 3D view is blank."
    def files():
        w = state["w"]
        for name in ("AlN.cif", "AlScN_mixed_ADP_synthetic.cif"): w.open_path(root/"samples"/name)
        for i in range(6): w.apply_style(i)
        assert w.poly_items or w.adp_missing == 0
    def exchange():
        from .file_formats import read_any
        w = state["w"]; w.open_path(root/"samples"/"AlN.cif")
        w.write_vesta(tmp/"a.vesta", w.base); w.write_pdb(str(tmp/"a.pdb"), w.base)
        assert len(read_any(tmp/"a.vesta")[0]) == len(read_any(tmp/"a.pdb")[0]) == len(w.base)
    def powder():
        from .powder_dialog import PowderDialog
        d = PowderDialog(state["w"])
        assert d.table.item(0, 0).text() == "(1 0 -1 0)", d.note.text()
        d.disp.setChecked(True); d.calculate(); d.beam.setCurrentIndex(1); d.calculate(); d.write_figure(tmp/"a.tif", dpi=150)
    def density():
        import numpy as np
        from . import map_tools as mt
        from .fields import make_isosurface
        from .powder import indices_to
        s = state["w"].base; h, _ = indices_to(s.lattice.matrix, .6); h = np.vstack(([[0, 0, 0]], h))
        f = mt.synthesis(s.lattice.matrix, h, mt.factors(s, h), 4*np.max(abs(h), axis=0)+1)
        assert make_isosurface(f, 10.).GetNumberOfPoints() > 50
        from .field_lab import FieldLab
        d = FieldLab(state["w"]); d.select(f, s); d.render_scene(); d.plot.close(); d.close()
    def science():
        from . import map_tools as mt
        s = state["w"].base
        assert mt.electrostatic(s, {"Al": 3, "N": -3})[0] < 0
        assert "BNS" in state["w"].magnetic_report([[0, 0, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]])
    def vector():
        from unittest.mock import patch
        w = state["w"]; w.apply_style(0)
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(tmp/"a.svg"), "")): w.vector_export()
        assert (tmp/"a.svg").stat().st_size > 500
    def resources():
        for name in ("README.txt", "assets/lattice_mark.png", "assets/latticeview_logo.png", "assets/latticeview.ico")+(("THIRD_PARTY_NOTICES.txt", "LICENSE", "licenses/LGPL-3.txt", "licenses/GPL-3.txt", "licenses/LGPL-2.1.txt") if getattr(sys, "frozen", False) else ()): assert (root/name).is_file(), name
    for title, fn in (("Program files", resources), ("Window and 3D view", window), ("Open files and draw every style", files), ("VESTA and PDB files", exchange),
                      ("Powder patterns", powder), ("Electron density", density), ("Charges and magnetic symmetry", science), ("SVG export", vector)):
        problems.clear()
        try:
            fn()
            if problems: raise RuntimeError("; ".join(problems))
            lines.append("OK      "+title)
        except Exception:
            failed += 1; lines.append("FAILED  "+title+"\n"+traceback.format_exc())
    if "w" in state: state["w"].close()
    lines.append("RESULT  "+("all checks passed" if not failed else f"{failed} checks failed"))
    Path(report).write_text("\n".join(lines)+"\n", encoding="utf-8")
    return 1 if failed else 0
