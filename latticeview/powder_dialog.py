"""One window for powder patterns: choose radiation, see the pattern, read the peaks."""
import csv
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QAbstractItemView, QSpinBox, QDialogButtonBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from .powder import SOURCES, index_text, is_hexagonal, profile, reflections

def spin(low, high, value, step, digits):
    w = QDoubleSpinBox(); w.setDecimals(digits); w.setRange(low, high); w.setSingleStep(step); w.setValue(value); w.setKeyboardTracking(False)
    return w

class PowderDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Powder diffraction · "+parent.name)
        self.resize(1080, 640)
        self.s, self.overlay, self.sets = parent.base, None, []
        body = QHBoxLayout(self)
        side = QWidget(); side.setFixedWidth(270); body.addWidget(side)
        col = QVBoxLayout(side); form = QFormLayout(); col.addLayout(form)
        self.beam = QComboBox(); self.beam.addItems(["X-ray", "Neutron"]); form.addRow("Radiation", self.beam)
        self.source = QComboBox(); self.source.addItems(SOURCES); form.addRow("Source", self.source)
        self.wave = spin(.1, 5, 1.54056, .01, 5); form.addRow("Wavelength (Å)", self.wave)
        self.low, self.high = spin(1, 170, 20, 5, 2), spin(5, 175, 90, 5, 2)
        form.addRow("2θ from (°)", self.low); form.addRow("2θ to (°)", self.high)
        self.width, self.eta = spin(.01, 5, .15, .05, 3), spin(0, 1, .5, .1, 2)
        form.addRow("Peak width (°)", self.width); form.addRow("Lorentzian share", self.eta)
        self.disp = QCheckBox("Anomalous dispersion"); form.addRow(self.disp)
        self.names = QCheckBox("Label peaks"); self.names.setChecked(True); form.addRow(self.names)
        for text, fn in (("Compare with measured data…", self.compare), ("Save figure…", self.save_figure), ("Save pattern as CSV…", self.save_profile), ("Save peak list as CSV…", self.save_peaks)):
            b = QPushButton(text); b.setAutoDefault(False); b.clicked.connect(lambda _=False, f=fn: self.safe(f)); col.addWidget(b)
        self.note = QLabel(); self.note.setWordWrap(True); col.addWidget(self.note); col.addStretch()
        tabs = QTabWidget(); body.addWidget(tabs, 1)
        page = QWidget(); box = QVBoxLayout(page)
        self.figure = Figure(layout="constrained"); self.canvas = FigureCanvasQTAgg(self.figure)
        box.addWidget(NavigationToolbar2QT(self.canvas, self)); box.addWidget(self.canvas, 1); tabs.addTab(page, "Pattern")
        self.table = QTableWidget(0, 6); self.table.setHorizontalHeaderLabels(["h k l", "2θ (°)", "d (Å)", "Intensity (%)", "Multiplicity", "|F|"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); self.table.verticalHeader().hide(); self.table.horizontalHeader().setStretchLastSection(True)
        tabs.addTab(self.table, "Peaks")
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(lambda: self.safe(self.calculate))
        self.beam.currentIndexChanged.connect(self.change_beam); self.source.currentIndexChanged.connect(self.change_source)
        for w in (self.wave, self.low, self.high, self.width, self.eta): w.valueChanged.connect(self.queue)
        self.wave.setEnabled(False)
        self.disp.toggled.connect(self.queue); self.names.toggled.connect(self.queue)
        self.safe(self.calculate)
    def safe(self, fn):
        try: fn(); return True
        except Exception as exc:
            self.note.setText(str(exc)); return False
    def queue(self, *_): self.timer.start(250)
    def change_beam(self, i):
        self.source.setEnabled(i == 0); self.disp.setEnabled(i == 0)
        self.wave.setEnabled(i == 1 or SOURCES[self.source.currentText()] is None); self.queue()
    def change_source(self, *_):
        lines = SOURCES[self.source.currentText()]
        self.wave.setEnabled(lines is None)
        if lines: self.wave.setValue(lines[0][0])
        self.queue()
    def lines(self):
        fixed = SOURCES[self.source.currentText()] if self.beam.currentIndex() == 0 else None
        return fixed or [(self.wave.value(), 1.)]
    def calculate(self):
        low, high = self.low.value(), self.high.value()
        self.sets = []
        for wave, weight in self.lines():
            peaks = reflections(self.s, self.beam.currentText(), wave, low, high, self.disp.isChecked() and self.disp.isEnabled())
            self.sets.append((peaks, weight))
        peaks = self.sets[0][0]
        if not peaks: raise ValueError("No reflections in this range.")
        self.x, self.y = profile(self.sets, low, high, self.width.value(), self.eta.value())
        hexagonal = is_hexagonal(self.s.lattice)
        self.table.setRowCount(len(peaks))
        for r, p in enumerate(peaks):
            for c, v in enumerate(["  ".join(index_text(h, hexagonal) for h, _ in p["hkl"]), f"{p['two_theta']:.4f}", f"{p['d']:.5f}", f"{p['intensity']:.3f}", str(p["multiplicity"]), f"{p['F']:.4f}"]):
                self.table.setItem(r, c, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        self.figure.clear(); self.paint(self.figure.add_subplot(), 9)
        self.canvas.draw_idle()
        self.note.setText(f"{len(peaks)} peaks. Indices refer to the input cell."+(" Occupancies and displacements are included." if any(a.properties.get("lv_adp_cart") is not None for a in self.s) else ""))
    def paint(self, ax, size, labels=True):
        ax.plot(self.x, self.y, color="#0b6e69", lw=1.2, label="Calculated")
        if self.overlay is not None:
            a = self.overlay; use = (a[:, 0] >= self.x[0]) & (a[:, 0] <= self.x[-1])
            if use.any(): ax.plot(a[use, 0], 100*a[use, 1]/a[use, 1].max(), color="#d2691e", lw=.9, label="Measured"); ax.legend(frameon=False, fontsize=size)
        if labels and self.names.isChecked():
            hexagonal, last = is_hexagonal(self.s.lattice), -99
            for p in self.sets[0][0]:
                if p["intensity"] < 4 or p["two_theta"]-last < (self.x[-1]-self.x[0])*.02: continue
                last = p["two_theta"]
                ax.annotate(index_text(p["hkl"][0][0], hexagonal), (last, float(np.interp(last, self.x, self.y))), rotation=90, ha="center", va="bottom",
                            fontsize=size, xytext=(0, 4), textcoords="offset points")
        ax.set(xlim=(self.x[0], self.x[-1]), ylim=(0, 128 if labels and self.names.isChecked() else 106), xlabel="2θ (°)", ylabel="Intensity (a.u.)")
    def compare(self):
        path, _ = QFileDialog.getOpenFileName(self, "Measured pattern: two columns, 2θ and intensity", "", "Data (*.xy *.csv *.txt *.dat *.asc);;All files (*)")
        if not path: return
        rows = []
        for line in open(path, encoding="utf-8", errors="replace"):
            try: v = [float(x) for x in line.replace(",", " ").replace(";", " ").split()[:2]]
            except ValueError: continue
            if len(v) == 2: rows.append(v)
        a = np.array(rows, float)
        if len(a) < 5 or not np.isfinite(a).all() or a[:, 1].max() <= 0: raise ValueError("Need two numeric columns: 2θ and intensity.")
        self.overlay = a; self.calculate()
    def save_figure(self):
        d = QDialog(self); d.setWindowTitle("Save figure"); f = QFormLayout(d)
        w, h = spin(30, 300, 80, 5, 1), spin(20, 300, 60, 5, 1)
        label, tick, dpi = QSpinBox(), QSpinBox(), QSpinBox()
        for b, lo, hi, v in ((label, 4, 40, 18), (tick, 4, 40, 12), (dpi, 72, 1200, 600)): b.setRange(lo, hi); b.setValue(v)
        frame = spin(.2, 5, 2, .5, 1); names = QCheckBox("Label peaks")
        for text, x in (("Width (mm)", w), ("Height (mm)", h), ("Axis labels (pt)", label), ("Numbers (pt)", tick), ("Frame width (pt)", frame), ("Resolution (dpi)", dpi)): f.addRow(text, x)
        f.addRow(names)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel); box.accepted.connect(d.accept); box.rejected.connect(d.reject); f.addRow(box)
        if not d.exec(): return
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "powder.tif", "TIFF (*.tif *.tiff);;PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if path: self.write_figure(path, w.value(), h.value(), label.value(), tick.value(), frame.value(), dpi.value(), names.isChecked())
    def write_figure(self, path, w=80, h=60, label=18, tick=12, frame=2., dpi=600, names=False):
        import matplotlib
        with matplotlib.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "svg.fonttype": "none", "pdf.fonttype": 42}):
            fig = Figure(figsize=(w/25.4, h/25.4), layout="constrained"); FigureCanvasAgg = __import__("matplotlib.backends.backend_agg", fromlist=["x"]).FigureCanvasAgg
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(); self.paint(ax, max(5, tick-4), names)
            ax.xaxis.label.set_size(label); ax.yaxis.label.set_size(label)
            ax.tick_params(labelsize=tick, width=frame, length=5, direction="in"); ax.set_yticks([])
            ax.xaxis.set_major_locator(__import__("matplotlib.ticker", fromlist=["x"]).MaxNLocator(4, steps=[1, 2, 5, 10]))
            for side in ax.spines.values(): side.set_linewidth(frame)
            extra = {"pil_kwargs": {"compression": "tiff_lzw"}} if str(path).lower().endswith((".tif", ".tiff")) else {}
            fig.savefig(path, dpi=dpi, **extra)
    def save_profile(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save pattern", "pattern.csv", "CSV (*.csv)")
        if path: np.savetxt(path, np.c_[self.x, self.y], delimiter=",", header="two_theta_deg,intensity_percent", comments="", fmt="%.6f")
    def save_peaks(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save peaks", "peaks.csv", "CSV (*.csv)")
        if path:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f); w.writerow(["h", "k", "l", "two_theta_deg", "d_A", "intensity_percent", "multiplicity", "F"])
                for p in self.sets[0][0]:
                    for h, m in p["hkl"]: w.writerow([*h, f"{p['two_theta']:.5f}", f"{p['d']:.6f}", f"{p['intensity']:.5f}", m, f"{p['F']:.6g}"])
