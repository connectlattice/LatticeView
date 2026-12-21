"""Lattice brand: colors taken from the connectlattice.net logo, cover and sign-up card."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QLinearGradient, QPainter, QPen, QRadialGradient

TEAL, MAGENTA, PINK, CYAN, INK = "#0d7680", "#d6127e", "#fa489e", "#61d6de", "#13242e"
CANVAS = "#0a212a"
CANVAS_LINE = "#c5e3e6"
OLD_CANVAS = {"#142132", "#17202b"}
SERIFS = ("Source Serif 4", "Palatino Linotype", "Book Antiqua", "Palatino", "Georgia", "Noto Serif", "DejaVu Serif", "Liberation Serif")

DARK = dict(window="#081c25", bar="#071820", panel="#0a212a", field="#0d2b36", raised="#103440", hover="#164652", line="#1b4a56", strong="#2b6a76",
            text="#eaf6f7", soft="#9fc3c9", faint="#5f8890", accent=CYAN, accent_text="#06161e", select="#14505b", select_text="#ffffff",
            primary=MAGENTA, primary_hover="#e92f92", on=TEAL, on_hover="#118994", note="#0c3a44", icon="#bfe3e7", stripe="#0c2731")
LIGHT = dict(window="#f6f9f9", bar="#ffffff", panel="#ffffff", field="#f7fafa", raised="#f1f7f7", hover="#e0f0f1", line="#dee6e8", strong="#a9c6ca",
             text=INK, soft="#55697a", faint="#93a3ad", accent=TEAL, accent_text="#ffffff", select="#d9eeef", select_text="#0a5a62",
             primary=MAGENTA, primary_hover="#b90d6b", on=TEAL, on_hover="#0a646d", note="#e2f2f3", icon="#2c4c59", stripe="#f3f8f8")
THEMES = {"dark": DARK, "light": LIGHT}
active = dict(DARK)

def use(name):
    active.clear(); active.update(THEMES.get(name, DARK))

def palette():
    from PySide6.QtGui import QPalette
    p, r = QPalette(), QPalette.ColorRole
    for role, key in ((r.Window, "window"), (r.WindowText, "text"), (r.Base, "field"), (r.AlternateBase, "stripe"), (r.Text, "text"), (r.Button, "raised"),
                      (r.ButtonText, "text"), (r.Highlight, "accent"), (r.HighlightedText, "accent_text"), (r.PlaceholderText, "faint"), (r.ToolTipBase, "raised"),
                      (r.ToolTipText, "text"), (r.Link, "accent"), (r.Light, "hover"), (r.Midlight, "line"), (r.Mid, "line"), (r.Dark, "strong"), (r.Accent, "accent")):
        p.setColor(role, QColor(active[key]))
    for role in (r.WindowText, r.Text, r.ButtonText): p.setColor(QPalette.ColorGroup.Disabled, role, QColor(active["faint"]))
    return p

def backdrop(width, height):
    """The cover artwork's glow and honeycomb. It fades out behind the model."""
    width, height = max(64, int(width)), max(64, int(height))
    image = QImage(width, height, QImage.Format.Format_RGB32)
    p = QPainter(image); p.setRenderHint(QPainter.RenderHint.Antialiasing)
    base = QLinearGradient(0, 0, width, height)
    for at, c in ((0, "#06161e"), (.5, CANVAS), (1, "#071a22")): base.setColorAt(at, QColor(c))
    p.fillRect(image.rect(), QBrush(base))
    glow = QRadialGradient(QPointF(width*.78, height*.4), max(width, height)*.55)
    glow.setColorAt(0, QColor(20, 78, 92, 190)); glow.setColorAt(.5, QColor(16, 59, 70, 90)); glow.setColorAt(1, QColor(10, 33, 42, 0))
    p.fillRect(image.rect(), QBrush(glow))
    rng = np.random.default_rng(7)
    size = max(26., min(width, height)/17)
    nodes = {}
    def strength(x, y):
        d = np.hypot((x-width/2)/(width*.5), (y-height/2)/(height*.62))
        return float(np.clip((d-.62)/.55, 0, 1))
    edges = set()
    for r in range(-1, int(height/size/1.5)+3):
        for q in range(-1, int(width/size/3**.5)+3):
            x, y = size*3**.5*(q+(r % 2)/2), size*1.5*r
            ring = [(x+size*np.cos(a), y+size*np.sin(a)) for a in np.radians(np.arange(30, 390, 60))]
            keys = []
            for a, b in ring:
                key = next((k for k in ((round(a)+i, round(b)+j) for i in (0, -1, 1) for j in (0, -1, 1)) if k in nodes), (round(a), round(b)))
                if key not in nodes:
                    s = np.sin(key[0]*12.9898+key[1]*78.233)*43758.5453; t = np.sin(key[0]*39.346+key[1]*11.135)*24634.6345
                    nodes[key] = (a+(s-np.floor(s)-.5)*size*.22, b+(t-np.floor(t)-.5)*size*.22)
                keys.append(key)
            for a, b in zip(keys, keys[1:]+keys[:1]):
                if a != b: edges.add((min(a, b), max(a, b)))
    for a, b in sorted(edges):
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        s = strength((x0+x1)/2, (y0+y1)/2)
        if s > .01: p.setPen(QPen(QColor(97, 214, 222, int(62*s)), 1.1)); p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
    p.setPen(Qt.PenStyle.NoPen)
    outer = sorted(k for k, v in nodes.items() if strength(*v) > .35 and 0 <= v[0] <= width and 0 <= v[1] <= height)
    bright = set(rng.choice(len(outer), min(len(outer), max(4, len(outer)//11)), replace=False).tolist()) if outer else set()
    for n, key in enumerate(outer):
        x, y = nodes[key]; s = strength(x, y)
        if n in bright:
            c = QColor(PINK if n % 4 == 0 else CYAN)
            halo = QRadialGradient(QPointF(x, y), size*.75); h = QColor(c); h.setAlpha(int(105*s)); halo.setColorAt(0, h); h = QColor(c); h.setAlpha(0); halo.setColorAt(1, h)
            p.setBrush(QBrush(halo)); p.drawEllipse(QPointF(x, y), size*.75, size*.75)
            c.setAlpha(int(200*s)); p.setBrush(c); p.drawEllipse(QPointF(x, y), 2.8, 2.8)
        else: p.setBrush(QColor(127, 222, 229, int(95*s))); p.drawEllipse(QPointF(x, y), 1.5, 1.5)
    p.end()
    return image

def as_texture(image):
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkRenderingCore import vtkTexture
    from vtkmodules.util.numpy_support import numpy_to_vtk
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = image.width(), image.height()
    a = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :3*w].reshape(h, w, 3)[::-1]
    data = vtkImageData(); data.SetDimensions(w, h, 1)
    data.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(a).reshape(-1, 3), deep=True))
    t = vtkTexture(); t.SetInputData(data); t.InterpolateOn()
    return t

def css():
    from string import Template
    from PySide6.QtGui import QFontDatabase
    have = set(QFontDatabase.families())
    return Template(SHEET).substitute(active, wordmark='"'+next((f for f in SERIFS if f in have), "serif")+'"')

SHEET = """
QWidget {color:$text}
QMainWindow, QDialog, QMessageBox {background:$window}
QToolTip {background:$raised;color:$text;border:1px solid $strong;padding:4px}
QMenuBar {background:$bar;color:$text;padding:3px 10px;border-bottom:1px solid $line}
QMenuBar::item {padding:5px 10px;border-radius:4px;background:transparent}
QMenuBar::item:selected, QMenu::item:selected {background:$select;color:$select_text}
QMenu {padding:5px;background:$panel;color:$text;border:1px solid $line}
QMenu::item {padding:6px 24px 6px 20px;border-radius:4px}
QMenu::item:disabled {color:$faint}
QMenu::separator {height:1px;background:$line;margin:4px 7px}
QFrame#bar {background:$bar;border-bottom:1px solid $line}
QFrame#inspector {background:$panel;border-left:1px solid $line}
QWidget#displaypage,QWidget#datapage,QWidget#viewpage,QWidget#selectpage,QFrame#inspector QScrollArea {background:$panel;border:none}
QFrame#measurebar {background:$note}
QLabel#wordmark {font-family:$wordmark;font-size:20px;font-weight:700;color:$text;padding-right:8px}
QFrame#bar QToolButton, QFrame#measurebar QToolButton, QFrame#inspector QToolButton {border:1px solid transparent;padding:6px 9px;border-radius:6px;color:$text;font-weight:500;background:transparent}
QFrame#bar QToolButton:hover, QFrame#inspector QToolButton:hover, QFrame#measurebar QToolButton:hover {background:$hover}
QFrame#bar QToolButton:checked {background:$on;color:white}
QFrame#bar QToolButton#primary {background:$primary;color:white;padding:6px 15px;border-radius:15px;font-weight:600}
QFrame#bar QToolButton#primary:hover {background:$primary_hover}
QFrame#bar QToolButton:disabled {color:$faint}
QToolButton:focus,QPushButton:focus {border:1px solid $accent}
QFrame#sep {background:$line;max-width:1px;min-width:1px;max-height:24px}
QFrame#rule {background:$line;min-height:1px;max-height:1px}
QLabel#heading {font-weight:600;font-size:14px;color:$text}
QLabel#note {color:$soft;font-size:12px}
QLabel#formula {font-family:$wordmark;font-size:22px;font-weight:700;color:$text}
QTabBar::tab {background:transparent;color:$soft;padding:9px 13px;border:none;border-bottom:2px solid $line}
QTabBar::tab:selected {color:$accent;border-bottom:2px solid $accent}
QTabBar::tab:hover {background:$hover}
QTabWidget::pane {border:1px solid $line;border-radius:6px;top:-1px}
QFrame#inspector QTabBar::tab {padding:13px 6px 11px;font-weight:500}
QScrollArea {border:none;background:transparent}
QPushButton {background:$raised;color:$text;border:1px solid $strong;border-radius:6px;padding:7px 14px}
QPushButton:hover {background:$hover;border-color:$accent}
QPushButton:default {background:$on;color:white;border-color:$on}
QPushButton:default:hover {background:$on_hover}
QPushButton:disabled {color:$faint;border-color:$line;background:transparent}
QFrame#inspector QPushButton {padding:7px 8px}
QWidget#viewpage QToolButton {border:1px solid $line;background:$raised}
QLineEdit, QPlainTextEdit, QTextBrowser, QTextEdit, QTableView, QTableWidget, QListWidget, QTreeWidget {background:$field;alternate-background-color:$stripe;color:$text;border:1px solid $line;border-radius:6px;selection-background-color:$select;selection-color:$select_text;gridline-color:$line}
QLineEdit {padding:5px 7px}
QPlainTextEdit, QTextBrowser {padding:4px}
QHeaderView::section {background:$raised;color:$text;padding:6px;border:none;border-bottom:1px solid $line;font-weight:600}
QTableCornerButton::section {background:$raised;border:none}
QFrame#inspector QSpinBox, QFrame#inspector QDoubleSpinBox, QFrame#inspector QComboBox, QFrame#measurebar QComboBox {min-height:30px;font-weight:500}
QFrame#inspector QTreeWidget {border:none;background:$panel;outline:none}
QFrame#inspector QTreeWidget::item {padding:4px 0px;border-radius:3px}
QFrame#inspector QTreeWidget::item:hover,QFrame#inspector QTreeWidget::item:selected {background:$hover;color:$text}
QFrame#inspector QPlainTextEdit {font-size:12px}
QListWidget#matches {border:none;outline:none}
QListWidget#matches::item {padding:8px;border-radius:4px}
QListWidget#matches::item:selected {background:$select;color:$select_text}
QStatusBar {color:$soft;background:$bar;border-top:1px solid $line;padding:2px 10px;font-size:12px}
QStatusBar::item {border:0px}
QDialogButtonBox {dialogbuttonbox-buttons-have-icons:0}
QLabel:disabled, QCheckBox:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {color:$faint}
QStatusBar QLabel {color:$soft;font-size:12px}
"""
