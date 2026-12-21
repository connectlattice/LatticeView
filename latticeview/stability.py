import logging
from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from PySide6.QtGui import QAction
from .publication import PublicationWindow

class StableWindow(PublicationWindow):
    def __init__(self):
        self.instanced=False
        super().__init__()
        self.setWindowTitle('LatticeView 1.0.0 — Windows edition')
        menu=self.menuBar().addMenu('Performance')
        for label,fn in [('Quality mode',lambda:self.performance(False)),('Instanced preview',lambda:self.performance(True))]:
            action=QAction(label,self); action.triggered.connect(lambda checked=False,f=fn:f()); menu.addAction(action)
    def performance(self,enabled):
        self.instanced=enabled
        if enabled:self.ao=False
        self.draw()
    def draw(self,*args):
        try:super().draw(*args)
        except Exception as exc:
            logging.exception('Rendering failed')
            QMessageBox.warning(self,'Rendering error',str(exc))
    def export_geometry(self):
        if self.instanced:
            QMessageBox.information(self,'Geometry export','Switch to Quality mode before exporting geometry.'); return
        super().export_geometry()
