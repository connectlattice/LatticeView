"""Qt and VTK smoke test. Use the same Python as the application."""
import os,sys
headless='--headless' in sys.argv
if headless:
    os.environ['QT_QPA_PLATFORM']='offscreen'
    os.environ['PYVISTA_OFF_SCREEN']='true'
    os.environ['VTK_DEFAULT_OPENGL_WINDOW']='vtkEGLRenderWindow'
os.environ['QT_API']='pyside6'
from PySide6.QtWidgets import QApplication
import numpy as np
from latticeview.scene_window import SceneWindow
from latticeview.field_lab import FieldLab
from latticeview.volume import integral
from pathlib import Path
import tempfile
def main():
    app=QApplication([])
    w=SceneWindow()
    if not headless: w.show()
    app.processEvents()
    d=FieldLab(w)
    try:
        if headless:
            import pyvista as pv
            qtplot=d.plot
            d.plot=pv.Plotter(off_screen=True,window_size=(940,760))
            d.plot.show(auto_close=False)
        else:
            d.show()
        app.processEvents()
        d.example()
        app.processEvents()
        assert len(d.items)==3 and abs(integral(d.field))<1e-10
        assert d.plot.renderer.actors
        d.color_field.setChecked(True)
        d.render_scene()
        d.color_field.setChecked(False)
        d.hkl.setText("1 1 1")
        d.offset.setValue(1.2)
        d.render_scene()
        assert np.nanmax(d.cut()[3])>0
        d.grad()
        assert len(d.items)==4
        d.primary.setCurrentIndex(2)
        d.render_scene(True)
        app.processEvents()
        path=Path(tempfile.gettempdir())/"LatticeView_v140_field_preview.png"
        image=d.plot.screenshot(str(path),return_img=True)
        assert image is not None and np.std(image)>10
        from PySide6.QtCore import QTimer
        def finish_graph():
            app.activeModalWidget().accept()
        for fn in [d.section_plot,d.summary]:
            QTimer.singleShot(150,finish_graph)
            fn()
        print("Field Studio checks passed", "with separate EGL renderer" if headless else "on desktop",path)
    finally:
        d.plot.close()
        if headless: qtplot.close()
        d.close()
        w.close()
if __name__=='__main__': main()
