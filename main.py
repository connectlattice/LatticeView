import os,sys,logging
from pathlib import Path
from logging.handlers import RotatingFileHandler
os.environ['QT_API']='pyside6'
logdir=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'LatticeView'
logdir.mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,handlers=[RotatingFileHandler(logdir/'latticeview.log',maxBytes=1000000,backupCount=3)],format='%(asctime)s %(levelname)s %(message)s')
def report(t,v,tb):
    logging.error('Unhandled exception',exc_info=(t,v,tb)); sys.__excepthook__(t,v,tb)
sys.excepthook=report
if __name__=='__main__':
    from PySide6.QtWidgets import QApplication, QSplashScreen
    from PySide6.QtGui import QIcon, QPixmap
    from PySide6.QtCore import Qt
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LatticeView.Crystallography.1")
    app=QApplication(sys.argv)
    from latticeview.workspace_style import configure_app
    configure_app(app)
    app.setApplicationName('LatticeView'); app.setApplicationVersion('1.4.3-alpha')
    if '--selftest' in sys.argv:
        from latticeview.selftest import run
        code=run(sys.argv[sys.argv.index('--selftest')+1]); sys.stdout and sys.stdout.flush(); os._exit(code)
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent/'assets'/'latticeview.ico')))
    splash=QSplashScreen(QPixmap(str(Path(__file__).resolve().parent / "assets" / "latticeview_logo.png")))
    splash.showMessage("Loading LatticeView 1.4.3 alpha…", Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, Qt.GlobalColor.white)
    splash.show(); app.processEvents()
    from latticeview.workspace import Workspace
    w=Workspace(); w.setWindowIcon(app.windowIcon()); w.show()
    splash.finish(w); sys.exit(app.exec())
