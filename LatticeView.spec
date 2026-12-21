# Build with build_exe.bat, or: python -m PyInstaller --noconfirm --clean LatticeView.spec
from pathlib import Path
from importlib.util import find_spec
from PyInstaller.utils.hooks import collect_all, collect_submodules
root = Path(SPECPATH)
datas = [(str(root/'README.txt'), '.'), (str(root/'LICENSE'), '.'), (str(root/'assets'), 'assets'), (str(root/'samples'), 'samples'),
         (str(root/'licenses'), 'licenses'), (str(root/'THIRD_PARTY_NOTICES.txt'), '.')]
binaries, hiddenimports = [], []
unwanted = ('.test', '.tests', '.testing', '.trame', '.jupyter', '.web', '.gui')
wanted = lambda name: not any(part in name+'.' for part in (u+'.' for u in unwanted))
for package in ('pymatgen', 'pyvista', 'pyvistaqt', 'spglib', 'monty', 'ase', 'xraydb'):
    if find_spec(package) is None:
        continue
    d, b, h = collect_all(package, filter_submodules=wanted)
    datas += [x for x in d if not any(p in ('test', 'tests') for p in Path(x[1]).parts)]
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules('latticeview')
hiddenimports += ['matplotlib.backends.backend_qtagg', 'matplotlib.backends.backend_agg', 'matplotlib.backends.backend_svg', 'matplotlib.backends.backend_pdf',
                  'vtkmodules.vtkRenderingOpenGL2', 'vtkmodules.vtkInteractionStyle', 'vtkmodules.vtkIOExportGL2PS', 'vtkmodules.vtkRenderingGL2PSOpenGL2',
                  'vtkmodules.vtkRenderingFreeType', 'vtkmodules.vtkRenderingUI', 'vtkmodules.util.data_model', 'vtkmodules.util.execution_model']
# Qt modules available only under the GPL must never be bundled.
GPL_ONLY = ('virtualkeyboard', 'datavisualization', 'qt6charts', 'quick3d', 'networkauth', 'qt6graphs')
a = Analysis(['main.py'], pathex=[str(root)], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=['PyQt5', 'PyQt6', 'PySide2', 'tkinter', 'IPython', 'pytest', 'trame', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtWebEngineCore', 'PySide6.QtPdf'])
a.binaries = [x for x in a.binaries if not any(k in x[0].lower() for k in GPL_ONLY)]
a.datas = [x for x in a.datas if not any(k in x[0].lower() for k in GPL_ONLY)]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='LatticeView', console=False, icon=str(root/'assets/latticeview.ico'), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='LatticeView')
