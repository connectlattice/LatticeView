"""Optional Windows Qt/PyVista smoke test; run only with desktop dependencies.
Not executed in the restricted source-development environment."""
import os
os.environ["QT_API"]="pyside6"
from pathlib import Path
import tempfile
import numpy as np
from PySide6.QtWidgets import QApplication
from latticeview.scene_window import SceneWindow
from latticeview.scene_composer import SceneComposer
from latticeview.scene_document import SceneDocument,SiteRef,Measurement
from latticeview.periodic_scene import periodic_edges
from latticeview.connectivity import periodic_components,hydrogen_bonds
from latticeview.site_io import read_structure

def main():
    app=QApplication([])
    w=SceneWindow();w.show();app.processEvents()
    d=None
    try:
        samples=Path(__file__).resolve().parent/"samples"
        s,notes=read_structure(samples/"AlScN_mixed_ADP_synthetic.cif")
        assert len(s)==4 and not s.is_ordered
        w.base=s;w.assign_labels(s);w.name="Synthetic mixed AlScN";w.draw();app.processEvents()
        d=SceneComposer(w);d.show();app.processEvents()
        d.doc=SceneDocument.load(samples/"Synthetic_AlScN_AlN_scene.lvscene")
        d.set_layers(0);d.render(reset=True);app.processEvents()
        assert len(d.doc.phases)==2 and len(d.visible_atoms)>4
        assert len(d.doc.measurements)==2
        assert d.plot.renderer.actors
        assert abs(d.doc.measure(d.doc.measurements[0])[1]-4.982*.382)<1e-7
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"test.lvscene";d.doc.save(p);again=SceneDocument.load(p)
            np.testing.assert_allclose(again.measure(again.measurements[1])[1],d.doc.measure(d.doc.measurements[1])[1])
        demo=SceneDocument.load(samples/"Synthetic_network_and_hbond.lvscene")
        mol,net=demo.phases
        h=hydrogen_bonds(mol.frac,mol.lattice,mol.identities,periodic_edges(mol.frac,mol.lattice,2.5))
        assert len(h)==1 and h[0].acceptor_image==(1,0,0)
        c=periodic_components(1,periodic_edges(net.frac,net.lattice,3.1))
        assert c[0].dimension==3
        d.doc=demo;d.set_layers(0);d.render(reset=True);app.processEvents()
        assert d.hbond_cache[mol.id]
        path=Path(tempfile.gettempdir())/"LatticeView_v130_scene_preview.png"
        d.plot.screenshot(str(path),window_size=(1400,900))
        print("Scene desktop smoke passed; inspect",path)
    finally:
        if d is not None:d.plot.close();d.close()
        w.close()
if __name__=="__main__":main()
