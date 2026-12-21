import numpy as np
from PySide6.QtWidgets import QDialog,QVBoxLayout,QPushButton,QFileDialog,QMessageBox
from PySide6.QtGui import QAction
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .advanced import AdvancedWindow
from .analysis import neighbors,rdf,coordination,geometry

class AnalysisWindow(AdvancedWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('LatticeView 0.6.0 — Quantitative crystallography')
        menu=self.menuBar().addMenu('Analysis')
        for label,fn in [('Crystal density and volume',self.bulk),('Radial distribution function',self.radial),('Coordination distribution',self.coord),('Neighbor distance histogram',self.distances),('Neighbor angle histogram',self.angles),('Distance / angle / dihedral',self.geom),('Lattice direction',self.direction),('Lattice mismatch',self.mismatch)]:
            a=QAction(label,self); a.triggered.connect(lambda checked=False,f=fn:self.safe(f)); menu.addAction(a)
    def bulk(self):
        s=self.base; QMessageBox.information(self,'Crystal properties · input cell',f'Formula: {s.composition.reduced_formula}\nSites: {len(s)}\nVolume: {s.volume:.6f} Å³\nDensity: {float(s.density):.6f} g/cm³')
    def ask_cutoff(self):
        t=self.ask('Neighbor cutoff','Distance in Å (all species)','2.2'); return None if t is None else float(t)
    def graph(self,x,y,xlabel,ylabel,title,bars=False):
        d=QDialog(self); d.setWindowTitle(title); d.resize(750,500); layout=QVBoxLayout(d)
        fig=Figure(tight_layout=True); ax=fig.add_subplot(); (ax.bar if bars else ax.plot)(x,y); ax.set(xlabel=xlabel,ylabel=ylabel,title=title); layout.addWidget(FigureCanvasQTAgg(fig))
        def save():
            path,_=QFileDialog.getSaveFileName(d,'Export data','','CSV (*.csv)')
            if path: np.savetxt(path if path.endswith('.csv') else path+'.csv',np.column_stack((x,y)),delimiter=',',header=xlabel+','+ylabel,comments='')
        b=QPushButton('Export CSV'); b.clicked.connect(save); layout.addWidget(b); d.exec()
    def radial(self):
        c=self.ask_cutoff()
        if c is not None:self.graph(*rdf(self.displayed(),c),'r (Å)','g(r)','Total periodic RDF (bulk normalization)')
    def coord(self):
        c=self.ask_cutoff()
        if c is not None:
            x,y=np.unique(coordination(self.displayed(),c),return_counts=True); self.graph(x,y,'Coordination number','Site count','Coordination distribution',True)
    def distances(self):
        c=self.ask_cutoff()
        if c is not None:
            *_,d=neighbors(self.displayed(),c); y,e=np.histogram(d,bins=50,range=(0,c)); self.graph((e[1:]+e[:-1])/2,y,'Distance (Å)','Directed neighbor count','Neighbor distances')
    def angles(self):
        c=self.ask_cutoff()
        if c is None:return
        s=self.displayed(); i,j,img,_=neighbors(s,c); vectors=s.lattice.get_cartesian_coords(s.frac_coords[j]+img-s.frac_coords[i]); counts=np.bincount(i,minlength=len(s));
        if np.sum(counts.astype(float)*(counts-1)/2)>2000000:raise ValueError('Too many neighbor pairs; reduce cutoff.')
        y=np.zeros(90,dtype=int); order=np.argsort(i); offsets=np.r_[0,np.cumsum(counts)]
        for a,b in zip(offsets[:-1],offsets[1:]):
            v=vectors[order[a:b]]; v=v/np.linalg.norm(v,axis=1)[:,None]; q=np.triu_indices(len(v),1); ang=np.degrees(np.arccos(np.clip((v@v.T)[q],-1,1))); y+=np.histogram(ang,bins=90,range=(0,180))[0]
        self.graph(np.arange(1,180,2),y,'Angle (degrees)','Count','Neighbor angles')
    def geom(self):
        t=self.ask('Geometry','Zero-based site indices; each followed by image i j k; separate sites with semicolons','0 0 0 0; 2 0 0 0')
        if t is None:return
        rows=np.array([list(map(int,r.split())) for r in t.split(';')]); value=geometry(self.displayed(),rows[:,0].tolist(),rows[:,1:]); QMessageBox.information(self,'Measurement',f'{value:.6f} '+('Å' if len(rows)==2 else 'degrees'))
    def direction(self):
        t=self.ask('Direction','Three direct-lattice indices u v w','0 0 1')
        if t is None:return
        v=self.base.lattice.get_cartesian_coords(list(map(int,t.split())))
        if np.linalg.norm(v)==0:raise ValueError('Zero direction.')
        up=np.eye(3)[np.argmin(abs(v/np.linalg.norm(v)))]; self.plot.view_vector(v,viewup=up); self.plot.render()
    def mismatch(self):
        t=self.ask('Lattice mismatch','Reference a b c (Å)','3.112 3.112 4.982')
        if t is None:return
        ref=np.array(list(map(float,t.split())))
        if ref.shape!=(3,) or not np.all(np.isfinite(ref)) or np.any(ref<=0):raise ValueError('Three positive reference lengths required.')
        m=np.round(100*(np.array(self.base.lattice.abc)/ref-1),4)+0.; QMessageBox.information(self,'Axial length mismatch','a, b, c (%): '+', '.join(f'{x:.4f}' for x in m)+'\nNot a full strain tensor.')
