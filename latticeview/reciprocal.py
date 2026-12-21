import numpy as np
import pyvista as pv
from PySide6.QtWidgets import QDialog,QVBoxLayout,QPushButton,QFileDialog,QMessageBox
from PySide6.QtGui import QAction
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from pyvistaqt import QtInteractor
from .quantitative import AnalysisWindow
from .diffraction import pattern,reciprocal_points,brillouin_vertices

class DiffractionWindow(AnalysisWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('LatticeView 0.7.0 — Diffraction and reciprocal space')
        menu=self.menuBar().addMenu('Diffraction')
        for label,fn in [('Powder XRD and comparison',self.powder),('Reciprocal lattice / Brillouin zone',self.reciprocal),('Scherrer size',self.scherrer),('Williamson–Hall fit',self.wh)]:
            a=QAction(label,self); a.triggered.connect(lambda checked=False,f=fn:self.safe(f)); menu.addAction(a)
    def powder(self):
        t=self.ask('Powder XRD','Wavelength (Å), min/max 2θ, FWHM (degrees), Lorentzian fraction (0–1)','1.5406 20 90 0.15 0.5')
        if t is None:return
        x,y,p=pattern(self.displayed(),*map(float,t.split()))
        d=QDialog(self); d.setWindowTitle('Powder XRD'); d.resize(900,600); layout=QVBoxLayout(d)
        fig=Figure(tight_layout=True); ax=fig.add_subplot(); ax.plot(x,y,label='Simulated'); ax.set(xlabel='2θ (degrees)',ylabel='Normalized intensity (%)'); canvas=FigureCanvasQTAgg(fig); layout.addWidget(canvas)
        for pos,intensity,hs in zip(p.x,p.y,p.hkls):
            if intensity>=15: ax.annotate('/'.join(str(tuple(h['hkl'])) for h in hs),(pos,np.interp(pos,x,y)),rotation=90,fontsize=7,xytext=(0,4),textcoords='offset points')
        ax.set_ylim(0,130); ax.legend()
        def compare():
            path,_=QFileDialog.getOpenFileName(d,'Two-column numeric CSV or text','','Data (*.csv *.txt *.xy *.dat);;All files (*)')
            if not path:return
            try:
                a=np.loadtxt(path,delimiter=',' if path.lower().endswith('.csv') else None,ndmin=2)
                if a.shape[1]!=2 or not np.isfinite(a).all() or a[:,1].max()<=0:raise ValueError('Expected two finite numeric columns and positive maximum intensity.')
                ax.plot(a[:,0],100*a[:,1]/a[:,1].max(),label='Experimental'); ax.legend(); canvas.draw()
            except Exception as e: QMessageBox.warning(d,'Import error',str(e))
        def save():
            path,_=QFileDialog.getSaveFileName(d,'Save simulated profile','','CSV (*.csv)')
            if path:np.savetxt(path,np.c_[x,y],delimiter=',',header='two_theta_deg,intensity_percent',comments='')
        def peaks():
            path,_=QFileDialog.getSaveFileName(d,'Save indexed reflections','','CSV (*.csv)')
            if path:
                import csv
                with open(path,'w',newline='',encoding='utf-8') as f:
                    w=csv.writer(f); w.writerow(['two_theta_deg','relative_intensity','d_A','hkl','multiplicity'])
                    for pos,i,ds,hs in zip(p.x,p.y,p.d_hkls,p.hkls):
                        for h in hs:w.writerow([pos,i,ds,str(h['hkl']),h['multiplicity']])
        def image():
            path,_=QFileDialog.getSaveFileName(d,'Save figure','','PNG (*.png);;SVG (*.svg)')
            if path:fig.savefig(path,dpi=600)
        for label,fn in [('Overlay experimental data',compare),('Export profile CSV',save),('Export indexed peaks CSV',peaks),('Export figure',image)]:
            b=QPushButton(label); b.clicked.connect(fn); layout.addWidget(b)
        d.exec()
    def reciprocal(self):
        t=self.ask('Reciprocal lattice','Index range ±n (1–8)','2')
        if t is None:return
        s=self.base; hkl,pts=reciprocal_points(s,int(t)); faces=brillouin_vertices(s)
        d=QDialog(self); d.resize(850,650); d.setWindowTitle('Reciprocal lattice (2π convention, Å⁻¹)'); layout=QVBoxLayout(d); plot=QtInteractor(d); layout.addWidget(plot.interactor)
        try:
            plot.add_points(pts,color='royalblue',point_size=9,render_points_as_spheres=True)
            for face in faces:
                mesh=pv.PolyData(np.asarray(face),np.r_[len(face),np.arange(len(face))]); plot.add_mesh(mesh,color='orange',opacity=.25,show_edges=True)
            plot.add_axes(color="white"); plot.reset_camera(); d.exec()
        finally:plot.close()
    def scherrer(self):
        t=self.ask('Scherrer','Wavelength Å, 2θ degrees, observed FWHM degrees, instrument FWHM degrees, shape factor K','1.5406 36 0.3 0.1 0.9')
        if t is None:return
        lam,ang,obs,inst,k=map(float,t.split())
        if not (lam>0 and 0<ang<180 and obs>inst>=0 and k>0):raise ValueError('Invalid widths or angle.')
        beta=np.deg2rad(np.sqrt(obs**2-inst**2)); size=k*lam/(beta*np.cos(np.deg2rad(ang/2)))/10
        QMessageBox.information(self,'Scherrer estimate',f'{size:.4f} nm\nGaussian instrumental correction; assumes size-only broadening.')
    def wh(self):
        t=self.ask('Williamson–Hall','Wavelength Å; corrected FWHM pairs (2θ degrees, FWHM degrees), separated by semicolons','1.5406; 33 0.2; 36 0.22; 60 0.3')
        if t is None:return
        parts=t.split(';'); lam=float(parts[0]); a=np.array([list(map(float,p.split())) for p in parts[1:]])
        if lam<=0 or a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all() or np.any(a<=0) or np.any(a[:,0]>=180):raise ValueError('Provide at least three valid corrected widths.')
        theta=np.deg2rad(a[:,0]/2); x=4*np.sin(theta); y=np.deg2rad(a[:,1])*np.cos(theta)
        if np.ptp(x)<1e-8:raise ValueError('Distinct angles required.')
        slope,intercept=np.polyfit(x,y,1); size=0.9*lam/intercept/10 if intercept>0 else float('nan')
        QMessageBox.information(self,'Williamson–Hall',f'Microstrain: {slope:.6g}\nSize (K=0.9): {size:.4g} nm\nIsotropic uniform deformation model; negative parameters indicate an unsuitable fit.')
        self.graph(x,y,'4 sin θ','β cos θ','Williamson–Hall data')
