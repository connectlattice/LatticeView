"""Small, high-DPI line symbols and styles for the desktop workspace."""
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QCheckBox
from . import theme

def icon(key, ink=None):
    ink=ink or theme.active["icon"]
    pix=QPixmap(96,96)
    pix.fill(Qt.GlobalColor.transparent)
    p=QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(4,4)
    p.setPen(QPen(QColor(ink),1.8,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
    def line(*xy):
        p.drawPolyline(QPolygonF([QPointF(*xy[i:i+2]) for i in range(0,len(xy),2)]))
    def circle(x,y,r):
        p.drawEllipse(QPointF(x,y),r,r)
    def box(x,y,w,h,r=2):
        p.drawRoundedRect(QRectF(x,y,w,h),r,r)
    if key=="open":
        line(2,18,2,5,9,5,11,7,20,7,20,10)
        line(2,19,5,10,22,10,19,19,2,19)
    elif key=="save":
        line(4,3,16,3,21,8,21,21,3,21,3,3,4,3)
        line(8,3,8,9,15,9,15,3)
        line(7,21,7,14,17,14,17,21)
    elif key=="undo":
        line(9,5,3,10,9,15)
        line(3,10,14,10)
        p.drawArc(QRectF(8,10,12,11),90*16,-140*16)
    elif key=="measure":
        line(2,15,15,2,22,9,9,22,2,15)
        for i in (5,8,11,14):line(i,17-i,i+2,19-i)
    elif key=="plane":
        line(2,13,9,7,22,10,15,16,2,13)
        line(12,3,12,10);line(12,14,12,21)
    elif key=="export":
        line(4,14,4,20,20,20,20,14);line(7,8,12,3,17,8);line(12,3,12,15)
    elif key=="search":
        circle(10,10,6.7);line(15,15,21,21)
    elif key=="fit":
        for a,b in [(1,1),(1,-1),(-1,-1),(-1,1)]:
            line(12+4*a,12+9*b,12+9*a,12+9*b,12+9*a,12+4*b)
    elif key=="panel":
        box(2,4,20,16);line(15,4,15,20)
    elif key=="tune":
        for x,y in [(8,7),(16,17)]:
            line(3,y,x-3,y);line(x+3,y,21,y);circle(x,y,2.6)
    elif key=="table":
        box(3,4,18,16);line(3,10,21,10);line(3,15,21,15);line(10,10,10,20)
    elif key=="close":
        line(6,6,18,18);line(6,18,18,6)
    elif key=="cube":
        line(12,2,21,7,21,17,12,22,3,17,3,7,12,2)
        line(3,7,12,12,21,7);line(12,12,12,22)
    elif key=="layers":
        line(2,8,12,3,22,8,12,13,2,8);line(2,12,12,17,22,12);line(2,16,12,21,22,16)
    elif key=="cursor":
        line(5,3,5,19,9,15,12,21,15,20,12,14,18,14,5,3)
    elif key=="color":
        p.setBrush(QColor(ink));circle(12,12,8)
    p.end()
    return QIcon(pix)

class Switch(QCheckBox):
    def __init__(self,label):
        super().__init__(label)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(28)
        self.setSizePolicy(self.sizePolicy().Policy.Expanding,self.sizePolicy().Policy.Fixed)
    def hitButton(self,pos):
        return self.rect().contains(pos)
    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():p.setOpacity(.5)
        p.setPen(QColor(theme.active["text"]))
        p.drawText(self.rect(),Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignLeft,self.text())
        x=self.width()-36
        y=(self.height()-18)/2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.active["accent"] if self.isChecked() else theme.active["strong"]))
        p.drawRoundedRect(QRectF(x,y,34,18),9,9)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(x+(25 if self.isChecked() else 9),y+9),6.5,6.5)
        if self.hasFocus():
            p.setPen(QPen(QColor(theme.active["accent"]),1,Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self.rect().adjusted(0,0,-1,-1))
        p.end()

def apply_theme(app,name):
    theme.use(name)
    app.setPalette(theme.palette())
    app.setStyleSheet(theme.css())

def configure_app(app,name=None):
    from PySide6.QtGui import QFont,QFontDatabase
    app.setStyle("Fusion")
    from PySide6.QtCore import QSettings
    apply_theme(app,name or QSettings("LatticeView","Workspace").value("theme","dark"))
    families=QFontDatabase.families()
    font=QFont(next((name for name in ("Segoe UI","Inter","DejaVu Sans") if name in families),app.font().family()))
    font.setPointSizeF(10.)
    app.setFont(font)
