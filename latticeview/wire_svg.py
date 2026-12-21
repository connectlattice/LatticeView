"""Project the visible wireframe actors to independent SVG lines and nodes."""
import xml.etree.ElementTree as ET
from PySide6.QtGui import QColor

def drawing(plot,background):
    plot.render()
    renderer=plot.renderer
    width,height=plot.render_window.GetSize()
    if min(width,height)<1:
        raise ValueError("Show the model before exporting.")
    root=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width=str(width),
                    height=str(height),viewBox=f"0 0 {width} {height}")
    ET.SubElement(root,"rect",width="100%",height="100%",fill=QColor(background).name())
    def project(point):
        renderer.SetWorldPoint(*map(float,point),1.)
        renderer.WorldToDisplay()
        x,y,_=renderer.GetDisplayPoint()
        return f"{x:.3f}",f"{height-y:.3f}"
    count=0
    for name,actor in sorted(renderer.actors.items(),key=lambda a:a[0]=="atoms_nodes"):
        if not (name in {"unit_cell","atoms_nodes"} or name.startswith("bonds")) or not actor.GetVisibility():
            continue
        geom=actor.mapper.dataset
        prop=actor.GetProperty()
        color=QColor.fromRgbF(*prop.GetColor()).name()
        group=ET.SubElement(root,"g",id=name,opacity=str(prop.GetOpacity()))
        points=[project(p) for p in geom.points]
        if name=="atoms_nodes":
            for x,y in points:
                ET.SubElement(group,"circle",cx=x,cy=y,r=str(prop.GetPointSize()/2),fill=color)
                count+=1
        else:
            group.attrib.update({"stroke":color,"stroke-width":str(prop.GetLineWidth()),"stroke-linecap":"round"})
            lines=geom.lines
            i=0
            while i<len(lines):
                n=int(lines[i])
                ids=lines[i+1:i+1+n]
                for a,b in zip(ids,ids[1:]):
                    x,y=points[a]
                    u,v=points[b]
                    ET.SubElement(group,"line",x1=x,y1=y,x2=u,y2=v)
                    count+=1
                i+=n+1
    if not count:raise ValueError("No visible nodes or lines to export.")
    return ET.tostring(root,encoding="utf-8",xml_declaration=True)
