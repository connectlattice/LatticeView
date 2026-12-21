"""LatticeView 1.4.3 desktop shell. All model operations use the original workbench."""
from pathlib import Path
import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QSize, QTimer, QSettings, QSignalBlocker
from PySide6.QtGui import QAction, QPixmap, QKeySequence, QColor, QShortcut
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QHBoxLayout, QVBoxLayout, QFrame,
    QToolBar,QDockWidget,QTabBar,QStackedWidget,QScrollArea,QComboBox,QToolButton,QPushButton,
    QCheckBox,QFileDialog,QMessageBox,QSizePolicy,QColorDialog,QHeaderView,QAbstractItemView,QPlainTextEdit,QDoubleSpinBox)
from .scene_window import SceneWindow
from .workspace_style import apply_theme,icon,Switch
from . import theme
from .inspect_tools import Finder,sheet,input_metadata,summary,measure_points
from .site_io import STYLE,label_for

def line(parent,name,spacing=6,margins=(0,0,0,0)):
    frame=QFrame()
    frame.setObjectName(name)
    parent.addWidget(frame)
    layout=QHBoxLayout(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return layout

def label(layout,value,kind=""):
    w=QLabel(value)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(kind)
    layout.addWidget(w)
    return w

def rule(layout,vertical=False):
    f=QFrame()
    f.setObjectName("sep" if vertical else "rule")
    layout.addWidget(f)

def tool(layout,text,fn,symbol="",tip="",name="",dark=False):
    b=QToolButton()
    b.setText(text)
    b.setObjectName(name)
    if symbol:
        ink="#ffffff" if name=="primary" or dark else None
        b.setIcon(icon(symbol,ink))
        b.setProperty("symbol",symbol if ink is None else "")
    b.setIconSize(QSize(18,18))
    b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text else Qt.ToolButtonStyle.ToolButtonIconOnly)
    b.setToolTip(tip or text)
    b.setAccessibleName(tip or text)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda _=False:fn())
    layout.addWidget(b)
    return b

def button(layout,text,fn,key=""):
    b=QPushButton(text)
    if key:
        b.setIcon(icon(key))
        b.setProperty("symbol",key)
    b.clicked.connect(lambda _=False:fn())
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    layout.addWidget(b)
    return b

class Spot:
    """A drawn position, for measuring between periodic copies."""
    def __init__(self,xyz):self.coords=np.asarray(xyz,float)

def bind_check(w,state):
    with QSignalBlocker(w):w.setChecked(bool(state))

from .simple_view import SimpleView,GRID_TYPES,VASP
from .scene_view import ModelView,OPTIONS
from .selection import Selection
from .model_tools import ModelTools
from .bonding import OUTSIDE,element_colors
from . import file_formats

class Workspace(SimpleView,Selection,ModelTools,ModelView,SceneWindow):
    def __init__(self,preferences=None):
        self.ready=False
        self.dots=False
        self.model_visible=True
        self.metadata={}
        self.notes=[]
        self.group=""
        self.measuring=False
        self.pick_ids=[]
        self.pref=preferences if preferences is not None else QSettings("LatticeView","Workspace")
        super().__init__()
        self.setStyleSheet("")
        for item in self.findChildren(QToolBar):
            self.removeToolBar(item)
            item.deleteLater()
        dock=self.tree.parentWidget()
        old=self.takeCentralWidget()
        self.info.hide()
        self.init_simple()
        self._menus()
        root=QWidget()
        self.setCentralWidget(root)
        stack=QVBoxLayout(root)
        stack.setContentsMargins(0,0,0,0)
        stack.setSpacing(0)
        self._toolbar(stack)
        self._measurement_bar(stack)
        self._selection_bar(stack)
        main=QHBoxLayout()
        main.setSpacing(0)
        stack.addLayout(main,1)
        canvas=QVBoxLayout()
        canvas.setSpacing(0)
        main.addLayout(canvas,1)
        self._viewbar(canvas)
        canvas.addWidget(self.plot.interactor,1)
        self._inspector(main)
        self.removeDockWidget(dock)
        dock.deleteLater()
        # The original renderer still writes its status summary into this label.
        self.info.setParent(root)
        self.info.hide()
        old.deleteLater()
        self.statusBar().setSizeGripEnabled(False)
        self.hints=QLabel("Drag to rotate     ·     Scroll to zoom     ·     Middle drag to pan")
        self.statusBar().addWidget(self.hints,1)
        self.status=QLabel()
        self.status.setContentsMargins(0,0,12,0)
        self.hints.setContentsMargins(8,0,0,0)
        self.statusBar().addPermanentWidget(self.status)
        self.setAcceptDrops(True)
        self.escape=QShortcut(QKeySequence("Escape"),self)
        self.escape.activated.connect(self.cancel_tool)
        self.backdrop_timer=QTimer(self)
        self.backdrop_timer.setSingleShot(True)
        self.backdrop_timer.timeout.connect(lambda:(self.paint_backdrop(),self.plot.render()))
        self.ready=True
        self.restore_defaults()
        self.parallel=self.pref.value("parallel",False,type=bool)
        self.bg=theme.CANVAS
        self.cell_color=theme.CANVAS_LINE
        self.colors={**element_colors(),**self.colors,"Al":"#c6d6e6","N":"#4799ec"}
        self.sphere_resolution=36
        with QSignalBlocker(self.radius):self.radius.setValue(1.3)
        # Only the built-in example opens as a repeat preview.
        for w,v in zip(self.reps,(2,2,1)):
            with QSignalBlocker(w):w.setValue(v)
        screen=QApplication.primaryScreen().availableGeometry()
        self.compact(screen.width()<1100)
        self.resize(min(1240,screen.width()-32),min(800,screen.height()-72))
        self.draw()
        self.home()
        self.set_panel(self.pref.value("panel142",False,type=bool))

    def _menus(self):
        bar=self.menuBar()
        bar.clear()
        self.commands=[]
        self.periodic_commands=[]
        self.tools={}
        file,build,view,spaces,analyze,help_=[bar.addMenu(s) for s in ("File","Edit","View","Model","Tools","Help")]
        def cmd(m,text,fn,shortcut="",periodic=False,terms="",key=""):
            path=m.title()
            if m.parentWidget() and hasattr(m.parentWidget(),"title"):
                path=m.parentWidget().title()+" / "+path
            a=QAction(text,self)
            a.triggered.connect(lambda _=False:self.execute(fn))
            if shortcut:a.setShortcut(QKeySequence(shortcut))
            m.addAction(a)
            self.commands.append((path,a,terms))
            if periodic:self.periodic_commands.append(a)
            if key:self.tools[key]=a
            return a
        def group(m,name,pairs,periodic=True):
            sub=m.addMenu(name)
            for text,fn in pairs:cmd(sub,text,fn,periodic=periodic)
            return sub
        cmd(file,"Open…",self.open_file,"Ctrl+O",terms="import cif xyz poscar lvproj",key="open")
        self.recent=file.addMenu("Open recent")
        self.recent.aboutToShow.connect(self.populate_recent)
        cmd(file,"Create crystal…",self.create_crystal,"Ctrl+N",True)
        cmd(file,"Find local structure…",self.lookup,terms="search database library CIF folder")
        file.addSeparator()
        self.simple_menus(cmd,group,file,build,view,spaces,analyze,help_)
        cmd(file,"Export structure…",self.save_structure,"Ctrl+Shift+E",terms="cif poscar xyz")
        cmd(file,"Export image…",self.export,"Ctrl+E",terms="png screenshot",key="export")
        group(file,"More exports",[("Publication image · PNG or TIFF",self.export_publication),("4K or 8K image",self.export_hd),("Atom and bond mesh",self.export_geometry)],False)
        file.addSeparator()
        cmd(file,"Close window",self.close,"Ctrl+W")
        cmd(file,"Exit LatticeView",QApplication.closeAllWindows,"Ctrl+Q")
        view.addSeparator()
        self.panel_action=cmd(view,"Show side panel",lambda:self.set_panel(self.panel_action.isChecked()),"F11",terms="focus hide inspector")
        self.panel_action.setCheckable(True)
        cmd(view,"Fit to window",self.fit,"F",key="fit")
        cmd(view,"Isometric view",self.home,"0",key="iso")
        for i,axis in enumerate("abc"):
            cmd(view,"Look along "+axis,lambda j=i:self.view_axis(j),str(i+1),True,key=axis)
        cmd(view,"Look along plane normal…",self.normal_view,periodic=True)

        view.addSeparator()
        cmd(view,"Appearance…",self.render_settings,"Ctrl+,",terms="lighting shadow opacity radius labels gradient legend background",key="appearance")
        group(view,"Background",[("Choose color…",self.background),("White for print",self.white_preset),("Lattice background",self.dark_preset)],False)
        group(view,"Theme",[("Lattice dark",lambda:self.set_theme("dark")),("Lattice light",lambda:self.set_theme("light"))],False)
        group(view,"Camera",[("Save camera position…",self.save_camera),("Load camera position…",self.load_camera)],False)
        group(view,"Performance",[("Full quality",lambda:self.performance(False)),("Fast preview",lambda:self.performance(True))],False)
        build.addSeparator()

        cmd(build,"Make repeats permanent",self.confirm_commit,periodic=True,terms="commit supercell",key="commit")
        group(build,"Transform cell",[("Transformation matrix…",self.matrix),("Primitive cell",lambda:self.standard(True)),("Conventional cell",lambda:self.standard(False)),("Niggli reduction",self.niggli),("Move the origin…",self.shift_origin),("Remove duplicate atoms…",self.remove_duplicates),("Apply lattice strain…",self.strain)])
        group(build,"Build materials",[("Surface or slab…",self.slab),("Stack aligned slabs…",self.interface),("Random alloy substitution…",self.alloy),("Multi-element alloy…",self.multialloy)])
        group(build,"Bonds and polyhedra",[("Edit bond rules…",self.edit_bond_rules),("Switch pair rules / global cutoff",self.toggle_bonds),("Edit coordination polyhedra…",self.edit_poly_rules),("Clear bond and polyhedron rules",self.clear_rules)])
        cmd(build,"Displacement ellipsoid probability…",self.ellipsoid_probability,periodic=True)
        cmd(build,"Clear crystal shape from the model",self.clear_habit,periodic=True)
        group(build,"Vectors and moments",[("Add temporary site vector…",self.site_vector),("Apply vector symmetry…",self.propagate_vector),("Show or hide moment arrows",self.toggle_moments),("Moment arrow scale…",self.set_moment_scale),("Clear polar and axial vectors…",self.clear_polar_vectors),("Clear ADPs and Cartesian moments…",self.clear_adp_moments)])
        group(build,"Crystal habit",[("From indexed faces…",self.crystal_habit),("From symmetry families…",self.family_habit)])
        analyze.addSeparator()
        cmd(analyze,"Structure data…",lambda:sheet(self),"Ctrl+D",terms="data sheet atomic parameters bib citation authors",key="sheet")
        cmd(analyze,"Displayed coordinates",self.coordinates)
        cmd(analyze,"Select and inspect",self.toggle_select,"S",terms="click atom bond polyhedron details volume distortion valence econ hide",key="select").setCheckable(True)
        self.measure_action=cmd(analyze,"Measure by picking",self.toggle_measure,"M",terms="distance angle length ruler",key="measure")
        self.measure_action.setCheckable(True)
        cmd(analyze,"Bond lengths and angles…",self.bond_table,"Ctrl+B",terms="geometrical parameters table list",key="bondtable")
        cmd(analyze,"Distance, angle or dihedral with images…",self.geom,periodic=True)


        cmd(analyze,"Formal charges…",self.edit_charges,terms="oxidation state number valence")
        group(analyze,"Geometry",[("Coordination polyhedron…",self.polyhedron),("Coordination volumes and counts",self.poly_report),("Best-fit plane…",self.best_plane),("Interfacial angle…",self.interfacial_angle),("Lattice direction…",self.direction),("Lattice mismatch…",self.mismatch),("Crystal density and volume",self.bulk)])
        group(analyze,"Symmetry",[("Symmetry report",self.symmetry),("Equivalent positions and operations",self.symmetry_operations),("Standardize crystal data…",self.standard_report),("Magnetic space group…",self.magnetic_symmetry)])
        group(analyze,"Distributions",[("Radial distribution function…",self.radial),("Coordination distribution…",self.coord),("Neighbor distances…",self.distances),("Neighbor angles…",self.angles)])
        group(analyze,"Diffraction",[("Powder pattern (XRD or neutron)…",self.powder),("Reciprocal lattice and Brillouin zone…",self.reciprocal),("Scherrer size…",self.scherrer),("Williamson–Hall fit…",self.wh)])
        cmd(spaces,"Field Studio…",self.open_studio,"Ctrl+Shift+F",terms="electron density charge contour slice isosurface grid CHGCAR VASP XSF cube")
        cmd(spaces,"Periodic Scene Composer…",self.phase_studio,"Ctrl+Alt+P",True,"multiple phases boundary clipping h bonds networks lvscene")
        cmd(spaces,"Legacy phase composition…",self.legacy_phase_studio,periodic=True)
        cmd(help_,"Find a tool…",self.find_tool,"Ctrl+K",key="find")
        cmd(help_,"Quick guide",self.guide,"F1")
        cmd(help_,"Check for updates",self.check_updates,terms="version download release")
        cmd(help_,"Open source licenses",self.show_licenses,terms="notices copyright LGPL")
        cmd(help_,"About LatticeView",lambda:QMessageBox.about(self,"LatticeView","LatticeView 1.4.3 Alpha\nCrystal structures and scalar fields\n\nCopyright (C) 2026 Shahbaz Afzal and the LatticeView contributors\nFree software under the GNU GPL, version 3. It comes with no warranty.\nhttps://connectlattice.net"))
    def execute(self,fn):
        try:fn()
        except Exception as exc:QMessageBox.warning(self,"LatticeView",str(exc))
    def _toolbar(self,stack):
        row=line(stack,"bar",5,(14,8,14,8))
        self.buttons={}
        self.mark=QLabel()
        pix=QPixmap(str(Path(__file__).resolve().parents[1]/"assets"/"lattice_mark.png"))
        pix.setDevicePixelRatio(4)
        self.mark.setPixmap(pix)
        row.addWidget(self.mark)
        self.wordmark=label(row,"LatticeView","wordmark")
        def add(key,title,symbol,tip,style=""):
            action=self.tools[key]
            b=tool(row,title,action.trigger,symbol,tip,style)
            b.setEnabled(action.isEnabled())
            action.changed.connect(lambda:b.setEnabled(action.isEnabled()))
            self.buttons[key]=b
            return b
        add("open","Open","open","Open a structure, project or grid  ·  Ctrl+O","primary")
        self.style_btn=tool(row,"Ball and stick",lambda:None,"cube","Choose a drawing style")
        self.style_btn.setMenu(self.style_menu)
        self.style_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.style_btn.setStyleSheet("QToolButton {padding-right:19px} QToolButton::menu-indicator {subcontrol-position:right center;subcontrol-origin:padding;right:4px}")
        rule(row,True)
        self.ruler=add("measure","Measure","measure","Pick a distance, angle or dihedral  ·  M")
        self.ruler.setCheckable(True)
        self.select_button=tool(row,"Select",self.tools["select"].trigger,"cursor","Click atoms, bonds or polyhedra for details, or hide them  ·  S")
        self.select_button.setCheckable(True)
        add("props","Properties","tune","Change model properties")
        row.addStretch()
        add("find","","search","Find a tool  ·  Ctrl+K")
        add("export","Export","export","Export a PNG  ·  Ctrl+E")
        self.toolbar=row.parentWidget()
        self.panel_button=tool(row,"",self.panel_action.trigger,"panel","Display panel  ·  F11")
    def compact(self,small):
        for key in ("props","export"):
            self.buttons[key].setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if small else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.wordmark.setVisible(not small)
        self.hints.setText("Drag to rotate  ·  Scroll to zoom" if small else "Drag to rotate     ·     Scroll to zoom     ·     Ctrl+K to find a tool")
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.ready and hasattr(self,"hints"):self.compact(self.width()<900)
        if self.ready:self.backdrop_timer.start(120)
    def _viewbar(self,canvas):
        self.doc_name=QLabel(self)
        self.doc_name.hide()
        self.count=QLabel(self)
        self.count.setTextFormat(Qt.TextFormat.PlainText)
        self.statusBar().addPermanentWidget(self.count)
    def open_scene_file(self,path):
        from .scene_composer import SceneComposer
        from .scene_document import SceneDocument
        d=SceneComposer(self,document=SceneDocument.load(path))
        try:d.exec()
        finally:d.plot.close();d.deleteLater()
    def _inspector(self,main):
        self.panel=QFrame()
        self.panel.setObjectName("inspector")
        self.panel.setFixedWidth(296)
        main.addWidget(self.panel)
        layout=QVBoxLayout(self.panel)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        self.tabs=QTabBar()
        self.tabs.setExpanding(True)
        self.tabs.setDrawBase(False)
        for title in ("Display","Data","View","Selected"):self.tabs.addTab(title)
        layout.addWidget(self.tabs)
        self.pages=QStackedWidget()
        layout.addWidget(self.pages)
        self.tabs.currentChanged.connect(self.pages.setCurrentIndex)
        def page(name):
            scroll=QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            pane=QWidget()
            pane.setObjectName(name)
            scroll.setWidget(pane)
            self.pages.addWidget(scroll)
            col=QVBoxLayout(pane)
            col.setContentsMargins(18,16,18,16)
            col.setSpacing(9)
            return col
        col=page("displaypage")
        label(col,"Model style","heading")
        self.mode.setAccessibleName("Model style")
        col.addWidget(self.mode)
        self.switches={}
        for key,title in [("cell","Unit cell"),("bonds","Bonds"),("labels","Site labels"),("parallel","Parallel projection")]:
            switch=Switch(title)
            self.switches[key]=switch
            switch.toggled.connect(lambda value,k=key:self.change_switch(k,value))
            col.addWidget(switch)
        rule(col)
        row=line(col,"repeat")
        self.repeat_title=label(row,"Cell repeats","heading")
        row.addStretch()
        self.reset_repeat=tool(row,"Reset",self.reset_reps,tip="Return to the original unit cell")
        row=line(col,"sizes",8)
        for axis,spin in zip("abc",self.reps):
            label(row,axis)
            spin.setMinimumWidth(50)
            spin.setAccessibleName("Repeat "+axis)
            spin.setToolTip("Preview repeats along "+axis+". The input cell stays unchanged.")
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.repeated)
            row.addWidget(spin,1)
        self.repeat_note=label(col,"Preview only · input cell unchanged","note")
        rule(col)
        row=line(col,"elist")
        label(row,"Elements","heading")
        row.addStretch()
        label(row,"Click to recolor","note")
        self.tree.setRootIsDecorated(False)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(0)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setIconSize(QSize(19,19))
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1,QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemDoubleClicked.disconnect(self.change_color)
        self.tree.itemClicked.connect(self.change_color)
        self.tree.setToolTip("Select an element to change its color.")
        self.tree.setCursor(Qt.CursorShape.PointingHandCursor)
        col.addWidget(self.tree)
        rule(col)
        self.more=button(col,"More display settings",self.toggle_more,"tune")
        self.details=QWidget()
        more=QVBoxLayout(self.details)
        more.setContentsMargins(0,2,0,2)
        for title,spin in [("Atom scale",self.radius),("Bond cutoff (Å)",self.cutoff)]:
            row=line(more,"adjust")
            label(row,title)
            row.addStretch()
            spin.setMinimumWidth(90)
            spin.setKeyboardTracking(False)
            row.addWidget(spin)
        button(more,"Lighting and opacity…",self.tools["appearance"].trigger)
        button(more,"Background color…",self.background)
        button(more,"White background for print",self.white_preset)
        button(more,"Lattice background",self.dark_preset)
        col.addWidget(self.details)
        self.details.hide()
        col.addStretch()
        self.outside_box=QComboBox()
        self.outside_box.addItems(OUTSIDE)
        self.outside_box.setAccessibleName("Atoms outside the cell")
        self.outside_box.setToolTip("Which atoms to draw beyond the cell faces")
        self.outside_box.currentIndexChanged.connect(self.change_outside)
        col.insertWidget(col.indexOf(self.repeat_title.parentWidget())-1,self.outside_box)
        data=page("datapage")
        self.formula=label(data,"","formula")
        self.formula.setWordWrap(True)
        self.properties=label(data,"")
        self.properties.setWordWrap(True)
        self.properties.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.properties.setTextFormat(Qt.TextFormat.RichText)
        rule(data)
        button(data,"Open data sheet",self.tools["sheet"].trigger,"table")
        button(data,"Displayed coordinates",self.coordinates)
        self.edit_button=button(data,"Edit sites and occupancies…",self.tools["edit"].trigger)
        self.import_status=label(data,"","note")
        self.import_status.setWordWrap(True)
        label(data,"Comments","heading")
        self.comment_box=QPlainTextEdit()
        self.comment_box.setPlaceholderText("Notes saved with the project")
        self.comment_box.setMaximumHeight(120)
        self.comment_box.textChanged.connect(lambda:setattr(self,"comment",self.comment_box.toPlainText()[:20000]))
        data.addWidget(self.comment_box)
        data.addStretch()
        self.view_page(page("viewpage"),label,rule,button)
        info=page("selectpage")
        self.details_text=QPlainTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.details_text.setPlaceholderText("Press S, then right-click an atom, bond or polyhedron.")
        self.details_text.setMinimumHeight(260)
        info.addWidget(self.details_text,1)
        self.valence_box=QWidget()
        box=QVBoxLayout(self.valence_box)
        box.setContentsMargins(0,0,0,0)
        label(box,"Bond valence parameter l0 (Å)")
        self.l0=QDoubleSpinBox()
        self.l0.setRange(0,4)
        self.l0.setDecimals(4)
        self.l0.setSingleStep(.01)
        self.l0.setSpecialValueText("Not set")
        self.l0.setToolTip("For b = 0.37 Å. The suggested value comes from published tables. Check it for your ions.")
        self.l0.valueChanged.connect(lambda _:self.show_details())
        box.addWidget(self.l0)
        info.addWidget(self.valence_box)
        self.valence_box.hide()
        button(info,"Formal charges…",self.edit_charges)
        button(info,"Hide selected",self.hide_selected)
        button(info,"Show everything",self.show_hidden)
        # Keep renderer state controls outside the visible layout.
        for w in (self.cell,self.bonds):
            w.setParent(self.panel)
            w.hide()
    def miller(self):
        from .quick_dialogs import plane_dialog
        if self.periodic:plane_dialog(self)
    def render_settings(self):
        from .quick_dialogs import appearance
        appearance(self)
    def change_switch(self,key,value):
        if key in ("cell","bonds"):getattr(self,key).setChecked(value)
        else:
            setattr(self,key,value)
            self.draw()
    def set_panel(self,state):
        self.panel.setVisible(state)
        self.panel_action.setChecked(state)
        self.pref.setValue("panel142",state)
        self.panel_button.setToolTip(("Hide" if state else "Show")+" side panel  ·  F11")
    def toggle_more(self):
        opened=self.details.isHidden()
        self.details.setVisible(opened)
        self.more.setText("Fewer display settings" if opened else "More display settings")
        if opened:self.pages.widget(0).ensureWidgetVisible(self.details)
    def reset_reps(self):
        for spin in self.reps:
            with QSignalBlocker(spin):spin.setValue(1)
        self.repeated()
    def repeated(self,*args):
        if not self.ready:return
        if len(self.base)*int(np.prod([spin.value() for spin in self.reps]))>10000:
            for spin,num in zip(self.reps,self.last_reps):
                with QSignalBlocker(spin):spin.setValue(num)
            self.statusBar().showMessage("Preview limit is 10,000 sites. Reduce another repeat first.",6000)
            return
        self.selected=None
        self.draw()
        self.fit()
    def confirm_commit(self):
        if QMessageBox.question(self,"Replace input cell","Make the displayed repeats the new input cell? You can undo this structure edit.")==QMessageBox.StandardButton.Yes:
            self.commit_supercell()
    def change_color(self,item,column):
        sym=item.text(0)
        color=QColorDialog.getColor(QColor(self.colors.get(sym,"#80b9a0")),self,"Color for "+sym)
        if color.isValid():
            self.colors[sym]=color.name()
            self.draw()
    def draw(self,*args):
        if self.ready and self.measuring:self.cancel_tool()
        if not self.ready:return
        super().draw(*args)
        if self.ready:
            if self.aa:self.plot.enable_anti_aliasing("fxaa")
            elif getattr(self,"_aa_on",False):self.plot.disable_anti_aliasing()
            self._aa_on=self.aa
            self.refresh_ui()
    def refresh_ui(self):
        from html import escape
        self.last_reps=[w.value() for w in self.reps]
        repeats=int(np.prod(self.last_reps)) if self.periodic else 1
        n=len(self.base)*repeats
        self.doc_name.setText(self.name)
        self.doc_name.setToolTip(self.name)
        self.setWindowTitle(f"{self.name}  —  LatticeView 1.4.3 Alpha")
        self.count.setText(f"{n:,} sites" if n!=1 else "1 site")
        self.group=self.space_group()
        formula=self.base.composition.reduced_formula
        values=summary(self.base,self.group)
        short=formula if len(formula)<=24 else formula[:23]+"…"
        self.status.setText("  ·  ".join([short,self.group," × ".join(map(str,self.last_reps))]) if self.periodic else short+"  ·  Molecule")
        self.formula.setText(formula)
        self.properties.setText("".join("<p style='margin: 0 0 10px 0'><b>"+escape(a)+"</b><br>"+escape(b)+"</p>" for a,b in values[1:]))
        self.import_status.setText("See data sheet for import notes." if self.notes else "")
        for a in self.periodic_commands:a.setEnabled(self.periodic)
        self.sync_simple()
        self.tools["undo"].setEnabled(bool(self.undo_stack))
        self.tools["commit"].setEnabled(self.periodic and repeats>1)
        self.tools["projection"].setChecked(self.parallel)
        self.edit_button.setEnabled(self.periodic)
        for key,w in self.switches.items():
            state=getattr(self,key)
            bind_check(w,state.isChecked() if key in ("cell","bonds") else state)
        with QSignalBlocker(self.outside_box):self.outside_box.setCurrentIndex(self.outside)
        self.outside_box.setEnabled(self.periodic)
        if self.comment_box.toPlainText()!=self.comment:
            with QSignalBlocker(self.comment_box):self.comment_box.setPlainText(self.comment)
        self.switches["cell"].setEnabled(self.periodic)
        self.switches["bonds"].setEnabled(self.mode.currentIndex()!=1)
        self.cutoff.setEnabled(self.bond_method==1)
        self.cutoff.setToolTip("Maximum distance for a displayed bond." if self.bond_method==1 else "Used when Properties → Bonds is set to one cutoff for all atoms.")
        self.reset_repeat.setEnabled(self.periodic and repeats>1)
        self.repeat_note.setText("Preview only · input cell unchanged" if self.periodic else "Repeats require a periodic structure.")
        for spin in self.reps:spin.setEnabled(self.periodic)
        for b in self.axis_buttons:b.setEnabled(self.periodic)
        self.tree.setFixedHeight(min(6,self.tree.topLevelItemCount())*32+4)
        for i in range(self.tree.topLevelItemCount()):
            item=self.tree.topLevelItem(i)
            el=item.text(0)
            item.setIcon(0,icon("color",self.colors.get(el,"#657487" if el=="Vacancy" else "#80b9a0")))
            item.setSizeHint(0,QSize(95,30))
            item.setTextAlignment(1,Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
            for j in (0,1):item.setToolTip(j,"Displayed population · "+item.text(1)+"   |   Click to recolor "+el)
        if self.mode.currentIndex()==2 and self.adp_missing:
            self.statusBar().showMessage(f"{self.adp_missing} sites lack usable displacement data. Wire spheres mark those sites.",8000)
    def home(self):
        self.plot.view_isometric()
        self.fit()
    def fit(self):
        self.plot.reset_camera()
        self.plot.render()
    def open_file(self):
        path,_=QFileDialog.getOpenFileName(self,"Open structure or project","","Supported files ("+file_formats.PATTERNS+" *.lvproj *.lvscene "+" ".join("*"+x for x in sorted(GRID_TYPES))+" CHGCAR LOCPOT ELFCAR PARCHG CHG);;All files (*)")
        if path:self.open_path(path)
    def open_path(self,path):
        p=Path(path)
        if not p.is_file():
            QMessageBox.warning(self,"File unavailable","Could not find "+str(path))
            return
        self.cancel_tool()
        if p.suffix.lower() in GRID_TYPES or p.name.upper() in VASP:
            self.execute(lambda:self.fields(path=str(p)))
        elif p.suffix.lower()==".lvscene":
            self.execute(lambda:self.open_scene_file(str(p)))
        elif p.suffix.lower()==".lvproj":self.load_project_path(str(p))
        else:self.load_structure_path(str(p))
    def settings(self):
        data=super().settings()
        data["display_options"]={"dots":self.dots,"model_visible":self.model_visible,"aa":self.aa}
        data["view143"]=self.view_settings()
        data["source_cif"]={"record":dict(self.metadata),"notes":self.notes}
        return data
    def loaded_document(self,path,notes,settings=None):
        flags=(settings or {}).get("display_options",{})
        if not isinstance(flags,dict):flags={}
        states=(bool(flags.get("dots",False)),bool(flags.get("model_visible",True)),bool(flags.get("aa",False)))
        if (self.dots,self.model_visible,self.aa)!=states:
            self.dots,self.model_visible,self.aa=states
            self.draw()
        self.project_path=Path(path) if settings else None
        self.redo_stack.clear()
        self.events=[]
        self.log_event("Opened "+Path(path).name)
        self.notes=list(notes)
        try:self.metadata=input_metadata(path)
        except Exception:self.metadata={}
        if settings:
            stored=settings.get("source_cif")
            if isinstance(stored,dict):
                record=stored.get("record")
                if isinstance(record,dict):
                    self.metadata={k:v for k,v in record.items() if isinstance(v,str)}
                if isinstance(stored.get("notes"),list):self.notes=[str(x) for x in stored["notes"]]
        path=str(Path(path).absolute())
        old=self.pref.value("recent",[],type=list)
        if self.pref.value("keep_recent",True,type=bool):self.pref.setValue("recent",[str(path)]+[s for s in old if s!=str(path)][:7])
        self.refresh_ui()
        if notes:self.statusBar().showMessage("CIF import notes available in Data sheet (Ctrl+D).",10000)
    def create_crystal(self):
        previous=self.base
        super().create_crystal()
        if self.base is not previous:
            self.project_path=None
            self.metadata={}
            self.notes=[]
            self.planes=[]
            self.habit=None
            self.draw()
    def populate_recent(self):
        self.recent.clear()
        for path in self.pref.value("recent",[],type=list):
            a=self.recent.addAction(str(path).replace("&","&&"))
            a.triggered.connect(lambda _=False,p=path:self.open_path(p))
        if self.recent.isEmpty():
            self.recent.addAction("No recent files").setEnabled(False)
        else:
            self.recent.addSeparator()
            self.recent.addAction("Clear list").triggered.connect(lambda:self.pref.remove("recent"))
    def dragEnterEvent(self,e):
        urls=e.mimeData().urls()
        if len(urls)==1 and urls[0].isLocalFile():
            p=Path(urls[0].toLocalFile())
            if p.suffix.lower()==".lvproj" or file_formats.is_structure(p) or p.suffix.lower() in GRID_TYPES|{".lvscene"} or p.name.upper() in VASP:
                e.acceptProposedAction()
    def dropEvent(self,e):
        urls=e.mimeData().urls()
        if len(urls)==1 and urls[0].isLocalFile():
            self.open_path(urls[0].toLocalFile())
            e.acceptProposedAction()
    def find_tool(self):
        d=Finder(self)
        if d.exec() and d.choice is not None:d.choice.trigger()
        d.deleteLater()
    def guide(self):
        QMessageBox.information(self,"Quick guide",
            "Drop a CIF, POSCAR, XYZ or .lvproj file on the window, or press Ctrl+O.\n\n"
            "Drag to rotate, middle-drag to pan and scroll to zoom. F fits the crystal. 0 restores an isometric view. 1, 2 and 3 look along a, b and c.\n\n"
            "F11 opens the display panel. Edit → Make repeats permanent changes the input cell. Ctrl+D opens the data sheet.\n\n"
            "M starts measurement. Right-click atoms in order. For an angle, pick the vertex second. For torsion pick four sites. Esc exits.\n\n"
            "S selects. Right-click an atom, bond or polyhedron for its details. Delete hides it and Show everything brings it back.\n\n"
            "Ctrl+B lists bond lengths and angles. Ctrl+K finds any tool by name.")
    def _measurement_bar(self,stack):
        row=line(stack,"measurebar",7,(15,6,12,6))
        self.measurebar=row.parentWidget()
        self.measurebar.hide()
        self.kind=QComboBox()
        self.kind.addItems(["Distance","Angle","Dihedral"])
        self.kind.currentIndexChanged.connect(self.restart_measure)
        row.addWidget(self.kind)
        self.nearest=QCheckBox("Nearest image")
        self.nearest.setToolTip("Use the periodic image nearest the second site. Turn off for displayed positions.")
        self.nearest.toggled.connect(self.restart_measure)
        row.addWidget(self.nearest)
        self.message=label(row,"")
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        row.setStretchFactor(self.message,1)
        tool(row,"Clear",self.restart_measure)
        tool(row,"Done",self.cancel_tool,"close")
    def begin_pick(self):
        self.cancel_tool()
        self.pick()
    def stop_pick(self):
        if self.measuring:self.cancel_tool()
        else:super().stop_pick()
    def _selection_bar(self,stack):
        row=line(stack,"measurebar",7,(15,6,12,6))
        self.selectbar=row.parentWidget()
        self.selectbar.hide()
        self.select_message=label(row,"")
        self.select_message.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        row.setStretchFactor(self.select_message,1)
        tool(row,"Hide selected",self.hide_selected,tip="Hide selected objects  ·  Delete")
        tool(row,"Show everything",self.show_hidden)
        tool(row,"Done",self.stop_select,"close")
        self.delete_key=QShortcut(QKeySequence("Delete"),self)
        self.delete_key.activated.connect(self.hide_selected)
    def show_licenses(self):
        path=Path(__file__).resolve().parents[1]/"THIRD_PARTY_NOTICES.txt"
        self.text_window("Open source licenses",path.read_text(encoding="utf-8") if path.is_file() else "The source package lists its libraries in requirements.txt. The full notices are created by build_exe.bat.")
    def set_theme(self,name):
        app=QApplication.instance()
        apply_theme(app,name)
        self.pref.setValue("theme",name)
        for w in app.topLevelWidgets():
            for b in w.findChildren(QToolButton)+w.findChildren(QPushButton):
                if b.property("symbol"):b.setIcon(icon(b.property("symbol")))
        self.ruler.setIcon(icon("measure","#ffffff" if self.measuring else None))
        self.refresh_ui()
        self.update()
    def change_outside(self,i):
        self.outside=i
        self.draw()
    def clear_habit(self):
        self.habit=None
        self.draw()
    def powder(self):
        from .powder_dialog import PowderDialog
        d=PowderDialog(self)
        d.exec()
        d.deleteLater()
    def space_group(self):
        if not self.periodic:return "Molecule"
        cached=getattr(self,"_group_cache",None)
        if cached and cached[0] is self.base and cached[1]==len(self.base):return cached[2]
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        try:
            a=SpacegroupAnalyzer(self.base,symprec=.01)
            group=f"{a.get_space_group_symbol()} ({a.get_space_group_number()})"
        except Exception:group="Unavailable"
        self._group_cache=(self.base,len(self.base),group)
        return group
    def cancel_tool(self):
        self.stop_select()
        if self.measuring:
            self.measuring=False
            for actor in self._blocked_picks:actor.PickableOn()
            self._blocked_picks=[]
            self.measurebar.hide()
            self.measure_action.setChecked(False)
            self.ruler.setChecked(False)
            self.ruler.setIcon(icon("measure"))
            self.remove_marks()
        super().stop_pick()
        if self.spin_timer.isActive():self.spin()
    def remove_marks(self):
        self.pick_ids=[]
        for i in range(4):
            for tail in ("","-labels","-points"):
                self.plot.remove_actor("ruler_"+str(i)+tail,reset_camera=False,render=False)
        self.plot.remove_actor("ruler_line",reset_camera=False,render=False)
        self.plot.render()
    def restart_measure(self,*args):
        if not self.measuring:return
        self.remove_marks()
        self.message.setText(["Right-click two atoms","Right-click three atoms · vertex second","Right-click four atoms in sequence"][self.kind.currentIndex()])
        self.message.setToolTip(self.message.text())
    def toggle_measure(self):
        if self.measuring:
            self.cancel_tool()
            return
        self.statusBar().clearMessage()
        self.plot.disable_picking()
        self._blocked_picks=[]
        for name,actor in self.plot.renderer.actors.items():
            if not name.startswith("atoms_") and hasattr(actor,"GetPickable") and actor.GetPickable():
                actor.PickableOff()
                self._blocked_picks.append(actor)
        self.measuring=True
        self.ruler.setChecked(True)
        self.ruler.setIcon(icon("measure","#ffffff"))
        self.measure_action.setChecked(True)
        self.nearest.setVisible(self.periodic)
        self.measurebar.show()
        self.restart_measure()
        try:
            self.plot.enable_surface_point_picking(callback=self.measure_hit,show_point=False,show_message=False,left_clicking=False)
        except Exception:
            self.cancel_tool()
            raise
    def measure_hit(self,point):
        if not self.measuring or point is None:return
        try:
            s=self.displayed()
            coords=self.scene.coords
            if not len(coords):return
            i=int(np.argmin(np.linalg.norm(coords-np.asarray(point),axis=1)))
            count=2+self.kind.currentIndex()
            if len(self.pick_ids)>=count:self.remove_marks()
            if i in self.pick_ids:
                self.message.setText("Choose a different atom, or Clear to restart.")
                return
            self.pick_ids.append(i)
            self.plot.add_point_labels(np.asarray([coords[i]]),[self.scene.tag(i)],show_points=False,always_visible=True,pickable=False,
                                       shape_color="#ffbd54",shape_opacity=1,text_color="#182433",font_size=16,
                                       name="ruler_"+str(len(self.pick_ids)-1),reset_camera=False)
            path=" → ".join(self.scene.tag(j) for j in self.pick_ids)
            if len(self.pick_ids)<count:
                self.message.setText(f"Site {path}  ·  Pick "+("the vertex" if count==3 and len(self.pick_ids)==1 else "the next atom"))
                return
            if self.nearest.isChecked():val,points=measure_points(s,[int(self.scene.index[j]) for j in self.pick_ids],True)
            else:val,points=measure_points([Spot(coords[j]) for j in self.pick_ids],list(range(count)),False)
            thickness=max([self.bond_radius]+[r.radius for r in self.bond_rules])+.028
            self.plot.add_mesh(pv.lines_from_points(points).tube(radius=thickness),color="#ffbd54",lighting=False,name="ruler_line",reset_camera=False,pickable=False)
            self.log_event(f"{self.kind.currentText()}  {path}   {val:.6g}"+(" Å" if count==2 else "°")+("  nearest image" if self.periodic and self.nearest.isChecked() else "  displayed"))
            self.message.setText(f"{path}     {val:.5f}"+(" Å" if count==2 else "°")+"   ·   Pick again to restart")
            self.message.setToolTip(self.message.text())
        except Exception as exc:
            self.message.setText(str(exc))
