[Setup]
AppId=LatticeView.Crystallography.Alpha
AppName=LatticeView Alpha
AppVersion=1.4.3-alpha
DefaultDirName={localappdata}\Programs\LatticeView Alpha
DefaultGroupName=LatticeView Alpha
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=installer
OutputBaseFilename=LatticeView_1.4.3_alpha_Setup
SetupIconFile=assets\latticeview.ico
UninstallDisplayIcon={app}\LatticeView.exe
Compression=lzma2
SolidCompression=yes
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
[Files]
Source: "dist\LatticeView\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion
[Icons]
Name: "{group}\LatticeView Alpha"; Filename: "{app}\LatticeView.exe"
Name: "{autodesktop}\LatticeView Alpha"; Filename: "{app}\LatticeView.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\LatticeView.exe"; Description: "Launch LatticeView"; Flags: nowait postinstall skipifsilent
