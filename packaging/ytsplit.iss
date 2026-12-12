; Inno Setup script: turns dist\ytsplit into an installer split into <2 GB parts
; (GitHub release files can be at most 2 GB each). Build: ISCC /DAppVersion=x.y.z packaging\ytsplit.iss
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{6F3B8B52-3C1E-4B8E-9D7A-2B5F3E0C9A41}
AppName=ytsplit
AppVersion={#AppVersion}
AppPublisher=ytsplit
DefaultDirName={localappdata}\Programs\ytsplit
DefaultGroupName=ytsplit
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=ytsplit-setup
SetupIconFile=ytsplit.ico
UninstallDisplayIcon={app}\ytsplit.exe
Compression=lzma2/fast
LZMANumBlockThreads=4
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=1900000000
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\ytsplit\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ytsplit"; Filename: "{app}\ytsplit.exe"
Name: "{group}\Uninstall ytsplit"; Filename: "{uninstallexe}"
Name: "{userdesktop}\ytsplit"; Filename: "{app}\ytsplit.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ytsplit.exe"; Description: "Start ytsplit"; Flags: nowait postinstall skipifsilent
