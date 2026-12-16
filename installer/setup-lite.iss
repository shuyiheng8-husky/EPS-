#define AppName "EPS 地震仪数据分析（轻量安装版）"
#define AppVersion "1.0.0"
#define AppExe "EPS数据分析.exe"

[Setup]
AppId={{7C4E9A21-5B18-4F6D-A3C2-91E8D4B6F017}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=长江大学
AppComments=EPS 便携式宽频带地震仪数据查看与分析
VersionInfoVersion=1.0.0.0
VersionInfoCompany=长江大学
VersionInfoDescription=EPS 地震仪数据分析（轻量安装版）
VersionInfoProductName={#AppName}
DefaultDirName={autopf}\EPS数据分析
DefaultGroupName=EPS 地震仪数据分析
DisableProgramGroupPage=yes
OutputDir=..\发布
OutputBaseFilename=EPS数据分析轻量安装版
SetupIconFile=..\epsapp\assets\app_icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/ultra64
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
SetupLogging=no

[Languages]
Name: "chinesesimp"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "..\dist-lite\EPS数据分析\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\EPS 地震仪数据分析"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{group}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\EPS 地震仪数据分析"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon; WorkingDir: "{app}"

[Run]
Filename: "{app}\{#AppExe}"; Description: "立即打开 {#AppName}"; Flags: nowait postinstall skipifsilent
