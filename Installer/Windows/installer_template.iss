#ifndef MyAppVersion
  #error "MyAppVersion must be defined on the command line."
#endif
#ifndef SourceDir
  #error "SourceDir must be defined on the command line."
#endif
#ifndef OutputBaseFilename
  #error "OutputBaseFilename must be defined on the command line."
#endif
#ifndef OutputDir
  #error "OutputDir must be defined on the command line."
#endif


#define MyAppName "VideOCR-FadeEnhanced"
#define MyAppURL "https://github.com/cknrsz/VideOCR-FadeEnhanced"
#define MyAppExeName "VideOCR.exe"
#define MyInstallerVersion MyAppVersion + ".0"
#define MyAppCopyright "timminator"

[Setup]
#ifdef UseSignTool
SignTool=signtool
#endif
AppId={{9D80AFAB-9C59-467A-9266-21E7D5204469}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyInstallerVersion}
AppCopyright={#MyAppCopyright}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
UsePreviousAppDir=yes
LicenseFile=..\..\LICENSE
DisableProgramGroupPage=yes
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ArchiveExtraction=full
UsePreviousSetupType=yes
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
SetupIconFile=..\VideOCR.ico
Compression=lzma2/normal
InternalCompressLevel=normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=6
WizardStyle=modern
WizardSizePercent=125
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}
LanguageDetectionMethod=uilanguage

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"
#if FileExists(AddBackslash(CompilerPath) + "Languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "portuguese"; MessagesFile: "compiler:Languages\Portuguese.isl"
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "arabic"; MessagesFile: "compiler:Languages\Arabic.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
#if FileExists(AddBackslash(CompilerPath) + "Languages\Indonesian.isl")
Name: "indonesian"; MessagesFile: "compiler:Languages\Indonesian.isl"
#endif
Name: "Thai"; MessagesFile: "compiler:Languages\Thai.isl"
Name: "Korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
#if FileExists(AddBackslash(CompilerPath) + "Languages\Vietnamese.isl")
Name: "vietnamese"; MessagesFile: "compiler:Languages\Vietnamese.isl"
#endif
Name: "slovenian"; MessagesFile: "compiler:Languages\Slovenian.isl"

[Files]
#include ComponentFiles

[Types]
Name: "standard"; Description: "Standard - Small, Medium and Google Lens"
Name: "custom"; Description: "Custom"; Flags: iscustom

[Components]
Name: "core"; Description: "VideOCR-FadeEnhanced - runtime and shared language files"; Types: standard custom; Flags: fixed
Name: "dsmall"; Description: "DET Small - fast detection"; Types: standard
Name: "dmedium"; Description: "DET Medium (Server) - higher accuracy"; Types: standard
Name: "dmanga"; Description: "DET Manga - illustrated text"
Name: "rsmall"; Description: "REC Small - fast recognition"; Types: standard
Name: "rmedium"; Description: "REC Medium (Server) - higher accuracy"; Types: standard
Name: "lens"; Description: "REC Google Lens - online (sends images to Google)"; Types: standard
Name: "rmanga"; Description: "REC Manga - illustrated text"
#ifdef HayaiFiles
Name: "hayai"; Description: "REC Hayai v2.7 - Japanese (requires 3 Hayai ZIPs next to Setup)"
#endif

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Components: core; Excludes: "portable_mode.txt,videocr_gui_config.ini,hayai\*,Chrome-Lens-OCR-*\*,PP-OCRv6_*_det\*,PP-OCRv6_*_rec\*"; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\{#LensDir}\*"; DestDir: "{app}\{#LensDir}"; Components: lens; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_small_det\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_small_det"; Components: dsmall; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_medium_det\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_medium_det"; Components: dmedium; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_manga_det\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\det\PP-OCRv6_manga_det"; Components: dmanga; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_small_rec\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_small_rec"; Components: rsmall; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_medium_rec\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_medium_rec"; Components: rmedium; Flags: ignoreversion recursesubdirs
Source: "{#SourceDir}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_manga_rec\*"; DestDir: "{app}\PaddleOCR.PP-OCRv6.support.files\rec\PP-OCRv6_manga_rec"; Components: rmanga; Flags: ignoreversion recursesubdirs



[Code]
function CheckModels: String;
begin
  Result := '';
  if not WizardIsComponentSelected('dsmall or dmedium or dmanga') then
    Result := 'Select at least one DET model.'
  else if not WizardIsComponentSelected('rsmall or rmedium or rmanga or lens' +
#ifdef HayaiFiles
    ' or hayai' +
#endif
    '') then
    Result := 'Select at least one REC model.';
#ifdef HayaiFiles
  if WizardIsComponentSelected('hayai') then begin
    if not WizardIsComponentSelected('dmedium or dmanga') then
      Result := 'Hayai requires Medium or Manga DET.'
    else if not (FileExists(ExpandConstant('{src}\{#Hayai1}')) and
                 FileExists(ExpandConstant('{src}\{#Hayai2}')) and
                 FileExists(ExpandConstant('{src}\{#Hayai3}'))) then
      Result := 'Place all three matching Hayai ZIP files next to Setup, or uncheck Hayai.';
  end;
#endif
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var Problem: String;
begin
  Result := True;
  if CurPageID = wpSelectComponents then begin
    Problem := CheckModels;
    Result := Problem = '';
    if not Result then MsgBox(Problem, mbError, MB_OK);
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := CheckModels;
  if FileExists(ExpandConstant('{app}\portable_mode.txt')) or
     (FileExists(ExpandConstant('{app}\VideOCR.exe')) and
      not FileExists(ExpandConstant('{app}\FadeEnhanced.install'))) then
    Result := 'Select a separate installation folder.';
end;

procedure CurStepChanged(Step: TSetupStep);
var
  Lines: TArrayOfString;
  I, Delimiter: Integer;
  Component, Relative: String;
begin
  if Step <> ssPostInstall then Exit;
  if not FileExists(ExpandConstant('{app}\FadeEnhanced.install')) then Exit;
  ExtractTemporaryFile('managed.txt');
  if not LoadStringsFromFile(ExpandConstant('{tmp}\managed.txt'), Lines) then Exit;
  for I := 0 to GetArrayLength(Lines) - 1 do begin
    Delimiter := Pos('|', Lines[I]);
    Component := Copy(Lines[I], 1, Delimiter - 1);
    Relative := Copy(Lines[I], Delimiter + 1, MaxInt);
    if (Delimiter > 1) and not WizardIsComponentSelected(Component) then
      DeleteFile(ExpandConstant('{app}\') + Relative);
  end;
end;

[Files]
Source: "..\..\_version.py"; DestDir: "{app}"; DestName: "FadeEnhanced.install"; Flags: ignoreversion

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}";

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
