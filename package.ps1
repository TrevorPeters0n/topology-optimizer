# Installs the desktop app for the current user (no administrator rights needed):
#   %LOCALAPPDATA%\Programs\Topology Optimizer\   program, DLLs, samples, docs
#   Desktop and Start-menu shortcuts "Topology Optimizer"
#
# Usage (PowerShell, from the project folder, after build.bat):
#   .\package.ps1              install / update
#   .\package.ps1 -Build       run build.bat first
#   .\package.ps1 -Uninstall   remove the installed folder and both shortcuts
#
# Saved projects and exports live wherever you save them; uninstalling does not touch them.
param([switch]$Build, [switch]$Uninstall)
$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$buildDir = if ($env:TOPOPT_BUILD_DIR) { Join-Path $root $env:TOPOPT_BUILD_DIR } else { Join-Path $root 'build' }
$dest = Join-Path $env:LOCALAPPDATA 'Programs\Topology Optimizer'
$name = 'Topology Optimizer'
$desktopLink = Join-Path ([Environment]::GetFolderPath('Desktop')) "$name.lnk"
$startLink = Join-Path ([Environment]::GetFolderPath('Programs')) "$name.lnk"

if ($Uninstall) {
    foreach ($p in @($desktopLink, $startLink)) { if (Test-Path $p) { Remove-Item $p -Force; "removed $p" } }
    if (Test-Path $dest) { Remove-Item $dest -Recurse -Force; "removed $dest" }
    return
}

if ($Build) { & (Join-Path $root 'build.bat'); if ($LASTEXITCODE -ne 0) { throw 'build.bat failed' } }

$exe = Join-Path $buildDir 'TopologyOptimizer.exe'
if (-not (Test-Path $exe)) { throw "$exe not found: run build.bat first (or .\package.ps1 -Build)" }
if (Get-Process -Name 'TopologyOptimizer' -ErrorAction SilentlyContinue) {
    throw 'Topology Optimizer is running; close it before updating the installation.'
}

New-Item -ItemType Directory -Force $dest | Out-Null
# Programs: the windowed app, plus the console app and CLI for scripted use.
foreach ($f in @('TopologyOptimizer.exe', 'topopt_app.exe', 'topopt_cli.exe')) {
    $src = Join-Path $buildDir $f
    if (Test-Path $src) { Copy-Item $src $dest -Force }
}
# DLLs from vcpkg (GLFW, OpenCASCADE, ...) that the build placed next to the programs.
Copy-Item (Join-Path $buildDir '*.dll') $dest -Force
# Microsoft C++ runtime, app-local, so the app also runs where the VC++ redistributable is missing.
$crt = Get-ChildItem "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT" -Directory -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1
if ($crt) { Copy-Item (Join-Path $crt.FullName '*.dll') $dest -Force }
else { Write-Warning 'MSVC runtime redistributable folder not found; relying on the system copy.' }

# Sample part and project, and the documentation.
$samples = Join-Path $dest 'samples'
New-Item -ItemType Directory -Force $samples | Out-Null
Copy-Item (Join-Path $root 'samples\*') $samples -Force
$docs = Join-Path $dest 'docs'
New-Item -ItemType Directory -Force $docs | Out-Null
Copy-Item (Join-Path $root 'docs\*.md') $docs -Force
# The tutorial's screenshots (docs/TUTORIAL.md links to tutorial/img/...).
if (Test-Path (Join-Path $root 'docs\tutorial')) { Copy-Item (Join-Path $root 'docs\tutorial') $docs -Recurse -Force }
Copy-Item (Join-Path $root 'src\app\app.ico') $dest -Force

# Shortcuts. The working folder is the samples folder, so file dialogs start next to the sample part.
$shell = New-Object -ComObject WScript.Shell
foreach ($lnk in @($desktopLink, $startLink)) {
    $s = $shell.CreateShortcut($lnk)
    $s.TargetPath = Join-Path $dest 'TopologyOptimizer.exe'
    $s.WorkingDirectory = $samples
    $s.IconLocation = (Join-Path $dest 'app.ico') + ',0'
    $s.Description = 'GPU topology optimization for 3D-printed parts'
    $s.Save()
}

$size = (Get-ChildItem $dest -Recurse | Measure-Object Length -Sum).Sum / 1MB
"Installed to $dest ({0:N0} MB)" -f $size
"Shortcuts: $desktopLink"
"           $startLink"
