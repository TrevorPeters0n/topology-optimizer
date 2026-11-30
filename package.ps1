# Installs the desktop app for the current user (no administrator rights needed):
#   %LOCALAPPDATA%\Programs\Topology Optimizer\   program, DLLs, samples, docs
#   Desktop and Start-menu shortcuts "Topology Optimizer"
# or makes a portable zip to share (for example as a GitHub release).
#
# Usage (PowerShell, from the project folder, after build.bat):
#   .\package.ps1              install / update
#   .\package.ps1 -Build       run build.bat first
#   .\package.ps1 -Uninstall   remove the installed folder and both shortcuts
#   .\package.ps1 -Zip         build for every supported GPU generation (in build-release\) and
#                              write dist\TopologyOptimizer-<commit>-win64.zip; installs nothing
#
# Saved projects and exports live wherever you save them; uninstalling does not touch them.
param([switch]$Build, [switch]$Uninstall, [switch]$Zip)
$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$name = 'Topology Optimizer'
# GPU generations of the zip: RTX 20 (7.5), RTX 30 (8.6; its code also runs on RTX 40, 8.9) and
# RTX 50 (12.0, plus PTX for later GPUs). CUDA 13 supports nothing older than 7.5.
$releaseArch = '75-real;86-real;120'

function Copy-AppFiles([string]$buildDir, [string]$dest) {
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

    # Sample parts and projects, and the documentation.
    $samples = Join-Path $dest 'samples'
    New-Item -ItemType Directory -Force $samples | Out-Null
    Copy-Item (Join-Path $root 'samples\*') $samples -Force
    $docs = Join-Path $dest 'docs'
    New-Item -ItemType Directory -Force $docs | Out-Null
    Copy-Item (Join-Path $root 'docs\*.md') $docs -Force
    # The tutorial's screenshots (docs/TUTORIAL.md links to tutorial/img/...).
    if (Test-Path (Join-Path $root 'docs\tutorial')) { Copy-Item (Join-Path $root 'docs\tutorial') $docs -Recurse -Force }
    Copy-Item (Join-Path $root 'src\app\app.ico') $dest -Force
}

if ($Zip) {
    $buildDir = Join-Path $root 'build-release'
    $bat = Join-Path $root 'build.bat'
    $env:TOPOPT_BUILD_DIR = 'build-release'
    $env:TOPOPT_CUDA_ARCH = $releaseArch   # read by CMakeLists.txt (cmd would split a ';' argument)
    # 'Continue': vcvars prints harmless lines on stderr, which 'Stop' turns into errors when redirected.
    $ErrorActionPreference = 'Continue'
    try { & $bat; if ($LASTEXITCODE -ne 0) { throw 'build.bat failed' } }
    finally { Remove-Item Env:\TOPOPT_BUILD_DIR, Env:\TOPOPT_CUDA_ARCH; $ErrorActionPreference = 'Stop' }

    $commit = (git -C $root rev-parse --short HEAD).Trim()
    if (git -C $root status --porcelain) { $commit += '-modified' }
    $dist = Join-Path $root 'dist'
    $stage = Join-Path $dist $name
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    Copy-AppFiles $buildDir $stage
    @"
Topology Optimizer ($commit)

Start TopologyOptimizer.exe. No installation is needed; the folder can live anywhere.
docs\TUTORIAL.md walks through a complete part, and the samples folder has setups to open
(open them under "Project file (save / open)" in the app).

Needs: Windows 10 or 11 (64-bit) and an NVIDIA GeForce RTX graphics card, RTX 20 series or
newer, with a current driver (supporting CUDA 13, driver 580 or newer). If the graphics card
cannot be used, the app says why under "Ready to run?".

topopt_cli.exe is the command-line version (topopt_cli help; docs\LLM_MANUAL.md).
Source and documentation: https://github.com/TrevorPeters0n/topology-optimizer
"@ | Set-Content -Encoding utf8 (Join-Path $stage 'READ ME FIRST.txt')
    $zipPath = Join-Path $dist "TopologyOptimizer-$commit-win64.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path $stage -DestinationPath $zipPath
    "Wrote $zipPath ({0:N0} MB), GPU code for compute capability $releaseArch" -f ((Get-Item $zipPath).Length / 1MB)
    return
}

$buildDir = if ($env:TOPOPT_BUILD_DIR) { Join-Path $root $env:TOPOPT_BUILD_DIR } else { Join-Path $root 'build' }
$dest = Join-Path $env:LOCALAPPDATA 'Programs\Topology Optimizer'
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

Copy-AppFiles $buildDir $dest

# Shortcuts. The working folder is the samples folder, so file dialogs start next to the sample part.
$samples = Join-Path $dest 'samples'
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
