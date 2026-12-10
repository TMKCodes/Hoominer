<#
.SYNOPSIS
    Packages the Windows release of Hoominer for GitHub.

.DESCRIPTION
    Produces releases\hoominer-<version>-windows.zip plus .sha1sum and .sha256sum files.
    The zip holds one folder, hoominer-<version>\, with:

      hoominer.exe + its DLLs     from build\Release (windows-clean-build.bat)
      vcruntime140*.dll           VC++ runtime, so users need no redistributable installer
      cubins\                     CUDA kernels for sm_75..sm_120 + a PTX fallback, built here with nvcc
      hoominer-gui.exe            the Tkinter launcher, frozen into one file with PyInstaller
      README.md, LICENSE.md

    The launcher finds hoominer.exe next to itself, so it never downloads anything.

    Checks before packaging, each one stops the script:
      * src\config.h and hoosat-miner.py carry the same version, and hoominer.exe reports it.
      * src\hoohash_cl_data.inc matches algorithms\GPU\OpenCL\Hoohash\Hoohash.cl.
      * hoominer.exe is newer than every file in src\ and CMakeLists.txt (use -Build otherwise).

.PARAMETER Build
    Run an incremental "cmake --build build --config Release" first. The build folder must
    already be configured by windows-clean-build.bat.

.PARAMETER SkipCuda
    Leave out the CUDA kernels (CPU + OpenCL only package). Not meant for public releases.

.PARAMETER Python
    Python used to create the PyInstaller virtual environment (default: python).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File windows-package.ps1 -Build
#>
[CmdletBinding()]
param(
    [switch]$Build,
    [switch]$SkipCuda,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = $PSScriptRoot
$CudaArchs = @(75, 80, 86, 89, 90, 100, 120)   # same set as algorithms\GPU\CUDA\combile.bat
$PtxArch = 75                                  # oldest architecture CUDA 13 still supports
$NvccFlags = "-O3 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -Xptxas --fmad=false -diag-suppress=68 -expt-relaxed-constexpr"

function Fail([string]$Message) {
    Write-Host ""
    Write-Host "ERROR: $Message" -ForegroundColor Red
    Write-Host "PACKAGING FAILED." -ForegroundColor Red
    exit 1
}

function Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

# Runs a native program; stderr output (pip, PyInstaller, nvcc) is not treated as a failure,
# only a non-zero exit code is.
function Invoke-Native([string]$File, [string[]]$Arguments) {
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $File @Arguments
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    if ($code -ne 0) { Fail "$File $($Arguments -join ' ') exited with code $code." }
}

function Read-Version([string]$Path, [string]$Pattern) {
    $m = Select-String -Path $Path -Pattern $Pattern | Select-Object -First 1
    if (-not $m) { Fail "No version found in $Path." }
    return $m.Matches[0].Groups[1].Value
}

function Find-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { Fail "vswhere.exe not found. Install Visual Studio 2022 (or Build Tools) with the C++ workload." }
    $path = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $path) { Fail "Visual Studio with the C++ workload was not found." }
    return $path.Trim()
}

# --------------------------------------------------------------------------------------------
# Versions and source checks
# --------------------------------------------------------------------------------------------
Step "Checking versions"
$Version = Read-Version (Join-Path $Root "src\config.h") '#define\s+HOOMINER_VERSION\s+"([^"]+)"'
$GuiScript = Join-Path $Root "releases\hoominer\hoosat-miner.py"
$GuiVersion = Read-Version $GuiScript '^HOOMINER_VERSION\s*=\s*"([^"]+)"'
if ($Version -ne $GuiVersion) {
    Fail "src\config.h says $Version but hoosat-miner.py says $GuiVersion. Update HOOMINER_VERSION in both."
}
Write-Host "Version $Version"

Step "Checking the embedded OpenCL kernel"
$incPath = Join-Path $Root "src\hoohash_cl_data.inc"
$clPath = Join-Path $Root "algorithms\GPU\OpenCL\Hoohash\Hoohash.cl"
$hex = [regex]::Matches([IO.File]::ReadAllText($incPath), '0x([0-9a-fA-F]{2})')
$embedded = New-Object byte[] $hex.Count
for ($i = 0; $i -lt $hex.Count; $i++) { $embedded[$i] = [Convert]::ToByte($hex[$i].Groups[1].Value, 16) }
# git may check the kernel out with CRLF; xxd -i in Git Bash sees the LF version.
$kernelText = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($clPath)).Replace("`r`n", "`n")
$kernel = [Text.Encoding]::UTF8.GetBytes($kernelText)
if ([Convert]::ToBase64String($embedded) -ne [Convert]::ToBase64String($kernel)) {
    Fail ("src\hoohash_cl_data.inc does not match Hoohash.cl. Regenerate it from Git Bash:`n" +
          "  cd algorithms/GPU/OpenCL/Hoohash && xxd -i Hoohash.cl > ../../../../src/hoohash_cl_data.inc`n" +
          "then run this script with -Build.")
}
Write-Host "src\hoohash_cl_data.inc matches Hoohash.cl"

# --------------------------------------------------------------------------------------------
# hoominer.exe
# --------------------------------------------------------------------------------------------
$Release = Join-Path $Root "build\Release"
$MinerExe = Join-Path $Release "hoominer.exe"

if ($Build) {
    Step "Building hoominer (Release)"
    if (-not (Test-Path (Join-Path $Root "build\CMakeCache.txt"))) {
        Fail "build\ is not configured. Run windows-clean-build.bat once."
    }
    Invoke-Native "cmake" @("--build", (Join-Path $Root "build"), "--config", "Release")
}

if (-not (Test-Path $MinerExe)) { Fail "$MinerExe not found. Run windows-clean-build.bat, or this script with -Build." }

$exeTime = (Get-Item $MinerExe).LastWriteTimeUtc
$newer = @(@(Get-ChildItem (Join-Path $Root "src") -File -Recurse) + @(Get-Item (Join-Path $Root "CMakeLists.txt")) |
    Where-Object { $_.LastWriteTimeUtc -gt $exeTime })
if ($newer.Count -gt 0) {
    Fail ("hoominer.exe is older than: " + (($newer | ForEach-Object { $_.Name }) -join ", ") + ". Run with -Build.")
}

# --------------------------------------------------------------------------------------------
# Staging folder
# --------------------------------------------------------------------------------------------
$Work = Join-Path $Root "build\package"
$PackageName = "hoominer-$Version"
$Stage = Join-Path $Work $PackageName
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force $Stage | Out-Null

Step "Copying hoominer.exe and its DLLs"
Copy-Item $MinerExe $Stage
Get-ChildItem $Release -Filter *.dll | Copy-Item -Destination $Stage

$ErrorActionPreference = "Continue"
$reported = (& (Join-Path $Stage "hoominer.exe") --version 2>&1 | Out-String)
$ErrorActionPreference = "Stop"
if ($reported -notmatch "Hoominer v(\S+)") { Fail "hoominer.exe --version printed no version:`n$reported" }
if ($Matches[1] -ne $Version) { Fail "hoominer.exe reports v$($Matches[1]), expected v$Version. Run with -Build." }
Write-Host "hoominer.exe reports v$Version"

Step "Copying the VC++ runtime"
$VsPath = Find-VisualStudio
$redistVersionFile = Join-Path $VsPath "VC\Auxiliary\Build\Microsoft.VCRedistVersion.default.txt"
if (-not (Test-Path $redistVersionFile)) { Fail "$redistVersionFile not found." }
$redistVersion = (Get-Content $redistVersionFile -TotalCount 1).Trim()
$crtDir = Get-ChildItem (Join-Path $VsPath "VC\Redist\MSVC\$redistVersion\x64") -Directory -Filter "Microsoft.VC*.CRT" |
    Select-Object -First 1
if (-not $crtDir) { Fail "VC++ runtime folder not found under $VsPath\VC\Redist\MSVC\$redistVersion\x64." }
foreach ($dll in @("vcruntime140.dll", "vcruntime140_1.dll")) {
    Copy-Item (Join-Path $crtDir.FullName $dll) $Stage
}
Write-Host "From $($crtDir.FullName)"

# --------------------------------------------------------------------------------------------
# CUDA kernels
# --------------------------------------------------------------------------------------------
if ($SkipCuda) {
    Write-Host ""
    Write-Host "WARNING: -SkipCuda: the package has no CUDA kernels; NVIDIA GPUs can only mine through OpenCL." -ForegroundColor Yellow
} else {
    Step "Building CUDA kernels"
    $cudaPath = $env:CUDA_PATH
    if (-not $cudaPath) {
        # The shell may predate the CUDA install; read the system-wide value.
        try {
            $cudaPath = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" -Name CUDA_PATH).CUDA_PATH
        } catch { $cudaPath = $null }
    }
    $nvcc = if ($cudaPath) { Join-Path $cudaPath "bin\nvcc.exe" } else { "" }
    if (-not $nvcc -or -not (Test-Path $nvcc)) { Fail "CUDA Toolkit not found (CUDA_PATH). Install it, or pass -SkipCuda." }
    $vcvars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { Fail "$vcvars not found." }
    Write-Host "Using $nvcc"

    $cubinDir = Join-Path $Stage "cubins"
    New-Item -ItemType Directory -Force $cubinDir | Out-Null
    $source = Join-Path $Root "algorithms\GPU\CUDA\hoohash.cu"

    # nvcc needs cl.exe and its include paths, so run everything inside one vcvars64 session.
    $lines = @("@echo off", "call `"$vcvars`" >nul 2>&1 || exit /b 1")
    foreach ($arch in $CudaArchs) {
        $lines += "echo   sm_$arch"
        $lines += "`"$nvcc`" -cubin -arch=sm_$arch $NvccFlags `"$source`" -o `"$cubinDir\hoohash_sm_$arch.cubin`" || exit /b 1"
    }
    # Portable fallback: the driver JIT-compiles it on GPUs without a matching cubin.
    # -fmad=false keeps mul/add unfused, so the JIT cannot change the hashes.
    $lines += "echo   compute_$PtxArch (PTX)"
    $lines += "`"$nvcc`" -ptx -arch=compute_$PtxArch $NvccFlags `"$source`" -o `"$cubinDir\hoohash.ptx`" || exit /b 1"
    $cudaScript = Join-Path $Work "build-cubins.bat"
    Set-Content -Path $cudaScript -Value $lines -Encoding ascii
    Invoke-Native "cmd.exe" @("/c", "`"$cudaScript`"")
}

# --------------------------------------------------------------------------------------------
# GUI launcher
# --------------------------------------------------------------------------------------------
Step "Freezing hoosat-miner.py with PyInstaller"
$venv = Join-Path $Work "venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Invoke-Native $Python @("-m", "venv", $venv)
}
Invoke-Native $venvPython @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--upgrade", "pyinstaller")

$pyiWork = Join-Path $Work "pyinstaller"
Invoke-Native $venvPython @(
    "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
    "--onefile", "--windowed", "--name", "hoominer-gui",
    "--distpath", (Join-Path $pyiWork "dist"),
    "--workpath", (Join-Path $pyiWork "work"),
    "--specpath", $pyiWork,
    $GuiScript
)
Copy-Item (Join-Path $pyiWork "dist\hoominer-gui.exe") $Stage

Copy-Item (Join-Path $Root "README.md") $Stage
Copy-Item (Join-Path $Root "LICENSE.md") $Stage

# --------------------------------------------------------------------------------------------
# Zip and checksums
# --------------------------------------------------------------------------------------------
Step "Creating the zip"
$OutDir = Join-Path $Root "releases"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$zipName = "$PackageName-windows.zip"
$zipPath = Join-Path $OutDir $zipName
foreach ($f in @($zipPath, "$zipPath.sha1sum", "$zipPath.sha256sum")) {
    if (Test-Path $f) { Remove-Item -Force $f }
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory($Stage, $zipPath, [IO.Compression.CompressionLevel]::Optimal, $true)

# "<hash>  <file>" as sha1sum/sha256sum write it; hoosat-miner.py reads the first field.
$sha1 = (Get-FileHash $zipPath -Algorithm SHA1).Hash.ToLower()
$sha256 = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$zipPath.sha1sum", "$sha1  $zipName`n")
[IO.File]::WriteAllText("$zipPath.sha256sum", "$sha256  $zipName`n")

Write-Host ""
Write-Host "Contents of $PackageName\:"
Get-ChildItem $Stage -Recurse -File | ForEach-Object {
    "  {0,-36} {1,10:N0} KB" -f $_.FullName.Substring($Stage.Length + 1), [math]::Ceiling($_.Length / 1KB)
}
Write-Host ""
Write-Host "Release files:" -ForegroundColor Green
Write-Host "  $zipPath ($([math]::Round((Get-Item $zipPath).Length / 1MB, 1)) MB)"
Write-Host "  $zipPath.sha1sum"
Write-Host "  $zipPath.sha256sum"
Write-Host "SHA256 $sha256"
