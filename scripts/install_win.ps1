<#
.SYNOPSIS
    SpireCoop Windows one-line installer & launcher (no system Python required).

.DESCRIPTION
    Usage in Windows PowerShell:
        irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1 | iex

    3-layer install into %LOCALAPPDATA%\SpireCoop\:
      1. Runtime (installed once, zero system Python):
         - NVIDIA GPU detected on Windows (default, unless -Cpu is passed): bootstraps standalone
           uv (~15 MB) + isolated Python 3.12 + CUDA 12.8 PyTorch (RTX 20/30/40/50) into
           %LOCALAPPDATA%\SpireCoop\venv.
         - No NVIDIA GPU (or -Cpu): downloads the ~200 MB prebuilt portable CPU runtime zip
           (or bootstraps uv CPU venv).
      2. App (~150 KB, auto-updates in <1s): downloads & SHA-256 verifies spirecoop-app.zip.
      3. Mod & Weights: auto-detects Slay the Spire 2 via Steam libraryfolders.vdf, skips local
         Mod copy if already subscribed on Steam Workshop, installs/updates local mods\SpireCoop
         otherwise, downloads & verifies global-b2-bf16.pt, and launches 127.0.0.1:19042.
#>
param(
    [switch]$Cuda,
    [switch]$Cpu,
    [switch]$NoShortcut,
    [switch]$NoStart,
    [string]$GameDir = "",
    [string]$ManifestUrl = "https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/manifest.json"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Join-Path $env:LOCALAPPDATA "SpireCoop"
$RuntimeDir = Join-Path $Root "runtime"
$VenvDir = Join-Path $Root "venv"
$AppDir = Join-Path $Root "app"
$ToolsDir = Join-Path $Root "tools"
$RepoRawBase = "https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main"

New-Item -ItemType Directory -Force -Path $Root | Out-Null

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Download-Verified([string]$Url, [string]$ExpectedSha, [string]$DestPath) {
    $tmp = "$DestPath.tmp"
    if (Test-Path $tmp) { Remove-Item -Force $tmp }
    Write-Host "[SpireCoop] Downloading $(Split-Path -Leaf $DestPath)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    if ($ExpectedSha) {
        $actual = Get-FileSha256 $tmp
        if ($actual -ne $ExpectedSha.ToLowerInvariant()) {
            Remove-Item -Force $tmp -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $DestPath (got $actual, expected $ExpectedSha)"
        }
    }
    Move-Item -Force $tmp $DestPath
}

Write-Host "=== SpireCoop Windows Installer (3-Layer Portable Runtime) ===" -ForegroundColor Green

# 1. Fetch latest release manifest.json
$Manifest = $null
try {
    $Manifest = Invoke-RestMethod -Uri $ManifestUrl -TimeoutSec 15 -UseBasicParsing
    Write-Host "[SpireCoop] Latest release: v$($Manifest.version)"
} catch {
    Write-Warning "[SpireCoop] Could not fetch $ManifestUrl ($($_.Exception.Message)); falling back to GitHub Releases API..."
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/Whale-Dolphin/spire-coop/releases/latest" -TimeoutSec 15 -UseBasicParsing
    $mAsset = $rel.assets | Where-Object { $_.name -eq "manifest.json" } | Select-Object -First 1
    if ($mAsset) {
        $Manifest = Invoke-RestMethod -Uri $mAsset.browser_download_url -TimeoutSec 15 -UseBasicParsing
    } else {
        throw "No manifest.json found in latest GitHub Release."
    }
}

# 2. Layer 2: Portable Runtime (auto-GPU CUDA 12.8 when NVIDIA GPU detected, else ~200 MB CPU)
$GpuName = ""
if (-not $Cpu) {
    $nvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvSmi) {
        try {
            $nvOut = & $nvSmi.Source --query-gpu=name --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and $nvOut) {
                $GpuName = ($nvOut | Select-Object -First 1).Trim()
            }
        } catch {}
    }
}
$UseCuda = [bool]($Cuda -or (-not $Cpu -and $GpuName))
if ($UseCuda) {
    $gpuLabel = if ($GpuName) { $GpuName } else { "NVIDIA GPU" }
    Write-Host "[SpireCoop] GPU mode enabled ($gpuLabel -> isolated CUDA 12.8 runtime; pass -Cpu for ~200 MB CPU-only runtime)." -ForegroundColor Cyan
}

$PythonExe = $null
foreach ($cand in @(
    (Join-Path $VenvDir "Scripts\python.exe"),
    (Join-Path $RuntimeDir "python.exe"),
    (Join-Path $RuntimeDir "Scripts\python.exe")
)) {
    if (Test-Path $cand) {
        $PythonExe = $cand
        break
    }
}

# If an existing CPU runtime is found and user explicitly requested -Cuda, upgrade to isolated CUDA 12.8 runtime.
if ($PythonExe -and $Cuda) {
    $hasCuda = $false
    try {
        $probe = & $PythonExe -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>$null
        if ($LASTEXITCODE -eq 0 -and ($probe | Select-Object -Last 1).Trim() -eq "1") {
            $hasCuda = $true
        }
    } catch {}
    if (-not $hasCuda) {
        Write-Host "[SpireCoop] Existing runtime is CPU-only; installing isolated CUDA 12.8 GPU runtime..." -ForegroundColor Cyan
        $PythonExe = $null
    }
}

if (-not $PythonExe) {
    $rtUrl = $Manifest.runtime_win_x64_url
    $rtSha = $Manifest.runtime_win_x64_sha256
    if (-not $UseCuda -and $rtUrl -and $rtSha) {
        $rtZip = Join-Path $Root "runtime-win-x64.zip"
        Download-Verified -Url $rtUrl -ExpectedSha $rtSha -DestPath $rtZip
        $rtStage = Join-Path $Root "runtime_staging"
        if (Test-Path $rtStage) { Remove-Item -Recurse -Force $rtStage }
        Write-Host "[SpireCoop] Extracting portable CPU runtime (~200 MB, one-time)..." -ForegroundColor Cyan
        Expand-Archive -Path $rtZip -DestinationPath $rtStage -Force
        Remove-Item -Force $rtZip
        $inner = Join-Path $rtStage "runtime"
        $src = if (Test-Path $inner) { $inner } else { $rtStage }
        if (Test-Path $RuntimeDir) { Remove-Item -Recurse -Force $RuntimeDir }
        Move-Item -Force $src $RuntimeDir
        if (Test-Path $rtStage) { Remove-Item -Recurse -Force $rtStage -ErrorAction SilentlyContinue }
        foreach ($cand in @((Join-Path $RuntimeDir "python.exe"), (Join-Path $RuntimeDir "Scripts\python.exe"))) {
            if (Test-Path $cand) { $PythonExe = $cand; break }
        }
    }
}

if (-not $PythonExe) {
    # Bootstrap lightweight standalone uv (~15 MB) + isolated Python 3.12 runtime (CUDA 12.8 for NVIDIA GPUs, or CPU)
    $UvExe = (Get-Command uv -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
    if (-not $UvExe) {
        $localUv = Join-Path $ToolsDir "uv.exe"
        if (-not (Test-Path $localUv)) {
            Write-Host "[SpireCoop] Installing standalone uv into $ToolsDir (no admin needed)..." -ForegroundColor Cyan
            New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
            $env:UV_INSTALL_DIR = $ToolsDir
            $env:INSTALLER_NO_MODIFY_PATH = "1"
            Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1" -UseBasicParsing | Invoke-Expression
        }
        $UvExe = $localUv
    }
    if (-not (Test-Path $UvExe)) {
        throw "Failed to install uv. Please download SpireCoop-Launcher-win-x64.zip from GitHub Releases."
    }
    Write-Host "[SpireCoop] Creating isolated Python 3.12 runtime in $VenvDir (one-time)..." -ForegroundColor Cyan
    & $UvExe venv $VenvDir --python 3.12 --clear
    $PythonExe = Join-Path $VenvDir "Scripts\python.exe"
    $TorchIdx = if ($UseCuda) { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }
    $ModeTag = if ($UseCuda) { "GPU CUDA 12.8 (RTX 20/30/40/50)" } else { "lightweight CPU (~180 MB)" }
    Write-Host "[SpireCoop] Installing PyTorch ($ModeTag) + NumPy..." -ForegroundColor Cyan
    & $UvExe pip install --python $PythonExe torch --index-url $TorchIdx
    & $UvExe pip install --python $PythonExe "numpy>=1.26"
}

# 3. Layer 3: Pure-Python App (~150 KB, auto-updated on every launch)
$AppZip = Join-Path $Root "spirecoop-app.zip"
$AppUrl = $Manifest.app_url
$AppSha = $Manifest.app_sha256
if (-not $AppUrl) {
    $AppUrl = "https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/SpireCoop-Launcher.zip"
    $AppSha = ""
}
Download-Verified -Url $AppUrl -ExpectedSha $AppSha -DestPath $AppZip
$AppStage = Join-Path $Root "app_staging"
if (Test-Path $AppStage) { Remove-Item -Recurse -Force $AppStage }
Expand-Archive -Path $AppZip -DestinationPath $AppStage -Force
Remove-Item -Force $AppZip

$AppSrc = $AppStage
if (-not (Test-Path (Join-Path $AppSrc "spirecoop_launcher.py"))) {
    $nested = Get-ChildItem -Path $AppStage -Directory | Where-Object { Test-Path (Join-Path $_.FullName "spirecoop_launcher.py") } | Select-Object -First 1
    if ($nested) { $AppSrc = $nested.FullName }
}
if (-not (Test-Path (Join-Path $AppSrc "spirecoop_launcher.py"))) {
    throw "Downloaded app archive does not contain spirecoop_launcher.py"
}
if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
Move-Item -Force $AppSrc $AppDir
if (Test-Path $AppStage) { Remove-Item -Recurse -Force $AppStage -ErrorAction SilentlyContinue }
$Manifest | ConvertTo-Json -Depth 10 | Set-Content -Path (Join-Path $AppDir "manifest.json") -Encoding UTF8

# 4. Write Start-SpireCoop.bat & optional Desktop shortcut
$StartBat = Join-Path $Root "Start-SpireCoop.bat"
try {
    Invoke-WebRequest -Uri "$RepoRawBase/scripts/Start-SpireCoop.bat" -OutFile $StartBat -UseBasicParsing -TimeoutSec 10
} catch {
    @"
@echo off
chcp 65001 >nul 2>&1
"%LOCALAPPDATA%\SpireCoop\runtime\python.exe" -u "%LOCALAPPDATA%\SpireCoop\app\spirecoop_launcher.py" %*
if errorlevel 1 pause
"@ | Set-Content -Path $StartBat -Encoding ASCII
}

if (-not $NoShortcut) {
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        if ($desktop -and (Test-Path $desktop)) {
            $shell = New-Object -ComObject WScript.Shell
            $lnk = $shell.CreateShortcut((Join-Path $desktop "SpireCoop Launcher.lnk"))
            $lnk.TargetPath = $StartBat
            $lnk.WorkingDirectory = $Root
            $lnk.Description = "Start SpireCoop Multiplayer AI Server for Slay the Spire 2"
            $lnk.Save()
            Write-Host "[SpireCoop] Created Desktop shortcut: SpireCoop Launcher" -ForegroundColor Green
        }
    } catch {
        # Optional convenience; never fail installation on shortcut error.
    }
}

Write-Host "[SpireCoop] Install complete! Future launches double-click 'SpireCoop Launcher' (auto-updates in <1s)." -ForegroundColor Green

if (-not $NoStart) {
    $launchArgs = @("-u", (Join-Path $AppDir "spirecoop_launcher.py"), "--install-mod", "--updated")
    if ($GameDir) {
        $launchArgs += @("--game-dir", $GameDir)
    }
    & $PythonExe @launchArgs
}
