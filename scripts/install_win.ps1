<#
.SYNOPSIS
    SpireCoop Windows one-line installer & launcher (no system Python required).

.DESCRIPTION
    Usage in Windows PowerShell:
        irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1 | iex

    3-layer install into %LOCALAPPDATA%\SpireCoop\:
      1. Runtime (installed once, zero system Python, ~230 MB GPU accelerated):
         - Default: DirectML GPU hybrid runtime (PyTorch CPU front-end + ONNX DirectML DX12 GPU
           6-layer Transformer trunk: works on NVIDIA RTX 20/30/40/50, AMD, and Intel GPUs in
           ~52 ms/step with zero 2.5 GB CUDA download!).
         - Optional -Cuda: full PyTorch CUDA 12.8 venv.
         - Optional -Cpu: lightweight CPU-only runtime without DirectML.
      2. App (~150 KB, auto-updates in <1s): copies from local Full Bundle if present, else
         downloads & SHA-256 verifies spirecoop-app.zip.
      3. Protocol & Mod: registers `spirecoop://start` in HKCU (no admin required) so clicking
         "Add AI partner" or enabling Autoplay in-game wakes the GPU engine automatically;
         auto-detects Slay the Spire 2 via Steam libraryfolders.vdf (never duplicates Workshop Mod).
#>
param(
    [switch]$Cuda,
    [switch]$Cpu,
    [switch]$NoShortcut,
    [switch]$NoProtocol,
    [switch]$NoStart,
    [string]$BundleDir = "",
    [string]$GameDir = "",
    [string]$ManifestUrl = "https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/configs/release.json"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUTF8 = "1"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Join-Path $env:LOCALAPPDATA "SpireCoop"
$RuntimeDir = Join-Path $Root "runtime"
$VenvDir = Join-Path $Root "venv"
$AppDir = Join-Path $Root "app"
$ModelsDir = Join-Path $Root "models"
$ToolsDir = Join-Path $Root "tools"
$RepoRawBase = "https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main"

New-Item -ItemType Directory -Force -Path $Root, $ModelsDir | Out-Null

function Register-SpireCoopUriProtocol([string]$StartBatPath) {
    try {
        $baseKey = "HKCU:\Software\Classes\spirecoop"
        New-Item -Path $baseKey -Force | Out-Null
        Set-ItemProperty -Path $baseKey -Name "(Default)" -Value "URL:SpireCoop AI Engine Protocol"
        Set-ItemProperty -Path $baseKey -Name "URL Protocol" -Value ""
        $cmdKey = Join-Path $baseKey "shell\open\command"
        New-Item -Path $cmdKey -Force | Out-Null
        # Launch minimized without stealing game focus; --auto-wake is single-instance & frees VRAM when idle.
        $cmdVal = "cmd.exe /c start `"`" /min `"$StartBatPath`" --auto-wake"
        Set-ItemProperty -Path $cmdKey -Name "(Default)" -Value $cmdVal
        Write-Host "[SpireCoop] Registered spirecoop:// auto-wake protocol (in-game lobby auto-start enabled)." -ForegroundColor Green
        return $true
    } catch {
        Write-Warning "[SpireCoop] Could not register spirecoop:// protocol ($($_.Exception.Message))."
        return $false
    }
}

function Write-InstalledMarker([string]$Version, [string]$PythonPath, [string]$DeviceHint, [bool]$ProtocolOk) {
    $markerPath = Join-Path $Root "installed.json"
    $obj = [ordered]@{
        schema = 1
        version = if ($Version) { $Version } else { "0.1.6" }
        port = 19042
        device_hint = $DeviceHint
        protocol_registered = $ProtocolOk
        python = $PythonPath
        launcher = (Join-Path $AppDir "spirecoop_launcher.py")
        updated_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    }
    $obj | ConvertTo-Json -Depth 4 | Set-Content -Path $markerPath -Encoding UTF8
}

function Get-FileSha256([string]$Path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace("-", "").ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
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

Write-Host "=== SpireCoop Windows Installer (GPU Portable Runtime) ===" -ForegroundColor Green

# Optional Channel-1 Full Bundle detection (GitHub Full zip carries local runtime/app/models/mod)
$BundledRuntime = if ($BundleDir -and (Test-Path (Join-Path $BundleDir "runtime\python.exe"))) { Join-Path $BundleDir "runtime" } else { "" }
$BundledApp = if ($BundleDir -and (Test-Path (Join-Path $BundleDir "app\spirecoop_launcher.py"))) { Join-Path $BundleDir "app" } else { "" }
$BundledModels = if ($BundleDir -and (Test-Path (Join-Path $BundleDir "models"))) { Join-Path $BundleDir "models" } else { "" }

if ($BundleDir -and (!$BundledApp -or !(Test-Path -LiteralPath (Join-Path $BundledApp "manifest.json")))) {
    throw "Extract the entire ZIP before running the installer."
}

# Keep each package paired with its own model and launcher on first run.
if ($BundledApp -and (Test-Path (Join-Path $BundledApp "manifest.json"))) {
    $Manifest = Get-Content (Join-Path $BundledApp "manifest.json") -Raw -Encoding UTF8 | ConvertFrom-Json
} else {
    $Manifest = Invoke-RestMethod -Uri $ManifestUrl -TimeoutSec 30 -UseBasicParsing
}
if ($Manifest.sha256 -notmatch '^[0-9a-f]{64}$') { throw "Missing model SHA-256" }

if ($BundleDir) {
    . (Join-Path $BundleDir "install_offline.ps1")
    return
}

# 2. Layer 2: Portable GPU Runtime (DirectML DX12 GPU by default ~230 MB; -Cuda for full PyTorch CUDA 12.8; -Cpu for CPU-only)
$UseCuda = [bool]$Cuda
$UseDml = [bool](-not $Cuda -and -not $Cpu)
if ($UseCuda) {
    Write-Host "[SpireCoop] Runtime mode: PyTorch CUDA 12.8 (-Cuda requested)." -ForegroundColor Cyan
} elseif ($UseDml) {
    Write-Host "[SpireCoop] Runtime mode: DirectML GPU hybrid (~230 MB, works on NVIDIA RTX 20/30/40/50, AMD & Intel GPUs)." -ForegroundColor Cyan
} else {
    Write-Host "[SpireCoop] Runtime mode: CPU-only (-Cpu requested)." -ForegroundColor Cyan
}

$PythonExe = $null
foreach ($cand in @(
    (Join-Path $RuntimeDir "python.exe"),
    (Join-Path $RuntimeDir "Scripts\python.exe"),
    (Join-Path $VenvDir "Scripts\python.exe")
)) {
    if (Test-Path $cand) {
        $PythonExe = $cand
        break
    }
}

$RuntimeArchive = if ($BundleDir) { Join-Path $BundleDir "runtime-win-x64.tar.gz" } else { "" }
if (-not $PythonExe -and -not $UseCuda -and $RuntimeArchive -and (Test-Path -LiteralPath $RuntimeArchive)) {
    Write-Host "[SpireCoop] Unpacking Windows runtime..."
    & tar.exe -xzf $RuntimeArchive -C $Root
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$RuntimeDir\python.exe")) { throw "Runtime extraction failed" }
    $PythonExe = Join-Path $RuntimeDir "python.exe"
}

# Copy bundled runtime straight from GitHub Full Bundle if present (zero second download!)
if (-not $PythonExe -and -not $UseCuda -and $BundledRuntime) {
    Write-Host "[SpireCoop] Installing bundled GPU runtime from Full Bundle -> $RuntimeDir..." -ForegroundColor Cyan
    if (Test-Path $RuntimeDir) { Remove-Item -Recurse -Force $RuntimeDir }
    Copy-Item -Recurse -Force $BundledRuntime $RuntimeDir
    $PythonExe = Join-Path $RuntimeDir "python.exe"
}

# If user explicitly asked for -Cuda on an existing non-CUDA runtime, upgrade cleanly.
if ($PythonExe -and $UseCuda) {
    $hasCuda = $false
    try {
        $probe = & $PythonExe -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>$null
        if ($LASTEXITCODE -eq 0 -and ($probe | Select-Object -Last 1).Trim() -eq "1") { $hasCuda = $true }
    } catch {}
    if (-not $hasCuda) {
        Write-Host "[SpireCoop] Upgrading runtime to isolated PyTorch CUDA 12.8..." -ForegroundColor Cyan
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
        Write-Host "[SpireCoop] Extracting portable GPU runtime (~230 MB, one-time)..." -ForegroundColor Cyan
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
    # Bootstrap lightweight standalone uv (~15 MB) + isolated Python 3.12 runtime
    $UvExe = (Get-Command uv -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
    if (-not $UvExe) {
        $localUv = Join-Path $ToolsDir "uv.exe"
        if (-not (Test-Path $localUv)) {
            Write-Host "[SpireCoop] Installing standalone uv into $ToolsDir (no admin needed)..." -ForegroundColor Cyan
            New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
            $env:UV_INSTALL_DIR = $ToolsDir
            $env:INSTALLER_NO_MODIFY_PATH = "1"
            $uvZip = Join-Path $ToolsDir "uv.zip"
            Download-Verified -Url $Manifest.uv_win_url -ExpectedSha $Manifest.uv_win_sha256 -DestPath $uvZip
            & tar.exe -xf $uvZip -C $ToolsDir uv.exe
            if ($LASTEXITCODE -ne 0) { throw "Failed to unpack uv.exe" }
        }
        $UvExe = $localUv
    }
    if (-not (Test-Path $UvExe)) {
        throw "Failed to install uv. Please download SpireCoop-Full-Windows-x64.zip from GitHub Releases."
    }
    Write-Host "[SpireCoop] Creating isolated Python 3.12 runtime in $VenvDir (one-time)..." -ForegroundColor Cyan
    & $UvExe venv $VenvDir --python 3.12 --clear
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare Python runtime" }
    $PythonExe = Join-Path $VenvDir "Scripts\python.exe"
    $TorchIdx = if ($UseCuda) { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }
    $ModeTag = if ($UseCuda) { "PyTorch CUDA 12.8" } elseif ($UseDml) { "PyTorch CPU + ONNX DirectML GPU (~230 MB)" } else { "PyTorch CPU (~180 MB)" }
    Write-Host "[SpireCoop] Installing $ModeTag + NumPy..." -ForegroundColor Cyan
    & $UvExe pip install --python $PythonExe torch --index-url $TorchIdx
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare Python runtime" }
    & $UvExe pip install --python $PythonExe "numpy>=1.26"
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare Python runtime" }
    if ($UseDml) {
        & $UvExe pip install --python $PythonExe onnx onnxruntime-directml
        if ($LASTEXITCODE -ne 0) { throw "Failed to prepare Python runtime" }
    }
}

# Copy pre-bundled model weights if running from GitHub Full Bundle
if ($BundledModels) {
    Get-ChildItem -File -Path $BundledModels -Filter "*.pt" -ErrorAction SilentlyContinue | ForEach-Object {
        $dstPt = Join-Path $ModelsDir $_.Name
        if (-not (Test-Path $dstPt)) {
            Write-Host "[SpireCoop] Copying bundled model weight $($_.Name)..." -ForegroundColor Cyan
            Copy-Item -Force $_.FullName $dstPt
        }
    }
}

# 3. Layer 3: App and critic ( copied from Full Bundle or downloaded & SHA-256 verified)
if ($BundledApp) {
    Write-Host "[SpireCoop] Installing bundled app code -> $AppDir..." -ForegroundColor Cyan
    if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
    Copy-Item -Recurse -Force $BundledApp $AppDir
    if ($Manifest) {
        $Manifest | ConvertTo-Json -Depth 10 | Set-Content -Path (Join-Path $AppDir "manifest.json") -Encoding UTF8
    }
} else {
    $AppZip = Join-Path $Root "spirecoop-app.zip"
    $AppUrl = $Manifest.app_url
    $AppSha = $Manifest.app_sha256
    if (-not $AppUrl -or $AppSha -notmatch '^[0-9a-f]{64}$') {
        throw "Missing verified Windows installer. Download SpireCoop-Workshop-Windows-x64.zip from Releases."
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
}

$ModelPath = Join-Path $ModelsDir ($Manifest.sha256 + ".pt")
if (-not (Test-Path -LiteralPath $ModelPath) -or (Get-FileSha256 $ModelPath) -ne $Manifest.sha256) {
    Download-Verified -Url $Manifest.url -ExpectedSha $Manifest.sha256 -DestPath $ModelPath
}
& $PythonExe -c "import torch,numpy"
if ($LASTEXITCODE -ne 0) { throw "Python runtime check failed" }

# 4. Write Start-SpireCoop.bat, register spirecoop:// auto-wake URI protocol, and write installed.json
$StartBat = Join-Path $Root "Start-SpireCoop.bat"
$BundledStartBat = if ($BundleDir -and (Test-Path (Join-Path $BundleDir "Start-SpireCoop.bat"))) { Join-Path $BundleDir "Start-SpireCoop.bat" } else { "" }
if ($BundledStartBat) {
    Copy-Item -Force $BundledStartBat $StartBat
} else {
    try {
        Invoke-WebRequest -Uri "$RepoRawBase/scripts/Start-SpireCoop.bat" -OutFile $StartBat -UseBasicParsing -TimeoutSec 10
    } catch {
        @"
@echo off
chcp 65001 >nul 2>&1
"$PythonExe" -u "%LOCALAPPDATA%\SpireCoop\app\spirecoop_launcher.py" --background %*
if errorlevel 1 pause
"@ | Set-Content -Path $StartBat -Encoding ASCII
    }
}

$ProtocolOk = Register-SpireCoopUriProtocol -StartBatPath $StartBat
$DeviceHint = if ($UseCuda) { "cuda" } elseif ($UseDml) { "dml-hybrid" } else { "cpu" }
Write-InstalledMarker -Version "$($Manifest.version)" -PythonPath $PythonExe -DeviceHint $DeviceHint -ProtocolOk $ProtocolOk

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

if (-not $NoStart) {
    $launchArgs = @("-u", (Join-Path $AppDir "spirecoop_launcher.py"), "--updated", "--background", "--install-host")
    if ($BundledModels -or -not $BundledApp) { $launchArgs += "--install-mod" }
    if ($GameDir) {
        $launchArgs += @("--game-dir", (Resolve-Path -LiteralPath $GameDir).Path)
    }
    & $PythonExe @launchArgs
    if ($LASTEXITCODE -ne 0) { throw "AI startup failed. See $Root\launcher.log" }
}
Write-Host "[SpireCoop] Install complete. Workshop hosts: enable SpireCoop Host on next game start. You can delete the extracted installer folder." -ForegroundColor Green
