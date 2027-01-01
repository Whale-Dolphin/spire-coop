# Runs in install_win.ps1's scope. No downloads or system Python.
$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
if (Get-Process -Name SlayTheSpire2 -ErrorAction SilentlyContinue) { throw "Exit the game before installing." }
$Archive = Join-Path $BundleDir "runtime-win-x64.tar.gz"
$InstallMode = Join-Path $BundleDir "install-mode.txt"
if ((Test-Path -LiteralPath $InstallMode) -and ([IO.File]::ReadAllText($InstallMode).Trim() -notin "workshop","full")) {
    throw "Invalid install mode. Extract the official ZIP again."
}
if (!(Test-Path -LiteralPath $Archive) -or !(Test-Path -LiteralPath $InstallMode) -or $Manifest.platform -ne "Windows-x64") {
    throw "Incomplete Windows package. Extract the entire Windows x64 ZIP before running Install-SpireCoop.bat."
}
if ($Cuda) { throw "The offline package uses DirectML. Use the separate online -Cuda installer for CUDA." }
Write-Host "[1/5] Checking Windows runtime archive..."
if ((Get-FileSha256 $Archive) -ne $Manifest.runtime_sha256) { throw "Damaged runtime archive. Extract a fresh ZIP." }
$Probe = "import torch,numpy,onnx,onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers()"
# Keep the longest torch paths below Windows PowerShell 5.1's MAX_PATH during rollback.
$TempName = "s-" + [guid]::NewGuid().ToString("N").Substring(0,12)
$TempRoot = Join-Path $Root $TempName
New-Item -ItemType Directory -Path $TempRoot | Out-Null
try {
    Write-Host "[2/5] Unpacking and testing the built-in runtime. This may take a minute..."
    & tar.exe -xzf $Archive -C $TempRoot
    if ($LASTEXITCODE -ne 0) { throw "Runtime extraction failed. Check free space and unzip the package again." }
    $Next = Join-Path $TempRoot "runtime"
    $NextPython = Join-Path $Next "python.exe"
    & $NextPython -I -B -c $Probe
    if ($LASTEXITCODE -ne 0) { throw "Runtime check failed. Check the error above and the Microsoft Visual C++ x64 runtime." }
    $ArgsSetup = @("-B", (Join-Path $BundleDir "app\bundle_setup.py"))
    if ($GameDir) { $ArgsSetup += @("--game-dir",(Resolve-Path -LiteralPath $GameDir).Path) }
    $Old = Join-Path $TempRoot "previous"
    if (Test-Path -LiteralPath $RuntimeDir) {
        if ((Get-Item -LiteralPath $RuntimeDir).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected linked runtime folder." }
        try { [IO.Directory]::Move($RuntimeDir,$Old) }
        catch { throw "Runtime in use. Close the game and SpireCoop Launcher, wait a few seconds and retry." }
    }
    try {
        [IO.Directory]::Move($Next,$RuntimeDir)
        $PythonExe = Join-Path $RuntimeDir "python.exe"
        & $PythonExe @ArgsSetup
        if ($LASTEXITCODE -ne 0) { throw "Installation incomplete. Check the error above, then retry." }
    } catch {
        if (Test-Path -LiteralPath $RuntimeDir) { [IO.Directory]::Move($RuntimeDir,$Next) }
        if (Test-Path -LiteralPath $Old) { [IO.Directory]::Move($Old,$RuntimeDir) }
        throw
    }
} finally {
    if ((Split-Path -Parent $TempRoot) -eq $Root -and (Split-Path -Leaf $TempRoot) -eq $TempName -and !(Test-Path -LiteralPath (Join-Path $TempRoot "previous"))) {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
if (Test-Path -LiteralPath $Old) {
    if ((Split-Path -Parent $TempRoot) -eq $Root -and (Split-Path -Leaf $TempRoot) -eq $TempName) {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
foreach ($name in @("Start-SpireCoop.bat", "Diagnose-SpireCoop.bat", "Uninstall-SpireCoop.bat", "uninstall_win.ps1")) {
    Copy-Item -LiteralPath (Join-Path $BundleDir $name) -Destination (Join-Path $Root $name) -Force
}
$StartBat = Join-Path $Root "Start-SpireCoop.bat"
$ProtocolOk = if ($NoProtocol) { $false } else { Register-SpireCoopUriProtocol -StartBatPath $StartBat }
if (!$NoProtocol -and !$ProtocolOk) { throw "Game launch registration failed. Run the installer again." }
$DeviceHint = if ($Cpu) { "cpu" } else { "dml-hybrid" }
Write-InstalledMarker -Version $Manifest.version -PythonPath $PythonExe -DeviceHint $DeviceHint -ProtocolOk $ProtocolOk
if (!$NoShortcut) {
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        if ($desktop -and (Test-Path -LiteralPath $desktop)) {
            $shell = New-Object -ComObject WScript.Shell
            $lnk = $shell.CreateShortcut((Join-Path $desktop "SpireCoop Launcher.lnk"))
            $lnk.TargetPath = $StartBat
            $lnk.WorkingDirectory = $Root
            $lnk.Save()
        }
    } catch { Write-Warning "Desktop shortcut unavailable. Use Start-SpireCoop.bat." }
}
if (!$NoStart) {
    $launchArgs = @("-u",(Join-Path $AppDir "spirecoop_launcher.py"),"--updated","--offline","--background")
    if ($GameDir) { $launchArgs += @("--game-dir",$GameDir) }
    if ($Cpu) { $launchArgs += @("--device","cpu") }
    & $PythonExe @launchArgs
    if ($LASTEXITCODE -ne 0) { throw "AI failed to start. Run Diagnose-SpireCoop.bat." }
}
Write-Host "[SpireCoop] Files installed. Restart the game, enable your mods and wait for AI ready." -ForegroundColor Green
