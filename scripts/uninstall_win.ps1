# Only remove the offline AI installation for this Windows user.
$ErrorActionPreference = "Stop"
$Root = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA "SpireCoop"))
$Start = Join-Path $Root "Start-SpireCoop.bat"
function Assert-PlainPath([string]$Path) {
    $item = Get-Item -Force -LiteralPath $Path
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing linked path: $Path" }
    return $item
}
function Assert-OwnedDirectory([string]$Name) {
    $path = Join-Path $Root $Name
    $item = Assert-PlainPath $path
    if (!$item.PSIsContainer -or $item.Parent.FullName -ne $Root -or $item.Name -ne $Name) {
        throw "Unexpected install directory."
    }
    foreach ($entry in $item.EnumerateFileSystemInfos("*", [IO.SearchOption]::TopDirectoryOnly)) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected linked install content." }
    }
}
function Get-InstallDigest([string]$Path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace("-", "")
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
}
function Read-InstallJson([string]$Name) {
    $item = Assert-PlainPath (Join-Path $Root $Name)
    return ([IO.File]::ReadAllText($item.FullName) | ConvertFrom-Json)
}
if (!(Test-Path -LiteralPath (Join-Path $Root "installed.json"))) {
    Write-Host "No installed SpireCoop AI found."
    exit 0
}
$null = Assert-PlainPath $Root
$marker = Read-InstallJson "installed.json"
if ($marker.launcher -ne (Join-Path $Root "app\spirecoop_launcher.py") -or
    $marker.python -ne (Join-Path $Root "runtime\python.exe")) { throw "Unrecognized installation." }
Assert-OwnedDirectory "app"
Assert-OwnedDirectory "runtime"
Assert-OwnedDirectory "models"
$info = Read-InstallJson "app\manifest.json"
if ($info.platform -ne "Windows-x64" -or $info.sha256 -notmatch '^[0-9a-f]{64}$') { throw "Invalid AI manifest." }
Write-Host "Remove SpireCoop AI, bundled models, runtime and matching Host add-on from $Root?"
Write-Host "Keeps your Mod, Steam subscriptions, game saves, settings, vocabulary and community data."
if ((Read-Host "Type Y to remove, or press Enter to cancel") -ne "Y") { exit 0 }
if (Get-Process -Name SlayTheSpire2 -ErrorAction SilentlyContinue) { throw "Exit the game before uninstalling." }
$runtime = Join-Path $Root "runtime"
foreach ($process in Get-Process -Name python,pythonw -ErrorAction SilentlyContinue) {
    if ($process.Path -and $process.Path.StartsWith(($runtime + "\"), [StringComparison]::OrdinalIgnoreCase)) {
        throw "SpireCoop AI is still running. Wait for it to exit."
    }
}
# Check nested entries individually. Never follow a junction during traversal.
function Test-InstallTree([IO.DirectoryInfo]$Folder) {
    foreach ($entry in $Folder.EnumerateFileSystemInfos()) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked install content." }
        if ($entry -is [IO.DirectoryInfo]) { Test-InstallTree $entry }
    }
}
foreach ($name in "app","runtime") { Test-InstallTree (Assert-PlainPath (Join-Path $Root $name)) }
$receiptPath = Join-Path $Root "host-install.json"
if (Test-Path -LiteralPath $receiptPath) {
    $mods = (Read-InstallJson "host-install.json").mods_dir
    if ($mods -notmatch '^[a-zA-Z]:\\' -or [IO.Path]::GetFileName($mods) -ne "mods") { throw "Invalid Host location." }
    $addon = Join-Path $mods "SpireCoopHost"
    if (Test-Path -LiteralPath $addon) {
        $null = Assert-PlainPath $mods
        $dir = Assert-PlainPath $addon
        if ($dir.Parent.FullName -ne $mods -or $dir.Name -ne "SpireCoopHost") { throw "Invalid Host path." }
        foreach ($ext in "dll","json") {
            $file = Join-Path $addon ("SpireCoopHost." + $ext)
            if (Test-Path -LiteralPath $file) {
                $item = Assert-PlainPath $file
                $field = "host_" + $ext + "_sha256"
                if (!$item.PSIsContainer -and (Get-InstallDigest $file) -eq $info.$field) {
                    Remove-Item -LiteralPath $file -Force
                } else { Write-Warning "Preserving modified Host file: $file" }
            }
        }
        if (!(Get-ChildItem -LiteralPath $addon -Force)) { [IO.Directory]::Delete($dir.FullName) }
    }
}
$key = "HKCU:\Software\Classes\spirecoop"
$open = Join-Path $key "shell\open\command"
if ($marker.protocol_registered -and (Test-Path -LiteralPath $open) -and
    (Get-Item -LiteralPath $open).GetValue("") -eq ('cmd.exe /c start "" /min "' + $Start + '" --auto-wake')) {
    Remove-Item -LiteralPath $key -Recurse -Force
}
$desktop = [Environment]::GetFolderPath("Desktop")
if ($desktop) {
    $link = Join-Path $desktop "SpireCoop Launcher.lnk"
    if (Test-Path -LiteralPath $link) {
        $shell = New-Object -ComObject WScript.Shell
        if ($shell.CreateShortcut($link).TargetPath -eq $Start) { Remove-Item -LiteralPath $link -Force }
    }
}
foreach ($name in "runtime","app") {
    Assert-OwnedDirectory $name
    Remove-Item -LiteralPath (Join-Path $Root $name) -Recurse -Force
}
foreach ($name in @("models\$($info.sha256).pt","Start-SpireCoop.bat","Diagnose-SpireCoop.bat",
                     "startup.txt","host-install.json","installed.json","uninstall_win.ps1")) {
    $path = Join-Path $Root $name
    if (Test-Path -LiteralPath $path -PathType Leaf) { Remove-Item -LiteralPath $path -Force }
}
if ($PSScriptRoot -ne $Root) {
    $batch = Join-Path $Root "Uninstall-SpireCoop.bat"
    if (Test-Path -LiteralPath $batch -PathType Leaf) { Remove-Item -LiteralPath $batch -Force }
}
Write-Host "SpireCoop local AI removed. Your Mod and game saves were kept." -ForegroundColor Green
