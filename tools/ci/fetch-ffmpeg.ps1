<#
.SYNOPSIS
    Fetch a pinned, SHA-256-verified FFmpeg 8.1 for Windows CI runners (tests and smoke tests only).

.DESCRIPTION
    Result: <Dest>\ffmpeg\<build>\bin\{ffmpeg,ffprobe}.exe and the DLLs they need
    (default Dest: third_party\ci). The verified archive stays in <Dest>\downloads for reuse.
    Prints the bin directory.

    The build is FFmpeg-Builds' shared GPL build of the 8.1 release branch from the November 2026
    month-end autobuild (month-end autobuilds are kept long-term). It is used to run Kinolift in
    CI and never bundled: Kinolift's release archives ship no FFmpeg. Linux: fetch-ffmpeg.sh.

    The archive is untrusted data: it is size- and hash-checked, then only the files directly in
    its bin\ folder are extracted, into a new, empty directory that is moved into place once both
    programs run. Nothing is ever deleted.

.EXAMPLE
    pwsh tools/ci/fetch-ffmpeg.ps1 -Dest $env:RUNNER_TEMP\ci
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [string] $Dest = ''
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false
$ProgressPreference = 'SilentlyContinue'

$Release = 'autobuild-2026-11-30-12-45'
$ArchiveName = 'ffmpeg-n8.1.3-1018-g945159fc5b-win64-gpl-shared-8.1.zip'
$Size = 90965317
$Sha256 = 'c857d67074b27ebbe31f22aaffea840dbf471d199c141b7fa89f1f18c28c4022'
$Url = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/$Release/$ArchiveName"

function Log([string] $Message) { Write-Host "[ffmpeg] $Message" }
function Die([string] $Message) { throw "[ffmpeg] error: $Message" }

if (-not $IsWindows) { Die 'this script fetches the Windows build; on Linux use tools/ci/fetch-ffmpeg.sh' }
if ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') { Die 'the pinned build is x64 only' }
if (-not $Dest) { $Dest = Join-Path $PSScriptRoot '..\..\third_party\ci' }
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$Dest = (Resolve-Path -LiteralPath $Dest).Path
$Downloads = Join-Path $Dest 'downloads'
$Stem = [IO.Path]::GetFileNameWithoutExtension($ArchiveName)
$Install = Join-Path $Dest "ffmpeg\$Stem"
$Archive = Join-Path $Downloads $ArchiveName
$Stamp = "$Sha256  $ArchiveName"

$stampFile = Join-Path $Install 'kinolift-fetch.txt'
if ((Test-Path -LiteralPath (Join-Path $Install 'bin\ffmpeg.exe')) -and (Test-Path -LiteralPath (Join-Path $Install 'bin\ffprobe.exe')) -and
    (Test-Path -LiteralPath $stampFile) -and ((Get-Content -LiteralPath $stampFile -Raw).Trim() -eq $Stamp)) {
    Log "already installed: $Install"
    Write-Output (Join-Path $Install 'bin')
    exit 0
}
if (Test-Path -LiteralPath $Install) { Die "$Install exists but is not a verified install; move it aside and re-run" }

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
function Get-Sha256([string] $Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
if ((Test-Path -LiteralPath $Archive) -and (Get-Sha256 $Archive) -eq $Sha256) {
    Log "using cached $Archive"
} else {
    if (Test-Path -LiteralPath $Archive) { Die "cached $Archive has the wrong hash; move it aside and re-run" }
    Log "downloading $Url"
    $partial = "$Archive.partial.$PID"
    Invoke-WebRequest -Uri $Url -OutFile $partial -MaximumRetryCount 5 -RetryIntervalSec 5 -UseBasicParsing
    $gotSize = (Get-Item -LiteralPath $partial).Length
    if ($gotSize -ne $Size) { Die "downloaded $gotSize bytes, expected $Size (left at $partial)" }
    $got = Get-Sha256 $partial
    if ($got -ne $Sha256) { Die "sha256 $got != pinned $Sha256 (left at $partial)" }
    Move-Item -LiteralPath $partial -Destination $Archive
    Log "verified $ArchiveName (sha256 $Sha256)"
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$stage = Join-Path (Join-Path $Dest 'ffmpeg') ('.extract.' + [IO.Path]::GetRandomFileName())
$stageBin = Join-Path $stage "$Stem\bin"
New-Item -ItemType Directory -Path $stageBin | Out-Null
$zip = [IO.Compression.ZipFile]::OpenRead($Archive)
try {
    $count = 0
    foreach ($entry in $zip.Entries) {
        # Only plain files directly in <stem>/bin/: no subdirectories, no path tricks.
        $name = $entry.FullName.Replace('\', '/')
        if (-not $name.StartsWith("$Stem/bin/")) { continue }
        $leaf = $name.Substring("$Stem/bin/".Length)
        if (-not $leaf -or $leaf -notmatch '^[A-Za-z0-9._+-]+$') { continue }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $stageBin $leaf))
        $count++
    }
} finally { $zip.Dispose() }
foreach ($tool in 'ffmpeg.exe', 'ffprobe.exe') {
    $exe = Join-Path $stageBin $tool
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { Die "$ArchiveName has no $Stem/bin/$tool" }
    & $exe -hide_banner -version | Out-Null
    if ($LASTEXITCODE -ne 0) { Die "the downloaded $tool does not run on this machine" }
}
[IO.File]::WriteAllText((Join-Path $stage "$Stem\kinolift-fetch.txt"), "$Stamp`n")
Move-Item -LiteralPath (Join-Path $stage $Stem) -Destination $Install
Remove-Item -LiteralPath $stage   # the now-empty staging directory (no -Recurse, no -Force)
Log "installed $count files; $((& (Join-Path $Install 'bin\ffmpeg.exe') -hide_banner -version) | Select-Object -First 1)"
Write-Output (Join-Path $Install 'bin')
