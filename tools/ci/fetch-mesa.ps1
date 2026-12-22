<#
.SYNOPSIS
    Fetch Mesa's lavapipe Vulkan CPU driver for Windows CI runners, which have no GPU.

.DESCRIPTION
    Result: <Dest>\mesa\<release>\vulkan_lvp.dll and lvp_icd.x86_64.json (default Dest:
    third_party\ci). The verified archive stays in <Dest>\downloads for reuse. Prints the path of
    vulkan_lvp.dll: point KINOLIFT_VULKAN_DRIVER at it (ncnn loads the driver directly, so no
    Vulkan loader is needed) and put its directory on PATH.

    The archive is pal1000/mesa-dist-win's MSVC release package (Mesa's own MIT licence), pinned
    by size and SHA-256. It is untrusted data: after the hash check only the x64 lavapipe files
    are extracted (7-Zip, preinstalled on GitHub's Windows images), into a new, empty directory
    that is moved into place. Nothing is ever deleted. CI only; never bundled.

.EXAMPLE
    $env:KINOLIFT_VULKAN_DRIVER = pwsh tools/ci/fetch-mesa.ps1 -Dest $env:RUNNER_TEMP\ci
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

$Release = '26.2.8'
$ArchiveName = "mesa3d-$Release-release-msvc.7z"
$Size = 66165815
$Sha256 = 'e4d6da116961fc5ab94c0b94ec3717a2f1c6fb93571d39f7544a20bb56c13c53'
$Url = "https://github.com/pal1000/mesa-dist-win/releases/download/$Release/$ArchiveName"
$Wanted = @('vulkan_lvp.dll', 'lvp_icd.x86_64.json')

function Log([string] $Message) { Write-Host "[mesa] $Message" }
function Die([string] $Message) { throw "[mesa] error: $Message" }

if (-not $IsWindows) { Die 'Windows only; Linux CI installs mesa-vulkan-drivers from the distribution' }
if (-not $Dest) { $Dest = Join-Path $PSScriptRoot '..\..\third_party\ci' }
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$Dest = (Resolve-Path -LiteralPath $Dest).Path
$Downloads = Join-Path $Dest 'downloads'
$Install = Join-Path $Dest "mesa\$Release"
$Archive = Join-Path $Downloads $ArchiveName
$Stamp = "$Sha256  $ArchiveName"
$Dll = Join-Path $Install 'vulkan_lvp.dll'

$stampFile = Join-Path $Install 'kinolift-fetch.txt'
if ((Test-Path -LiteralPath $Dll) -and (Test-Path -LiteralPath $stampFile) -and ((Get-Content -LiteralPath $stampFile -Raw).Trim() -eq $Stamp)) {
    Log "already installed: $Install"
    Write-Output $Dll
    exit 0
}
if (Test-Path -LiteralPath $Install) { Die "$Install exists but is not a verified install; move it aside and re-run" }

$sevenZip = (Get-Command 7z -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $sevenZip -and (Test-Path -LiteralPath "$env:ProgramFiles\7-Zip\7z.exe")) { $sevenZip = "$env:ProgramFiles\7-Zip\7z.exe" }
if (-not $sevenZip) { Die '7-Zip (7z.exe) is required' }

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

# Find the x64 copies in the listing rather than assuming the package's folder layout.
$listing = & $sevenZip l -slt -ba $Archive
if ($LASTEXITCODE -ne 0) { Die "7-Zip cannot list $ArchiveName" }
$paths = @($listing | Where-Object { $_ -like 'Path = *' } | ForEach-Object { $_.Substring(7) })
$members = foreach ($want in $Wanted) {
    $hits = @($paths | Where-Object { ($_ -replace '/', '\') -match "(^|\\)x64\\$([regex]::Escape($want))$" })
    if ($hits.Count -ne 1) { Die "expected one x64\$want in $ArchiveName, found $($hits.Count): $($hits -join ', ')" }
    $hits[0]
}

$stage = Join-Path (Join-Path $Dest 'mesa') ('.extract.' + [IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $stage | Out-Null
# e: extract without folder names into the new, empty directory; only the named members.
& $sevenZip e -bso0 -bsp0 -y "-o$stage" $Archive @members
if ($LASTEXITCODE -ne 0) { Die "7-Zip could not extract $($members -join ', ')" }
foreach ($want in $Wanted) {
    if (-not (Test-Path -LiteralPath (Join-Path $stage $want) -PathType Leaf)) { Die "$want was not extracted" }
}
Log "lavapipe ICD manifest: $((Get-Content -LiteralPath (Join-Path $stage 'lvp_icd.x86_64.json') -Raw) -replace '\s+', ' ')"
[IO.File]::WriteAllText((Join-Path $stage 'kinolift-fetch.txt'), "$Stamp`n")
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Install) | Out-Null
Move-Item -LiteralPath $stage -Destination $Install
Log "installed $Install"
Write-Output $Dll
