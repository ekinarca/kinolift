<#
.SYNOPSIS
    Set up a Kinolift development checkout on Windows, from a fresh clone to `cargo test`.

.DESCRIPTION
    The Windows counterpart of tools/bootstrap.sh. Checks the prerequisites (with the command that
    installs each missing one), then runs, each step idempotent:
      1. tools/ncnn/build.ps1             static ncnn (MSVC)               -> third_party\ncnn\
      2. tools/models/fetch-dev-ncnn.sh   Real-ESRGAN ncnn models          -> third_party\models\
      3. tools/models/fetch-general.sh    realesr-general-x4v3 (converted) -> third_party\models\
    The two model scripts run in Git for Windows' bash (which brings curl, unzip and sha256sum);
    WSL's bash is never used. Nothing is installed system-wide, and nothing is deleted.

.PARAMETER Check
    Check the prerequisites only.

.PARAMETER Jobs
    Parallel C++ build jobs for the ncnn build (default: all logical processors).

.EXAMPLE
    pwsh tools/bootstrap.ps1
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [switch] $Check,
    [int] $Jobs = 0
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$FfmpegMin = [version] '7.1'
$script:Failed = 0

function Log([string] $Message) { Write-Host "[bootstrap] $Message" -ForegroundColor Cyan }
function Ok([string] $Message) { Write-Host '  ok       ' -ForegroundColor Green -NoNewline; Write-Host $Message }
function Missing([string] $Message) { Write-Host '  missing  ' -ForegroundColor Red -NoNewline; Write-Host $Message; $script:Failed++ }
function Optional([string] $Message) { Write-Host '  optional ' -ForegroundColor Yellow -NoNewline; Write-Host $Message }
function Hint([string] $Message) { Write-Host "           $Message" }
function Die([string] $Message) { throw "[bootstrap] error: $Message" }

# The oldest Rust the workspace builds with: Cargo.toml's rust-version, read rather than copied so
# that the check cannot fall behind it.
$msrvMatch = Select-String -LiteralPath (Join-Path $RepoRoot 'Cargo.toml') -Pattern '^rust-version = "([0-9][0-9.]*)"$' |
    Select-Object -First 1
if (-not $msrvMatch) { Die "cannot read the workspace's rust-version from $(Join-Path $RepoRoot 'Cargo.toml')" }
$Msrv = [version] $msrvMatch.Matches[0].Groups[1].Value

if (-not $IsWindows) { Die 'on macOS and Linux run tools/bootstrap.sh' }
$hostArch = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
$ncnnArch = if ($hostArch -eq 'Arm64') { 'ARM64' } else { 'x64' }
Log "checking prerequisites (Windows $hostArch)"

function Find-App([string] $Name) {
    $cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*\WindowsApps\*' } | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    return $null
}

$git = Find-App 'git'
if ($git) { Ok "git ($git)" } else { Missing 'git'; Hint 'winget install --id Git.Git -e' }

# Git for Windows' bash, never WSL's C:\Windows\System32\bash.exe.
$gitBash = $null
if ($git) {
    $gitRoot = Split-Path -Parent (Split-Path -Parent $git)
    foreach ($candidate in (Join-Path $gitRoot 'bin\bash.exe'), (Join-Path $gitRoot 'usr\bin\bash.exe')) {
        if (Test-Path -LiteralPath $candidate) { $gitBash = $candidate; break }
    }
}
if ($gitBash) { Ok "Git Bash ($gitBash)" } else { Missing 'Git for Windows bash.exe (runs the model scripts)'; Hint 'winget install --id Git.Git -e' }

$cmake = Find-App 'cmake'
if ($cmake) {
    $cmakeVersion = [version] (((& $cmake --version) | Select-Object -First 1) -replace '^cmake version ([0-9.]+).*$', '$1')
    if ($cmakeVersion -ge [version] '3.21') { Ok "CMake $cmakeVersion" }
    else { Missing "CMake 3.21 or newer (found $cmakeVersion)"; Hint 'winget install --id Kitware.CMake -e' }
} else { Missing 'CMake 3.21 or newer'; Hint 'winget install --id Kitware.CMake -e' }

$generator = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vcComponent = if ($ncnnArch -eq 'ARM64') { 'Microsoft.VisualStudio.Component.VC.Tools.ARM64' } else { 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64' }
$vsVersion = $null
if (Test-Path -LiteralPath $vswhere) {
    $vsVersion = (& $vswhere -latest -products '*' -requires $vcComponent -property installationVersion) | Select-Object -First 1
}
if ($vsVersion) {
    $vsMajor = ([version] $vsVersion).Major
    if ($vsMajor -eq 17) {
        Ok "Visual Studio 2022 C++ tools ($vsVersion)"
    } elseif ($vsMajor -ge 18) {
        $generator = 'Visual Studio 18 2026'
        if ($cmake -and ((& $cmake --help) -join "`n") -match [regex]::Escape($generator)) {
            Ok "Visual Studio $vsVersion C++ tools (CMake generator '$generator')"
        } else {
            Missing "a CMake that knows the '$generator' generator (for Visual Studio $vsVersion)"
            Hint 'winget upgrade --id Kitware.CMake -e'
        }
    } else {
        Missing "Visual Studio 2022 or newer with C++ tools (found $vsVersion)"
    }
} else {
    Missing 'Visual Studio 2022 (or Build Tools) with the "Desktop development with C++" workload'
    Hint 'winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
}

$python = $null
$pythonArgs = @()
foreach ($candidate in 'python3', 'python', 'py') {
    $exe = Find-App $candidate
    if (-not $exe) { continue }
    $prefix = if ($candidate -eq 'py') { @('-3') } else { @() }
    $probe = & $exe @prefix -c 'import sys; print(sys.version_info[0] * 100 + sys.version_info[1]); print(sys.executable)' 2>$null
    if ($LASTEXITCODE -eq 0 -and $probe -and [int]$probe[0] -ge 309) {
        $python = $probe[1]
        break
    }
}
if ($python) { Ok "Python 3.9+ ($python)" }
else { Missing 'Python 3.9 or newer (converts the general model; lists crate licences when packaging)'; Hint 'winget install --id Python.Python.3.13 -e' }

$cargo = Find-App 'cargo'
$rustc = Find-App 'rustc'
if ($cargo -and $rustc) {
    $rustVersionText = ((& $rustc --version) -split ' ')[1]
    $rustTarget = ((& $rustc -vV) | Where-Object { $_ -like 'host: *' }) -replace '^host: ', ''
    if ([version] ($rustVersionText -replace '-.*$', '') -lt $Msrv) {
        Missing "Rust $Msrv or newer (found $rustVersionText)"; Hint 'rustup update stable'
    } elseif ($rustTarget -notlike '*-pc-windows-msvc') {
        Missing "the MSVC Rust toolchain (host is $rustTarget)"; Hint 'rustup default stable-msvc'
    } else { Ok "Rust $rustVersionText ($rustTarget)" }
} else {
    Missing "Rust $Msrv or newer (cargo, rustc)"; Hint 'winget install --id Rustlang.Rustup -e; then: rustup default stable-msvc'
}

$ffmpeg = Find-App 'ffmpeg'
$ffprobe = Find-App 'ffprobe'
if ($ffmpeg -and $ffprobe) {
    $ffmpegVersion = (((& $ffmpeg -hide_banner -version) | Select-Object -First 1) -split ' ')[2]
    # "8.1", "n8.1.3-...", "8.0-full_build-www.gyan.dev"; snapshots ("2026-12-01-git-...",
    # "N-12345-g...") are assumed new enough, as Kinolift itself does.
    $parts = @((($ffmpegVersion -replace '^n', '') -replace '[^0-9.].*$', '') -split '\.' | Where-Object { $_ })
    $tooOld = $false
    if ($parts.Count -ge 2) { $tooOld = [version] "$($parts[0]).$($parts[1])" -lt $FfmpegMin }
    elseif ($parts.Count -eq 1 -and $parts[0].Length -le 2) { $tooOld = [int] $parts[0] -lt $FfmpegMin.Major }
    if ($tooOld) { Missing "FFmpeg $FfmpegMin or newer (found $ffmpegVersion)"; Hint 'winget upgrade --id Gyan.FFmpeg -e' }
    else { Ok "FFmpeg $ffmpegVersion ($ffmpeg)" }
} else {
    Missing "FFmpeg $FfmpegMin or newer (ffmpeg and ffprobe on PATH; Kinolift runs them, and the tests need them)"
    Hint 'winget install --id Gyan.FFmpeg -e   (or pass --ffmpeg-dir DIR / set KINOLIFT_FFMPEG_DIR)'
}

if (Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\vulkan-1.dll')) { Ok 'Vulkan loader (vulkan-1.dll)' }
else { Optional 'Vulkan loader (vulkan-1.dll): comes with current AMD, Intel and NVIDIA drivers; without it the fast tier runs on the CPU only' }

if ($script:Failed -gt 0) { Die "$script:Failed prerequisite(s) missing; install them (hints above) and re-run tools/bootstrap.ps1" }
Log 'all prerequisites found'
if ($Check) { exit 0 }

Log "1/3 building ncnn (tools/ncnn/build.ps1 -Arch $ncnnArch)"
$buildArgs = @{ Arch = $ncnnArch }
if ($Jobs -gt 0) { $buildArgs.Jobs = $Jobs }
if ($generator) { $buildArgs.Generator = $generator }
& (Join-Path $RepoRoot 'tools\ncnn\build.ps1') @buildArgs | Out-Null

function Invoke-GitBash([string] $Script) {
    $env:PYTHON = $python.Replace('\', '/')
    & $gitBash (Join-Path $RepoRoot $Script).Replace('\', '/') | Out-Null
    if ($LASTEXITCODE -ne 0) { Die "$Script failed (exit $LASTEXITCODE)" }
}
Log '2/3 fetching the Real-ESRGAN ncnn models (tools/models/fetch-dev-ncnn.sh)'
Invoke-GitBash 'tools/models/fetch-dev-ncnn.sh'
Log '3/3 fetching and converting realesr-general-x4v3 (tools/models/fetch-general.sh)'
Invoke-GitBash 'tools/models/fetch-general.sh'

Write-Host ''
Write-Host 'Ready.' -ForegroundColor Green -NoNewline
Write-Host " Next, from ${RepoRoot}:"
Write-Host ''
Write-Host '  cargo test --workspace                        # unit and integration tests (GPU tests need a Vulkan driver)'
Write-Host '  cargo run -p kinolift-cli -- doctor           # what Kinolift finds on this machine'
Write-Host '  cargo run -p kinolift-cli -- models           # the models it can use'
Write-Host '  cargo run -p kinolift-cli -- run input.mp4 -o output.mkv'
Write-Host ''
Write-Host 'A debug build like these finds the models in third_party\ by itself. A release build is'
Write-Host 'much faster but, like an installed program, does not search the source tree, so give it the models:'
Write-Host ''
Write-Host '  cargo run --release -p kinolift-cli -- run input.mp4 -o output.mkv --models-dir third_party\models'
Write-Host ''
Write-Host 'Release archives: pwsh tools/build-release.ps1 -Target <triple>, then pwsh tools/package.ps1 -Target <triple>.'
