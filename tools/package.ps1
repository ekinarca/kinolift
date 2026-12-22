<#
.SYNOPSIS
    Package a release build of kinolift.exe as a self-contained zip (Windows).

.DESCRIPTION
    The Windows counterpart of tools/package.sh; see that script for the archive layout.

    Input: a release build of kinolift.exe for -Target (default:
    $env:CARGO_TARGET_DIR or target\<target>\release\kinolift.exe, as
    `pwsh tools/build-release.ps1 -Target <target>` builds it), the ncnn install made by
    tools/ncnn/build.ps1 (for its licence notices) and the model bundles listed in
    tools/package-models.txt.

    No folder of the build machine may be named in the archive. rustc writes source paths into the
    program, and tools/build-release.ps1 rewrites them (rustc --remap-path-prefix): the workspace to
    /kinolift, CARGO_TARGET_DIR to /target, CARGO_HOME to /cargo, the toolchain's rust-src folder
    to /rustc/<commit>. A plain `cargo build --release` leaves them in. Before the zip is written,
    tools/check-build-paths.py searches every staged file for this machine's folders (the
    workspace, USERPROFILE, CARGO_HOME, RUSTUP_HOME, the Rust sysroot, CARGO_TARGET_DIR, TEMP,
    RUNNER_TEMP), and kinolift.exe also for anyone's home folder (C:\Users\<name>\ and the Unix
    forms); any it finds are listed and fail the packaging.

    Output: <OutDir>\kinolift-<version>-<target>.zip and a .sha256 file next to it
    (default OutDir: <cargo target dir>\dist).

    Windows specifics: the Visual C++ runtime DLLs kinolift.exe needs (vcruntime140*.dll,
    msvcp140*.dll and vcomp140.dll for ncnn's OpenMP) are copied next to it from the Visual Studio
    installation's redistributable folders, so the archive runs on Windows installations without
    the Visual C++ Redistributable. Which DLLs are needed is read from the executable's import
    table with dumpbin, transitively; any import that is neither one of those runtime DLLs nor a
    Windows system DLL fails the packaging.

    Zip entries are sorted, use forward slashes and carry SOURCE_DATE_EPOCH (default: the HEAD
    commit time) as their time stamp. Nothing is ever deleted: the archive is staged in a new
    temporary directory, and an existing archive is replaced only with -Force.

.PARAMETER Target
    Rust target triple of the build.

.PARAMETER Binary
    Path of kinolift.exe (default: the cargo target directory's release build for -Target).

.PARAMETER OutDir
    Where to write the zip (default: <cargo target dir>\dist).

.PARAMETER ModelsRoot
    Directory holding the model bundles (default: third_party\models).

.PARAMETER NcnnDir
    ncnn install whose share\licenses to ship (default: the one the build linked, from the
    kinolift-ncnn-sys build output; else KINOLIFT_NCNN_DIR; else third_party\ncnn\*\<target>).

.PARAMETER AllowIncomplete
    Package what exists when README.md, CHANGELOG.md or a model bundle is missing, and mark the
    archive with INCOMPLETE.txt. For local experiments only; CI never passes it.

.PARAMETER Force
    Replace an existing archive.

.EXAMPLE
    pwsh tools/package.ps1 -Target x86_64-pc-windows-msvc
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('x86_64-pc-windows-msvc', 'aarch64-pc-windows-msvc')]
    [string] $Target,
    [string] $Binary = '',
    [string] $OutDir = '',
    [string] $ModelsRoot = '',
    [string] $NcnnDir = '',
    [switch] $AllowIncomplete,
    [switch] $Force
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false
$ProgressPreference = 'SilentlyContinue'

function Log([string] $Message) { Write-Host "[package] $Message" }
function Warn([string] $Message) { Write-Warning "[package] $Message" }
function Die([string] $Message) { throw "[package] error: $Message" }

if (-not $IsWindows) { Die 'tools/package.ps1 packages Windows builds on Windows; use tools/package.sh elsewhere' }

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Arch = if ($Target -like 'aarch64-*') { 'arm64' } else { 'x64' }
$Machine = if ($Arch -eq 'arm64') { 0xAA64 } else { 0x8664 }

$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot 'target' }
if (-not [IO.Path]::IsPathRooted($TargetDir)) { $TargetDir = Join-Path $RepoRoot $TargetDir }
if (-not $Binary) { $Binary = Join-Path $TargetDir "$Target\release\kinolift.exe" }
if (-not $OutDir) { $OutDir = Join-Path $TargetDir 'dist' }
if (-not $ModelsRoot) { $ModelsRoot = Join-Path $RepoRoot 'third_party\models' }
if (-not $NcnnDir -and $env:KINOLIFT_NCNN_DIR) { $NcnnDir = $env:KINOLIFT_NCNN_DIR }
if (-not (Test-Path -LiteralPath $Binary -PathType Leaf)) {
    Die "no kinolift.exe at $Binary; build it with: pwsh tools/build-release.ps1 -Target $Target"
}
$Binary = (Resolve-Path -LiteralPath $Binary).Path

function Invoke-Native {
    param([string] $Exe, [string[]] $Arguments)
    $output = & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Die "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
    return $output
}

function Get-PeMachine([string] $Path) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 0x40 -or $bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) { Die "$Path is not a PE file" }
    $pe = [BitConverter]::ToInt32($bytes, 0x3C)
    if ($bytes[$pe] -ne 0x50 -or $bytes[$pe + 1] -ne 0x45) { Die "$Path has no PE header" }
    return [BitConverter]::ToUInt16($bytes, $pe + 4)
}

if ((Get-PeMachine $Binary) -ne $Machine) { Die "$Binary is not a $Arch executable" }

$meta = (Invoke-Native 'cargo' @('metadata', '--no-deps', '--format-version', '1', '--manifest-path', (Join-Path $RepoRoot 'Cargo.toml'))) -join "`n" | ConvertFrom-Json
$Version = ($meta.packages | Where-Object { $_.name -eq 'kinolift-cli' } | Select-Object -First 1).version
if (-not $Version) { Die "could not read kinolift-cli's version with cargo metadata" }
$Name = "kinolift-$Version-$Target"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path
$Archive = Join-Path $OutDir "$Name.zip"
if ((Test-Path -LiteralPath $Archive) -and -not $Force) { Die "$Archive exists; pass -Force to replace it" }

$Missing = New-Object System.Collections.Generic.List[string]
function Add-Missing([string] $What) {
    if (-not $AllowIncomplete) { Die "$What (pass -AllowIncomplete to package anyway)" }
    Warn "INCOMPLETE: $What"
    $Missing.Add($What)
}

# On GitHub's runners TEMP is an 8.3 path (C:\Users\RUNNER~1\...); RUNNER_TEMP is a long one.
$tempRoot = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
$StageParent = Join-Path $tempRoot ('kinolift-package.' + [IO.Path]::GetRandomFileName())
$Stage = Join-Path $StageParent $Name
New-Item -ItemType Directory -Path (Join-Path $Stage 'LICENSES\kinolift') -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $Stage 'models') -Force | Out-Null
Log "staging $Name in $Stage"
Copy-Item -LiteralPath $Binary -Destination (Join-Path $Stage 'kinolift.exe')

# ---------------------------------------------------------------------------------------------
# Visual C++ runtime, app-local
# ---------------------------------------------------------------------------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { Die "vswhere.exe not found; install Visual Studio 2022 (or newer) with the C++ workload" }
$vs = (Invoke-Native $vswhere @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')) | Select-Object -First 1
if (-not $vs) { Die 'no Visual Studio installation with the C++ x64 tools found' }
$auxBuild = Join-Path $vs 'VC\Auxiliary\Build'
$toolsVersion = (Get-Content -LiteralPath (Join-Path $auxBuild 'Microsoft.VCToolsVersion.default.txt') | Select-Object -First 1).Trim()
$redistVersion = (Get-Content -LiteralPath (Join-Path $auxBuild 'Microsoft.VCRedistVersion.default.txt') | Select-Object -First 1).Trim()
$dumpbin = Join-Path $vs "VC\Tools\MSVC\$toolsVersion\bin\Hostx64\x64\dumpbin.exe"
if (-not (Test-Path -LiteralPath $dumpbin)) { Die "dumpbin.exe not found at $dumpbin" }
$redistRoot = Join-Path $vs "VC\Redist\MSVC\$redistVersion\$Arch"
$redistDirs = @(Get-ChildItem -LiteralPath $redistRoot -Directory | Where-Object { $_.Name -match '^Microsoft\.VC\d+\.(CRT|OpenMP)$' })
if ($redistDirs.Count -lt 2) { Die "no CRT and OpenMP redistributable folders in $redistRoot" }
$redist = @{}
foreach ($dir in $redistDirs) {
    foreach ($dll in (Get-ChildItem -LiteralPath $dir.FullName -Filter '*.dll' -File)) {
        $redist[$dll.Name.ToLowerInvariant()] = $dll.FullName
    }
}

function Get-PeImports([string] $Path) {
    $lines = Invoke-Native $dumpbin @('/NOLOGO', '/DEPENDENTS', $Path)
    return @($lines | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^[A-Za-z0-9_.\-]+\.dll$' })
}

$bundled = New-Object System.Collections.Generic.List[string]
$queue = New-Object System.Collections.Generic.Queue[string]
$queue.Enqueue((Join-Path $Stage 'kinolift.exe'))
while ($queue.Count -gt 0) {
    $image = $queue.Dequeue()
    foreach ($import in (Get-PeImports $image)) {
        $key = $import.ToLowerInvariant()
        if ($redist.ContainsKey($key)) {
            if (-not $bundled.Contains($key)) {
                $dest = Join-Path $Stage $key
                Copy-Item -LiteralPath $redist[$key] -Destination $dest
                $bundled.Add($key)
                $queue.Enqueue($dest)
            }
        } elseif ($key -like 'api-ms-win-*' -or $key -like 'ext-ms-*' -or (Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32\$key"))) {
            continue
        } else {
            Die "$(Split-Path -Leaf $image) imports $import, which is neither a Visual C++ runtime DLL nor a Windows system DLL"
        }
    }
}
if (-not $bundled.Contains('vcomp140.dll')) { Warn 'kinolift.exe does not import vcomp140.dll; was ncnn built without OpenMP?' }
Log "Visual C++ runtime $redistVersion bundled: $($bundled -join ', ')"

# ---------------------------------------------------------------------------------------------
# ncnn and glslang notices: the install the binary was linked against
# ---------------------------------------------------------------------------------------------
$ncnnRoot = ''
$ncnnLicenses = ''
if ($NcnnDir) {
    $ncnnRoot = $NcnnDir
    $ncnnLicenses = Join-Path $NcnnDir 'share\licenses'
} else {
    $buildRoot = Join-Path $TargetDir "$Target\release\build"
    $out = $null
    if (Test-Path -LiteralPath $buildRoot) {
        $out = Get-ChildItem -LiteralPath $buildRoot -Directory -Filter 'kinolift-ncnn-sys-*' |
            ForEach-Object { Join-Path $_.FullName 'output' } |
            Where-Object { Test-Path -LiteralPath $_ } |
            Sort-Object { (Get-Item -LiteralPath $_).LastWriteTimeUtc } -Descending |
            Select-Object -First 1
    }
    if ($out) {
        foreach ($line in Get-Content -LiteralPath $out) {
            if ($line -match '^cargo::?(metadata=)?root=(.+)$') { $ncnnRoot = $Matches[2] }
            if ($line -match '^cargo::?(metadata=)?licenses=(.+)$') { $ncnnLicenses = $Matches[2] }
        }
    }
    if (-not $ncnnLicenses) {
        $installs = @(Get-Item -Path (Join-Path $RepoRoot "third_party\ncnn\*\$Target") -ErrorAction SilentlyContinue |
            Where-Object { $_.PSIsContainer -and (Test-Path -LiteralPath (Join-Path $_.FullName 'share\licenses')) })
        if ($installs.Count -gt 1) { Die "several ncnn installs for $Target; pick one with -NcnnDir" }
        if ($installs.Count -eq 1) {
            $ncnnRoot = $installs[0].FullName
            $ncnnLicenses = Join-Path $ncnnRoot 'share\licenses'
        }
    }
}
if (-not $ncnnLicenses -or -not (Test-Path -LiteralPath (Join-Path $ncnnLicenses 'ncnn\LICENSE.txt'))) {
    Die 'no ncnn licence notices found (share\licenses of the ncnn install); re-run tools/ncnn/build.ps1 or pass -NcnnDir'
}
if (-not (Test-Path -LiteralPath (Join-Path $ncnnLicenses 'glslang'))) { Die "$ncnnLicenses has no glslang notices; re-run tools/ncnn/build.ps1" }
Copy-Item -LiteralPath (Join-Path $ncnnLicenses 'ncnn') -Destination (Join-Path $Stage 'LICENSES\ncnn') -Recurse
Copy-Item -LiteralPath (Join-Path $ncnnLicenses 'glslang') -Destination (Join-Path $Stage 'LICENSES\glslang') -Recurse
$ncnnStamp = if ($ncnnRoot) { Join-Path $ncnnRoot 'kinolift-ncnn-build.txt' } else { '' }
Log "ncnn notices from $ncnnLicenses"

# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
$modelLines = New-Object System.Collections.Generic.List[string]
$bundles = @(Get-Content -LiteralPath (Join-Path $RepoRoot 'tools\package-models.txt') |
    ForEach-Object { ($_ -replace '#.*$', '').Trim() } | Where-Object { $_ })
if ($bundles.Count -eq 0) { Die 'tools/package-models.txt lists no model bundle' }
foreach ($bundle in $bundles) {
    $src = Join-Path $ModelsRoot $bundle
    if (-not (Test-Path -LiteralPath $src -PathType Container)) {
        Add-Missing "model bundle $bundle is not installed at $src (run tools/bootstrap.ps1)"
        continue
    }
    $sidecars = @(Get-ChildItem -LiteralPath $src -Filter '*.json' -File | Sort-Object Name)
    if ($sidecars.Count -eq 0) { Die "$src has no model sidecars (*.json)" }
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($sidecar in $sidecars) {
        $spec = Get-Content -LiteralPath $sidecar.FullName -Raw | ConvertFrom-Json
        foreach ($key in 'param', 'bin') {
            $pin = $spec.PSObject.Properties["$($key)_sha256"]
            if (-not $pin -or -not $pin.Value) { Die "$($sidecar.Name): no $($key)_sha256 pin; release models must be pinned" }
            $file = Join-Path $src $spec.PSObject.Properties[$key].Value
            $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($hash -ne $pin.Value) { Die "${file}: SHA-256 $hash does not match the sidecar's $($pin.Value)" }
        }
        $names.Add($spec.name)
    }
    $destModels = Join-Path $Stage "models\$bundle"
    $destNotices = Join-Path $Stage "LICENSES\models\$bundle"
    New-Item -ItemType Directory -Force -Path $destModels, $destNotices | Out-Null
    $notices = 0
    foreach ($f in (Get-ChildItem -LiteralPath $src -File)) {
        if ($f.Name -match '\.(param|bin|json)$') {
            Copy-Item -LiteralPath $f.FullName -Destination $destModels
        } elseif ($f.Name -match '^(NOTICE|LICENSE|LICENCE)') {
            Copy-Item -LiteralPath $f.FullName -Destination $destModels
            Copy-Item -LiteralPath $f.FullName -Destination $destNotices
            $notices++
        }
    }
    if ($notices -eq 0) { Die "model bundle $bundle has no NOTICE or LICENSE file" }
    $modelLines.Add("  ${bundle}: $($names -join ',')")
    Log "models: $bundle ($($names -join ','))"
}
Copy-Item -LiteralPath (Join-Path $RepoRoot 'tools\licenses\Real-ESRGAN.LICENSE.txt') -Destination (Join-Path $Stage 'LICENSES\models')
Copy-Item -LiteralPath (Join-Path $RepoRoot 'tools\licenses\Real-ESRGAN-ncnn-vulkan.LICENSE.txt') -Destination (Join-Path $Stage 'LICENSES\models')
Copy-Item -LiteralPath (Join-Path $RepoRoot 'tools\licenses\microsoft-vc-runtime.txt') -Destination (Join-Path $Stage 'LICENSES')

# ---------------------------------------------------------------------------------------------
# Kinolift's own licences, the Rust crates' notices, docs
# ---------------------------------------------------------------------------------------------
foreach ($f in 'LICENSE-AGPL', 'LICENSE-APACHE') {
    $path = Join-Path $RepoRoot $f
    if (-not (Test-Path -LiteralPath $path)) { Die "$f is missing from the repository root" }
    Copy-Item -LiteralPath $path -Destination (Join-Path $Stage "LICENSES\kinolift\$f")
}

# Python 3.9+: python3, python, or the py launcher; the Microsoft Store stubs do not count.
$pyExe = ''
$pyPrefix = @()
foreach ($candidate in 'python3', 'python', 'py -3') {
    $parts = @($candidate -split ' ')
    $cmd = Get-Command $parts[0] -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $cmd -or $cmd.Source -like '*\WindowsApps\*') { continue }
    $prefix = @($parts | Select-Object -Skip 1)
    $probe = & $cmd.Source @prefix -c 'import sys; print(sys.version_info[0] * 100 + sys.version_info[1])' 2>$null
    if ($LASTEXITCODE -eq 0 -and $probe -and [int]($probe | Select-Object -First 1) -ge 309) {
        $pyExe = $cmd.Source
        $pyPrefix = $prefix
        break
    }
}
if (-not $pyExe) { Die 'Python 3.9 or newer is required (python, python3 or the py launcher)' }
$pyArgs = $pyPrefix + @('-I', (Join-Path $RepoRoot 'tools\third-party-licenses.py'), '--target', $Target, '--output', (Join-Path $Stage 'LICENSES\rust-crates.txt'))
& $pyExe @pyArgs
if ($LASTEXITCODE -ne 0) { Die 'could not write the Rust crate notices' }

foreach ($f in 'README.md', 'CHANGELOG.md') {
    $path = Join-Path $RepoRoot $f
    if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination (Join-Path $Stage $f) }
    else { Add-Missing "$f is missing from the repository root" }
}

$SourceUrl = if ($env:KINOLIFT_SOURCE_URL) { $env:KINOLIFT_SOURCE_URL } else { 'https://github.com/ekinarca/kinolift' }
$commit = 'unknown'
$epoch = $env:SOURCE_DATE_EPOCH
if (Get-Command git -ErrorAction SilentlyContinue) {
    $head = & git -C $RepoRoot rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $head) {
        $commit = $head.Trim()
        $dirty = & git -C $RepoRoot status --porcelain --untracked-files=no 2>$null
        if ($dirty) { $commit = "$commit-modified" }
        if (-not $epoch) { $epoch = "$(& git -C $RepoRoot log -1 --format=%ct)".Trim() }
    }
}
if (-not $epoch) { $epoch = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() }
$SourceDate = [DateTimeOffset]::FromUnixTimeSeconds([long] $epoch)
$utf8 = New-Object System.Text.UTF8Encoding($false)

$readme = @(
    'Licences of the files in this archive'
    '====================================='
    ''
    'kinolift.exe (the program)       GNU AGPL-3.0-only    kinolift/LICENSE-AGPL'
    "Kinolift's library crates in it  Apache-2.0           kinolift/LICENSE-APACHE"
    'Model sidecars (models/*/*.json) Apache-2.0           kinolift/LICENSE-APACHE'
    'Rust crates compiled into it     see the file         rust-crates.txt'
    'ncnn (Tencent), linked in        BSD-3-Clause         ncnn/LICENSE.txt (with its third-party notices)'
    "glslang (part of ncnn's build)   BSD-3-Clause, others glslang/LICENSE.txt, glslang/LICENSES/"
    'Visual C++ runtime DLLs          Microsoft terms      microsoft-vc-runtime.txt'
    'Real-ESRGAN model weights        BSD-3-Clause         models/Real-ESRGAN.LICENSE.txt'
    'Real-ESRGAN ncnn conversions     MIT                  models/Real-ESRGAN-ncnn-vulkan.LICENSE.txt'
    "Each model bundle's own notices                       models/<bundle>/"
    ''
    'Corresponding source code of this build (AGPL-3.0 section 6):'
    "  $SourceUrl at commit $commit"
    "  (release tags: $SourceUrl/releases/tag/v$Version)"
    ''
    'FFmpeg is not part of this archive; Kinolift runs the ffmpeg and ffprobe programs'
    'installed on the system, under their own licences.'
)
[IO.File]::WriteAllText((Join-Path $Stage 'LICENSES\README.txt'), (($readme -join "`n") + "`n"), $utf8)

$rustc = (& rustc -V 2>$null) ; if (-not $rustc) { $rustc = 'unknown' }
$cargoVersion = (& cargo -V 2>$null) ; if (-not $cargoVersion) { $cargoVersion = 'unknown' }
$info = New-Object System.Collections.Generic.List[string]
$info.Add("kinolift_version=$Version")
$info.Add("target=$Target")
$info.Add("source=$SourceUrl")
$info.Add("commit=$commit")
$info.Add("source_date=$($SourceDate.UtcDateTime.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'"))")
$info.Add("rustc=$rustc")
$info.Add("cargo=$cargoVersion")
$info.Add("vc_redist_version=$redistVersion")
$info.Add("vc_runtime_bundled=$($bundled -join ',')")
$info.Add('models:')
foreach ($line in $modelLines) { $info.Add($line) }
if ($ncnnStamp -and (Test-Path -LiteralPath $ncnnStamp)) {
    $info.Add('ncnn:')
    foreach ($line in Get-Content -LiteralPath $ncnnStamp) { $info.Add("  $line") }
}
[IO.File]::WriteAllText((Join-Path $Stage 'BUILDINFO.txt'), (($info -join "`n") + "`n"), $utf8)

if ($Missing.Count -gt 0) {
    $text = @('This archive is INCOMPLETE and must not be published. Missing:') + ($Missing | ForEach-Object { "- $_" })
    [IO.File]::WriteAllText((Join-Path $Stage 'INCOMPLETE.txt'), (($text -join "`n") + "`n"), $utf8)
}

# ---------------------------------------------------------------------------------------------
# No folder of this machine in the archive
# ---------------------------------------------------------------------------------------------
$checkArgs = $pyPrefix + @('-I', (Join-Path $RepoRoot 'tools\check-build-paths.py'), '--workspace', $RepoRoot,
    '--executable', (Join-Path $Stage 'kinolift.exe'), $Stage)
& $pyExe @checkArgs
if ($LASTEXITCODE -ne 0) {
    Die "the archive would name folders of this machine (listed above); build kinolift.exe with pwsh tools/build-release.ps1 -Target $Target, which remaps them"
}

# ---------------------------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------------------------
$hostArch = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($Arch -eq 'x64' -or $hostArch -eq 'Arm64') {
    # Run to its end before the first line is taken, so that its exit code is known.
    $got = @(& (Join-Path $Stage 'kinolift.exe') --version)
    if ($LASTEXITCODE -ne 0 -or $got.Count -eq 0) { Die 'the staged kinolift.exe does not run' }
    $got = $got[0]
    if ($got -ne "kinolift $Version") { Die "the staged kinolift.exe reports '$got', expected 'kinolift $Version'" }
    Log "self-check: $got"
} else {
    Log "self-check skipped: this machine cannot run $Target binaries"
}

# ---------------------------------------------------------------------------------------------
# Zip: sorted entries, forward slashes, fixed time stamps
# ---------------------------------------------------------------------------------------------
Add-Type -AssemblyName System.IO.Compression
$entries = [string[]] @(Get-ChildItem -LiteralPath $Stage -Recurse -File |
    ForEach-Object { [IO.Path]::GetRelativePath($StageParent, $_.FullName).Replace('\', '/') })
foreach ($rel in $entries) { if ($rel.StartsWith('../') -or -not $rel.StartsWith("$Name/")) { Die "unexpected staged path $rel" } }
[Array]::Sort($entries, [StringComparer]::Ordinal)
$partial = Join-Path $OutDir ".$Name.zip.partial.$PID"
$stream = [IO.File]::Open($partial, [IO.FileMode]::CreateNew)
try {
    $zip = New-Object System.IO.Compression.ZipArchive($stream, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($rel in $entries) {
            $entry = $zip.CreateEntry($rel, [IO.Compression.CompressionLevel]::Optimal)
            $entry.LastWriteTime = $SourceDate
            $in = [IO.File]::OpenRead((Join-Path $StageParent $rel))
            try {
                $out = $entry.Open()
                try { $in.CopyTo($out) } finally { $out.Dispose() }
            } finally { $in.Dispose() }
        }
    } finally { $zip.Dispose() }
} finally { $stream.Dispose() }
Move-Item -LiteralPath $partial -Destination $Archive -Force
$sum = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$Archive.sha256", "$sum  $Name.zip`n", $utf8)

Log "wrote $Archive ($((Get-Item -LiteralPath $Archive).Length) bytes)"
Log "sha256 $sum"
if ($Missing.Count -gt 0) { Warn 'the archive is INCOMPLETE (see INCOMPLETE.txt inside); do not publish it' }
Write-Output $Archive
