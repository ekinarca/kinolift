<#
.SYNOPSIS
    Build the pinned Tencent ncnn release, with Kinolift's patches, as a static library for
    kinolift-ncnn-sys (Windows, MSVC).

.DESCRIPTION
    Windows counterpart of tools/ncnn/build.sh, with the same pins, patches and output layout:

        third_party\ncnn\<tag>\<rust-target-triple>\{include,lib,share\licenses,kinolift-ncnn-build.txt}

    Differences from the Unix build, all forced by MSVC:
      * OpenMP comes from MSVC's own runtime (/openmp -> vcomp.lib -> VCOMP140.DLL, shipped with
        the Visual C++ redistributable) because ncnn's NCNN_SIMPLEOMP passes -fopenmp, which cl.exe
        does not accept.
      * The CRT is the dynamic release CRT (/MD), which is what rustc's *-pc-windows-msvc targets
        and the cc crate use by default. Building ncnn with /MT or /MDd would produce LNK2038
        runtime-library mismatches when kinolift links.

    Idempotent: the install is skipped when its stamp records the same configuration, and the
    source is fetched only when something has to be built. The checkout is accepted in exactly two
    states, the pinned commit or the pinned commit with every patch in tools\ncnn\patches applied
    (applied here when missing); anything else stops the build.

    Requirements: git, Visual Studio 2022 or newer (or its Build Tools) with the "Desktop
    development with C++" workload (plus "MSVC ARM64 build tools" for -Arch ARM64), and CMake
    3.21 or newer for Visual Studio 2022, 4.2 or newer for Visual Studio 2026. Run from any shell:
    the Visual Studio generator finds the compiler itself, and for other generators (Ninja) the
    script enters the Visual Studio developer environment for -Arch unless one is already active.

.PARAMETER Arch
    x64 (default) or ARM64.

.PARAMETER Force
    Rebuild even if the install stamp matches.

.PARAMETER Jobs
    Parallel build jobs (default: number of logical processors).

.PARAMETER Generator
    CMake generator. By default the newest Visual Studio with the C++ tools for -Arch is found
    with vswhere ("Visual Studio 17 2022" or "Visual Studio 18 2026"); for a newer Visual Studio
    the choice is left to CMake. $env:CMAKE_GENERATOR is honoured when this is not given.

.EXAMPLE
    pwsh tools/ncnn/build.ps1
    pwsh tools/ncnn/build.ps1 -Arch ARM64 -Force
    pwsh tools/ncnn/build.ps1 -Generator Ninja
#>
[CmdletBinding()]
param(
    [ValidateSet('x64', 'ARM64')]
    [string] $Arch = 'x64',
    [switch] $Force,
    [int] $Jobs = [Environment]::ProcessorCount,
    [string] $Generator = ''
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false

# Pins: keep in sync with tools/ncnn/build.sh and crates/kinolift-ncnn-sys/src/lib.rs.
#   git ls-remote https://github.com/Tencent/ncnn.git refs/tags/20261020
#     -> 7e36d25cb153092ba87a60530455c7376fedf452 (lightweight tag)
#   git ls-tree 7e36d25 glslang -> 780b6a209132dc74e99458f62ebe5fa7e57c41cf
$NcnnTag = '20261020'
$NcnnCommit = '7e36d25cb153092ba87a60530455c7376fedf452'
$GlslangCommit = '780b6a209132dc74e99458f62ebe5fa7e57c41cf'
$NcnnRepo = 'https://github.com/Tencent/ncnn.git'
# Bump when the CMake configuration below changes, so stale installs are rebuilt.
$ConfigRevision = '3'

function Log([string] $Message) { Write-Host "[ncnn-build] $Message" }
function Die([string] $Message) { throw "[ncnn-build] error: $Message" }

function Invoke-Checked {
    param([string] $Exe, [string[]] $Arguments, [string] $LogFile)
    if ($LogFile) {
        # Windows PowerShell 5.1 turns redirected native stderr lines (CMake warnings, git
        # progress) into error records, which 'Stop' would make fatal; success is judged by the
        # exit code instead.
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $Exe @Arguments *> $LogFile
        } finally {
            $ErrorActionPreference = $previousPreference
        }
    } else {
        & $Exe @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        if ($LogFile) { Get-Content $LogFile -Tail 40 | Write-Host }
        Die "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE$(if ($LogFile) { " (log: $LogFile)" })"
    }
}

function Git-Out([string] $Dir, [string[]] $Arguments) {
    $out = & git -C $Dir @Arguments
    if ($LASTEXITCODE -ne 0) { Die "git $($Arguments -join ' ') failed in $Dir" }
    return ($out | Out-String).Trim()
}

# Runs git and returns only whether it exited with 0 (for --quiet comparisons).
function Git-Succeeds([string] $Dir, [string[]] $Arguments) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & git -C $Dir @Arguments 2>&1 | Out-Null
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    return ($LASTEXITCODE -eq 0)
}

foreach ($tool in 'git', 'cmake') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Die "$tool is required but not on PATH" }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PatchDir = Join-Path $PSScriptRoot 'patches'
$NcnnRoot = Join-Path $RepoRoot "third_party\ncnn\$NcnnTag"
$SrcDir = Join-Path $NcnnRoot 'src'
$Triple = if ($Arch -eq 'ARM64') { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }
$InstallDir = Join-Path $NcnnRoot $Triple
$BuildDir = Join-Path $NcnnRoot "build\$Triple"
$StampPath = Join-Path $InstallDir 'kinolift-ncnn-build.txt'

# ---------------------------------------------------------------------------------------------
# Patches. tools\ncnn\patches\SHA256SUMS pins each one by SHA-256, one line per patch in the order
# they are applied, in sha256sum's format ("<sha256>  <file>"). It is the only list: build.sh and
# kinolift-ncnn-sys/build.rs read the same file, and build.rs refuses an install whose stamp
# records other patches. Every listed patch must exist with its pinned hash, and every patch in
# the directory must be listed. Each patch file explains what it changes and why.
# ---------------------------------------------------------------------------------------------
$PatchSums = Join-Path $PatchDir 'SHA256SUMS'
if (-not (Test-Path -LiteralPath $PatchSums -PathType Leaf)) {
    Die "missing tools\ncnn\patches\SHA256SUMS, the SHA-256 pins of the patches in the order they apply"
}
$Patches = @()
$lineNumber = 0
# ReadAllLines splits on CRLF, LF and CR and drops a UTF-8 byte order mark.
foreach ($line in [IO.File]::ReadAllLines($PatchSums)) {
    $lineNumber++
    if ($line -eq '') { continue }
    # Case-sensitive, and character lists rather than ranges, as in build.sh.
    if (-not ($line -cmatch '^([0123456789abcdef]{64}) [ *]([ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-]+\.patch)$')) {
        Die "tools\ncnn\patches\SHA256SUMS line $lineNumber is not '<sha256>  <name>.patch' (lowercase hex, two spaces): $line"
    }
    $name = $Matches[2]
    $sha256 = $Matches[1]
    if ($Patches | Where-Object { $_.Name -eq $name }) { Die "tools\ncnn\patches\SHA256SUMS lists $name twice" }
    $Patches += @{ Name = $name; Sha256 = $sha256 }
}
if ($Patches.Count -eq 0) { Die "tools\ncnn\patches\SHA256SUMS lists no patches" }

$PatchFiles = @()
foreach ($patch in $Patches) {
    $path = Join-Path $PatchDir $patch.Name
    if (-not (Test-Path -LiteralPath $path)) { Die "missing patch tools\ncnn\patches\$($patch.Name)" }
    $have = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
    if ($have -ne $patch.Sha256) {
        Die "tools\ncnn\patches\$($patch.Name) has SHA-256 $have, but tools\ncnn\patches\SHA256SUMS pins $($patch.Sha256). If the patch changed on purpose, update its line there (Get-FileHash -Algorithm SHA256 prints the hash; write it in lowercase). (A CRLF checkout also changes the hash: tools/ncnn/patches/.gitattributes keeps the files byte for byte.)"
    }
    $PatchFiles += $path
}
foreach ($file in Get-ChildItem -LiteralPath $PatchDir -Filter '*.patch') {
    if (-not ($Patches | Where-Object { $_.Name -eq $file.Name })) {
        Die "tools\ncnn\patches\$($file.Name) is not listed in tools\ncnn\patches\SHA256SUMS; add its line (its SHA-256 and name) where it applies in the series"
    }
}
$PatchFingerprint = ($Patches | ForEach-Object { $_.Sha256 }) -join ','

# ---------------------------------------------------------------------------------------------
# Generator. The Visual Studio version is never hard-coded: runner images and workstations move
# to new versions (windows-latest has only Visual Studio 2026 since mid 2026).
# ---------------------------------------------------------------------------------------------
$CmakeVersionLine = ((& cmake --version) | Select-Object -First 1)
if ($CmakeVersionLine -notmatch '(\d+)\.(\d+)\.(\d+)') { Die "cannot read the CMake version from '$CmakeVersionLine'" }
$CmakeVersion = [version]"$($Matches[1]).$($Matches[2]).$($Matches[3])"

$VcComponent = if ($Arch -eq 'ARM64') { 'Microsoft.VisualStudio.Component.VC.Tools.ARM64' } else { 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64' }

# The newest Visual Studio installation with the C++ tools for -Arch, or $null.
function Find-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { return $null }
    $common = @('-latest', '-products', '*', '-requires', $VcComponent)
    $path = (& $vswhere @common -property installationPath) | Select-Object -First 1
    $line = (& $vswhere @common -property catalog_productLineVersion) | Select-Object -First 1
    if (-not $path) { return $null }
    return @{ Path = "$path".Trim(); ProductLine = "$line".Trim() }
}

$VisualStudio = Find-VisualStudio
$GeneratorSource = 'parameter'
if (-not $Generator -and $env:CMAKE_GENERATOR) {
    $Generator = $env:CMAKE_GENERATOR
    $GeneratorSource = 'CMAKE_GENERATOR'
}
if (-not $Generator) {
    $GeneratorSource = 'vswhere'
    if (-not $VisualStudio) {
        Die "no Visual Studio 2022 or newer with $VcComponent was found. Install Visual Studio or its Build Tools with the 'Desktop development with C++' workload$(if ($Arch -eq 'ARM64') { " and 'MSVC ARM64 build tools'" }), or pass -Generator."
    }
    # vswhere's catalog_productLineVersion is the year up to Visual Studio 2022 ('2022') and the
    # major version from Visual Studio 2026 on ('18'), so each version is matched both ways.
    switch ($VisualStudio.ProductLine) {
        { $_ -in '2022', '17' } { $Generator = 'Visual Studio 17 2022' }
        { $_ -in '2026', '18' } { $Generator = 'Visual Studio 18 2026' }
        default {
            # A Visual Studio newer than this script: let CMake pick the newest one it knows.
            $Generator = ''
            $GeneratorSource = "CMake's default for Visual Studio $($VisualStudio.ProductLine)"
        }
    }
}
$IsVisualStudioGenerator = (-not $Generator) -or $Generator.StartsWith('Visual Studio')
if ($Generator -eq 'Visual Studio 18 2026' -and $CmakeVersion -lt [version]'4.2.0') {
    Die "the Visual Studio 2026 generator needs CMake 4.2 or newer; this is CMake $CmakeVersion. Install a newer CMake."
}
if ($Generator -eq 'Visual Studio 17 2022' -and $CmakeVersion -lt [version]'3.21.0') {
    Die "the Visual Studio 2022 generator needs CMake 3.21 or newer; this is CMake $CmakeVersion. Install a newer CMake."
}

# A build tree keeps the generator it was configured with; CMake refuses another one.
$CachePath = Join-Path $BuildDir 'CMakeCache.txt'
if (Test-Path -LiteralPath $CachePath) {
    $cachedLine = Select-String -LiteralPath $CachePath -Pattern '^CMAKE_GENERATOR:INTERNAL=(.*)$' | Select-Object -First 1
    if ($cachedLine) {
        $cached = $cachedLine.Matches[0].Groups[1].Value
        if (-not $Generator) {
            $Generator = $cached
            $IsVisualStudioGenerator = $Generator.StartsWith('Visual Studio')
            $GeneratorSource = 'existing build tree'
        } elseif ($cached -ne $Generator) {
            Die "$BuildDir was configured with the '$cached' generator, not '$Generator'. Move that directory aside (it is never deleted automatically), or pass -Generator '$cached'."
        }
    }
}
$GeneratorLabel = if ($Generator) { $Generator } else { 'CMake default' }

$Fingerprint = "tag=$NcnnTag commit=$NcnnCommit glslang=$GlslangCommit config=$ConfigRevision patches=$PatchFingerprint triple=$Triple crt=MD openmp=vcomp generator=$GeneratorLabel"

# Copy the notices of everything statically linked into an install (same layout as build.sh):
# ncnn BSD-3-Clause; glslang BSD-3-Clause, BSD-2-Clause, Apache-2.0, MIT-style and
# GPL-3.0-with-Bison-exception files. Binary distributions must carry them.
function Install-Licenses([string] $Dir) {
    $dest = Join-Path $Dir 'share\licenses'
    $glslangDest = Join-Path $dest 'glslang'
    New-Item -ItemType Directory -Force -Path (Join-Path $dest 'ncnn'), $glslangDest | Out-Null
    Copy-Item -LiteralPath (Join-Path $SrcDir 'LICENSE.txt') -Destination (Join-Path $dest 'ncnn\LICENSE.txt') -Force
    Copy-Item -LiteralPath (Join-Path $SrcDir 'glslang\LICENSE.txt') -Destination (Join-Path $glslangDest 'LICENSE.txt') -Force
    $licenses = Join-Path $SrcDir 'glslang\LICENSES'
    if (Test-Path $licenses) {
        $licensesDest = Join-Path $glslangDest 'LICENSES'
        New-Item -ItemType Directory -Force -Path $licensesDest | Out-Null
        Get-ChildItem -LiteralPath $licenses -Filter *.txt | Copy-Item -Destination $licensesDest -Force
    }
}

if (-not $Force -and (Test-Path $StampPath)) {
    $first = Get-Content $StampPath -TotalCount 1
    if ($first -eq "fingerprint=$Fingerprint") {
        # Copy the notices again when the source is at hand; without it, the install must have them.
        if (Test-Path (Join-Path $SrcDir 'LICENSE.txt')) {
            Install-Licenses $InstallDir
        } elseif (-not (Test-Path (Join-Path $InstallDir 'share\licenses\ncnn\LICENSE.txt'))) {
            Die "$InstallDir has no share\licenses and the source is not here to copy them from; re-run with -Force"
        }
        Log "up to date: $InstallDir"
        exit 0
    }
}

# Before any work: an interrupted install has to be looked at by a person.
if (Test-Path "$InstallDir.partial") {
    Die "$InstallDir.partial exists from an interrupted run. Move it aside and re-run."
}

New-Item -ItemType Directory -Force -Path $NcnnRoot | Out-Null

# ---------------------------------------------------------------------------------------------
# Source: shallow fetch of exactly the pinned commit into a temporary directory, verified,
# patched, then renamed into place. An existing checkout is re-verified rather than trusted.
# ---------------------------------------------------------------------------------------------

# The tree the checkout must have once patched: the pinned commit with every patch applied,
# computed in a scratch index so neither the working tree nor its index changes. $null if the
# patches do not apply.
function Get-PatchedTree([string] $Dir) {
    $scratch = Join-Path ([IO.Path]::GetTempPath()) ("kinolift-ncnn-patch-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $scratch | Out-Null
    $index = Join-Path $scratch 'index'
    $previousIndex = $env:GIT_INDEX_FILE
    $env:GIT_INDEX_FILE = $index
    try {
        if (-not (Git-Succeeds $Dir @('read-tree', $NcnnCommit))) { return $null }
        # One git apply call for the whole series: it applies all of it or nothing.
        if (-not (Git-Succeeds $Dir (@('apply', '--cached') + $PatchFiles))) { return $null }
        $tree = (& git -C $Dir write-tree | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) { return $null }
        return $tree
    } finally {
        if ($null -eq $previousIndex) { Remove-Item Env:GIT_INDEX_FILE -ErrorAction SilentlyContinue } else { $env:GIT_INDEX_FILE = $previousIndex }
        if (Test-Path -LiteralPath $index) { Remove-Item -LiteralPath $index }
        Remove-Item -LiteralPath $scratch -ErrorAction SilentlyContinue
    }
}

# 'pristine' (the pinned commit), 'patched' (the pinned commit with every patch applied) or
# 'other' (anything else: another commit, a moved submodule, untracked files, local edits).
function Get-SourceState([string] $Dir) {
    if (-not (Test-Path (Join-Path $Dir '.git'))) { return 'other' }
    if ((Git-Out $Dir @('rev-parse', 'HEAD')) -ne $NcnnCommit) { return 'other' }
    $gitlink = Git-Out $Dir @('ls-tree', 'HEAD', 'glslang')
    if ($gitlink -notmatch "^160000 commit $GlslangCommit\s") { return 'other' }
    if ((Git-Out (Join-Path $Dir 'glslang') @('rev-parse', 'HEAD')) -ne $GlslangCommit) { return 'other' }
    if ((Git-Out (Join-Path $Dir 'glslang') @('status', '--porcelain')) -ne '') { return 'other' }
    if ((Git-Out $Dir @('ls-files', '--others', '--exclude-standard')) -ne '') { return 'other' }
    if (Git-Succeeds $Dir @('diff', '--quiet', 'HEAD', '--')) { return 'pristine' }
    $tree = Get-PatchedTree $Dir
    if (-not $tree) { return 'other' }
    if (Git-Succeeds $Dir @('diff', '--quiet', $tree, '--')) { return 'patched' }
    return 'other'
}

function Add-Patches([string] $Dir) {
    Log "applying Kinolift's patches to $Dir"
    # One git apply call for the whole series: it applies all of it or nothing.
    Invoke-Checked git (@('-C', $Dir, 'apply') + $PatchFiles)
    if ((Get-SourceState $Dir) -ne 'patched') { Die "patching $Dir did not produce the expected tree" }
}

if (Test-Path $SrcDir) {
    switch (Get-SourceState $SrcDir) {
        'patched' { Log "source ok: $SrcDir @ $NcnnCommit with Kinolift's patches" }
        'pristine' { Add-Patches $SrcDir }
        default {
            Die "$SrcDir is neither ncnn $NcnnCommit (glslang $GlslangCommit) nor that commit with exactly the patches in tools\ncnn\patches. Move it aside (it is never deleted automatically) and re-run."
        }
    }
} else {
    $partial = "$SrcDir.partial.$PID"
    Log "fetching ncnn $NcnnTag ($NcnnCommit)"
    Invoke-Checked git @('init', '--quiet', $partial)
    # Byte-exact checkout: the patches and the tree comparison work on the committed bytes.
    Invoke-Checked git @('-C', $partial, 'config', 'core.autocrlf', 'false')
    Invoke-Checked git @('-C', $partial, 'remote', 'add', 'origin', $NcnnRepo)
    Invoke-Checked git @('-C', $partial, 'fetch', '--quiet', '--depth', '1', 'origin', $NcnnCommit)
    Invoke-Checked git @('-C', $partial, '-c', 'advice.detachedHead=false', 'checkout', '--quiet', 'FETCH_HEAD')
    Invoke-Checked git @('-C', $partial, '-c', 'core.autocrlf=false', 'submodule', 'update', '--init', '--depth', '1', '--quiet', 'glslang')
    if ((Get-SourceState $partial) -ne 'pristine') { Die "fetched checkout in $partial does not match the pins" }
    Add-Patches $partial
    Rename-Item -Path $partial -NewName (Split-Path $SrcDir -Leaf)
    Log "source verified and patched: $NcnnCommit (glslang $GlslangCommit)"
}

# ---------------------------------------------------------------------------------------------
# Compiler environment for generators other than Visual Studio (Ninja, NMake): they use whatever
# cl.exe is on PATH, so the developer environment must target -Arch.
# ---------------------------------------------------------------------------------------------
$VsTargetArch = if ($Arch -eq 'ARM64') { 'arm64' } else { 'x64' }
if (-not $IsVisualStudioGenerator) {
    if ($env:VSCMD_ARG_TGT_ARCH) {
        if ($env:VSCMD_ARG_TGT_ARCH -ne $VsTargetArch) {
            Die "this developer shell targets $($env:VSCMD_ARG_TGT_ARCH), not $VsTargetArch. Open a developer shell for $VsTargetArch, or run build.ps1 from a plain shell and it enters one itself."
        }
    } else {
        if (-not $VisualStudio) { Die "the $Generator generator needs the Visual Studio C++ tools for $Arch, and none were found" }
        $devShell = Join-Path $VisualStudio.Path 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
        if (-not (Test-Path -LiteralPath $devShell)) { Die "$devShell is missing; open a developer shell for $VsTargetArch and re-run" }
        $hostArch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'amd64' }
        $devCmdArch = if ($Arch -eq 'ARM64') { 'arm64' } else { 'amd64' }
        Import-Module $devShell
        Log "entering the Visual Studio developer environment ($($VisualStudio.Path), $devCmdArch on $hostArch)"
        Enter-VsDevShell -VsInstallPath $VisualStudio.Path -SkipAutomaticLocation -DevCmdArguments "-arch=$devCmdArch -host_arch=$hostArch -no_logo" | Out-Null
    }
}

# ---------------------------------------------------------------------------------------------
# Configure, build, install into <triple>.partial, then swap in.
# ---------------------------------------------------------------------------------------------
$cmakeArgs = @('-S', $SrcDir, '-B', $BuildDir)
if ($Generator) { $cmakeArgs += @('-G', $Generator) }
if ($IsVisualStudioGenerator) {
    # A platform (-A) exists only for Visual Studio generators; CMake rejects it for any other.
    $cmakeArgs += @('-A', $Arch)
} else {
    $cmakeArgs += @('-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl')
}
$cmakeArgs += @(
    "-DNCNN_VERSION=$NcnnTag",
    '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL',
    '-DNCNN_BUILD_WITH_STATIC_CRT=OFF',
    '-DNCNN_SHARED_LIB=OFF',
    '-DNCNN_VULKAN=ON',
    '-DNCNN_SIMPLEVK=ON',
    '-DNCNN_SYSTEM_GLSLANG=OFF',
    '-DNCNN_OPENMP=ON',
    '-DNCNN_SIMPLEOMP=OFF',
    '-DNCNN_THREADS=ON',
    '-DNCNN_C_API=ON',
    '-DNCNN_STDIO=ON',
    '-DNCNN_STRING=ON',
    '-DNCNN_VALIDATION=ON',
    '-DNCNN_RUNTIME_CPU=ON',
    '-DNCNN_INSTALL_SDK=ON',
    '-DNCNN_BUILD_TOOLS=OFF',
    '-DNCNN_BUILD_EXAMPLES=OFF',
    '-DNCNN_BUILD_BENCHMARK=OFF',
    '-DNCNN_BUILD_TESTS=OFF',
    '-DNCNN_PYTHON=OFF',
    '-DNCNN_ENABLE_LTO=OFF',
    "-DCMAKE_INSTALL_PREFIX=$InstallDir.partial",
    '-DCMAKE_INSTALL_LIBDIR=lib'
)

Log "configuring $Triple with the $GeneratorLabel generator (chosen by $GeneratorSource; CMake $CmakeVersion)"
Invoke-Checked cmake $cmakeArgs (Join-Path $NcnnRoot "build-$Triple.configure.log")

# The compiler CMake found must target -Arch (a developer shell for the wrong architecture would
# otherwise install x64 libraries under the ARM64 triple, or the other way round).
$compilerFile = Get-ChildItem -LiteralPath (Join-Path $BuildDir 'CMakeFiles') -Directory |
    ForEach-Object { Join-Path $_.FullName 'CMakeCXXCompiler.cmake' } |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($compilerFile) {
    $archLine = Select-String -LiteralPath $compilerFile -Pattern 'set\(CMAKE_CXX_COMPILER_ARCHITECTURE_ID "?([A-Za-z0-9_]+)"?\)' | Select-Object -First 1
    if ($archLine) {
        $compilerArch = $archLine.Matches[0].Groups[1].Value
        if ($compilerArch -ne $Arch) { Die "the C++ compiler CMake found targets $compilerArch, not $Arch; nothing was installed" }
    }
}

Log "building $Triple with $Jobs jobs"
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', "$Jobs") (Join-Path $NcnnRoot "build-$Triple.log")
Invoke-Checked cmake @('--install', $BuildDir, '--config', 'Release') (Join-Path $NcnnRoot "install-$Triple.log")

$libDir = Join-Path "$InstallDir.partial" 'lib'
foreach ($required in 'ncnn.lib', 'glslang.lib') {
    if (-not (Test-Path (Join-Path $libDir $required))) { Die "install lacks lib\$required" }
}
$platformH = Join-Path "$InstallDir.partial" 'include\ncnn\platform.h'
$platform = Get-Content $platformH -Raw
foreach ($define in 'NCNN_VULKAN 1', 'NCNN_SIMPLEVK 1', 'NCNN_C_API 1', 'NCNN_STDIO 1', 'NCNN_STRING 1', 'KINOLIFT_NCNN_PATCH_0004 1') {
    if ($platform -notmatch "#define $define") { Die "platform.h lacks '#define $define'" }
}
if ($platform -notmatch "NCNN_VERSION_STRING `"1\.0\.$NcnnTag`"") { Die "platform.h does not carry version 1.0.$NcnnTag" }

Install-Licenses "$InstallDir.partial"

$libs = (Get-ChildItem $libDir -Filter *.lib | Sort-Object Name | ForEach-Object { $_.Name }) -join ' '
@(
    "fingerprint=$Fingerprint",
    "libs=$libs",
    "date=$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))",
    "cmake=$CmakeVersionLine",
    "generator=$GeneratorLabel",
    "visual_studio=$(if ($VisualStudio) { "$($VisualStudio.ProductLine) $($VisualStudio.Path)" } else { 'not found by vswhere' })"
) | Set-Content -Path (Join-Path "$InstallDir.partial" 'kinolift-ncnn-build.txt') -Encoding utf8

# Swap in, keeping the previous install as <triple>.previous; an older .previous is renamed with a
# timestamp (same policy as build.sh: installs are never deleted automatically).
if (Test-Path $InstallDir) {
    if (Test-Path "$InstallDir.previous") {
        $stamp = (Get-Date).ToString('yyyyMMddHHmmss')
        Rename-Item -Path "$InstallDir.previous" -NewName "$Triple.previous.$stamp"
    }
    Rename-Item -Path $InstallDir -NewName "$Triple.previous"
}
Rename-Item -Path "$InstallDir.partial" -NewName $Triple
Log "installed: $InstallDir"
Log "kinolift-ncnn-sys finds it automatically; or set KINOLIFT_NCNN_DIR=$InstallDir"
