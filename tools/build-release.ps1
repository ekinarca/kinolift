<#
.SYNOPSIS
    Build kinolift.exe for a release archive (Windows), without the folders of this machine in it.

.DESCRIPTION
    The Windows counterpart of tools/build-release.sh, which says why this matters. Runs
    `cargo build --release --locked -p kinolift-cli --target <target>` in the repository;
    tools/package.ps1 then packages <cargo target dir>\<target>\release\kinolift.exe.

    The folders rustc writes into the program are rewritten (rustc --remap-path-prefix):
      the workspace                    -> /kinolift
      CARGO_TARGET_DIR, when set       -> /target
      CARGO_HOME (default ~\.cargo)    -> /cargo
      <sysroot>\lib\rustlib\src\rust   -> /rustc/<commit>, where the precompiled standard library
                                          already points (rustc --print sysroot, rustc -vV)
    each as named and, when it is a link, as the folder it leads to. The flags are added to those
    in RUSTFLAGS (or CARGO_ENCODED_RUSTFLAGS) and passed as CARGO_ENCODED_RUSTFLAGS, so folders
    with spaces work; the environment is put back afterwards.

    MSVC has no documented counterpart of -ffile-prefix-map (its /pathmap and /d1trimfile options
    are undocumented), so C and C++ are compiled as they are. In a release build the C++ in
    kinolift.exe (ncnn and Kinolift's shim) writes no source path into it, and tools/package.ps1
    checks that with tools/check-build-paths.py.

.PARAMETER Target
    Rust target triple to build for.

.PARAMETER CargoArgs
    More arguments for cargo build.

.EXAMPLE
    pwsh tools/build-release.ps1 -Target x86_64-pc-windows-msvc
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('x86_64-pc-windows-msvc', 'aarch64-pc-windows-msvc')]
    [string] $Target,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $CargoArgs = @()
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false

function Log([string] $Message) { Write-Host "[build-release] $Message" }
function Die([string] $Message) { throw "[build-release] error: $Message" }

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$rustc = if ($env:RUSTC) { $env:RUSTC } else { 'rustc' }
$separator = [string] [char] 0x1f
$flags = [System.Collections.Generic.List[string]]::new()
$remaps = [System.Collections.Generic.List[string]]::new()

# A folder as named, then the folder it leads to if it is a link: rustc may see either.
function Get-FolderVariant([string] $Folder) {
    $variants = [System.Collections.Generic.List[string]]::new()
    $variants.Add($Folder)
    try {
        $item = Get-Item -LiteralPath $Folder -Force -ErrorAction Stop
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            $resolved = $item.ResolveLinkTarget($true)
            if ($resolved -and $resolved.FullName -ne $Folder) { $variants.Add($resolved.FullName) }
        }
    } catch {
        Write-Verbose "$Folder is remapped as named: $($_.Exception.Message)"
    }
    return $variants
}

# rustc applies the last remapping that matches, so the more specific folders come later.
function Add-Remap([string] $Folder, [string] $To) {
    foreach ($variant in @(Get-FolderVariant $Folder)) {
        $flags.Add("--remap-path-prefix=$variant=$To")
        $remaps.Add("  $variant -> $To")
    }
}

$savedRustflags = $env:RUSTFLAGS
$savedEncoded = $env:CARGO_ENCODED_RUSTFLAGS
# Cargo and rustc pick the toolchain from the directory they run in.
Push-Location -LiteralPath $RepoRoot
try {
    # Each native program runs to its end before its output is filtered: a pipeline that
    # Select-Object -First stops early leaves $LASTEXITCODE unset (under Set-StrictMode, an
    # error) or as an earlier program left it.
    $sysrootLines = @(& $rustc --print sysroot)
    if ($LASTEXITCODE -ne 0 -or $sysrootLines.Count -eq 0) { Die "$rustc --print sysroot failed" }
    $sysroot = $sysrootLines[0]
    $versionLines = @(& $rustc -vV)
    if ($LASTEXITCODE -ne 0) { Die "$rustc -vV failed" }
    $commit = ($versionLines | Where-Object { $_ -like 'commit-hash: *' } | Select-Object -First 1) -replace '^commit-hash: ', ''
    $rustSrcTo = if ($commit -and $commit -ne 'unknown') { "/rustc/$commit" } else { '/rustc' }

    if ($savedEncoded) { $flags.AddRange([string[]] $savedEncoded.Split([char] 0x1f)) }
    elseif ($savedRustflags) { $flags.AddRange([string[]] @($savedRustflags.Split(' ') | Where-Object { $_ })) }

    Add-Remap $RepoRoot '/kinolift'
    if ($env:CARGO_TARGET_DIR) { Add-Remap ([IO.Path]::GetFullPath($env:CARGO_TARGET_DIR, $RepoRoot)) '/target' }
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
    Add-Remap ([IO.Path]::GetFullPath($cargoHome, $RepoRoot)) '/cargo'
    Add-Remap (Join-Path $sysroot 'lib\rustlib\src\rust') $rustSrcTo

    Log "building kinolift.exe for $Target, with these folders remapped:"
    $remaps | ForEach-Object { Write-Host $_ }
    $env:RUSTFLAGS = $null
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join $separator
    & cargo build --release --locked -p kinolift-cli --target $Target @CargoArgs
    if ($LASTEXITCODE -ne 0) { Die "cargo build failed (exit code $LASTEXITCODE)" }
} finally {
    $env:RUSTFLAGS = $savedRustflags
    $env:CARGO_ENCODED_RUSTFLAGS = $savedEncoded
    Pop-Location
}
