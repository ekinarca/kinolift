<#
.SYNOPSIS
    Smoke-test a kinolift Windows release zip the way a user runs it.

.DESCRIPTION
    The Windows counterpart of tools/smoke-test.sh. The zip is extracted into a new directory
    outside the repository and run from there with every variable that could point Kinolift at
    files outside the archive removed from the environment. It checks:
      1. the layout: kinolift.exe, the app-local Visual C++ runtime, models, licences, docs
      2. kinolift --version
      3. kinolift models --json: every model sidecar in the archive is found, from inside the
         archive, without problems
      4. kinolift doctor --json: runs, finds FFmpeg, lists the GPUs it sees
      5. real upscales on the CPU of a 12-frame lavfi clip (96x64) with realesr-animevideov3-x2,
         realesr-general-x4v3 at x4, and the default run (no -m, no --scale: the general model at
         twice the size); Kinolift verifies each output and ffprobe checks its size and frames
      6. the same x2 upscale on the GPU: -Gpu try (default) reports the result, require fails
         without a working GPU path, skip does not try. -VulkanDriver names a Vulkan driver DLL
         (e.g. Mesa's vulkan_lvp.dll on a machine without a GPU) for this step only.
      7. through a symbolic link to kinolift.exe in another directory, as people put kinolift on
         their PATH: steps 3 and 4 again, and the x2 upscale (on the GPU when step 6 got one). A
         DLL named vulkan-1.dll is planted in the link's directory and in the directory kinolift
         runs in (the -VulkanDriver DLL, else a copy of the archive's vcruntime140.dll), and
         doctor must not report it as its Vulkan library. Creating the link needs Developer Mode
         or an administrator: on GitHub's runners a failure fails the test, elsewhere the step is
         skipped with a warning.

    Needs ffmpeg and ffprobe 7.1 or newer, on PATH or in -FfmpegDir (passed to kinolift as
    --ffmpeg-dir). The zip's .sha256 file, when present next to it, is checked first. Nothing is
    deleted: the work directory is kept for inspection and its path is printed.

.EXAMPLE
    pwsh tools/smoke-test.ps1 target\dist\kinolift-0.1.0-x86_64-pc-windows-msvc.zip -ExpectVersion 0.1.0
#>
#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string] $Archive,
    [string] $WorkDir = '',
    [string] $ExpectVersion = '',
    [ValidateSet('try', 'require', 'skip')]
    [string] $Gpu = 'try',
    [string] $FfmpegDir = '',
    [string] $VulkanDriver = '',
    [switch] $AllowIncomplete
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
# Every native program's exit code is checked where it runs; PowerShell 7.3 and later must not
# turn a non-zero one into an error of its own: some are expected, and the others are reported
# with what failed.
$PSNativeCommandUseErrorActionPreference = $false
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding

function Log([string] $Message) { Write-Host "[smoke] $Message" }
function Warn([string] $Message) { Write-Warning "[smoke] $Message" }
function Die([string] $Message) { throw "[smoke] FAILED: $Message" }

if (-not $IsWindows) { Die 'tools/smoke-test.ps1 tests Windows archives on Windows; use tools/smoke-test.sh elsewhere' }
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not (Test-Path -LiteralPath $Archive -PathType Leaf)) { Die "no such archive: $Archive" }
$Archive = (Resolve-Path -LiteralPath $Archive).Path
if ($Archive -notlike '*.zip') { Die "$Archive is not a .zip" }
$ExpectVersion = $ExpectVersion.TrimStart('v')

if ($FfmpegDir) {
    $FfmpegDir = (Resolve-Path -LiteralPath $FfmpegDir).Path
    $Ffmpeg = Join-Path $FfmpegDir 'ffmpeg.exe'
    $Ffprobe = Join-Path $FfmpegDir 'ffprobe.exe'
} else {
    $Ffmpeg = (Get-Command ffmpeg -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    $Ffprobe = (Get-Command ffprobe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
}
if (-not $Ffmpeg -or -not (Test-Path -LiteralPath $Ffmpeg)) { Die 'ffmpeg not found (install FFmpeg 7.1+ or pass -FfmpegDir)' }
if (-not $Ffprobe -or -not (Test-Path -LiteralPath $Ffprobe)) { Die 'ffprobe not found (install FFmpeg 7.1+ or pass -FfmpegDir)' }
if ($VulkanDriver) {
    if (-not (Test-Path -LiteralPath $VulkanDriver -PathType Leaf)) { Die "-VulkanDriver $VulkanDriver does not exist" }
    $VulkanDriver = (Resolve-Path -LiteralPath $VulkanDriver).Path
}

if (Test-Path -LiteralPath "$Archive.sha256") {
    $want = ((Get-Content -LiteralPath "$Archive.sha256" -Raw).Trim() -split '\s+')[0].ToLowerInvariant()
    $got = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $want) { Die "SHA-256 of $Archive is $got, its .sha256 file says $want" }
    Log "checksum ok: $got"
}

# On GitHub's runners TEMP is an 8.3 path (C:\Users\RUNNER~1\...); RUNNER_TEMP is a long one.
$tempRoot = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
if (-not $WorkDir) { $WorkDir = Join-Path $tempRoot ('kinolift-smoke.' + [IO.Path]::GetRandomFileName()) }
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$WorkDir = (Resolve-Path -LiteralPath $WorkDir).Path
if (@(Get-ChildItem -LiteralPath $WorkDir -Force).Count -ne 0) { Die "the work directory $WorkDir is not empty" }
if (($WorkDir + '\').StartsWith($RepoRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    Die "the work directory must be outside the repository ($RepoRoot)"
}
Log "work directory: $WorkDir"

Add-Type -AssemblyName System.IO.Compression.FileSystem
$extract = Join-Path $WorkDir 'pkg'
[IO.Compression.ZipFile]::ExtractToDirectory($Archive, $extract)
$top = @(Get-ChildItem -LiteralPath $extract -Force)
if ($top.Count -ne 1 -or -not $top[0].PSIsContainer) { Die "the archive must hold exactly one top-level directory, found: $($top.Name -join ', ')" }
$Name = $top[0].Name
if ($Name -notmatch '^kinolift-[^-]+.*-pc-windows-msvc$') { Die "unexpected top-level directory name $Name" }
if ([IO.Path]::GetFileName($Archive) -ne "$Name.zip") { Die "archive name does not match its top-level directory $Name" }
$Pkg = $top[0].FullName
$Exe = Join-Path $Pkg 'kinolift.exe'

# ---------------------------------------------------------------------------------------------
# 1. Layout
# ---------------------------------------------------------------------------------------------
$required = @('kinolift.exe', 'BUILDINFO.txt', 'LICENSES\README.txt', 'LICENSES\kinolift\LICENSE-AGPL',
    'LICENSES\kinolift\LICENSE-APACHE', 'LICENSES\rust-crates.txt', 'LICENSES\ncnn\LICENSE.txt',
    'LICENSES\glslang\LICENSE.txt', 'LICENSES\models\Real-ESRGAN.LICENSE.txt',
    'LICENSES\models\Real-ESRGAN-ncnn-vulkan.LICENSE.txt', 'LICENSES\microsoft-vc-runtime.txt',
    'vcruntime140.dll', 'vcomp140.dll')
foreach ($f in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $Pkg $f) -PathType Leaf)) { Die "the archive has no $f" }
}
if (Test-Path -LiteralPath (Join-Path $Pkg 'INCOMPLETE.txt')) {
    if (-not $AllowIncomplete) { Die "the archive is marked INCOMPLETE: $((Get-Content -LiteralPath (Join-Path $Pkg 'INCOMPLETE.txt')) -join ' ')" }
    Warn 'the archive is marked INCOMPLETE (allowed by -AllowIncomplete)'
} else {
    foreach ($f in 'README.md', 'CHANGELOG.md') {
        if (-not (Test-Path -LiteralPath (Join-Path $Pkg $f) -PathType Leaf)) { Die "the archive has no $f" }
    }
}
$sidecars = @(Get-ChildItem -Path (Join-Path $Pkg 'models\*\*.json') -File | ForEach-Object { $_.FullName })
if ($sidecars.Count -eq 0) { Die 'the archive has no model sidecars under models\<bundle>\' }
Log "layout ok ($($sidecars.Count) models)"

# Run kinolift as a user would: from an unrelated directory, with nothing in the environment that
# points outside the archive. This script is its own process, so removing them here is enough.
foreach ($v in 'KINOLIFT_MODELS', 'KINOLIFT_DEV_MODELS', 'KINOLIFT_VULKAN_DRIVER', 'KINOLIFT_NCNN_DIR',
    'KINOLIFT_FFMPEG_DIR', 'VK_ICD_FILENAMES', 'VK_DRIVER_FILES', 'VK_ADD_DRIVER_FILES', 'VK_LAYER_PATH',
    'VK_ADD_LAYER_PATH', 'VK_INSTANCE_LAYERS', 'VK_LOADER_LAYERS_ENABLE', 'NCNN_VULKAN_DRIVER') {
    Remove-Item -LiteralPath "Env:$v" -ErrorAction SilentlyContinue
}
$env:NO_COLOR = '1'
$RunDir = Join-Path $WorkDir 'run'
New-Item -ItemType Directory -Path $RunDir | Out-Null
$KlArgs = if ($FfmpegDir) { @('--ffmpeg-dir', $FfmpegDir) } else { @() }

function Invoke-Kinolift {
    param([string[]] $Arguments, [string] $Stdout, [string] $Stderr)
    Push-Location -LiteralPath $RunDir
    try {
        & $Exe @KlArgs @Arguments > $Stdout 2> $Stderr
        return $LASTEXITCODE
    } finally { Pop-Location }
}

function Test-Inside([string] $Path) {
    $full = [IO.Path]::GetFullPath($Path)
    return $full.StartsWith($Pkg.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)
}

# ---------------------------------------------------------------------------------------------
# 2. Version
# ---------------------------------------------------------------------------------------------
# Run to its end before the first line is taken: a pipeline that Select-Object -First stops early
# leaves $LASTEXITCODE unset (under Set-StrictMode, an error) or as an earlier program left it.
Push-Location -LiteralPath $RunDir
try { $versionLines = @(& $Exe --version) } finally { Pop-Location }
if ($LASTEXITCODE -ne 0 -or $versionLines.Count -eq 0) { Die "kinolift --version failed (exit $LASTEXITCODE)" }
$version = "$($versionLines[0])".Trim()
$reported = $version -replace '^kinolift ', ''
if (-not $Name.StartsWith("kinolift-$reported-")) { Die "'$version' does not match the archive name $Name" }
if ($ExpectVersion -and $version -ne "kinolift $ExpectVersion") { Die "kinolift --version printed '$version', expected 'kinolift $ExpectVersion'" }
Log "version ok: $version"

# ---------------------------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------------------------
# Runs kinolift models --json (output named after $Label) and checks that every sidecar in the
# archive is found, from the archive; returns the names of the models found.
function Test-Models([string] $Label) {
    $code = Invoke-Kinolift @('models', '--json') (Join-Path $WorkDir "$Label.json") (Join-Path $WorkDir "$Label.log")
    if ($code -ne 0) { Die "${Label}: kinolift models --json failed (exit $code)" }
    $models = Get-Content -LiteralPath (Join-Path $WorkDir "$Label.json") -Raw | ConvertFrom-Json
    $errors = New-Object System.Collections.Generic.List[string]
    $dirs = @($models.dirs)
    $firstDir = if ($dirs.Count) { $dirs[0] } else { '' }
    if (-not $firstDir -or [IO.Path]::GetFullPath($firstDir).TrimEnd('\') -ne (Join-Path $Pkg 'models')) {
        $errors.Add("the first model directory searched is $firstDir, not the archive's models\")
    }
    $found = @{}
    foreach ($m in @($models.models)) { $found[[IO.Path]::GetFullPath($m.sidecar).ToLowerInvariant()] = $m.name }
    foreach ($s in $sidecars) {
        if (-not $found.ContainsKey($s.ToLowerInvariant())) { $errors.Add("packaged sidecar not found by kinolift: $s") }
    }
    foreach ($m in @($models.models)) {
        if (-not (Test-Inside $m.sidecar)) { $errors.Add("model $($m.name) was found outside the archive: $($m.sidecar)") }
    }
    foreach ($p in @($models.problems)) {
        if ($null -eq $p) { continue }
        if (Test-Inside "$($p.sidecar)") { $errors.Add("problem inside the archive: $($p | ConvertTo-Json -Compress)") }
        else { Warn "problem outside the archive (ignored): $($p | ConvertTo-Json -Compress)" }
    }
    if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Host "[smoke] $_" }; Die "${Label}: kinolift models --json is not right" }
    $names = @($models.models | ForEach-Object { $_.name } | Sort-Object)
    Log "${Label} ok: $($names -join ' ')"
    return $names
}
$modelNames = @(Test-Models 'models')

# ---------------------------------------------------------------------------------------------
# 4. Doctor
# ---------------------------------------------------------------------------------------------
# Runs kinolift doctor --json (output named after $Label), checks it and reports what it found;
# returns the parsed document.
function Test-Doctor([string] $Label) {
    $code = Invoke-Kinolift @('doctor', '--json') (Join-Path $WorkDir "$Label.json") (Join-Path $WorkDir "$Label.log")
    if ($code -ne 0) { Get-Content -LiteralPath (Join-Path $WorkDir "$Label.log") | Write-Host; Die "${Label}: kinolift doctor --json failed (exit $code)" }
    $doctor = Get-Content -LiteralPath (Join-Path $WorkDir "$Label.json") -Raw | ConvertFrom-Json
    if (-not $doctor.ffmpeg -or -not ($doctor.ffmpeg.version -is [string])) { Die "${Label}: doctor found no FFmpeg version" }
    $working = @($doctor.encoders | Where-Object { $_.works } | ForEach-Object { $_.name })
    if ($working -notcontains 'ffv1') { Die "${Label}: FFV1 does not work according to doctor: $($working -join ', ')" }
    $outside = @($doctor.models.found | Where-Object { -not (Test-Inside $_.sidecar) } | ForEach-Object { $_.sidecar })
    if ($outside.Count -gt 0) { Die "${Label}: doctor found models outside the archive: $($outside -join ', ')" }
    $gpus = @($doctor.hardware.gpus | ForEach-Object {
        $driver = if ($_.PSObject.Properties['vulkan'] -and $_.vulkan) { $_.vulkan.driver_name } else { 'no Vulkan' }
        "$($_.name) ($driver)"
    })
    Log "${Label} ok: FFmpeg $($doctor.ffmpeg.version) at $($doctor.ffmpeg.ffmpeg); encoders $($working -join ', ')"
    Log "Vulkan library: $(Get-VulkanLibrary $doctor)"
    Log "GPUs: $(if ($gpus.Count) { $gpus -join '; ' } else { 'none' })"
    return $doctor
}

# The path of the Vulkan library doctor reports it loaded (hardware.vulkan_library.path), or ''.
function Get-VulkanLibrary($Doctor) {
    $hw = $Doctor.hardware
    if (-not $hw.PSObject.Properties['vulkan_library'] -or -not $hw.vulkan_library) { return '' }
    return "$($hw.vulkan_library.path)"
}
$null = Test-Doctor 'doctor'

# ---------------------------------------------------------------------------------------------
# 5./6. Real upscales
# ---------------------------------------------------------------------------------------------
$clip = Join-Path $RunDir 'in.mkv'
& $Ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i 'testsrc2=size=96x64:rate=12' -frames:v 12 -pix_fmt yuv420p -c:v ffv1 $clip
if ($LASTEXITCODE -ne 0) { Die 'ffmpeg could not make the test clip' }

# Upscales the clip with $Model to $Scale times its size on $Device, asking for that size with
# --scale. $Model 'default' names neither a model nor a size, as a user who names nothing: the
# general model at twice the size, which $Scale must then be.
function Test-Upscale {
    param([string] $Label, [string] $Model, [int] $Scale, [string] $Device)
    $out = Join-Path $RunDir "out-$Label.mkv"
    $ndjson = Join-Path $WorkDir "run-$Label.ndjson"
    $log = Join-Path $WorkDir "run-$Label.log"
    $options = if ($Model -eq 'default') { @() } else { @('-m', $Model, '--scale', "$Scale") }
    $code = Invoke-Kinolift (@('run', $clip, '-o', $out) + $options + @('--device', $Device, '--codec', 'ffv1', '--json')) $ndjson $log
    if ($code -ne 0) {
        Log "${Label}: kinolift run failed (exit $code); last lines:"
        Get-Content -LiteralPath $ndjson, $log -Tail 5 -ErrorAction SilentlyContinue | Write-Host
        return $false
    }
    $events = @(Get-Content -LiteralPath $ndjson | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
    # Set-StrictMode makes an index past the end an error: count first.
    if ($events.Count -eq 0) { Log "${Label}: kinolift run wrote no events"; return $false }
    $last = $events[-1]
    if ($last.event -ne 'done' -or -not $last.verify.ok -or $last.frames -ne 12) {
        Log "${Label}: the job did not finish verified: $($last | ConvertTo-Json -Compress -Depth 6)"
        return $false
    }
    $plans = @($events | Where-Object { $_.event -eq 'plan' })
    $plan = if ($plans.Count) { $plans[0] } else { $null }
    if (-not $plan -or $plan.output_width -ne 96 * $Scale -or $plan.output_height -ne 64 * $Scale) {
        Log "${Label}: unexpected plan: $($plan | ConvertTo-Json -Compress)"
        return $false
    }
    $processor = "$($plan.processor)"
    $onDevice = if ($Device -eq 'cpu') { $processor.EndsWith(' on CPU') } else { $processor.Contains(' on Vulkan: ') }
    if (-not $onDevice) { Log "${Label}: ran as '$processor', not on the requested device $Device"; return $false }
    # \S* stands for the multiplication sign, which this file keeps out (it is ASCII).
    if ($Model -eq 'default' -and $processor -notmatch '^general \(realesr-general-x4v3, denoise 0\.5\) \S*4 resampled to \S*2 ') {
        Log "${Label}: the default ran as '$processor', not the general model at x2"
        return $false
    }
    $probe = @(& $Ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames -of csv=p=0 $out)
    if ($LASTEXITCODE -ne 0) { Log "${Label}: ffprobe cannot read $out (exit $LASTEXITCODE)"; return $false }
    $size = if ($probe.Count) { "$($probe[0])".Trim() } else { '' }
    if ($size -ne "$(96 * $Scale),$(64 * $Scale),12") { Log "${Label}: ffprobe says $size"; return $false }
    Log "$Label ok: $processor"
    return $true
}

if (-not (Test-Upscale 'cpu-x2' 'realesr-animevideov3-x2' 2 'cpu')) { Die 'CPU upscale with realesr-animevideov3-x2' }
if ($modelNames -contains 'realesr-general-x4v3') {
    if (-not (Test-Upscale 'cpu-general-x4' 'realesr-general-x4v3' 4 'cpu')) { Die 'CPU upscale with realesr-general-x4v3' }
    if (-not (Test-Upscale 'cpu-default' 'default' 2 'cpu')) { Die 'CPU upscale with the defaults (the general model at x2)' }
} else {
    Warn 'the archive has no realesr-general-x4v3; skipping its upscale'
}

if ($Gpu -ne 'skip') {
    if ($VulkanDriver) {
        $env:KINOLIFT_VULKAN_DRIVER = $VulkanDriver
        Log "GPU run with KINOLIFT_VULKAN_DRIVER=$VulkanDriver"
    }
    try { $gpuOk = Test-Upscale 'gpu-x2' 'realesr-animevideov3-x2' 2 'gpu' }
    finally { Remove-Item -LiteralPath Env:KINOLIFT_VULKAN_DRIVER -ErrorAction SilentlyContinue }
    if (-not $gpuOk) {
        if ($Gpu -eq 'require') { Die 'the GPU upscale failed and -Gpu require was given' }
        Warn "no working GPU path on this machine (the CPU path passed); see $(Join-Path $WorkDir 'run-gpu-x2.log')"
    }
} else {
    $gpuOk = $false
}

# ---------------------------------------------------------------------------------------------
# 7. Through a link
# ---------------------------------------------------------------------------------------------
# People put a link to kinolift.exe in a directory on their PATH. Started through such a link,
# from the same unrelated directory, kinolift must still take its models from the archive, and
# never load a vulkan-1.dll from the link's directory or the directory it runs in.
$LinkDir = Join-Path $WorkDir 'link'
New-Item -ItemType Directory -Path $LinkDir | Out-Null
$link = Join-Path $LinkDir 'kinolift.exe'
$linked = $false
try {
    New-Item -ItemType SymbolicLink -Path $link -Target (Join-Path $Pkg 'kinolift.exe') | Out-Null
    $linked = $true
} catch {
    if ($env:GITHUB_ACTIONS -eq 'true') { Die "cannot create a symbolic link on this runner: $($_.Exception.Message)" }
    Warn "cannot create a symbolic link here (it needs Developer Mode or an administrator), so the run through a link is skipped: $($_.Exception.Message)"
}
if ($linked) {
    $Exe = $link
    Log "through a link: $Exe -> $(Join-Path $Pkg 'kinolift.exe')"
    # A valid DLL under the loader's name, where a search that looks next to the link or in the
    # current directory would find it first.
    $plant = if ($VulkanDriver) { $VulkanDriver } else { Join-Path $Pkg 'vcruntime140.dll' }
    $planted = @((Join-Path $LinkDir 'vulkan-1.dll'), (Join-Path $RunDir 'vulkan-1.dll'))
    foreach ($p in $planted) { Copy-Item -LiteralPath $plant -Destination $p }
    Log "planted $plant as $($planted -join ' and ')"
    $null = Test-Models 'link-models'
    $linkDoctor = Test-Doctor 'link-doctor'
    $library = Get-VulkanLibrary $linkDoctor
    if ($library -and [IO.Path]::IsPathRooted($library)) {
        $full = [IO.Path]::GetFullPath($library)
        foreach ($p in $planted) {
            if ($full -ieq $p) { Die "through a link, doctor loaded the planted $p as its Vulkan library" }
        }
    } elseif ($library) {
        Warn "through a link, doctor reports its Vulkan library as '$library', not a full path; it cannot be told apart from the planted files"
    }
    $linkDevice = if ($gpuOk) { 'gpu' } else { 'cpu' }
    if ($linkDevice -eq 'gpu' -and $VulkanDriver) { $env:KINOLIFT_VULKAN_DRIVER = $VulkanDriver }
    try { $linkOk = Test-Upscale "link-$linkDevice-x2" 'realesr-animevideov3-x2' 2 $linkDevice }
    finally { Remove-Item -LiteralPath Env:KINOLIFT_VULKAN_DRIVER -ErrorAction SilentlyContinue }
    if (-not $linkOk) { Die "through a link: the $linkDevice upscale with realesr-animevideov3-x2" }
    Log 'through a link ok'
}

Log "PASSED: $Name (work directory $WorkDir)"
