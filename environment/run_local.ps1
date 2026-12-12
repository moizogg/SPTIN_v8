param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

$ErrorActionPreference = 'Stop'
$MambaRoot = if ($env:SPTIN_MAMBA_ROOT) { $env:SPTIN_MAMBA_ROOT } else { Join-Path $env:LOCALAPPDATA "sptinvisualizer_v8\micromamba" }
$Micromamba = Join-Path $MambaRoot "micromamba.exe"
$EnvPrefix = Join-Path $MambaRoot "envs\env-geo-pdal"

if (-not (Test-Path $Micromamba)) {
    throw "micromamba.exe not found at $Micromamba"
}
if (-not (Test-Path $EnvPrefix)) {
    throw "env-geo-pdal not found at $EnvPrefix"
}

$env:MAMBA_ROOT_PREFIX = $MambaRoot
$env:MPLBACKEND = "Agg"
$env:PYTHONNOUSERSITE = "1"

if (-not $CommandArgs -or $CommandArgs.Count -eq 0) {
    $CommandArgs = @("python", "--version")
}

& $Micromamba run -p $EnvPrefix @CommandArgs
exit $LASTEXITCODE
