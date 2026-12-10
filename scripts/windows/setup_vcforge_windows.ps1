# Iraqi Voice Studio — Windows VCClient Forge full setup script
# Usage: powershell -ExecutionPolicy Bypass -File scripts\windows\setup_vcforge_windows.ps1 [-RequireModel] [-NoStart] [-NoVerify]
[CmdletBinding()]
param(
  [string]$ProjectRoot = "",
  [switch]$RequireModel = $false,
  [switch]$NoStart = $false,
  [switch]$NoVerify = $false
)
$ErrorActionPreference = "Stop"

if (-not $ProjectRoot) {
  if ($PSScriptRoot) {
    $ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
  } elseif (Test-Path "pyproject.toml") {
    $ProjectRoot = (Get-Location).Path
  } else {
    throw "ProjectRoot not found. Run from the iraqi-voice-platform repository root."
  }
}

$env:RVC_PLATFORM_ROOT = $ProjectRoot
if (-not $env:VC_FORGE_HOST) { $env:VC_FORGE_HOST = "127.0.0.1" }
if (-not $env:VC_FORGE_PORT) { $env:VC_FORGE_PORT = "18888" }
if (-not $env:VC_FORGE_EXTRA) { $env:VC_FORGE_EXTRA = "standard" }

if (-not $env:RVC_HF_TOKEN) {
  if ($env:HF_TOKEN) { $env:RVC_HF_TOKEN = $env:HF_TOKEN }
  elseif ($env:HUGGINGFACE_TOKEN) { $env:RVC_HF_TOKEN = $env:HUGGINGFACE_TOKEN }
}

$uvDir = Join-Path $env:USERPROFILE ".local\bin"
if (Test-Path $uvDir) { $env:Path = "$uvDir;$env:Path" }

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  throw "git is required to install VCClient Forge on Windows."
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  throw "uv is required to install VCClient Forge on Windows."
}

$Provisioner = Join-Path $ProjectRoot "scripts\vcforge\provision_vcforge.py"
if (-not (Test-Path $Provisioner)) {
  throw "Missing provision_vcforge.py at $Provisioner"
}

$ProvArgs = @($Provisioner, "--project-root", $ProjectRoot)
if ($RequireModel) { $ProvArgs += "--require-model" }
if ($NoStart) { $ProvArgs += "--no-start" }
if ($NoVerify) { $ProvArgs += "--no-verify" }

$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Write-Host "[vcforge-win] Configuring VCClient Forge ($($env:VC_FORGE_HOST):$($env:VC_FORGE_PORT), extra=$($env:VC_FORGE_EXTRA))..." -ForegroundColor Cyan
if (Test-Path $VenvPy) {
  & $VenvPy @ProvArgs
} else {
  & uv run --project $ProjectRoot --no-sync python @ProvArgs
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[vcforge-win] VCClient Forge is ready." -ForegroundColor Green
