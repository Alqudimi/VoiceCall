# Iraqi Voice Studio — Windows full setup & launcher (equivalent to curl-bash start scripts)
# Usage (PowerShell one-liner):
#   irm https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/windows/start_windows.ps1 | iex
# Or local:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\start_windows.ps1 [-Tunnel]
[CmdletBinding()]
param(
  [switch]$Tunnel = $false,
  [switch]$SkipVcForge = $false
)
$ErrorActionPreference = "Stop"

function Say($msg) { Write-Host "`n[VoiceCall/Windows] $msg" -ForegroundColor Cyan }

if (-not $env:RVC_HF_REPO) { $env:RVC_HF_REPO = "eng7mi/Iraqi-v4" }
if (-not $env:RVC_HF_MODEL_FILE) { $env:RVC_HF_MODEL_FILE = "best/model.pth" }
if (-not $env:RVC_HF_INDEX_FILE) { $env:RVC_HF_INDEX_FILE = "best/index.index" }
if (-not $env:RVC_HF_LOCAL_NAME) { $env:RVC_HF_LOCAL_NAME = "iraqi_voice" }
if (-not $env:RVC_HF_AUTO_DOWNLOAD) { $env:RVC_HF_AUTO_DOWNLOAD = "true" }
if (-not $env:RVC_HF_AUTO_LOAD) { $env:RVC_HF_AUTO_LOAD = "true" }

if (-not $env:RVC_HF_TOKEN -and $env:HF_TOKEN) { $env:RVC_HF_TOKEN = $env:HF_TOKEN }

$RepoUrl = if ($env:IRAQI_VOICE_REPO) { $env:IRAQI_VOICE_REPO } else { "https://github.com/Alqudimi/VoiceCall.git" }
$ProjectDir = $null
if ($PSScriptRoot) {
  $Cand = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
  if ((Test-Path (Join-Path $Cand "pyproject.toml")) -and (Test-Path (Join-Path $Cand "src\rvc_platform"))) {
    $ProjectDir = $Cand
  }
}
if (-not $ProjectDir -and (Test-Path "pyproject.toml") -and (Test-Path "src\rvc_platform")) {
  $ProjectDir = (Get-Location).Path
}
if (-not $ProjectDir) {
  $ProjectDir = if ($env:VOICECALL_DIR) { $env:VOICECALL_DIR } else { Join-Path $HOME "iraqi-voice-platform" }
  if (-not ((Test-Path (Join-Path $ProjectDir "pyproject.toml")) -and (Test-Path (Join-Path $ProjectDir "src\rvc_platform")))) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
      if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Git.Git -e --accept-source-agreements --accept-package-agreements
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
      } else {
        throw "git is required to clone $RepoUrl"
      }
    }
    Say "Cloning $RepoUrl into $ProjectDir..."
    & git clone --depth 1 $RepoUrl $ProjectDir
  }
}

Set-Location $ProjectDir
$env:RVC_PLATFORM_ROOT = $ProjectDir

Say "1/3 — Installing VoiceCall core platform & GPU runtime..."
& (Join-Path $ProjectDir "scripts\windows\install_windows.ps1") -GpuVariant "auto" -SkipVcForge

$uvDir = Join-Path $env:USERPROFILE ".local\bin"
if (Test-Path $uvDir) { $env:Path = "$uvDir;$env:Path" }
$VenvPy = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (Test-Path $VenvPy) {
  $cudaVer = & $VenvPy -c "import torch; print(torch.version.cuda or '')" 2>$null
  if ($cudaVer) {
    $env:UV_NO_SYNC = "1"
    Say "CUDA torch ($cudaVer) active — keeping UV_NO_SYNC=1."
  }
}

if (-not $SkipVcForge -and $env:SKIP_VCFORGE -ne "1") {
  Say "2/3 — Installing VCClient Forge, merging model, and starting Forge server..."
  $VcArgs = @{ ProjectRoot = $ProjectDir }
  if ($env:RVC_HF_TOKEN) { $VcArgs["RequireModel"] = $true }
  & (Join-Path $ProjectDir "scripts\windows\setup_vcforge_windows.ps1") @VcArgs
}

$UseTunnel = $Tunnel -or ($env:RVC_TUNNEL -eq "1")
$WebHost = if ($env:RVC_HOST) { $env:RVC_HOST } else { if ($UseTunnel) { "0.0.0.0" } else { "127.0.0.1" } }
$WebPort = if ($env:RVC_SERVER_PORT) { $env:RVC_SERVER_PORT } else { "8320" }
$WebArgs = @("run", "--project", $ProjectDir, "rvc-platform", "web", "--host", $WebHost, "--port", $WebPort)

if ($UseTunnel) {
  if (-not $env:RVC_AUTH_TOKEN) {
    $env:RVC_AUTH_TOKEN = & $VenvPy -c "import secrets; print(secrets.token_urlsafe(48))"
  }
  $env:RVC_AUTH_ENABLED = "true"
  Write-Host "`n==================================================================" -ForegroundColor Yellow
  Write-Host "  Panel Auth Token: $($env:RVC_AUTH_TOKEN)" -ForegroundColor Yellow
  Write-Host "==================================================================`n" -ForegroundColor Yellow
  $WebArgs += "--tunnel"
}

Say "3/3 — Starting Iraqi Voice Studio Web Server (VCClient Forge active on port $($env:VC_FORGE_PORT))..."
& uv @WebArgs
