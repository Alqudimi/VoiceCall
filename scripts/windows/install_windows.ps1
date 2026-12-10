# Iraqi Voice Studio — Windows installer (PowerShell)
# Usage:
#   irm https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/windows/install_windows.ps1 | iex
#   powershell -ExecutionPolicy Bypass -File scripts\windows\install_windows.ps1 [-SkipAssets] [-SkipVcForge] [-GpuVariant auto|cu118|cu126|cu128|none]
[CmdletBinding()]
param(
  [switch]$SkipAssets = $false,
  [switch]$SkipVcForge = $false,
  [string]$GpuVariant = "none"
)
$ErrorActionPreference = "Stop"

$ProjectRoot = $null
if ($PSScriptRoot) {
  $Cand = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
  if ((Test-Path (Join-Path $Cand "pyproject.toml")) -and (Test-Path (Join-Path $Cand "src\rvc_platform"))) {
    $ProjectRoot = $Cand
  }
}
if (-not $ProjectRoot -and (Test-Path "pyproject.toml") -and (Test-Path "src\rvc_platform")) {
  $ProjectRoot = (Get-Location).Path
}

function Log($msg)  { Write-Host "[install] $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "[ok] $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "[warn] $msg" -ForegroundColor Yellow }

# ---------------------------------------------------------------- system ----
Log "Windows $([System.Environment]::OSVersion.Version) | PS $($PSVersionTable.PSVersion) | arch $env:PROCESSOR_ARCHITECTURE"
$WinMajor = [System.Environment]::OSVersion.Version.Major
if ($WinMajor -lt 10) {
  Warn "Windows versions below 10 are not supported (detected $WinMajor)"
  exit 3
}
if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") { Warn "only x64 is tested" }

# ---------------------------------------------------------------- winget ----
function Ensure-Command($name, $wingetId, $hint) {
  if (Get-Command $name -ErrorAction SilentlyContinue) { Ok "$name present"; return $true }
  if (Get-Command winget -ErrorAction SilentlyContinue) {
    Log "installing $name via winget ($wingetId)"
    winget install --id $wingetId -e --accept-source-agreements --accept-package-agreements
    # refresh PATH for the current session
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    if (Get-Command $name -ErrorAction SilentlyContinue) { Ok "$name installed"; return $true }
  }
  Warn "$name missing — $hint"
  return $false
}

Ensure-Command "git"  "Git.Git"    "install Git for Windows from https://git-scm.com"
Ensure-Command "ffmpeg" "Gyan.FFmpeg" "install ffmpeg (needed for MP3/M4A uploads; WAV works without it)"
Ensure-Command "cloudflared" "Cloudflare.cloudflared" "optional — only needed for make tunnel"

if (-not $ProjectRoot) {
  $TargetDir = if ($env:VOICECALL_DIR) { $env:VOICECALL_DIR } else { Join-Path $HOME "iraqi-voice-platform" }
  $RepoUrl = if ($env:IRAQI_VOICE_REPO) { $env:IRAQI_VOICE_REPO } else { "https://github.com/Alqudimi/VoiceCall.git" }
  if ((Test-Path (Join-Path $TargetDir "pyproject.toml")) -and (Test-Path (Join-Path $TargetDir "src\rvc_platform"))) {
    $ProjectRoot = $TargetDir
  } else {
    Log "cloning $RepoUrl into $TargetDir"
    & git clone --depth 1 $RepoUrl $TargetDir
    $ProjectRoot = $TargetDir
  }
}
$env:RVC_PLATFORM_ROOT = $ProjectRoot

# ---------------------------------------------------------------- python ----
# uv manages Python 3.12 itself; a system python is NOT required.
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Log "installing uv (official astral installer)"
  $installPs1 = Invoke-WebRequest -UseBasicParsing "https://astral.sh/uv/install.ps1"
  & ([scriptblock]::Create($installPs1.Content))
  $uvDir = Join-Path $env:USERPROFILE ".local\bin"
  if (Test-Path $uvDir) { $env:Path = "$uvDir;$env:Path" }
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Warn "uv still unavailable — install from https://docs.astral.sh/uv/ then re-run"
  exit 2
}
Ok "uv $(uv --version)"
Log "ensuring Python 3.12 (uv-managed)"
uv python install 3.12

# ---------------------------------------------------------------- gpu -------
$HasGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  $smi = nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
  if ($smi) { $HasGpu = $true; Log "NVIDIA GPU: $($smi -join ' | ')" }
  # CUDA runtime version reported by the driver (matches the Ubuntu installer)
  $cudaLine = nvidia-smi 2>$null | Select-String -Pattern "CUDA Version:\s*([0-9]+\.[0-9]+)"
  if ($cudaLine) {
    $driverCuda = $cudaLine.Matches[0].Groups[1].Value
    Log "driver CUDA runtime: $driverCuda"
    if ($HasGpu -and ($GpuVariant -eq "none" -or $GpuVariant -eq "auto")) {
      # available variants for the locked torch 2.7.x: cu118 / cu126 / cu128
      # only (cu121/cu124 have no wheels for this version).
      $major = [int]($driverCuda.Split(".")[0])
      $minor = if ($driverCuda -match "\d+\.(\d+)") { [int]$Matches[1] } else { 0 }
      $detectedVariant = if ($major -ge 13 -or ($major -eq 12 -and $minor -ge 8)) {
        "cu128"
      } elseif ($major -eq 12 -and $minor -ge 2) {
        "cu126"
      } else {
        "cu118"
      }
      if ($GpuVariant -eq "auto") {
        $GpuVariant = $detectedVariant
        Log "auto-selected CUDA torch variant: $GpuVariant"
      } else {
        Log "suggested torch variant: $detectedVariant (make env-gpu CUDA=$detectedVariant)"
      }
    }
  }
}
if (-not $HasGpu) {
  Warn "no NVIDIA GPU detected — CPU mode: training VERY slow, realtime unusable"
} elseif ($GpuVariant -eq "none") {
  Log "GPU found; install CUDA torch with: make env-gpu CUDA=cu128"
  Log "(or re-run this script with -GpuVariant cu128)"
}

# ---------------------------------------------------------------- project ---
Push-Location $ProjectRoot
Log "syncing python environment (CPU wheels default)"
uv sync --all-groups
if ($HasGpu -and $GpuVariant -ne "none") {
  Log "installing CUDA torch variant: $GpuVariant"
  uv run rvc-platform env gpu $GpuVariant
  if ($LASTEXITCODE -eq 0) {
    # plain `uv run` re-syncs from the lockfile and would revert GPU wheels
    # back to CPU — keep them for the rest of this installer.
    $env:UV_NO_SYNC = "1"
  }
}

# ---------------------------------------------------------------- assets ----
if (-not $SkipAssets) {
  Log "downloading pretrained assets (~600 MB)"
  uv run rvc-platform download-models
} else {
  Log "skipping assets; run: uv run rvc-platform download-models"
}

# ---------------------------------------------------------------- verify ----
Log "verifying installation"
uv run rvc-platform install check
if (-not $SkipAssets) { uv run rvc-platform install doctor }

# ---------------------------------------------------------------- vcforge ---
if (-not $SkipVcForge -and $env:SKIP_VCFORGE -ne "1") {
  Log "provisioning VCClient Forge (install + model merge + server)"
  & (Join-Path $ProjectRoot "scripts\windows\setup_vcforge_windows.ps1") -ProjectRoot $ProjectRoot
} else {
  Log "skipping VCClient Forge setup (-SkipVcForge / SKIP_VCFORGE=1)"
}

Pop-Location
Ok "installation complete"
Write-Host ""
Write-Host "  start web interface:   uv run rvc-platform web     (or: make web)"
Write-Host "  open:                  http://127.0.0.1:8320"
Write-Host "  prepare dataset:       uv run rvc-platform prepare-dataset data\raw\my_voice iraqi_voice"
Write-Host "  train:                 uv run rvc-platform train start --dataset data\raw\my_voice --experiment iraqi_voice"
Write-Host "  tunnel:                uv run rvc-platform web --tunnel  (auth token auto-enables)"
