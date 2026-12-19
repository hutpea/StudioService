# Build everything git does not carry: Python environments, upstream code, model weights, the local API key.
#   .\setup.ps1                        # everything (tens of GB of downloads); safe to run again, finished parts are kept
#   .\setup.ps1 -Groups image,voice    # only these weights: image, mesh, mesh21, voice, sfx
#   .\setup.ps1 -SkipModels            # environments and upstream code only
# Needs Windows, an NVIDIA GPU, git and uv (https://docs.astral.sh/uv/).
param([string[]]$Groups = @("image", "mesh", "voice", "sfx"), [switch]$SkipModels)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string]$Exe, [string[]]$Arguments) {
    Write-Host "> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

foreach ($tool in "git", "uv") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not installed or not on PATH" }
}

# 1. Upstream code, at the commits Studio was built with
$vendor = @(
    @("Hunyuan3D-2",   "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",   "f8db63096c8282cb27354314d896feba5ba6ff8a"),
    @("Hunyuan3D-2.1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git", "82920d643c0dc2f7bfd7255f45f62d386edfe60c"),
    @("MOSS-TTS",      "https://github.com/OpenMOSS/MOSS-TTS.git",             "6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0")
)
foreach ($v in $vendor) {
    $dir = "vendor/$($v[0])"
    if (-not (Test-Path "$dir/.git")) { Invoke-Step git @("clone", "--no-checkout", $v[1], $dir) }
    Invoke-Step git @("-C", $dir, "checkout", "--detach", $v[2])
}

# 2. One Python environment per group of backends
$cu128 = @("--index-strategy", "unsafe-best-match", "--extra-index-url", "https://download.pytorch.org/whl/cu128")
$cu124 = @("--index-strategy", "unsafe-best-match", "--extra-index-url", "https://download.pytorch.org/whl/cu124")
$envs = @(
    @{ Name = "gateway"; Python = "3.12"; Index = @() },
    @{ Name = "image";   Python = "3.11"; Index = $cu128 },
    @{ Name = "mesh";    Python = "3.11"; Index = $cu124 },
    @{ Name = "audio";   Python = "3.12"; Index = $cu128 }
)
foreach ($e in $envs) {
    $python = "envs/$($e.Name)/Scripts/python.exe"
    if (-not (Test-Path $python)) { Invoke-Step uv @("venv", "envs/$($e.Name)", "--python", $e.Python) }
    Invoke-Step uv (@("pip", "install", "--python", $python) + $e.Index + @("-r", "requirements-$($e.Name).txt"))
}
Invoke-Step uv @("pip", "install", "--python", "envs/audio/Scripts/python.exe", "--no-deps", "-e", "vendor/MOSS-TTS/moss_soundeffect_v2")

# 3. API key for calls from other machines, in the file git ignores
if (-not (Test-Path "studio.local.toml")) {
    $key = & envs/gateway/Scripts/python.exe -c "import secrets; print(secrets.token_urlsafe(24))"
    Set-Content studio.local.toml -Encoding ascii -Value "[server]", "api_key = `"$key`""
    Write-Host "wrote a new API key to studio.local.toml"
}

# 4. Weights from Hugging Face, then the fp8 copy the image backend loads
if (-not $SkipModels) {
    Invoke-Step "envs/image/Scripts/python.exe" (@("tools/download_models.py") + $Groups)
    if (($Groups -contains "image") -and -not (Test-Path "models/klein-4b-fp8/*.json")) {
        Invoke-Step "envs/image/Scripts/python.exe" @("tools/prepare_weights.py")
    }
}
Write-Host "Ready: .\start.ps1"
