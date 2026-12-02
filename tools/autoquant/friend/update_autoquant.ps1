# update_autoquant.ps1 - gets (or updates) the Veltra repo with the autoquant tool and runs its self-test.
# Safe by design: it never forces, never discards local changes, never runs anything from the download except the tool's own offline self-test.
#   powershell -ExecutionPolicy Bypass -File update_autoquant.ps1 [-Dir C:\src\veltra-public] [-Branch autoquant]
param(
    [string]$Dir = "$HOME\veltra-public",
    [string]$Branch = "autoquant",          # switch to "main" once the pull request is merged
    [string]$Repo = "https://github.com/MrRetslav/veltra-public.git"
)
$ErrorActionPreference = "Stop"
function Need($cmd) { if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd is not installed or not on PATH" } }
Need git; Need python

if (-not (Test-Path "$Dir\.git")) {
    Write-Host "Cloning $Repo into $Dir"
    git clone --branch $Branch $Repo $Dir
} else {
    Set-Location $Dir
    if (git status --porcelain) { throw "You have local changes in $Dir. Commit or stash them yourself first; this script will not touch them." }
    git fetch origin
    git checkout $Branch
    git pull --ff-only origin $Branch
}
Set-Location $Dir
Write-Host "At commit: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"

python -m pip install --quiet numpy tokenizers
Write-Host "Running the offline self-test of the tool..."
python tools\autoquant\test_autoquant.py
if ($LASTEXITCODE -ne 0) { throw "autoquant self-test FAILED: do not use the tool until this is fixed" }
Write-Host "OK. Next: give Claude the text in tools\autoquant\friend\CLAUDE_PROMPT.md"
