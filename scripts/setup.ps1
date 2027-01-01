# One-time setup on Windows: Python venv, Node packages, MediaPipe assets and .env.
# Windows version of scripts/setup.sh. Run from the project folder:
#   scripts\setup.cmd
# or: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

# --- find Python 3.11+ (the "py" launcher first, then python on PATH) --------
function Test-Python {
    param([string]$Exe, [string[]]$Arguments)
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $false }
    try {
        & $Exe @Arguments -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }   # e.g. "py -3.12" when that version is not installed
}
$py = $null
$pyArgs = @()
if ($env:PYTHON) { $py = $env:PYTHON }
else {
    foreach ($v in @('-3.12', '-3.11', '-3.13')) {
        if (Test-Python 'py' @($v)) { $py = 'py'; $pyArgs = @($v); break }
    }
    if (-not $py) {
        foreach ($c in @('python', 'python3')) {
            # the Microsoft Store "python" stub fails this check, so it is skipped
            if (Test-Python $c @()) { $py = $c; break }
        }
    }
}
if (-not $py) { throw 'Python 3.11+ is required. Install it from python.org (tick "Add python.exe to PATH").' }
Write-Host "==> Python: $(& $py @pyArgs --version)"

if (-not (Get-Command node -ErrorAction SilentlyContinue)) { throw 'Node.js 20.12+ is required. Install it from nodejs.org.' }

# --- Python virtual environment + packages -------------------------------------
$venvPy = Join-Path (Get-Location) '.venv\Scripts\python.exe'
function Test-VenvPip {
    if (-not (Test-Path $venvPy)) { return $false }
    try {
        & $venvPy -m pip --version 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}
# A .venv whose pip is broken (for example, an interrupted pip upgrade leaves a
# "~ip" folder and pip fails with "cannot import name ...") is rebuilt from scratch.
if ((Test-Path .venv) -and -not (Test-VenvPip)) {
    Write-Host '==> .venv is broken (pip does not start); recreating it'
    Remove-Item -Recurse -Force .venv
}
if (-not (Test-Path .venv)) { Invoke-Checked $py ($pyArgs + @('-m', 'venv', '.venv')) }
if (-not (Test-VenvPip)) { throw 'pip does not work in the new .venv. Reinstall Python from python.org, then run scripts\setup.cmd again.' }
# pip is NOT upgraded here: on Windows a pip that upgrades itself can be left
# half-installed, which is what breaks a .venv. The bundled pip is new enough.
Invoke-Checked $venvPy @('-m', 'pip', 'install', '-q', '-r', 'backend\requirements-dev.txt')
# CPU-only PyTorch wheel (no CUDA download). On Windows this is also PyPI's default.
Invoke-Checked $venvPy @('-m', 'pip', 'install', '-q', 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu')
Invoke-Checked $venvPy @('-m', 'pip', 'install', '-q', '-r', 'ai\requirements.txt')

# --- Node packages + MediaPipe / ONNX Runtime assets ------------------------
Write-Host "==> Node: $(node --version)"
Push-Location signaling
try { Invoke-Checked 'npm' @('install', '--no-audit', '--no-fund', '--loglevel=error') } finally { Pop-Location }
Push-Location frontend
try {
    Invoke-Checked 'npm' @('install', '--no-audit', '--no-fund', '--loglevel=error')
    Invoke-Checked 'npm' @('run', 'assets')
} finally { Pop-Location }

# --- .env with a random JWT_SECRET -------------------------------------------
if (-not (Test-Path .env)) {
    $secret = (& $venvPy -c 'import secrets; print(secrets.token_urlsafe(48))').Trim()
    $lines = Get-Content .env.example | ForEach-Object { if ($_ -match '^JWT_SECRET=') { "JWT_SECRET=$secret" } else { $_ } }
    # UTF-8 without BOM and LF line endings, same as the file setup.sh writes
    [System.IO.File]::WriteAllText((Join-Path (Get-Location) '.env'), (($lines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))
    Write-Host '==> created .env with a random JWT_SECRET'
}
Write-Host '==> setup complete. Start everything with: scripts\dev.cmd'
