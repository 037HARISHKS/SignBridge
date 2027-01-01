# Runs every automated test suite (Python, signaling, frontend unit tests, typecheck).
# Windows version of scripts/test.sh.
#   scripts\test.cmd
# or: powershell -ExecutionPolicy Bypass -File scripts\test.ps1
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$venvPy = Join-Path $root '.venv\Scripts\python.exe'

function Invoke-Suite {
    param([string]$Name, [string]$Dir, [string]$Exe, [string[]]$Arguments)
    Write-Host "==> $Name"
    Push-Location (Join-Path $root $Dir)
    try {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "$Name failed" }
    } finally { Pop-Location }
}

Invoke-Suite 'Python (backend + AI)' '.'         $venvPy @('-m', 'pytest')
Invoke-Suite 'Signaling server'      'signaling' 'npm'   @('test', '--silent')
Invoke-Suite 'Frontend unit tests'   'frontend'  'npx'   @('vitest', 'run')
Invoke-Suite 'Frontend typecheck'    'frontend'  'npx'   @('tsc', '--noEmit', '-p', '.')
Write-Host 'All suites passed.'
