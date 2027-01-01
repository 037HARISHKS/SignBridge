# Starts backend (8000), signaling (4000) and frontend (5173) with auto-reload
# on code changes. Ctrl+C stops all three. Windows version of scripts/dev.sh.
#   scripts\dev.cmd
# or: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
if (-not (Test-Path .env)) { throw 'No .env - run scripts\setup.cmd first' }
$venvPy = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) { throw 'No .venv - run scripts\setup.cmd first' }

$procs = @()
try {
    $procs += Start-Process -FilePath $venvPy -NoNewWindow -PassThru -WorkingDirectory (Join-Path $root 'backend') `
        -ArgumentList @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8000', '--reload', '--reload-dir', 'app')
    $procs += Start-Process -FilePath 'node' -NoNewWindow -PassThru -WorkingDirectory (Join-Path $root 'signaling') `
        -ArgumentList @('--watch', 'src/index.js')
    $procs += Start-Process -FilePath 'node' -NoNewWindow -PassThru -WorkingDirectory (Join-Path $root 'frontend') `
        -ArgumentList @('node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', '5173')

    Write-Host 'SignBridge AI: open http://localhost:5173  (Ctrl+C stops everything)'
    # Stop everything if one of the three exits (for example, a port already in use)
    while ($true) {
        $dead = $procs | Where-Object { $_.HasExited }
        if ($dead) { Write-Host "A service stopped (PID $($dead[0].Id)); shutting down the others."; break }
        Start-Sleep -Seconds 1
    }
}
finally {
    # /T also stops child processes (uvicorn's reloader worker, node --watch child)
    foreach ($p in $procs) {
        if ($p -and -not $p.HasExited) { try { & taskkill /PID $p.Id /T /F 2>$null | Out-Null } catch { } }
    }
}
