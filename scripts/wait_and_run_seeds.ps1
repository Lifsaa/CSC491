# Wait for Nautilus matrix to finish, then start multi-seed HPO runs.
param(
    [int]$PollSeconds = 60,
    [int]$HpoIterations = 200
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$DoneMarker = Join-Path $Root "results\runs\kyle_matrix_hpo\16w_cpu_kyle_matrix_hpo.json"
$Bash = "C:\Program Files\Git\bin\bash.exe"

Write-Host "Waiting for matrix to finish..." -ForegroundColor Cyan
Write-Host "  Marker file: $DoneMarker"

while (-not (Test-Path $DoneMarker)) {
    $local = @(
        "kyle_local_baseline", "kyle_local_scaled", "kyle_local_hpo"
    ) | ForEach-Object {
        $d = Join-Path $Root "results\runs\$_"
        if (Test-Path $d) { Get-ChildItem $d -Filter "*.json" | Measure-Object | Select-Object -Expand Count } else { 0 }
    }
    Write-Host "  $(Get-Date -Format 'HH:mm:ss') matrix still running (local json counts: $($local -join '/'))"
    Start-Sleep -Seconds $PollSeconds
}

Write-Host "Matrix complete. Starting seed runs..." -ForegroundColor Green
& $Bash -lc "cd '/c/Users/Tony Stark/Desktop/CSC-Senior Project/CSC491' && bash ./cluster/run_seed_runs.sh $HpoIterations"

Write-Host "Seed runs finished." -ForegroundColor Green
