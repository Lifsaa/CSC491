# Kyle's end-to-end solo experiment pipeline
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase local
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase nautilus
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase seeds
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase analyze

param(
    [ValidateSet("local", "nautilus", "seeds", "analyze", "all")]
    [string]$Phase = "local",
    [int]$LocalIterations = 30,
    [int]$NautilusIterations = 200,
    [string]$Python = "C:\Users\Tony Stark\AppData\Local\Programs\Python\Python312\python.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function ResultPath {
    param([string]$Name, [int]$Workers, [int]$Seed = -1)
    $suffix = if ($Seed -ge 0) { "_seed$Seed" } else { "" }
    return Join-Path $Root "results\runs\$Name\${Workers}w_cpu_${Name}${suffix}.json"
}

function Run-Train {
    param([int]$Workers, [string]$Name, [string]$Profile, [int]$Iterations, [int]$Seed = -1)
    $out = ResultPath -Name $Name -Workers $Workers -Seed $Seed
    if (Test-Path $out) {
        Write-Host "Skipping existing: $out" -ForegroundColor DarkYellow
        return
    }
    $args = @(
        "src/train.py",
        "--workers", $Workers,
        "--name", $Name,
        "--profile", $Profile,
        "--iterations", $Iterations,
        "--no-cuda",
        "--no-evaluation"
    )
    if ($Seed -ge 0) { $args += @("--seed", $Seed) }
    Write-Host "`n>>> $Python $($args -join ' ')" -ForegroundColor Cyan
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "train.py failed for $Name $Profile ${Workers}w" }
}

function Run-LocalMatrix {
    Write-Host "==> Local matrix ($LocalIterations iterations)" -ForegroundColor Green
    foreach ($profile in @("baseline", "scaled", "hpo")) {
        $name = "kyle_local_$profile"
        foreach ($w in @(4, 16)) {
            Run-Train -Workers $w -Name $name -Profile $profile -Iterations $LocalIterations
        }
        & $Python src/compare_matrix.py $name --workers 4 16
    }
}

function Run-NautilusMatrix {
    $bash = "C:\Program Files\Git\bin\bash.exe"
    if (-not (Test-Path $bash)) { throw "Git Bash required for cluster/run.sh" }
    if (-not (Test-Path "$env:USERPROFILE\.kube\config")) {
        throw "kubeconfig missing. See cluster/kubeconfig.README"
    }
    Write-Host "==> Nautilus matrix ($NautilusIterations iterations)" -ForegroundColor Green
    # Reuse existing Ray cluster if head/worker pods are already Running.
    & $bash -lc "./cluster/run.sh --skip-deploy --name kyle_matrix_baseline --profile baseline --workers 4,16 --iterations 30"
    & $bash -lc "./cluster/run.sh --skip-deploy --name kyle_matrix_scaled --profile scaled --workers 4,16 --iterations 30"
    & $bash -lc "./cluster/run.sh --skip-deploy --name kyle_matrix_hpo --profile hpo --workers 4,16 --iterations $NautilusIterations"
}

function Run-SeedRuns {
    $bash = "C:\Program Files\Git\bin\bash.exe"
    foreach ($seed in @(0, 1, 2)) {
        & $bash -lc "./cluster/run.sh --skip-deploy --name kyle_matrix_hpo_s$seed --profile hpo --workers 4,16 --iterations $NautilusIterations --seed $seed"
    }
}

function Run-Analyze {
    Write-Host "==> Analysis" -ForegroundColor Green
    $runs = @(
        "kyle_local_baseline", "kyle_local_scaled", "kyle_local_hpo",
        "kyle_matrix_baseline", "kyle_matrix_scaled", "kyle_matrix_hpo",
        "kyle_matrix_hpo_s0", "kyle_matrix_hpo_s1", "kyle_matrix_hpo_s2"
    )
    foreach ($run in $runs) {
        $dir = Join-Path $Root "results\runs\$run"
        if (Test-Path $dir) {
            Write-Host "`n--- $run ---"
            & $Python src/compare_matrix.py $run --workers 4 16
        }
    }
    & $Python src/compare.py
    if (Test-Path "src/plot_scaling.py") { & $Python src/plot_scaling.py }
}

switch ($Phase) {
    "local"    { Run-LocalMatrix }
    "nautilus" { Run-NautilusMatrix }
    "seeds"    { Run-SeedRuns }
    "analyze"  { Run-Analyze }
    "all"      { Run-LocalMatrix; Run-NautilusMatrix; Run-SeedRuns; Run-Analyze }
}

Write-Host "`nDone ($Phase)." -ForegroundColor Green
