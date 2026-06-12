# Verify Nautilus cluster access before running experiments

$ErrorActionPreference = "Continue"
$NS = "cal-poly-mpanto01"

function Find-Tool([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "$Name.exe" -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1).FullName
}

Write-Host "==> Verifying CSC491 cluster setup" -ForegroundColor Cyan

$kubectl = Find-Tool "kubectl"
$helm = Find-Tool "helm"
$config = Join-Path $env:USERPROFILE ".kube\config"

$ok = $true

if (-not $kubectl) { Write-Host "[FAIL] kubectl not found"; $ok = $false }
else { Write-Host "[ OK ] kubectl: $kubectl" }

if (-not $helm) { Write-Host "[FAIL] helm not found"; $ok = $false }
else { Write-Host "[ OK ] helm: $helm" }

if (-not (Test-Path $config)) {
    Write-Host "[FAIL] kubeconfig missing: $config"
    Write-Host "       Download from NRP portal and save there."
    $ok = $false
} else {
    Write-Host "[ OK ] kubeconfig: $config"
}

$oidcPlugin = Get-Command kubectl-oidc_login -ErrorAction SilentlyContinue
if ($oidcPlugin) {
    Write-Host "[ OK ] oidc-login plugin: $($oidcPlugin.Source)"
} else {
    $fallback = Join-Path $env:USERPROFILE ".kube\bin\kubectl-oidc_login.exe"
    if (Test-Path $fallback) {
        Write-Host "[ OK ] oidc-login plugin: $fallback (restart terminal if kubectl cannot find it)"
    } else {
        Write-Host "[WARN] oidc-login plugin not found (run setup-windows.ps1)"
    }
}

if ($helm) {
    $repos = & $helm repo list 2>$null | Out-String
    if ($repos -match "kuberay") {
        Write-Host "[ OK ] kuberay helm repo configured"
    } else {
        Write-Host "[WARN] kuberay helm repo missing. Run: helm repo add kuberay https://ray-project.github.io/kuberay-helm"
    }
}

if ($kubectl -and (Test-Path $config)) {
    Write-Host ""
    Write-Host "==> Testing cluster access (browser may open for OIDC login)..."
    & $kubectl get pods -n $NS
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[ OK ] Can access namespace $NS" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] Could not access namespace $NS" -ForegroundColor Red
        $ok = $false
    }
}

if ($ok) {
    Write-Host ""
    Write-Host "Ready to run: ./cluster/run.sh --name matrix_hpo --profile hpo --workers 4,16 --iterations 200" -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Fix the items above, then re-run this script." -ForegroundColor Yellow
exit 1
