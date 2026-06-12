# CSC491 Nautilus cluster setup for Windows
# Run from PowerShell in the repo root:
#   powershell -ExecutionPolicy Bypass -File .\cluster\setup-windows.ps1

$ErrorActionPreference = "Stop"

function Find-WingetTool {
    param([string]$Name)
    $item = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "$Name.exe" -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($item) { return $item.FullName }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Add-UserPathEntry {
    param([string]$Dir)
    if (-not $Dir -or -not (Test-Path $Dir)) { return }
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = $userPath -split ";" | Where-Object { $_ -and $_.Trim() -ne "" }
    if ($parts -notcontains $Dir) {
        $parts = @($Dir) + $parts
        [Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), "User")
        $env:Path = "$Dir;$env:Path"
        Write-Host "Added to user PATH: $Dir"
    }
}

function Ensure-OidcLoginPlugin {
    $plugin = Get-Command kubectl-oidc_login -ErrorAction SilentlyContinue
    if ($plugin) {
        Write-Host "oidc-login plugin: $($plugin.Source)"
        return
    }

    $kubelogin = Find-WingetTool "kubelogin"
    if (-not $kubelogin) {
        Write-Host "Installing kubelogin via winget..."
        winget install int128.kubelogin --accept-package-agreements --accept-source-agreements | Out-Null
        $kubelogin = Find-WingetTool "kubelogin"
    }

    if (-not $kubelogin) {
        throw "kubelogin not found after install"
    }

    $binDir = Join-Path $env:USERPROFILE ".kube\bin"
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    Copy-Item $kubelogin (Join-Path $binDir "kubectl-oidc_login.exe") -Force
    Add-UserPathEntry $binDir
    Write-Host "oidc-login plugin installed: $binDir\kubectl-oidc_login.exe"
}

Write-Host "==> CSC491 Nautilus setup (Windows)" -ForegroundColor Cyan

# 1) kubectl + helm
$kubectl = Find-WingetTool "kubectl"
$helm = Find-WingetTool "helm"
if (-not $kubectl) {
    Write-Host "Installing kubectl..."
    winget install Kubernetes.kubectl --accept-package-agreements --accept-source-agreements | Out-Null
    $kubectl = Find-WingetTool "kubectl"
}
if (-not $helm) {
    Write-Host "Installing helm..."
    winget install Helm.Helm --accept-package-agreements --accept-source-agreements | Out-Null
    $helm = Find-WingetTool "helm"
}
if (-not $kubectl -or -not $helm) {
    throw "kubectl or helm missing after install"
}

Add-UserPathEntry (Split-Path $kubectl -Parent)
Add-UserPathEntry (Split-Path $helm -Parent)

Write-Host "kubectl: $kubectl"
Write-Host "helm:    $helm"
& $kubectl version --client
& $helm version

# 2) OIDC login plugin (kubelogin; krew often fails on Windows without Developer Mode)
Ensure-OidcLoginPlugin
& $kubectl oidc-login --help | Select-Object -First 2

# 3) Helm repo
& $helm repo add kuberay https://ray-project.github.io/kuberay-helm 2>$null
& $helm repo update
& $helm repo list

# 4) kubeconfig
$kubeDir = Join-Path $env:USERPROFILE ".kube"
New-Item -ItemType Directory -Force -Path $kubeDir | Out-Null
$configPath = Join-Path $kubeDir "config"
if (-not (Test-Path $configPath)) {
    Write-Host ""
    Write-Host "==> kubeconfig not found at $configPath" -ForegroundColor Yellow
    Write-Host "    1. Log in to the NRP portal: https://portal.nrp-nautilus.io/"
    Write-Host "    2. Download your kubeconfig"
    Write-Host "    3. Save it as: $configPath"
    Write-Host "    4. Run: powershell -ExecutionPolicy Bypass -File .\cluster\patch-kubeconfig.ps1"
} else {
    Write-Host "Found kubeconfig: $configPath"
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "patch-kubeconfig.ps1")
}

Write-Host ""
Write-Host "==> Setup complete." -ForegroundColor Green
Write-Host "Next: powershell -ExecutionPolicy Bypass -File .\cluster\verify-cluster.ps1"
Write-Host "Then (Git Bash): ./cluster/run.sh --name matrix_hpo --profile hpo --workers 4,16 --iterations 200"
Write-Host "Open a NEW terminal so PATH changes take effect."
