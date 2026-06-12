# Apply Windows-friendly OIDC settings to ~/.kube/config
# See cluster/SETUP.md and https://nrp.ai/documentation/userdocs/start/getting-started/

$ErrorActionPreference = "Stop"
$configPath = Join-Path $env:USERPROFILE ".kube\config"

if (-not (Test-Path $configPath)) {
    Write-Host "ERROR: kubeconfig not found at $configPath" -ForegroundColor Red
    Write-Host "Download it from the NRP portal first."
    exit 1
}

$content = Get-Content $configPath -Raw
$original = $content

# Undo a bad prior patch that merged args into one line.
$content = $content -replace '- oidc-login --listen-address=127\.0\.0\.1:18000', '- oidc-login'

# Prefer disk token cache on Windows.
$content = $content.Replace('token-cache-storage=memory', 'token-cache-storage=disk')
$content = $content.Replace('token-cache-storage=keyring', 'token-cache-storage=disk')

# Use a fixed local port (NRP docs: avoids port 8000 conflicts on Windows).
$content = $content.Replace('--listen-address=0.0.0.0:8000', '--listen-address=127.0.0.1:18000')
$content = $content.Replace('--listen-address=0.0.0.0:18000', '--listen-address=127.0.0.1:18000')

# Add token-cache-storage if missing (must be its own args list entry).
if ($content -notmatch 'token-cache-storage=disk') {
    $content = $content -replace '(- --oidc-extra-scope=profile,offline_access)', "`$1`n      - --token-cache-storage=disk"
}

if ($content -eq $original) {
    Write-Host "kubeconfig already patched (or no changes needed)."
} else {
    if (-not (Test-Path "$configPath.bak")) {
        Copy-Item $configPath "$configPath.bak" -Force
    }
    Set-Content -Path $configPath -Value $content -NoNewline
    Write-Host "Patched kubeconfig. Backup: $configPath.bak"
}

Write-Host "kubeconfig ready at $configPath"
