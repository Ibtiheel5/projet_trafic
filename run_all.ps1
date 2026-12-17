# Exécute tout le projet sous Windows (PowerShell).
# Usage :  .\run_all.ps1            (30 jours de streaming)
#          .\run_all.ps1 -Days 10
param([int]$Days = 30)
$ErrorActionPreference = "Stop"
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:PYTHONUTF8 = "1"

$steps = @(
    @("src/01_eda_preparation.py"),
    @("src/02_prediction.py"),
    @("src/03_congestion.py"),
    @("src/05_streaming.py", "--days", "$Days", "--interval", "1")
)
foreach ($s in $steps) {
    Write-Host "`n===== python $($s -join ' ') =====" -ForegroundColor Cyan
    & python @s
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nÉchec de l'étape $($s[0]) (code $LASTEXITCODE). Arrêt." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
Write-Host "`nTerminé. Résultats : outputs\metrics et outputs\figures" -ForegroundColor Green
