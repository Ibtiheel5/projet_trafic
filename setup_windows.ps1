# Préparation Windows : télécharge winutils.exe et hadoop.dll (nécessaires à Spark
# pour écrire des fichiers sous Windows) dans le dossier hadoop\bin du projet.
# Usage :  powershell -ExecutionPolicy Bypass -File setup_windows.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$bin  = Join-Path $root "hadoop\bin"
New-Item -ItemType Directory -Force -Path $bin | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $root "data") | Out-Null

$base = "https://raw.githubusercontent.com/kontext-tech/winutils/master/hadoop-3.4.0-win10-x64/bin"
foreach ($f in @("winutils.exe", "hadoop.dll")) {
    $dest = Join-Path $bin $f
    if (-not (Test-Path $dest)) {
        Write-Host "Téléchargement de $f ..."
        Invoke-WebRequest -Uri "$base/$f" -OutFile $dest -UseBasicParsing
    }
}
Write-Host "OK : $bin"
Write-Host "Les scripts Python l'utilisent automatiquement (HADOOP_HOME est défini pour vous)."

# Vérifications utiles
try { $j = (& java -version 2>&1 | Select-Object -First 1); Write-Host "Java : $j" }
catch { Write-Warning "Java introuvable : installer Java 17 ou 21 (ex. Eclipse Temurin) et définir JAVA_HOME." }
$csv = Join-Path $root "data\Metro_Interstate_Traffic_Volume.csv"
if (Test-Path $csv) { Write-Host "Données : OK ($csv)" }
else { Write-Warning "Placer Metro_Interstate_Traffic_Volume.csv dans $(Join-Path $root 'data')" }
