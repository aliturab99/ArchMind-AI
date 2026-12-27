# Stop immediately if any command fails
$ErrorActionPreference = "Stop"

Write-Host "Starting Model Training Pipeline..." -ForegroundColor Cyan

Write-Host "Starting creating Env. and installing Packages"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Write-Host "Starting Loading Data"
if (-not (Test-Path "ResPlan")) {
    git clone -q --depth 1 https://github.com/m-agour/ResPlan
}
Expand-Archive -Path "ResPlan\ResPlan.zip" -DestinationPath "ResPlan" -Force

Write-Host "Starting setting dataset for Training"
pip install -q shapely
python floorplan.py prep --pkl ResPlan/ResPlan.pkl --split ResPlan/split.json

Write-Host "Training Model (adding 20k step as per test after 20k this start overfitting almost 96 epochs (100 batch size for each epoch) )"
if (-not (Test-Path "floorplan")) {
    New-Item -ItemType Directory -Path "floorplan" | Out-Null
}
python floorplan.py train --steps 20000 --out floorplan

Write-Host "Checking if model is working"
python floorplan.py sample --out floorplan --index 0 --rooms bedroom=3,bathroom=2,kitchen=1,living=1,balcony=1

Write-Host "Pipeline Complete!" -ForegroundColor Green
