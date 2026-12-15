param(
    [switch]$InstallDeps,
    [switch]$Train,
    [int]$Epochs = 6,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "PolypVision AI - Single-Command Setup & Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10+ was not found in PATH. Please install Python and retry."
    exit 1
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js / npm was not found in PATH. Please install Node.js 18+ and retry."
    exit 1
}

# 1. Verify / Install Python dependencies
$needsPython = $InstallDeps.IsPresent
if (-not $needsPython) {
    python -c "import torch, torchvision, fastapi, uvicorn, reportlab, cv2, yaml, pandas, sklearn, scipy, matplotlib, httpx" 2>$null
    if ($LASTEXITCODE -ne 0) { $needsPython = $true }
}
if ($needsPython) {
    Write-Host "[1/5] Installing Python dependencies from requirements.txt..." -ForegroundColor Yellow
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[1/5] Python dependencies verified." -ForegroundColor Green
}

# 2. Verify / Install Frontend packages
$NodeModules = Join-Path $ProjectRoot "frontend\node_modules"
if ($InstallDeps.IsPresent -or -not (Test-Path $NodeModules)) {
    Write-Host "[2/5] Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location (Join-Path $ProjectRoot "frontend")
    npm install
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -ne 0) { exit $code }
} else {
    Write-Host "[2/5] Frontend dependencies verified." -ForegroundColor Green
}

# 3. Ensure Kvasir-SEG dataset and 70/15/15 splits are downloaded & prepared
$ProcImages = Join-Path $ProjectRoot "data\processed\images"
$ProcMasks = Join-Path $ProjectRoot "data\processed\masks"
$ManifestPath = Join-Path $ProjectRoot "results\split_manifest.csv"
$ImageCount = if (Test-Path $ProcImages) { (Get-ChildItem $ProcImages -File -ErrorAction SilentlyContinue | Measure-Object).Count } else { 0 }
$MaskCount = if (Test-Path $ProcMasks) { (Get-ChildItem $ProcMasks -File -ErrorAction SilentlyContinue | Measure-Object).Count } else { 0 }

if ($ImageCount -lt 100 -or $MaskCount -lt 100 -or -not (Test-Path $ManifestPath)) {
    Write-Host "[3/5] Downloading and preparing Kvasir-SEG dataset..." -ForegroundColor Yellow
    python scripts\prepare_dataset.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[3/5] Kvasir-SEG dataset verified ($ImageCount images, $MaskCount masks)." -ForegroundColor Green
}

# 4. Ensure trained U-Net + PM Dice checkpoint and held-out test evaluation exist
$BestCheckpoint = Join-Path $ProjectRoot "models\best_model.pth"
if ($Train.IsPresent -or -not (Test-Path $BestCheckpoint)) {
    Write-Host "[4/5] Training U-Net + PM Dice model ($Epochs epochs)..." -ForegroundColor Yellow
    if ((Test-Path $BestCheckpoint) -and $Train.IsPresent) {
        python -m src.training.train --loss pm_dice --epochs $Epochs --batch-size 8 --lr 0.0005 --base-channels 32 --resume models\best_model.pth --name unet_pm_dice_final
    } else {
        python -m src.training.train --loss pm_dice --epochs $Epochs --batch-size 8 --lr 0.001 --base-channels 32 --name unet_pm_dice_final
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[4/5] Trained model verified (models\best_model.pth)." -ForegroundColor Green
}

$EvalDir = Join-Path $ProjectRoot "results\evaluation"
$HasTestSummary = (Test-Path $EvalDir) -and ((Get-ChildItem $EvalDir -Filter "*_test_summary.json" -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0)
if (-not $HasTestSummary -and (Test-Path $BestCheckpoint)) {
    Write-Host "Running held-out test split evaluation..." -ForegroundColor Yellow
    python -m src.training.evaluate --checkpoint models\best_model.pth --split test
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 5. Launch FastAPI backend in background and run Vite frontend
Write-Host "[5/5] Starting FastAPI backend (http://127.0.0.1:$BackendPort)..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath "python" `
    -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port $BackendPort" `
    -WorkingDirectory $ProjectRoot `
    -PassThru `
    -WindowStyle Minimized

try {
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$BackendPort/api/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {}
    }
    if (-not $ready) {
        throw "Backend failed to become healthy on port $BackendPort."
    }

    Write-Host "FastAPI backend ready. Opening React app at http://127.0.0.1:$FrontendPort ..." -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop both frontend and backend." -ForegroundColor DarkGray

    Push-Location (Join-Path $ProjectRoot "frontend")
    npx vite --host 127.0.0.1 --port $FrontendPort
    Pop-Location
}
finally {
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping FastAPI backend..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
