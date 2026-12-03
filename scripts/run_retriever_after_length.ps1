$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$summary = "runs\gemma4b_length_dev\summary.json"
while (-not (Test-Path $summary)) {
    Start-Sleep -Seconds 60
}

$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

& ".\.venv\Scripts\python.exe" scripts\train_answer_aware_retriever.py `
    --encoder BAAI/bge-m3 `
    --output-dir runs\carma_retriever_2B `
    --embed-batch-size 32 `
    --mine-batch-size 256 `
    --train-batch-size 256 `
    --epochs 10

if ($LASTEXITCODE -ne 0) {
    throw "Answer-aware 2B retriever training failed."
}
