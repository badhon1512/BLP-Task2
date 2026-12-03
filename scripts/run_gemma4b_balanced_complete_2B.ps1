$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$python = ".\.venv\Scripts\python.exe"
$outputDir = "runs\gemma4b_balanced_complete_2B"
$predictions = Join-Path $outputDir "predictions.jsonl"
$scores = Join-Path $outputDir "predictions_scores.json"
$adapter = Join-Path $outputDir "adapter\adapter_model.safetensors"
$gold = "official\data\dev\all.jsonl"

New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

if (-not (Test-Path $adapter)) {
    & $python scripts\train_lora.py `
        --model google/gemma-3-4b-it `
        --load-in-4bit `
        --subtask 2B `
        --output-dir $outputDir `
        --predict-split dev `
        --prompt-style complete `
        --metadata-tags `
        --language-sampling-alpha 0.5 `
        --epochs 7 `
        --lr 1e-4 `
        --batch-size 2 `
        --grad-accum 16 `
        --lora-r 16 `
        --max-length 512 `
        --max-new-tokens 300 `
        --gen-batch-size 64 `
        --eval-samples 0 `
        --eval-strategy epoch `
        --early-stopping-patience 2 `
        --early-stopping-threshold 0.001 `
        --save-total-limit 7 `
        --train-only `
        --model-name Gemma-3-4B-it-QLoRA-2B-balanced-complete
    if ($LASTEXITCODE -ne 0) { throw "Balanced complete 2B training failed." }
}

$checkpointResults = @()
$checkpoints = Get-ChildItem (Join-Path $outputDir "checkpoints") -Directory | Sort-Object Name
if ($checkpoints.Count -eq 0) { throw "Training produced no epoch checkpoints." }

foreach ($checkpoint in $checkpoints) {
    $checkpointEvalDir = Join-Path $outputDir ("checkpoint_eval\" + $checkpoint.Name)
    $checkpointPredictions = Join-Path $checkpointEvalDir "predictions.jsonl"
    $checkpointScores = Join-Path $checkpointEvalDir "predictions_scores.json"
    New-Item -ItemType Directory -Path $checkpointEvalDir -Force | Out-Null

    if (-not (Test-Path $checkpointPredictions)) {
        & $python scripts\train_lora.py `
            --model google/gemma-3-4b-it `
            --load-in-4bit `
            --adapter $checkpoint.FullName `
            --subtask 2B `
            --output-dir $checkpointEvalDir `
            --predict-split dev `
            --prompt-style complete `
            --metadata-tags `
            --max-new-tokens 300 `
            --gen-batch-size 64 `
            --resume-generation `
            --model-name ("Gemma-3-4B-it-QLoRA-2B-balanced-" + $checkpoint.Name)
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $($checkpoint.Name)." }
    }

    if (-not (Test-Path $checkpointScores)) {
        $previousErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $python official\scorer\task.py `
            -g $gold `
            -p $checkpointPredictions `
            --output-json $checkpointScores 2>&1 | Tee-Object -FilePath (Join-Path $checkpointEvalDir "scores.txt")
        $scorerExitCode = $LASTEXITCODE
        $ErrorActionPreference = $previousErrorActionPreference
        if ($scorerExitCode -ne 0) { throw "Scoring failed for $($checkpoint.Name)." }
    }

    $scoreData = Get-Content $checkpointScores -Raw | ConvertFrom-Json
    $checkpointResults += [pscustomobject]@{
        checkpoint = $checkpoint.Name
        path = $checkpoint.FullName
        macro_bertscore_f1 = [double]$scoreData.'2B_all'.bertscore_f1
        bn = [double]$scoreData.results.'2B'.bn.bertscore_f1
        en = [double]$scoreData.results.'2B'.en.bertscore_f1
        as = [double]$scoreData.results.'2B'.as.bertscore_f1
        hi = [double]$scoreData.results.'2B'.hi.bertscore_f1
        predictions = $checkpointPredictions
        scores = $checkpointScores
    }
}

$checkpointResults | ConvertTo-Json -Depth 4 | Set-Content `
    (Join-Path $outputDir "checkpoint_bertscore_summary.json") -Encoding UTF8
$best = $checkpointResults | Sort-Object macro_bertscore_f1 -Descending | Select-Object -First 1
Copy-Item -LiteralPath $best.predictions -Destination $predictions -Force
Copy-Item -LiteralPath $best.scores -Destination $scores -Force
$best | ConvertTo-Json -Depth 4 | Set-Content `
    (Join-Path $outputDir "selected_checkpoint.json") -Encoding UTF8
Write-Output ("Selected {0} with macro BERTScore F1 {1:F6}" -f $best.checkpoint, $best.macro_bertscore_f1)
