$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$python = ".\.venv\Scripts\python.exe"
$adapter = "runs\gemma4b_qlora\2B\adapter"
$gold = "official\data\dev\all.jsonl"
$runRoot = "runs\gemma4b_length_dev"

$configs = @(
    @{ Name = "concise"; Style = "concise"; Scale = "1.0"; MaxTokens = "192" },
    @{ Name = "complete"; Style = "complete"; Scale = "1.0"; MaxTokens = "300" },
    @{ Name = "targeted_1.0"; Style = "targeted"; Scale = "1.0"; MaxTokens = "300" }
)

New-Item -ItemType Directory -Path $runRoot -Force | Out-Null

foreach ($config in $configs) {
    $outputDir = Join-Path $runRoot $config.Name
    $predictions = Join-Path $outputDir "predictions.jsonl"
    $scores = Join-Path $outputDir "predictions_scores.json"
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

    if (-not (Test-Path $predictions)) {
        & $python scripts\train_lora.py `
            --model google/gemma-3-4b-it `
            --load-in-4bit `
            --adapter $adapter `
            --subtask 2B `
            --output-dir $outputDir `
            --predict-split dev `
            --max-new-tokens $config.MaxTokens `
            --gen-batch-size 64 `
            --resume-generation `
            --prompt-style $config.Style `
            --length-scale $config.Scale `
            --model-name "Gemma-3-4B-it-QLoRA-2B-$($config.Name)"
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $($config.Name)" }
    }

    if (-not (Test-Path $scores)) {
        # The official scorer logs normal INFO messages to stderr. Windows PowerShell
        # wraps those as NativeCommandError records, so do not let strict mode stop
        # the pipeline before checking the scorer's actual exit code.
        $previousErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $python official\scorer\task.py `
            -g $gold `
            -p $predictions `
            --output-json $scores 2>&1 | Tee-Object -FilePath (Join-Path $outputDir "scores.txt")
        $scorerExitCode = $LASTEXITCODE
        $ErrorActionPreference = $previousErrorActionPreference
        if ($scorerExitCode -ne 0) { throw "Scoring failed for $($config.Name)" }
    }
}

& $python -c @'
import json
from pathlib import Path

root = Path("runs/gemma4b_length_dev")
summary = {}
for path in sorted(root.glob("*/predictions_scores.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    result = data["results"]["2B"]
    summary[path.parent.name] = {
        **{lang: result[lang]["bertscore_f1"] for lang in ("bn", "en", "as", "hi")},
        "macro": data["2B_all"]["bertscore_f1"],
    }
(root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
'@
