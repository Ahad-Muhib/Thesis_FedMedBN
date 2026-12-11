param([switch]$ReplayBanglaBert, [switch]$AllModelDp, [int]$WaitForProcess = 0)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
Set-Location -LiteralPath $PSScriptRoot
$env:HSA_OVERRIDE_GFX_VERSION = '10.3.0'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUNBUFFERED = '1'
$python = Join-Path $PSScriptRoot '.venv-rocm\Scripts\python.exe'
$output = 'results/defence'
$logs = 'results/logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$queueLog = Join-Path $logs 'defence_queue.log'
if ($WaitForProcess -and (Get-Process -Id $WaitForProcess -ErrorAction SilentlyContinue)) {
    Add-Content $queueLog "$(Get-Date -Format o) WAITING for PID $WaitForProcess"
    Wait-Process -Id $WaitForProcess -ErrorAction SilentlyContinue
}

function Invoke-DefenceRun($model, $methods, $batch, $physical, $noise = '1.1') {
    $name = "${model}_${methods}_${noise}"
    Add-Content $queueLog "$(Get-Date -Format o) START $name"
    & $python -u run_experiments.py --models $model --methods $methods --epochs 5 --rounds 5 `
        --local-epochs 1 --max-len 192 --batch-size $batch --dp-physical-batch-size $physical `
        --noise $noise --out-dir $output --require-gpu --skip-existing *> "$logs/defence_$name.log"
    $runExit = $LASTEXITCODE
    Add-Content $queueLog "$(Get-Date -Format o) EXIT $runExit $name"
    if ($runExit -ne 0) {
        Write-Warning "Run $name exited with $runExit. See $logs/defence_$name.log."
    } else {
        & $python make_defence_report.py --out-dir $output *>> "$logs/defence_report.log"
    }
}

if ($ReplayBanglaBert) {
    Invoke-DefenceRun 'banglabert' 'centralized,fedavg' 8 4
}
Invoke-DefenceRun 'banglabert' 'dp' 8 4 '1.1'
Invoke-DefenceRun 'bangla_bert_base' 'centralized,fedavg' 8 3
Invoke-DefenceRun 'mbert' 'centralized,fedavg' 8 3
Invoke-DefenceRun 'mt5' 'centralized,fedavg' 4 1
Invoke-DefenceRun 'banglabert' 'dp' 8 4 '2.0,0.5'
if ($AllModelDp) {
    Invoke-DefenceRun 'bangla_bert_base' 'dp' 8 3 '1.1,2.0,0.5'
    Invoke-DefenceRun 'mbert' 'dp' 8 3 '1.1,2.0,0.5'
    Invoke-DefenceRun 'mt5' 'dp' 4 1 '1.1,2.0,0.5'
}
Add-Content $queueLog "$(Get-Date -Format o) QUEUE FINISHED"
