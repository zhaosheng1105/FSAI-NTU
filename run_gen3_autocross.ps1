param(
    [int]$OnnxDevice = 0,
    [string]$RunDir,
    [string]$ZedVendor = 'runs/zed_vendor',
    [int]$ZedPort = 30600,
    [switch]$ShowWindow,
    [string]$BaselineCheckout
)

$ErrorActionPreference = 'Stop'
$previousPythonPath = $env:PYTHONPATH
$previousPythonUtf8 = $env:PYTHONUTF8
$previousBaseline = $env:FSAI_BASELINE_DRIVER
$previousDevice = $env:FSAI_DML_DEVICE
Push-Location -LiteralPath $PSScriptRoot
try {
    $ort = (Resolve-Path -LiteralPath 'runs/ort_dml').Path
    $env:PYTHONPATH = $ort
    $env:PYTHONUTF8 = '1'
    $options = @{
        VisionControl = $true
        Imu = $true
        Mission = 'autocross'
        Speed = 3.2
        FPS = 12
        Frames = 1100
        Duration = 95
        Weights = 'runs/external_weights/zawar_fsoco_yolov8m.onnx'
        ShowWindow = $ShowWindow.IsPresent
    }
    $runLabel = 'gen3'
    if ($BaselineCheckout) {
        $commit = git -C $BaselineCheckout rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $commit -ne '640d06a037fa2d81029233b37067f269b39383bf') {
            throw 'BaselineCheckout must point to the zed2i-ddt-v1.2 checkout.'
        }
        $env:FSAI_BASELINE_DRIVER = (Resolve-Path -LiteralPath (Join-Path $BaselineCheckout 'scripts/drive_fsds_vision.py')).Path
        $env:FSAI_DML_DEVICE = [string]$OnnxDevice
        $options.DriverScript = 'scripts/drive_v12_directml.py'
        $runLabel = 'v1.2-matched'
    }
    else {
        $options.ImuHz = 400
        $options.OnnxProvider = 'directml'
        $options.OnnxDevice = $OnnxDevice
        $options.ZedVendor = $ZedVendor
        $options.ZedOptics = 'configs/zed-sdk-5.6.1-fsds-optics.json'
        $options.ZedPort = $ZedPort
    }
    if (-not $RunDir) { $RunDir = 'runs/reproduction/' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '-' + $runLabel }
    & .\scripts\run_fsds_capture.ps1 -RunDir $RunDir @options
    $checks = @('--mission', 'autocross')
    if (-not $BaselineCheckout) { $checks += '--require-gen3' }
    & .\.venv\Scripts\python.exe scripts/verify_run.py $RunDir @checks
    if ($LASTEXITCODE -ne 0) { throw "Autocross acceptance checks failed. See $RunDir." }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONUTF8 = $previousPythonUtf8
    $env:FSAI_BASELINE_DRIVER = $previousBaseline
    $env:FSAI_DML_DEVICE = $previousDevice
    Pop-Location
}
