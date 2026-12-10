param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('acceleration', 'skidpad', 'autocross', 'trackdrive', 'demonstration', 'all')]
    [string]$Mission,
    [int]$OnnxDevice = 0,
    [string]$RunDir,
    [string]$ZedVendor = 'runs/zed_vendor',
    [int]$ZedPort = 30600,
    [switch]$ShowWindow
)

$ErrorActionPreference = 'Stop'
$previousPythonPath = $env:PYTHONPATH
$previousPythonUtf8 = $env:PYTHONUTF8
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONPATH = (Resolve-Path -LiteralPath 'runs/ort_dml').Path
    $env:PYTHONUTF8 = '1'
    $weights = 'runs/external_weights/zawar_fsoco_yolov8m.onnx'
    if (-not (Test-Path -LiteralPath $weights -PathType Leaf)) { throw 'Run setup.ps1 to export the detector.' }
    if (-not (Test-Path -LiteralPath (Join-Path $ZedVendor 'sender/sl_zed64.dll') -PathType Leaf)) {
        throw "ZED simulator sender library is missing under $ZedVendor. Run setup.ps1."
    }
    $presets = Get-Content -LiteralPath 'configs/missions.json' -Raw | ConvertFrom-Json
    $missions = if ($Mission -eq 'all') { $presets.missions.PSObject.Properties.Name } else { @($Mission) }
    if (-not $RunDir) { $RunDir = 'runs/reproduction/' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '-' + $Mission }
    $failed = @()
    foreach ($event in $missions) {
        $path = if ($Mission -eq 'all') { Join-Path $RunDir $event } else { $RunDir }
        $options = @{
            RunDir = $path
            Mission = $event
            VisionControl = $true
            Imu = $true
            ImuHz = 400
            Weights = $weights
            OnnxProvider = 'directml'
            OnnxDevice = $OnnxDevice
            ZedVendor = $ZedVendor
            ZedOptics = 'configs/zed-sdk-5.6.1-fsds-optics.json'
            ZedPort = $ZedPort
            ShowWindow = $ShowWindow.IsPresent
        }
        foreach ($preset in @($presets.defaults, $presets.missions.$event)) {
            foreach ($parameter in $preset.PSObject.Properties) { $options[$parameter.Name] = $parameter.Value }
        }
        try {
            & .\scripts\run_fsds_capture.ps1 @options
            & .\.venv\Scripts\python.exe scripts/verify_run.py $path --mission $event --require-gen3
            if ($LASTEXITCODE -ne 0) { $failed += $event }
        }
        catch {
            Write-Warning "$event failed. $($_.Exception.Message)"
            $failed += $event
        }
    }
    if ($failed.Count) { throw "DDT mission checks failed for $($failed -join ', '). See $RunDir." }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONUTF8 = $previousPythonUtf8
    Pop-Location
}
