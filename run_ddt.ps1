param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('acceleration','skidpad','autocross','trackdrive','demonstration','all')]
    [string]$Mission,
    [string]$RunDir,
    [switch]$ShowWindow
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $presets = Get-Content -LiteralPath 'configs/missions.json' -Raw | ConvertFrom-Json
    $missions = if ($Mission -eq 'all') { $presets.missions.PSObject.Properties.Name } else { @($Mission) }
    $python = '.\.venv\Scripts\python.exe'
    $runStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    if (-not $RunDir) { $RunDir = Join-Path 'runs/reproduction' "$runStamp-$Mission" }
    $failed = @()
    foreach ($event in $missions) {
        $path = if ($Mission -eq 'all') { Join-Path $RunDir $event } else { $RunDir }
        $options = @{ RunDir = $path; Mission = $event; VisionControl = $true; Imu = $true; ShowWindow = $ShowWindow.IsPresent }
        foreach ($parameter in $presets.defaults.PSObject.Properties) { $options[$parameter.Name] = $parameter.Value }
        foreach ($parameter in $presets.missions.$event.PSObject.Properties) { $options[$parameter.Name] = $parameter.Value }
        try {
            & .\scripts\run_fsds_capture.ps1 @options
            & $python scripts/verify_run.py $path --mission $event
            if ($LASTEXITCODE -ne 0) { $failed += $event }
        }
        catch {
            Write-Warning "$event failed. $($_.Exception.Message)"
            $failed += $event
        }
    }
    if ($failed.Count) { throw "Acceptance checks failed for $($failed -join ', '). See $RunDir." }
}
finally { Pop-Location }
