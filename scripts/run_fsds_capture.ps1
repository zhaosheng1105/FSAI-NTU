param(
    [Parameter(Mandatory = $true)][string]$RunDir,
    [string]$FsdsRoot = 'runs/fsds_runtime',
    [int]$Frames = 690,
    [double]$FPS = 15,
    [double]$Speed = 4,
    [int]$Port = 41451,
    [int]$CaptureWidth = 960,
    [int]$CaptureHeight = 540,
    [int]$DisparityWidth = 640,
    [int]$DetectorSize = 640,
    [switch]$ShowWindow,
    [switch]$KeepOpen,
    [switch]$VisionControl,
    [switch]$Imu,
    [switch]$Lidar,
    [switch]$LidarOdometry,
    [switch]$VerifySkidpad,
    [switch]$SkidpadVisualMap,
    [ValidateSet('acceleration','skidpad','autocross','trackdrive','demonstration')][string]$Mission,
    [double]$Duration = 115,
    [int]$Laps = 2
)

$ErrorActionPreference = 'Stop'
if ($SkidpadVisualMap -and (-not $VisionControl -or -not $Imu -or $Mission -ne 'skidpad' -or $Lidar)) {
    throw 'Use -SkidpadVisualMap with -Mission skidpad, -VisionControl and -Imu, without -Lidar.'
}
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Push-Location -LiteralPath $project
try {
    $python = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path
    $runtime = (Resolve-Path -LiteralPath $FsdsRoot).Path
    $exe = (Resolve-Path -LiteralPath (Join-Path $runtime 'FSOnline/Binaries/Win64/Blocks.exe')).Path
    $run = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)
    if (Test-Path -LiteralPath $run) { throw "Run directory already exists: $run" }
    $config = Join-Path $run 'config'
    $sequence = Join-Path $run 'sequence'
    $prepare = @('prepare', '--config', $config, '--port', $Port,
                 '--width', $CaptureWidth, '--height', $CaptureHeight)
    if ($ShowWindow) { $prepare += '--show-window' }
    if ($Imu) { $prepare += '--imu' }
    if ($Lidar) {
        if (-not $VisionControl) { throw 'Use -Lidar with -VisionControl.' }
        $prepare += '--lidar'
    }
    if ($Mission) { $prepare += @('--mission', $Mission) }
    if ($KeepOpen -and -not $ShowWindow) { throw 'Use -ShowWindow with -KeepOpen.' }
    & $python scripts/record_fsds_rgb.py @prepare
    if ($LASTEXITCODE -ne 0) { throw 'FSDS configuration generation failed.' }
    $map = Join-Path $config 'track.csv'
    $log = Join-Path $config 'runtime.log'
    $arguments = @('FSOnline', ('-CustomMapPath="' + $map + '"'), ('-abslog="' + $log + '"'),
                   '-vulkan', '-windowed', '-ResX=1280', '-ResY=720', '-unattended', '-nosound')
    $style = 'Normal'
    if (-not $ShowWindow) {
        $style = 'Hidden'
        $arguments += '-RenderOffscreen'
    }
    $launch = @{ FilePath = $exe; WorkingDirectory = $config; ArgumentList = $arguments; WindowStyle = $style }
    $process = Start-Process @launch -PassThru
    $recorded = $false
    try {
        $ready = $false
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            if ($process.HasExited) { break }
            $probe = [System.Net.Sockets.TcpClient]::new()
            try {
                $probe.Connect('127.0.0.1', $Port)
                $ready = $true
                break
            }
            catch { Start-Sleep -Milliseconds 500 }
            finally { $probe.Dispose() }
        }
        if (-not $ready) { throw "FSDS RPC is unavailable. See $log" }
        Start-Sleep -Milliseconds 900
        if ($process.HasExited) { throw "FSDS exited before the course was ready. See $log" }
        $capture = @('--config', $config, '--out', $sequence, '--port', $Port,
                     '--frames', $Frames, '--fps', $FPS, '--speed', $Speed)
        if ($VisionControl) {
            $capture += @('--disparity-width', $DisparityWidth, '--detector-size', $DetectorSize)
            if ($Imu) { $capture += '--imu' }
            if ($Lidar) { $capture += '--lidar' }
            if ($LidarOdometry) { $capture += '--lidar-odometry' }
            if ($VerifySkidpad) { $capture += '--verify-skidpad' }
            if ($SkidpadVisualMap) { $capture += '--skidpad-visual-map' }
            if ($Mission) { $capture += @('--mission', $Mission) }
            & $python scripts/drive_fsds_vision.py @capture --duration $Duration --laps $Laps
        }
        else {
            & $python scripts/record_fsds_rgb.py record @capture --drive
        }
        if ($LASTEXITCODE -ne 0) { throw "Recording failed. See $log" }
        $recorded = $true
    }
    finally {
        if (-not $process.HasExited -and -not ($KeepOpen -and $recorded)) {
            Stop-Process -Id $process.Id
        }
    }
}
finally { Pop-Location }
