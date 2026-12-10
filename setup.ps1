param(
    [string]$Python,
    [ValidateSet('cuda', 'cpu')][string]$Compute = 'cuda'
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $pythonArgs = @()
    if (-not $Python) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $Python = 'py'
            $pythonArgs = @('-3.12')
        }
        elseif (Get-Command uv -ErrorAction SilentlyContinue) {
            $Python = 'uv'
            $pythonArgs = @('run', '--no-project', '--python', '3.12.14', 'python')
        }
        else { $Python = 'python' }
    }
    & $Python @pythonArgs -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) and sys.maxsize > 2**32 else 1)'
    if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 or pass -Python with its executable path.' }
    $venv = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $venv -PathType Leaf)) {
        & $Python @pythonArgs -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
    }

    $wheel = if ($Compute -eq 'cuda') { 'cu126' } else { 'cpu' }
    & $venv -m pip install --index-url "https://download.pytorch.org/whl/$wheel" --extra-index-url https://pypi.org/simple -c requirements-lock.txt "torch==2.6.0+$wheel" "torchvision==0.21.0+$wheel"
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install the locked PyTorch wheels.' }
    & $venv -m pip install --index-url https://pypi.org/simple -r requirements-lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install the locked Python packages.' }
    & $venv -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency check failed.' }

    if ($Compute -eq 'cuda') {
        & $venv -c 'import torch,sys; print(torch.__version__); sys.exit(0 if torch.cuda.is_available() else 1)'
        if ($LASTEXITCODE -ne 0) { throw 'CUDA inference unavailable. Check the NVIDIA driver and GPU. Use -Compute cpu for a smoke test.' }
    }
    & $venv scripts/fetch_assets.py
    if ($LASTEXITCODE -ne 0) { throw 'Install or verify the upstream simulator and weights as described in README.md.' }

    $weights = 'runs/external_weights/zawar_fsoco_yolov8m.onnx'
    if (-not (Test-Path -LiteralPath $weights -PathType Leaf)) {
        & $venv -m pip install --no-deps onnx==1.17.0
        if ($LASTEXITCODE -ne 0) { throw 'Unable to install the ONNX exporter.' }
        & $venv -c "from ultralytics import YOLO; YOLO('runs/external_weights/zawar_fsoco_yolov8m.pt').export(format='onnx', imgsz=640, opset=17, dynamic=True, simplify=False, half=False, device='cpu')"
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $weights -PathType Leaf)) {
            throw 'Unable to export the YOLO model to FP32 ONNX.'
        }
    }
    & $venv -m pip install --no-deps --upgrade --target runs/ort_dml onnxruntime-directml==1.23.0
    if ($LASTEXITCODE -ne 0) { throw 'Unable to install the isolated DirectML runtime.' }
    & $venv -m pip install --no-deps 'https://download.stereolabs.com/py/pyzed-5.6-cp312-cp312-win_amd64.whl'
    if ($LASTEXITCODE -ne 0) { throw 'Unable to install the ZED SDK Python API.' }

    $sender = 'runs/zed_vendor/sender'
    $dll = Join-Path $sender 'sl_zed64.dll'
    $dllHash = '9E52AE1D5DBE07A36F4B6C3FA618A53D8F9CDB5EB763059B3BD2C03E5BC8503A'
    if (-not (Test-Path -LiteralPath $dll -PathType Leaf) -or (Get-FileHash -LiteralPath $dll).Hash -ne $dllHash) {
        $archive = 'runs/zed_vendor/sender.tar.gz'
        New-Item -ItemType Directory -Path $sender -Force | Out-Null
        $uri = 'https://stereolabs.sfo2.cdn.digitaloceanspaces.com/utils/zed_isaac_sim/sl_zed/5.6.0/sl_zed64_windows_x86_64_5.6.0.tar.gz'
        Invoke-WebRequest $uri -OutFile $archive
        if ((Get-FileHash -LiteralPath $archive).Hash -ne '0171F7291EDA486BFB06C2B4D2003A220AF6B7AD560AE9A60F7476951D3E8E97') {
            throw 'Unexpected ZED simulator sender archive checksum.'
        }
        tar -xzf $archive -C $sender sl_zed64.dll
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $dll).Hash -ne $dllHash) {
            throw 'Unable to extract and verify the ZED simulator sender.'
        }
    }
}
finally { Pop-Location }
