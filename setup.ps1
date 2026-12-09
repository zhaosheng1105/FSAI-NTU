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
}
finally { Pop-Location }
