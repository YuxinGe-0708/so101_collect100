$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$envRoot = Join-Path $PSScriptRoot '.env'
$pythonPath = Join-Path $envRoot 'python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $condaPath = $null
    $available = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($available) { $condaPath = $available.Source }
    foreach ($candidate in @('D:\miniconda\Scripts\conda.exe',"$env:USERPROFILE\miniconda3\Scripts\conda.exe","$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe")) {
        if (-not $condaPath -and (Test-Path -LiteralPath $candidate)) { $condaPath = $candidate }
    }
    if (-not $condaPath) { throw 'Install Miniconda from your manufacturer archive, then run this installer again.' }
    & $condaPath create --prefix $envRoot python=3.10.18 pip tk -y -c conda-forge
    if ($LASTEXITCODE -ne 0) { throw 'Conda environment creation failed.' }
}
$env:PATH = "$envRoot;$envRoot\Library\bin;$envRoot\Scripts;$env:PATH"
& $pythonPath -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
& $pythonPath -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
& $pythonPath -m pip install --only-binary=:all: av==15.1.0 --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw 'PyAV Windows binary installation failed. A C++ compiler is not required; check the package index/network.' }
& $pythonPath -m pip install --only-binary=av -c (Join-Path $PSScriptRoot 'constraints.txt') -e ("{0}[feetech]" -f (Join-Path $PSScriptRoot 'lerobot'))
if ($LASTEXITCODE -ne 0) { throw 'LeRobot dependency installation failed.' }
& $pythonPath (Join-Path $PSScriptRoot 'verify_install.py')
if ($LASTEXITCODE -ne 0) { throw 'Installed package verification failed. See the error above.' }
& $pythonPath -m pip freeze | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'installed_versions.txt') -Encoding utf8
Write-Host 'Installation complete. Next run 01_configure.cmd.' -ForegroundColor Green
