$ErrorActionPreference = "Stop"

$projectPath = (Resolve-Path $PSScriptRoot).Path
$wslHome = (& wsl.exe -d Ubuntu-24.04 -- printenv HOME).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wslHome) {
    throw "WSL 사용자 홈을 확인하지 못했어요."
}

$python = "$wslHome/Badminton/.venv/bin/python"
& wsl.exe -d Ubuntu-24.04 -- test -x $python
if ($LASTEXITCODE -ne 0) {
    throw "WSL Python 환경이 없어요: $python"
}

& wsl.exe -d Ubuntu-24.04 -- env BADMINTON_REQUIRE_GPU=1 $python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU를 사용할 수 없어요'; print('GPU:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) {
    throw "WSL에서 GPU를 사용할 수 없어요."
}

& wsl.exe -d Ubuntu-24.04 --cd $projectPath -- env BADMINTON_GPU=0 BADMINTON_REQUIRE_GPU=1 $python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
exit $LASTEXITCODE
