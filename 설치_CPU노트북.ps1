# GPU 없는 노트북에서 시연(render_demo.py)을 돌리기 위한 설치 스크립트 (Claude 작성, 2026-12-04)
# - 파이썬 가상환경을 제출 폴더 밖(사용자 폴더\cqb_venv)에 만들어서, 제출 압축에 섞이지 않게 함
# - PyTorch는 CPU 버전 (시연은 CPU로 충분히 빠름. 학습은 GPU 노트북에서만)
# 준비: Python 3.12 설치 (https://www.python.org/downloads/ , 설치 화면에서 "Add python.exe to PATH" 체크)
# 실행: 이 폴더(cqb_drone)에서 PowerShell로
#   powershell -ExecutionPolicy Bypass -File .\설치_CPU노트북.ps1
$ErrorActionPreference = "Stop"
$venv = Join-Path $env:USERPROFILE "cqb_venv"
$py = $null
foreach ($c in @("py -3.12", "python")) {
    try { $v = Invoke-Expression "$c --version" 2>$null; if ($v -match "3\.12") { $py = $c; break } } catch {}
}
if (-not $py) { Write-Host "Python 3.12를 찾지 못했어요. python.org에서 3.12를 설치한 뒤 다시 실행하세요."; exit 1 }
Write-Host "Python: $py  →  가상환경: $venv"
if (-not (Test-Path $venv)) { Invoke-Expression "$py -m venv `"$venv`"" }
$pip = Join-Path $venv "Scripts\python.exe"
& $pip -m pip install --upgrade pip
& $pip -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
& $pip -m pip install -r requirements.txt
& $pip -c "import torch, stable_baselines3, pygame; print('설치 확인: torch', torch.__version__, '/ SB3', stable_baselines3.__version__)"
Write-Host ""
Write-Host "끝. 시연 명령 (이 폴더에서):"
Write-Host "  & `"$pip`" render_demo.py --model models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0/final_model.zip --mask-home --seed 10002 --episodes 1 --fps 12"
