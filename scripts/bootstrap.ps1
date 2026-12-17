param(
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& ".venv\Scripts\python.exe" -m pip install --upgrade pip
& ".venv\Scripts\python.exe" -m pip install -e "." --no-build-isolation
& ".venv\Scripts\python.exe" scripts\make_demo_data.py
& ".venv\Scripts\python.exe" scripts\train_demo.py --device $Device
