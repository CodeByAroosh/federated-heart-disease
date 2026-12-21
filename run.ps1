$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is not installed. Install it from https://docs.astral.sh/uv/getting-started/installation/ and rerun this script."
}

uv python install 3.12
if ($LASTEXITCODE -ne 0) {
    throw "Could not install Python 3.12."
}

uv sync --python 3.12
if ($LASTEXITCODE -ne 0) {
    throw "Dependency setup failed. Read the uv error above."
}

$env:FED_HEART_DISEASE_DATA_DIR = Join-Path $PSScriptRoot "data\fed_heart_disease"

uv run flwr run . --stream --federation-config="num-supernodes=4"
if ($LASTEXITCODE -ne 0) {
    throw "Flower stopped with an error. Read the output above."
}