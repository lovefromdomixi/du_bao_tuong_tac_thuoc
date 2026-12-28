#!/usr/bin/env bash
set -e

echo "=== [1/3] Installing Python dependencies ==="
python -m pip install --upgrade pip
pip install -r requirements.txt ipykernel jupyter

echo "=== [2/3] Registering Jupyter kernel ==="
python -m ipykernel install --user --name python3 --display-name "Python 3 (DDI CDSS)"

echo "=== [3/3] Initializing SQL Server 2022 database DDI_CDSS ==="
python scripts/init_sqlserver.py
