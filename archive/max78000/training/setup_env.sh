#!/usr/bin/env bash
# Provision the ai8x-training environment (Python 3.11, CPU PyTorch 2.3.1).
# Run from anywhere; logs progress. Not `set -e` so we see every stage's outcome.
cd /home/ismail/MA2/MLonMCU/ai8x-training || exit 1
UV=/home/ismail/MA2/MLonMCU/PROJECT/.venv/bin/uv
PY=.venv/bin/python

echo "==[1] create venv (Python 3.11.8) =="
$UV venv .venv --python 3.11.8

echo "==[2] base build tools =="
$UV pip install --python $PY -q pip setuptools wheel

echo "==[3] CPU PyTorch stack (torch/vision/audio 2.3.1) =="
$UV pip install --python $PY torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cpu

echo "==[4] base requirements =="
$UV pip install --python $PY -r requirements-base.txt

echo "==[5] dataset requirements =="
$UV pip install --python $PY -r requirements-datasets.txt

echo "==[6] distiller (editable) =="
$UV pip install --python $PY -e distiller

echo "==[7] verify =="
$PY -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())" || echo "TORCH IMPORT FAILED"
$PY -c "import ai8x; print('ai8x import OK')" || echo "AI8X IMPORT FAILED"
$PY -c "import distiller; print('distiller import OK')" || echo "DISTILLER IMPORT FAILED"
echo "==[done]=="
