#!/usr/bin/env bash
# Complete the ai8x env: the earlier visdom build (torchnet->distiller dep) failed under
# uv build isolation (missing pkg_resources), which aborted installing the rest (matplotlib...).
cd /home/ismail/MA2/MLonMCU/ai8x-training || exit 1
UV=/home/ismail/MA2/MLonMCU/PROJECT/.venv/bin/uv
PY=.venv/bin/python

echo "==[a] setuptools that still ships pkg_resources =="
$UV pip install --python $PY "setuptools<80" wheel pip
$PY -c "import pkg_resources; print('pkg_resources OK')"

echo "==[b] visdom without build isolation (uses env setuptools) =="
$UV pip install --python $PY --no-build-isolation visdom==0.2.4

echo "==[c] finish base + dataset requirements (matplotlib, seaborn, opencv, ...) =="
$UV pip install --python $PY -r requirements-base.txt -r requirements-datasets.txt

echo "==[d] verify =="
$PY -c "import ai8x; print('ai8x OK')" || echo AI8X_FAIL
if $PY train.py --help >/dev/null 2>&1; then echo "train.py loads OK"; else echo "train.py load error:"; $PY train.py --help 2>&1 | tail -8; fi
echo "==[done]=="
