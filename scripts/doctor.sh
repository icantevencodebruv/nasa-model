#!/bin/sh
set -euo pipefail
. .venv/bin/activate || true
PY=python
$PY -V || true
$PY - <<'PY'
import sys, json, subprocess, re
def have(mod):
    try:
        __import__(mod); return True
    except Exception:
        return False
def ver(pkg):
    import importlib.metadata as im
    try: return im.version(pkg)
    except: return "missing"
wanted={
 "python": sys.version.split()[0],
 "numpy":"1.26.4",
 "torch":"2.8.0","torchvision":"0.23.0","torchaudio":"2.8.0",
 "faiss-cpu":"1.11.0","fsspec":"2024.6.1"
}
installed={k:ver(k) for k in ["numpy","torch","torchvision","torchaudio","faiss-cpu","fsspec"]}
print(json.dumps({"python":wanted["python"],"installed":installed},indent=2))
fix=[]
for k,v in installed.items():
    if v=="missing" or v!=wanted.get(k,v):
        if k in wanted: fix.append(f"{k}=={wanted[k]}")
if fix:
    subprocess.check_call([sys.executable,"-m","pip","install","--upgrade","--force-reinstall",*fix])
print("mps:", hasattr(__import__("torch").backends,"mps") and __import__("torch").backends.mps.is_available())
PY
curl -s http://localhost:8000/v1/models || true
