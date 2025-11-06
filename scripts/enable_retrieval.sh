#!/bin/sh
set -euo pipefail
if [ -d .venv ]; then
  . .venv/bin/activate
fi
python - <<'PY'
import yaml
p="abx.yml"
y=yaml.safe_load(open(p))
y.setdefault("retrieval",{})["enabled"]=True
y["retrieval"]["top_k"]=3
open(p,"w").write(yaml.safe_dump(y,sort_keys=False))
print("ok")
PY
