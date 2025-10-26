#!/bin/sh
set -euo pipefail
python - <<'PY'
import yaml
p="abx.yml"
y=yaml.safe_load(open(p))
y.setdefault("models",{}).setdefault("base",{})["kind"]="vllm"
y["models"]["base"]["vllm_base_url"]="http://localhost:8000/v1"
y["models"]["base"]["model_id"]="qwen2p5-base"
y.setdefault("models",{}).setdefault("tuned",{})["kind"]="vllm"
y["models"]["tuned"]["vllm_base_url"]="http://localhost:8001/v1"
y["models"]["tuned"]["model_id"]="qwen2p5-tuned"
open(p,"w").write(yaml.safe_dump(y,sort_keys=False))
print("ok")
PY
