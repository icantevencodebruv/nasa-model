#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
poetry run abx configure \
  --base-model-id "Qwen/Qwen2.5-1.5B-Instruct" \
  --vllm-base-url "http://localhost:8000/v1" \
  --niche-dataset "./data/spaceqa_artemis.jsonl" \
  --niche-task-type qa
python - <<'PY'
import yaml
p="abx.yml"
y=yaml.safe_load(open(p))
y.setdefault("retrieval",{})["enabled"]=False
y.setdefault("eval",{}).setdefault("decode_params",{"temperature":0.1,"top_p":0.9,"max_new_tokens":64})
open(p,"w").write(yaml.safe_dump(y,sort_keys=False))
print("ok")
PY
