from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch, os, sys
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
if len(sys.argv)!=3:
    print("usage: python scripts/merge_lora.py <LORA_DIR> <OUT_DIR>")
    sys.exit(1)
LORA_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
os.makedirs(OUT_DIR, exist_ok=True)
tok = AutoTokenizer.from_pretrained(BASE, use_fast=True, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, trust_remote_code=True)
m = PeftModel.from_pretrained(m, LORA_DIR)
m = m.merge_and_unload()
m.save_pretrained(OUT_DIR, safe_serialization=True)
tok.save_pretrained(OUT_DIR)
print(OUT_DIR)
