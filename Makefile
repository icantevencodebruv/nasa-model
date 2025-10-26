.PHONY: env install pins vllm-base verify dummy cfg eval-base enable-retrieval lora-merge vllm-tuned wire-tuned eval-tuned doctor
env:
	scripts/env_bootstrap.sh
install:
	scripts/install_project.sh
pins:
	scripts/runtime_pins.sh
vllm-base:
	scripts/launch_vllm_base.sh
verify:
	scripts/verify_vllm.sh
dummy:
	scripts/make_dummy_spaceqa.sh
cfg:
	scripts/configure_abx_baseline.sh
eval-base:
	scripts/run_eval_base.sh
enable-retrieval:
	scripts/enable_retrieval.sh
lora-merge:
	. .venv/bin/activate; pip install peft safetensors; python scripts/merge_lora.py $(LORA_DIR) $(OUT_DIR)
vllm-tuned:
	scripts/launch_vllm_tuned.sh $(MERGED_DIR)
wire-tuned:
	scripts/wire_tuned_in_config.sh
eval-tuned:
	scripts/run_eval_tuned.sh
doctor:
	scripts/doctor.sh
