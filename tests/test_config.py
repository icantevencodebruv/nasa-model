from pathlib import Path

from abx.config.schema import AbxConfig, load_config


def test_load_defaults(tmp_path: Path) -> None:
    config = load_config(
        config_path=None,
        defaults_path=Path("abx/config/defaults.yaml"),
    )
    assert isinstance(config, AbxConfig)
    assert config.project.name == "spaceqa_artemis_ab"
    assert config.models.base.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
