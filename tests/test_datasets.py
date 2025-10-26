from pathlib import Path

from abx.io.datasets import load_niche_dataset


def test_load_niche_dataset() -> None:
    dataset_path = Path("data/spaceqa_artemis.jsonl")
    samples = load_niche_dataset(dataset_path)
    assert len(samples) == 3
    assert samples[0].id == "q1"
