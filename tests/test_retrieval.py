from abx.io.datasets import load_chunk_metadata
from abx.retrieval.embed import build_index
from abx.retrieval.retrieve import retrieve_top_k


def test_retrieval_pipeline(tmp_path) -> None:
    chunks = load_chunk_metadata("corpus/chunks/metadata.jsonl")
    index = build_index(chunks)
    results = retrieve_top_k("Which rocket launches Artemis II?", index, top_k=1)
    assert results
    assert "Artemis II" in results[0].text
