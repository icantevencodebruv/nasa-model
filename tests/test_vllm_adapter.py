from abx.models.interfaces import GenerationConfig
from abx.models.vllm_adapter import VLLMAdapter


class DummyResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_vllm_adapter_generate(monkeypatch) -> None:
    adapter = VLLMAdapter(
        base_url="http://localhost:8000/v1",
        model_id="test-model",
    )

    def fake_post(url, json):
        assert url.endswith("/chat/completions")
        return DummyResponse(
            {
                "choices": [{"message": {"content": "B"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }
        )

    monkeypatch.setattr(adapter._client, "post", fake_post)
    result = adapter.generate("Prompt text", GenerationConfig())
    assert result.completion == "B"
    assert result.usage.prompt_tokens == 5
    adapter.close()
