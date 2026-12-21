import pytest

from AgentCrew.modules.llm.model_registry import ModelRegistry
from AgentCrew.modules.llm.types import Model
from AgentCrew.modules.utils.vision_preprocessing import (
    BROWSER_VISUAL_GROUNDING_PROMPT,
    BROWSER_VISUAL_OMITTED_TEXT,
    VISION_DESCRIPTION_PROMPT,
    VisionDescriptionCache,
    VisionPreprocessingUtils,
    build_vision_cache_key,
    fingerprint_image_url,
    normalize_remote_url,
)


class StubLLM:
    provider_name = "test_provider"
    model = "text-model"

    def __init__(self):
        self.describe_calls = 0
        self.seen_model_ids = []

    async def process_message(self, prompt, temperature=0, model_id=None):
        self.describe_calls += 1
        self.seen_model_ids.append(model_id)
        return "A detailed generated description."


@pytest.fixture(autouse=True)
def model_registry_fixture():
    registry = ModelRegistry.get_instance()
    old_models = registry.models.copy()
    old_current = registry.current_model
    registry.register_model(
        Model(
            id="text-model",
            provider="test_provider",
            name="Text Model",
            description="Text model",
            capabilities=["stream"],
            vision_model="vision-model",
        )
    )
    registry.register_model(
        Model(
            id="vision-model",
            provider="test_provider",
            name="Vision Model",
            description="Vision model",
            capabilities=["stream", "vision"],
        )
    )
    yield
    registry.models = old_models
    registry.current_model = old_current


def test_fingerprint_data_url_uses_decoded_bytes():
    first = fingerprint_image_url("data:image/png;base64,aGVsbG8=")
    second = fingerprint_image_url("data:image/png;base64,aGVsbG8=")

    assert first == second
    assert first["image_source_type"] == "data_url"
    assert first["image_mime_type"] == "image/png"


def test_remote_url_normalization_removes_fragment_and_sorts_query():
    normalized = normalize_remote_url("HTTPS://Example.com/image.png?b=2&a=1#frag")

    assert normalized == "https://example.com/image.png?a=1&b=2"


def test_cache_key_changes_when_vision_model_changes():
    key_a = build_vision_cache_key(
        image_fingerprint="sha256:image",
        provider="provider",
        vision_model="vision-a",
    )
    key_b = build_vision_cache_key(
        image_fingerprint="sha256:image",
        provider="provider",
        vision_model="vision-b",
    )

    assert key_a != key_b


def test_cache_round_trip(tmp_path):
    cache = VisionDescriptionCache(base_path=tmp_path)
    cache.set("sha256:test", {"description": "cached"})

    assert cache.get("sha256:test")["description"] == "cached"


@pytest.mark.asyncio
async def test_preprocess_replaces_image_and_uses_current_llm_service_cache(tmp_path):
    cache = VisionDescriptionCache(base_path=tmp_path)
    llm = StubLLM()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,aGVsbG8="},
                },
            ],
        }
    ]

    await VisionPreprocessingUtils.preprocess_messages(messages, llm, cache)

    assert messages[0]["content"][1]["type"] == "text"
    assert "A detailed generated description." in messages[0]["content"][1]["text"]
    assert llm.describe_calls == 1
    assert llm.seen_model_ids == ["vision-model"]


class PromptStub(StubLLM):
    def __init__(self):
        super().__init__()
        self.prompts: list[object] = []

    async def process_message(self, prompt, temperature=0, model_id=None):
        self.prompts.append(prompt)
        self.describe_calls += 1
        self.seen_model_ids.append(model_id)
        return "grid points"


def _prompt_text(prompt: object) -> str:
    if not isinstance(prompt, list):
        return str(prompt)
    chunks: list[str] = []
    for message in prompt:
        content = message.get("content", [])
        if isinstance(content, list):
            chunks.extend(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    return "\n".join(chunks)


def _image_part(role: str | None = None) -> dict:
    part = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,aGVsbG8="},
    }
    if role:
        part["agentcrew_image_role"] = role
    return part


@pytest.mark.asyncio
async def test_browser_visual_image_uses_grounding_prompt_and_strips_role(tmp_path):
    llm = PromptStub()
    cache = VisionDescriptionCache(base_path=tmp_path)
    messages = [{"role": "tool", "content": [_image_part("browser_visual")]}]

    await VisionPreprocessingUtils.preprocess_messages(messages, llm, cache)

    replacement = messages[0]["content"][0]
    assert replacement["type"] == "text"
    assert "agentcrew_image_role" not in replacement
    assert BROWSER_VISUAL_GROUNDING_PROMPT in _prompt_text(llm.prompts[0])
    assert VISION_DESCRIPTION_PROMPT not in _prompt_text(llm.prompts[0])


@pytest.mark.asyncio
async def test_generic_image_still_uses_description_prompt(tmp_path):
    llm = PromptStub()
    cache = VisionDescriptionCache(base_path=tmp_path)
    messages = [{"role": "user", "content": [_image_part()]}]

    await VisionPreprocessingUtils.preprocess_messages(messages, llm, cache)

    assert VISION_DESCRIPTION_PROMPT in _prompt_text(llm.prompts[0])
    assert BROWSER_VISUAL_GROUNDING_PROMPT not in _prompt_text(llm.prompts[0])


@pytest.mark.asyncio
async def test_browser_visual_without_companion_is_omitted():
    registry = ModelRegistry.get_instance()
    registry.register_model(
        Model(
            id="blind-model",
            provider="test_provider",
            name="Blind",
            description="No vision companion",
            capabilities=["stream"],
        )
    )
    llm = PromptStub()
    llm.model = "blind-model"
    messages = [{"role": "tool", "content": [_image_part("browser_visual")]}]

    await VisionPreprocessingUtils.preprocess_messages(messages, llm)

    assert messages[0]["content"][0]["text"] == BROWSER_VISUAL_OMITTED_TEXT
    assert llm.prompts == []


def test_browser_visual_purpose_changes_cache_key():
    plain = build_vision_cache_key(
        image_fingerprint="sha256:image",
        provider="provider",
        vision_model="vision-a",
    )
    grounded = build_vision_cache_key(
        image_fingerprint="sha256:image",
        provider="provider",
        vision_model="vision-a",
        purpose="browser_visual",
    )

    assert plain != grounded
