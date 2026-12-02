"""Optional Anthropic (Claude) backend. Requires ``pip install 'specialty-claims-lab[llm]'``.

Uses JSON-schema structured outputs so the response is schema-valid JSON, and opts into
server-side refusal fallbacks by default (set ``fallbacks=None`` to disable). Credentials are
resolved by the SDK from the environment; no key is read or stored by this package.

Data governance: only send synthetic or appropriately approved and redacted data to any
external model provider.
"""

from __future__ import annotations

from typing import Any

from specialty_claims_lab.llm.base import LLMRequest, LLMResponse

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicClient:
    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        fallbacks: str | None = "default",
        client: Any | None = None,
    ):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install the optional extra: pip install 'specialty-claims-lab[llm]'") from e
        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.fallbacks = model, effort, fallbacks

    def generate(self, request: LLMRequest) -> LLMResponse:  # pragma: no cover - requires network
        output_config: dict[str, Any] = {"effort": self.effort}
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "output_config": output_config,
        }
        if self.fallbacks is not None:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks=self.fallbacks, **kwargs
            )
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            return LLMResponse(text="", model=resp.model, stop_reason="refusal", refused=True)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return LLMResponse(text=text, model=resp.model, stop_reason=resp.stop_reason or "", usage=usage)
