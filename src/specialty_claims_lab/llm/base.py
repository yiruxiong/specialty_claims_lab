"""Provider-agnostic LLM interface.

Every backend implements :class:`LLMClient.generate`, taking a system prompt, a user prompt and
a JSON schema for the expected output, and returning raw text plus metadata. Pipelines never
import a vendor SDK directly, so backends can be swapped, mocked in tests, or routed through an
internal gateway without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class LLMRequest:
    system: str
    user: str
    json_schema: dict[str, Any] | None = None
    max_tokens: int = 4000
    metadata: dict[str, Any] = field(default_factory=dict)  # tracing / mock context; never sent to vendors


@dataclass
class LLMResponse:
    text: str
    model: str
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)
    refused: bool = False


@runtime_checkable
class LLMClient(Protocol):
    name: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...
